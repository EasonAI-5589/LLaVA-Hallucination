"""
DoLa (Decoding by Contrasting Layers) implementation for LLaMA.

Based on: ICLR 2024 - "DoLa: Decoding by Contrasting Layers Improves Factuality in Large Language Models"
Reference: https://arxiv.org/abs/2309.03883

This module provides DoLa-specific methods that can be added to LlamaForCausalLM.
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import List, Optional, Tuple, Union
from transformers.generation.logits_process import LogitsProcessorList
from transformers.generation.stopping_criteria import validate_stopping_criteria, StoppingCriteriaList
from transformers.generation.utils import GenerateDecoderOnlyOutput


class DoLaDecodingMixin:
    """
    Mixin class that adds DoLa decoding capabilities to LlamaForCausalLM.

    Key methods:
    - _relative_top_filter: Filters tokens below relative_top threshold
    - dola_greedy_decode: Main DoLa decoding loop with layer contrasting
    """

    def _relative_top_filter(
        self,
        scores: torch.FloatTensor,
        relative_top: float = 0.1,
        filter_value: float = -1e4,
        min_tokens_to_keep: int = 1
    ) -> torch.FloatTensor:
        """
        Filter tokens that fall below the relative_top threshold.

        Args:
            scores: Logits tensor to filter
            relative_top: Threshold as fraction of max probability
            filter_value: Value to assign to filtered tokens
            min_tokens_to_keep: Minimum tokens to keep regardless of threshold

        Returns:
            Filtered log-softmax scores
        """
        # Normalize to log probabilities
        scores_normalized = torch.log_softmax(scores, dim=-1)

        # Sort to find threshold
        sorted_logits, _ = torch.sort(scores_normalized, descending=True)
        min_thresh = sorted_logits[..., min_tokens_to_keep - 1]

        # Calculate relative threshold
        probs_max = torch.max(scores_normalized, dim=-1).values
        probs_thresh = probs_max + np.log(relative_top)
        probs_thresh = torch.min(min_thresh, probs_thresh)
        probs_thresh = probs_thresh.unsqueeze(-1)

        # Apply filter
        scores_normalized = torch.where(
            scores_normalized < probs_thresh,
            torch.full_like(scores_normalized, filter_value),
            scores_normalized
        )
        return scores_normalized

    def dola_greedy_decode(
        self,
        input_ids: torch.LongTensor,
        logits_processor: Optional[LogitsProcessorList] = None,
        stopping_criteria: Optional[StoppingCriteriaList] = None,
        max_length: Optional[int] = None,
        pad_token_id: Optional[int] = None,
        eos_token_id: Optional[Union[int, List[int]]] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        output_scores: Optional[bool] = None,
        return_dict_in_generate: Optional[bool] = None,
        synced_gpus: bool = False,
        streamer: Optional["BaseStreamer"] = None,
        **model_kwargs,
    ) -> Union[GenerateDecoderOnlyOutput, torch.LongTensor]:
        """
        DoLa greedy decoding with layer contrasting.

        Core algorithm:
        1. Get hidden states from all layers
        2. Compute logits for each layer
        3. Dynamically select premature layer via JS divergence
        4. Contrast: logits_mature - logits_premature
        5. Apply APC constraint, relative_top filter, and repetition penalty
        6. Select next token via argmax

        Fixed hyperparameters (from ICLR 2024 paper):
        - alpha = 0.5 (APC threshold)
        - repetition_penalty = 1.2
        - relative_top = 0.1
        - candidate_premature_layers = even layers [0, 2, 4, ...]
        """
        # === Fixed hyperparameters ===
        alpha = 0.5  # APC (Adaptive Plausibility Constraint) threshold
        repetition_penalty = 1.2
        relative_top = 0.1

        num_hidden_layers = self.config.num_hidden_layers
        candidate_premature_layers = list(range(0, num_hidden_layers - 1, 2))  # Even layers: [0, 2, 4, ...]

        # === Initialization ===
        logits_processor = logits_processor if logits_processor is not None else LogitsProcessorList()
        if max_length is None:
            max_length = input_ids.shape[1] + 128
        stopping_criteria = stopping_criteria if stopping_criteria is not None else StoppingCriteriaList()
        stopping_criteria = validate_stopping_criteria(stopping_criteria, max_length=max_length)

        # Determine device from input_ids or inputs_embeds
        if input_ids is not None:
            device = input_ids.device
        else:
            inputs_embeds_init = model_kwargs.get("inputs_embeds", None)
            device = inputs_embeds_init.device if inputs_embeds_init is not None else torch.device("cuda")

        pad_token_id = pad_token_id if pad_token_id is not None else self.generation_config.pad_token_id
        eos_token_id = eos_token_id if eos_token_id is not None else self.generation_config.eos_token_id
        if isinstance(eos_token_id, int):
            eos_token_id = [eos_token_id]
        eos_token_id_tensor = torch.tensor(eos_token_id).to(device) if eos_token_id is not None else None

        output_scores = output_scores if output_scores is not None else self.generation_config.output_scores
        output_attentions = output_attentions if output_attentions is not None else self.generation_config.output_attentions
        output_hidden_states = output_hidden_states if output_hidden_states is not None else self.generation_config.output_hidden_states
        return_dict_in_generate = return_dict_in_generate if return_dict_in_generate is not None else self.generation_config.return_dict_in_generate

        scores = () if return_dict_in_generate and output_scores else None
        decoder_hidden_states = () if return_dict_in_generate and output_hidden_states else None

        # Handle inputs_embeds if provided (for LLaVA multimodal inputs)
        # After first iteration, we'll have generated tokens and can use input_ids normally
        if input_ids is not None:
            batch_size = input_ids.shape[0]
            seq_length = input_ids.shape[1]
        else:
            # Use inputs_embeds to determine batch size
            inputs_embeds_init = model_kwargs.get("inputs_embeds", None)
            if inputs_embeds_init is not None:
                batch_size = inputs_embeds_init.shape[0]
                seq_length = inputs_embeds_init.shape[1]
            else:
                raise ValueError("Must provide either input_ids or inputs_embeds")

        # Ensure attention_mask exists
        if "attention_mask" not in model_kwargs or model_kwargs["attention_mask"] is None:
            model_kwargs["attention_mask"] = torch.ones((batch_size, seq_length), dtype=torch.long, device=device)

        unfinished_sequences = torch.ones(batch_size, dtype=torch.long, device=device)

        this_peer_finished = False

        # === Main decoding loop ===
        while True:
            if synced_gpus:
                # Synchronize across devices
                device = input_ids.device if input_ids is not None else model_kwargs.get("inputs_embeds").device
                this_peer_finished_flag = torch.tensor(0.0 if this_peer_finished else 1.0).to(device)
                torch.distributed.all_reduce(this_peer_finished_flag, op=torch.distributed.ReduceOp.SUM)
                if this_peer_finished_flag.item() == 0.0:
                    break

            # Prepare model inputs
            # If input_ids is None (first iteration with inputs_embeds), prepare_inputs_for_generation will handle it
            model_inputs = self.prepare_inputs_for_generation(input_ids, **model_kwargs)

            # Forward pass - MUST return hidden states from all layers
            outputs = self(
                **model_inputs,
                return_dict=True,
                output_hidden_states=True,  # Critical for DoLa
                output_attentions=output_attentions,
            )

            # Extract hidden states from all layers
            hidden_states = outputs.hidden_states  # Tuple of (num_layers + 1,) tensors

            # Get last token's hidden state from each layer and compute logits
            last_hiddens = [h[:, -1, :] for h in hidden_states]  # List of [batch_size, hidden_dim]
            logits_all = [self.lm_head(h) for h in last_hiddens]  # List of [batch_size, vocab_size]

            # Mature layer (last layer) and its logits
            logits_mature = logits_all[-1]
            probs_mature = torch.softmax(logits_mature, dim=-1)

            # === Dynamic premature layer selection via JS divergence ===
            def jsd(p, q):
                """Jensen-Shannon Divergence between two probability distributions."""
                m = (p + q) / 2
                return 0.5 * (
                    F.kl_div(p.log(), m, reduction='batchmean') +
                    F.kl_div(q.log(), m, reduction='batchmean')
                )

            # Compute JS divergence between mature layer and each candidate premature layer
            probs_all = [torch.softmax(logits_all[i], dim=-1) for i in candidate_premature_layers]
            jsd_values = [jsd(probs_mature, p) for p in probs_all]

            # Select premature layer with highest divergence (most different from mature)
            best_layer = candidate_premature_layers[torch.argmax(torch.tensor(jsd_values)).item()]
            logits_premature = logits_all[best_layer]

            # === Contrastive decoding with APC constraint ===
            # APC: Only keep tokens with prob >= alpha * max_prob
            max_probs = probs_mature.max(dim=-1, keepdim=True).values
            apc_mask = probs_mature >= alpha * max_probs
            mask_value = -1e4

            contrast_logits = torch.where(
                apc_mask,
                logits_mature - logits_premature,  # Contrast high-probability tokens
                torch.full_like(logits_mature, mask_value)  # Mask out low-probability tokens
            )

            # === Apply relative top filter ===
            contrast_logits = self._relative_top_filter(contrast_logits, relative_top=relative_top)

            # === Apply repetition penalty ===
            if repetition_penalty != 1.0 and input_ids is not None and input_ids.shape[1] > 1:
                for i in range(input_ids.shape[0]):
                    for token_id in set(input_ids[i].tolist()):
                        contrast_logits[i, token_id] /= repetition_penalty

            # Apply logits processors (e.g., temperature, top_p)
            # logits_processor expects input_ids for some processors, use current input_ids or create dummy
            current_ids = input_ids if input_ids is not None else torch.zeros((contrast_logits.shape[0], 1), dtype=torch.long, device=contrast_logits.device)
            next_token_scores = logits_processor(current_ids, contrast_logits)
            if return_dict_in_generate and output_scores:
                scores += (next_token_scores,)

            # Select next token via argmax
            next_tokens = torch.argmax(next_token_scores, dim=-1)

            # Finished sentences should have their next token be a padding token
            if eos_token_id_tensor is not None:
                if pad_token_id is None:
                    raise ValueError("pad_token_id must be defined if eos_token_id is defined.")
                next_tokens = next_tokens * unfinished_sequences + pad_token_id * (1 - unfinished_sequences)

            # Update input_ids
            if input_ids is None:
                # First iteration with inputs_embeds only - create input_ids from generated token
                input_ids = next_tokens[:, None]
            else:
                input_ids = torch.cat([input_ids, next_tokens[:, None]], dim=-1)
            if streamer is not None:
                streamer.put(next_tokens.cpu())

            # Update model kwargs for next iteration (e.g., past_key_values)
            model_kwargs = self._update_model_kwargs_for_generation(
                outputs, model_kwargs, is_encoder_decoder=self.config.is_encoder_decoder
            )

            # Check if we're done
            if eos_token_id_tensor is not None:
                unfinished_sequences = unfinished_sequences.mul(
                    next_tokens.tile(eos_token_id_tensor.shape[0], 1)
                    .ne(eos_token_id_tensor.unsqueeze(1))
                    .prod(dim=0)
                )
                if unfinished_sequences.max() == 0:
                    this_peer_finished = True

            if stopping_criteria(input_ids, scores):
                this_peer_finished = True

            if this_peer_finished and not synced_gpus:
                break

        if streamer is not None:
            streamer.end()

        if return_dict_in_generate:
            return GenerateDecoderOnlyOutput(
                sequences=input_ids,
                scores=scores,
                hidden_states=decoder_hidden_states,
                past_key_values=model_kwargs.get("past_key_values"),
            )
        else:
            return input_ids

"""
OPERA Beam Search Implementation

OPERA: Alleviating Hallucination in Multi-Modal Large Language Models
       via Over-Trust Penalty and Retrospection-Allocation (CVPR 2024 Highlight)

Paper: https://arxiv.org/abs/2311.17911
Code: https://github.com/shikiw/OPERA

This is a standalone implementation that does not require modified transformers.
"""

import copy
import warnings
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers.generation.beam_search import BeamSearchScorer
from transformers.generation.logits_process import LogitsProcessorList
from transformers.generation.stopping_criteria import (
    StoppingCriteriaList,
    validate_stopping_criteria,
)


def _get_cache_length(past_key_values) -> int:
    """
    Get the current length of the KV cache.

    Args:
        past_key_values: KV cache (can be DynamicCache or legacy format)

    Returns:
        Cache sequence length
    """
    if past_key_values is None:
        return 0

    # DynamicCache (transformers 4.36+)
    if hasattr(past_key_values, 'get_seq_length'):
        return past_key_values.get_seq_length()

    # Legacy cache format: list of (key, value) tuples
    if isinstance(past_key_values, (list, tuple)) and len(past_key_values) > 0:
        first_layer = past_key_values[0]
        if isinstance(first_layer, (list, tuple)) and len(first_layer) >= 1:
            return first_layer[0].shape[2]  # [batch, heads, seq_len, head_dim]

    return 0


def _compute_position_ids_for_inputs(
    model_inputs: dict,
    past_key_values
) -> torch.Tensor:
    """
    Compute position_ids explicitly based on model_inputs and KV cache state.

    This provides robust position_ids computation that works with
    modified transformers environments (e.g., FastV).

    Args:
        model_inputs: Dict from prepare_inputs_for_generation
        past_key_values: KV cache from previous forward pass

    Returns:
        position_ids tensor
    """
    # Get actual input_ids that will be used (may be truncated by prepare_inputs_for_generation)
    input_ids = model_inputs.get("input_ids")
    if input_ids is None:
        # Using inputs_embeds instead
        inputs_embeds = model_inputs.get("inputs_embeds")
        if inputs_embeds is not None:
            batch_size, seq_len = inputs_embeds.shape[:2]
            device = inputs_embeds.device
        else:
            return None
    else:
        batch_size, seq_len = input_ids.shape
        device = input_ids.device

    cache_len = _get_cache_length(past_key_values)

    # Compute position_ids based on cache length
    position_ids = torch.arange(
        cache_len, cache_len + seq_len,
        dtype=torch.long, device=device
    )
    position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)

    return position_ids


def opera_beam_search(
    model,
    input_ids: torch.LongTensor,
    beam_scorer: BeamSearchScorer,
    logits_processor: Optional[LogitsProcessorList] = None,
    stopping_criteria: Optional[StoppingCriteriaList] = None,
    max_length: Optional[int] = None,
    pad_token_id: Optional[int] = None,
    eos_token_id: Optional[Union[int, List[int]]] = None,
    output_attentions: bool = True,
    output_scores: Optional[bool] = None,
    return_dict_in_generate: Optional[bool] = None,
    key_position: Optional[Dict[str, int]] = None,
    scale_factor: float = 50.0,
    threshold: int = 15,
    num_attn_candidates: int = 5,
    window_size: int = 512,
    penalty_weights: float = 1.0,
    **model_kwargs,
) -> torch.LongTensor:
    """
    OPERA beam search decoding.

    Args:
        model: The language model
        input_ids: Input token IDs [batch_size * num_beams, seq_len]
        beam_scorer: BeamSearchScorer instance
        logits_processor: Optional logits processors
        stopping_criteria: Stopping criteria
        max_length: Maximum generation length
        pad_token_id: Padding token ID
        eos_token_id: End of sequence token ID(s)
        output_attentions: Must be True for OPERA
        key_position: Dict with 'image_start', 'image_end', 'response_start'
        scale_factor: Scale factor for attention weights (default: 50.0)
        threshold: Retrospection trigger threshold (default: 15)
        num_attn_candidates: Number of candidates to evaluate per step (default: 5)
        window_size: Window size for history tracking (default: 512)
        penalty_weights: Weight for penalty scores (default: 1.0)
        **model_kwargs: Additional model kwargs (images, attention_mask, etc.)

    Returns:
        Generated token IDs
    """
    # Validate inputs
    if key_position is None:
        raise ValueError("OPERA decoding requires key_position dict!")

    if not output_attentions:
        warnings.warn("OPERA requires output_attentions=True, enabling it automatically.")
        output_attentions = True

    # Initialize processors and criteria
    logits_processor = logits_processor if logits_processor is not None else LogitsProcessorList()
    stopping_criteria = stopping_criteria if stopping_criteria is not None else StoppingCriteriaList()

    if max_length is not None:
        stopping_criteria = validate_stopping_criteria(stopping_criteria, max_length)

    # Get token IDs
    pad_token_id = pad_token_id if pad_token_id is not None else model.generation_config.pad_token_id
    eos_token_id = eos_token_id if eos_token_id is not None else model.generation_config.eos_token_id
    if isinstance(eos_token_id, int):
        eos_token_id = [eos_token_id]

    # Get batch and beam info
    batch_size = len(beam_scorer._beam_hyps)
    num_beams = beam_scorer.num_beams
    batch_beam_size, cur_len = input_ids.shape

    if num_beams * batch_size != batch_beam_size:
        raise ValueError(
            f"Batch dimension of `input_ids` should be {num_beams * batch_size}, but is {batch_beam_size}."
        )

    # Initialize beam scores
    beam_scores = torch.zeros((batch_size, num_beams), dtype=torch.float, device=input_ids.device)
    beam_scores[:, 1:] = -1e9
    beam_scores = beam_scores.view((batch_size * num_beams,))

    # Initialize history variables for OPERA
    history_states = []
    history_rollback_locs = None
    beam_next_tokens = None
    beam_idx = None
    attn_previous = None
    rollback_pos = 0
    max_rollback_time = torch.zeros(window_size)
    history_length = window_size
    reject_token_pos_gather = [[] for _ in range(window_size)]
    model_kwargs_ori = model_kwargs.copy()

    # Get vocab size
    vocab_size = model.config.vocab_size

    while True:
        # Save current state for potential rollback
        current_state = {
            "input_ids": input_ids.clone(),
            "beam_scorer": copy.deepcopy(beam_scorer),
            "cur_len": cur_len,
            "beam_scores": beam_scores.clone(),
            "beam_next_tokens": beam_next_tokens.clone() if beam_next_tokens is not None else None,
            "beam_idx": beam_idx.clone() if beam_idx is not None else None,
        }

        # Prepare model inputs
        model_inputs = model.prepare_inputs_for_generation(input_ids, **model_kwargs)

        # Explicitly compute position_ids to ensure compatibility with modified transformers
        past_kv = model_kwargs.get("past_key_values")
        position_ids = _compute_position_ids_for_inputs(model_inputs, past_kv)
        if position_ids is not None:
            model_inputs["position_ids"] = position_ids

        # Forward pass
        outputs = model(
            **model_inputs,
            return_dict=True,
            output_attentions=output_attentions,
        )

        # Get attention weights from last layer
        if "past_key_values" not in model_kwargs or model_kwargs["past_key_values"] is None:
            attn_previous = outputs.attentions[-1].clone()  # [batch*beams, heads, q, kv]
        else:
            assert beam_idx is not None and attn_previous is not None
            attn_previous = torch.cat([attn_previous, torch.zeros_like(attn_previous).sum(-1, keepdim=True)], -1)
            attn_previous = torch.cat(
                [attn_previous[beam_idx], outputs.attentions[-1].clone().max(1, keepdim=True).values.data], -2
            )

        # Max over heads
        attn_previous = attn_previous.max(1, keepdim=True).values.data
        current_state["attn_previous"] = attn_previous.data.cpu()

        next_token_logits = outputs.logits[:, -1, :]

        # Select top-k candidates
        if num_attn_candidates < 1:
            raise ValueError(f"num_attn_candidates must be >= 1, got {num_attn_candidates}")

        candidate_token_scores, candidate_tokens = torch.topk(
            next_token_logits, num_attn_candidates, dim=-1, largest=True, sorted=True
        )
        current_state["candidate_tokens"] = candidate_tokens.clone()

        # Walk through all candidates to get their attention weights
        attn_last = []
        for candidate_id in range(num_attn_candidates):
            # Create temporary input with candidate token
            input_ids_tmp = torch.cat([input_ids, candidate_tokens[:, candidate_id].unsqueeze(-1)], dim=-1)

            model_kwargs_tmp = model_kwargs.copy()
            model_kwargs_tmp = model._update_model_kwargs_for_generation(
                outputs, model_kwargs_tmp, is_encoder_decoder=model.config.is_encoder_decoder
            )
            # Don't reprocess images - they're already in the KV cache
            if "images" in model_kwargs_tmp:
                model_kwargs_tmp["images"] = None
            # Remove position-related keys to let model recompute for candidate
            for key in ["position_ids", "cache_position"]:
                model_kwargs_tmp.pop(key, None)

            model_inputs_tmp = model.prepare_inputs_for_generation(input_ids_tmp, **model_kwargs_tmp)

            # Explicitly compute position_ids for candidate forward
            past_kv_tmp = model_kwargs_tmp.get("past_key_values")
            position_ids_tmp = _compute_position_ids_for_inputs(model_inputs_tmp, past_kv_tmp)
            if position_ids_tmp is not None:
                model_inputs_tmp["position_ids"] = position_ids_tmp

            # Forward pass for candidate
            outputs_tmp = model(
                **model_inputs_tmp,
                return_dict=True,
                output_attentions=output_attentions,
            )

            # Build attention matrix
            attn_output = outputs_tmp.attentions[-1].clone()
            attn_output = attn_output.max(1, keepdim=True).values.data
            attn_square = torch.cat([attn_previous, torch.zeros_like(attn_previous).sum(-1, keepdim=True)], -1)
            attn_square = torch.cat([attn_square, attn_output], -2)
            attn_last.append(attn_square)

        del input_ids_tmp, model_kwargs_tmp, model_inputs_tmp, outputs_tmp

        # Gather attention from all candidates
        attn_last = torch.cat(attn_last, 1)  # [batch*beams, num_candidates, q+1, kv+1]
        attn_last = attn_last / (attn_last.sum(-1, keepdim=True) + 1e-8)

        # Extract local attention (response tokens only)
        attn_pos = key_position
        attn_local = attn_last[:, :, attn_pos["response_start"]:, attn_pos["response_start"]:]

        # Scale attention and compute scores
        attn_local = scale_factor * attn_local
        attn_local_scores = torch.zeros(
            (attn_local.shape[0], attn_local.shape[1], attn_local.shape[-1]),
            dtype=torch.float32, device=candidate_token_scores.device
        )

        for j in range(attn_local.shape[-1]):
            local_score = 1e-7 * attn_local[..., j:, j].prod(-1).data
            attn_local_scores[..., j] = local_score.to(torch.float32)

        # Compute penalty scores
        cur_response_lens = attn_local.shape[-1]

        # Attention to image tokens (for first 10 tokens)
        attn_i = attn_last[:, :, -1, attn_pos["image_start"]:attn_pos["image_end"] + 1].sum(-1)
        attn_scores = attn_i

        # Rollback scores (for subsequent tokens)
        rollback_scores, rollback_locs = attn_local_scores.max(-1)
        rollback_loc = rollback_locs.mode().values.data
        rollback_loc = rollback_loc.mode().values.data

        # Choose penalty based on response length
        penalty_scores = -attn_scores if cur_response_lens <= 10 else rollback_scores

        # Track rollback locations
        if history_rollback_locs is None:
            history_rollback_locs = [rollback_locs.mode().values.data[:, None]]
        else:
            history_rollback_locs.append(rollback_locs.mode().values.data[:, None])
        rollback_loc_gathers = torch.cat(history_rollback_locs, -1)

        # Apply penalty
        candidate_token_scores = candidate_token_scores - penalty_weights * penalty_scores
        current_state["candidate_token_scores"] = candidate_token_scores.clone()

        # Manage history
        if len(history_states) >= history_length:
            history_states.pop(0)
        history_states.append(current_state)

        # Check if rollback is needed
        try:
            should_rollback = all(
                (rollback_loc_gather == rollback_loc).long().sum() > int(threshold)
                for _, rollback_loc_gather in enumerate(rollback_loc_gathers)
            )

            if should_rollback:
                if rollback_loc < 10:
                    raise ValueError("Rollback position too early")

                # Locate rollback position
                rollback_pos = rollback_loc + 1
                if max_rollback_time[rollback_pos] >= num_attn_candidates:
                    rollback_pos = rollback_pos - 1
                    if max_rollback_time[rollback_pos] >= num_attn_candidates:
                        raise ValueError("Max rollback times exceeded")
                    else:
                        max_rollback_time[rollback_pos] += 1
                else:
                    max_rollback_time[rollback_pos] += 1

                if cur_response_lens - rollback_pos > history_length + 1:
                    rollback_pos = max(1, cur_response_lens - history_length - 1)

                # Discard rollbacked states
                for j in range(cur_response_lens - rollback_pos - 2):
                    history_states.pop(-1)
                    history_rollback_locs.pop(-1)
                    reject_token_pos_gather[-(j + 1)] = []

                # Revive variables from rollback position
                input_ids = history_states[-2]["input_ids"]
                beam_scorer = history_states[-2]["beam_scorer"]
                cur_len = history_states[-2]["cur_len"]

                attn_previous = history_states[-2]["attn_previous"].to(input_ids.device)
                candidate_token_scores = history_states[-2]["candidate_token_scores"]
                candidate_tokens = history_states[-2]["candidate_tokens"]

                beam_scores = history_states[-2]["beam_scores"]
                beam_next_tokens = history_states[-1]["beam_next_tokens"]
                beam_idx = history_states[-1]["beam_idx"]

                # Rebuild model kwargs
                if "images" in model_kwargs_ori:
                    model_kwargs = model_kwargs_ori.copy()
                    if "attention_mask" in model_kwargs:
                        model_kwargs["attention_mask"] = torch.cat([
                            model_kwargs["attention_mask"],
                            torch.ones((
                                input_ids.shape[0],
                                input_ids[:, :-1].shape[1] - model_kwargs["attention_mask"].shape[1]
                            ), device=input_ids.device)
                        ], 1)

                    model_inputs_tmp = model.prepare_inputs_for_generation(input_ids[:, :-1], **model_kwargs)
                else:
                    answer_embeds = model.model.embed_tokens(input_ids[:, 1:-1])
                    model_kwargs = model_kwargs_ori.copy()
                    if "inputs_embeds" in model_kwargs:
                        model_kwargs["inputs_embeds"] = torch.cat([model_kwargs["inputs_embeds"], answer_embeds], 1)
                    if "attention_mask" in model_kwargs:
                        model_kwargs["attention_mask"] = torch.cat(
                            [model_kwargs["attention_mask"], torch.ones_like(input_ids[:, 1:-1]).to(input_ids.device)], 1
                        )

                    model_inputs_tmp = model.prepare_inputs_for_generation(input_ids[:, 1:-1], **model_kwargs)

                # Compute position_ids for rollback rebuild (no cache - fresh start)
                position_ids_rollback = _compute_position_ids_for_inputs(model_inputs_tmp, None)
                if position_ids_rollback is not None:
                    model_inputs_tmp["position_ids"] = position_ids_rollback

                outputs_tmp = model(
                    **model_inputs_tmp,
                    return_dict=True,
                    output_attentions=output_attentions,
                )
                model_kwargs = model._update_model_kwargs_for_generation(
                    outputs_tmp, model_kwargs, is_encoder_decoder=model.config.is_encoder_decoder
                )
                # Images are now in KV cache, don't reprocess
                if "images" in model_kwargs:
                    model_kwargs["images"] = None
                # Remove position-related keys to let us recompute explicitly
                for key in ["position_ids", "cache_position"]:
                    model_kwargs.pop(key, None)

                # Another inference (for the last token only, using cache)
                model_inputs_tmp = model.prepare_inputs_for_generation(input_ids, **model_kwargs)

                # Compute position_ids for second inference (with cache)
                past_kv_after_rollback = model_kwargs.get("past_key_values")
                position_ids_after_rollback = _compute_position_ids_for_inputs(model_inputs_tmp, past_kv_after_rollback)
                if position_ids_after_rollback is not None:
                    model_inputs_tmp["position_ids"] = position_ids_after_rollback

                outputs = model(
                    **model_inputs_tmp,
                    return_dict=True,
                    output_attentions=output_attentions,
                )
                next_token_logits = outputs.logits[:, -1, :]
                del outputs_tmp, model_inputs_tmp

                # Discard last rollbacked state
                history_states.pop(-1)
                history_rollback_locs.pop(-1)
                reject_token_pos_gather[rollback_pos + 1] = []

                # Set penalty on failed tokens
                next_token_logits = next_token_logits - 999. - next_token_logits.min(-1, keepdim=True).values.data
                next_token_logits = next_token_logits.view(batch_size, num_beams * vocab_size)
                beam_idx = beam_idx.view(batch_size, num_beams)
                beam_next_tokens = beam_next_tokens.view(batch_size, num_beams)
                reject_token_pos = beam_idx * vocab_size + beam_next_tokens
                if len(reject_token_pos_gather[rollback_pos]) > 0:
                    reject_token_pos = torch.cat([reject_token_pos_gather[rollback_pos], reject_token_pos], -1)
                reject_token_pos_gather[rollback_pos] = reject_token_pos
                next_token_logits = next_token_logits.scatter_(-1, reject_token_pos, -999.)
                next_token_logits = next_token_logits.view(batch_size * num_beams, vocab_size)
            else:
                raise ValueError("No rollback needed")
        except:
            # No rollback, use candidate scores
            next_token_logits.fill_(-999.)
            next_token_logits = next_token_logits.scatter_(-1, candidate_tokens, candidate_token_scores)

        del attn_last, attn_local, attn_local_scores

        # Apply log softmax
        next_token_scores = F.log_softmax(next_token_logits, dim=-1)

        # Apply logits processors
        next_token_scores_processed = logits_processor(input_ids, next_token_scores)
        next_token_scores = next_token_scores_processed + beam_scores[:, None].expand_as(next_token_scores)

        # Reshape for beam search
        next_token_scores = next_token_scores.view(batch_size, num_beams * vocab_size)

        # Get top 2*num_beams tokens
        next_token_scores, next_tokens = torch.topk(
            next_token_scores, 2 * num_beams, dim=1, largest=True, sorted=True
        )

        next_indices = torch.div(next_tokens, vocab_size, rounding_mode="floor")
        next_tokens = next_tokens % vocab_size

        # Process beam outputs
        beam_outputs = beam_scorer.process(
            input_ids,
            next_token_scores,
            next_tokens,
            next_indices,
            pad_token_id=pad_token_id,
            eos_token_id=eos_token_id,
        )

        beam_scores = beam_outputs["next_beam_scores"]
        beam_next_tokens = beam_outputs["next_beam_tokens"]
        beam_idx = beam_outputs["next_beam_indices"]

        # Update input_ids
        input_ids = torch.cat([input_ids[beam_idx, :], beam_next_tokens.unsqueeze(-1)], dim=-1)

        # Update model kwargs
        model_kwargs = model._update_model_kwargs_for_generation(
            outputs, model_kwargs, is_encoder_decoder=model.config.is_encoder_decoder
        )
        if model_kwargs.get("past_key_values") is not None:
            model_kwargs["past_key_values"] = model._reorder_cache(model_kwargs["past_key_values"], beam_idx)
            # Images are now in KV cache, don't reprocess in subsequent iterations
            if "images" in model_kwargs:
                model_kwargs["images"] = None
        # Remove position-related keys to let model recompute in next iteration
        for key in ["position_ids", "cache_position"]:
            model_kwargs.pop(key, None)

        cur_len = cur_len + 1

        # Check stopping criteria
        if beam_scorer.is_done or stopping_criteria(input_ids, None):
            break

    # Finalize
    sequence_outputs = beam_scorer.finalize(
        input_ids,
        beam_scores,
        next_tokens,
        next_indices,
        pad_token_id=pad_token_id,
        eos_token_id=eos_token_id,
        max_length=stopping_criteria.max_length if hasattr(stopping_criteria, 'max_length') else None,
    )

    return sequence_outputs["sequences"]


def opera_generate(
    model,
    input_ids: torch.LongTensor,
    key_position: Dict[str, int],
    num_beams: int = 5,
    max_new_tokens: int = 512,
    scale_factor: float = 50.0,
    threshold: int = 15,
    num_attn_candidates: int = 5,
    penalty_weights: float = 1.0,
    pad_token_id: Optional[int] = None,
    eos_token_id: Optional[int] = None,
    **model_kwargs,
) -> torch.LongTensor:
    """
    High-level OPERA generation function.

    Args:
        model: The language model
        input_ids: Input token IDs [batch_size, seq_len]
        key_position: Dict with 'image_start', 'image_end', 'response_start'
        num_beams: Number of beams (default: 5, must be >= 2)
        max_new_tokens: Maximum new tokens to generate
        scale_factor: OPERA scale factor
        threshold: Retrospection threshold
        num_attn_candidates: Number of candidates per step
        penalty_weights: Penalty weight
        **model_kwargs: Additional model kwargs

    Returns:
        Generated token IDs
    """
    if num_beams < 2:
        raise ValueError("OPERA requires num_beams >= 2")

    batch_size = input_ids.shape[0]
    device = input_ids.device

    # Get token IDs
    pad_token_id = pad_token_id or getattr(model.generation_config, 'pad_token_id', None) or model.config.pad_token_id
    eos_token_id = eos_token_id or getattr(model.generation_config, 'eos_token_id', None) or model.config.eos_token_id

    # Create beam scorer
    beam_scorer = BeamSearchScorer(
        batch_size=batch_size,
        num_beams=num_beams,
        device=device,
        length_penalty=1.0,
        do_early_stopping=False,
        num_beam_hyps_to_keep=1,
        max_length=input_ids.shape[1] + max_new_tokens,
    )

    # Expand inputs for beam search
    input_ids = input_ids.repeat_interleave(num_beams, dim=0)

    # Expand model_kwargs
    if "images" in model_kwargs and model_kwargs["images"] is not None:
        model_kwargs["images"] = model_kwargs["images"].repeat_interleave(num_beams, dim=0)
    if "image_sizes" in model_kwargs and model_kwargs["image_sizes"] is not None:
        image_sizes = model_kwargs["image_sizes"]
        if isinstance(image_sizes, list):
            model_kwargs["image_sizes"] = image_sizes * num_beams
    if "attention_mask" in model_kwargs and model_kwargs["attention_mask"] is not None:
        model_kwargs["attention_mask"] = model_kwargs["attention_mask"].repeat_interleave(num_beams, dim=0)

    # Create stopping criteria
    from transformers.generation.stopping_criteria import MaxLengthCriteria
    stopping_criteria = StoppingCriteriaList([
        MaxLengthCriteria(max_length=input_ids.shape[1] + max_new_tokens)
    ])

    # Run OPERA beam search
    output_ids = opera_beam_search(
        model=model,
        input_ids=input_ids,
        beam_scorer=beam_scorer,
        stopping_criteria=stopping_criteria,
        pad_token_id=pad_token_id,
        eos_token_id=eos_token_id,
        output_attentions=True,
        key_position=key_position,
        scale_factor=scale_factor,
        threshold=threshold,
        num_attn_candidates=num_attn_candidates,
        penalty_weights=penalty_weights,
        **model_kwargs,
    )

    return output_ids

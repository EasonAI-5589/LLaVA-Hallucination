"""
DoLa (Decoding by Contrasting Layers) for hallucination mitigation.

DoLa improves factuality by contrasting the differences in logits obtained from
projecting later layers versus earlier layers to the vocabulary space.

Reference: ICLR 2024 - "DoLa: Decoding by Contrasting Layers Improves Factuality
in Large Language Models" (https://arxiv.org/abs/2309.03883)

Core Mechanism:
1. Get logits from mature layer (later layer, usually the last layer)
2. Get logits from premature layer (earlier layer)
3. Compute: next_token_logits = mature_logits - premature_logits
4. Apply relative_top filter to focus on high-probability tokens

For dynamic layer selection:
- Compute JS divergence between mature layer and each candidate premature layer
- Select the premature layer with highest JS divergence (most different from mature)

Hyperparameters:
    mature_layer: Index of the mature layer (default: -1, last layer)
    premature_layer: Index of the premature layer for static mode (default: None)
    candidate_premature_layers: List of candidate layers for dynamic mode (default: [0,2,4,6,8,10,12,14,32])
    relative_top: Threshold for filtering low-probability tokens (default: 0.1)
    mode: 'static' (fixed premature layer) or 'dynamic' (JS divergence selection)
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Optional, List, Dict, Tuple
from dataclasses import dataclass, field


@dataclass
class DoLaConfig:
    """
    Configuration for DoLa decoding.

    Official settings for LLaMA-7B: early_exit_layers = 0,2,4,6,8,10,12,14,32
    """
    mature_layer: int = 32  # Last layer for 7B model
    premature_layer: Optional[int] = None  # For static mode
    candidate_premature_layers: List[int] = field(
        default_factory=lambda: [0, 2, 4, 6, 8, 10, 12, 14]
    )  # For dynamic mode (official 7B setting)
    relative_top: float = 0.1  # Filter threshold
    mode: str = 'dynamic'  # 'static' or 'dynamic'


class DoLaLogitsProcessor:
    """
    A logits processor that implements DoLa decoding.

    This processor modifies the logits by contrasting outputs from different layers.
    It requires the model to output hidden states from all layers.
    """

    def __init__(
        self,
        model,
        dola_config: DoLaConfig,
        num_layers: int = 32,
    ):
        self.model = model
        self.config = dola_config
        self.num_layers = num_layers
        self.premature_layer_dist: Dict[int, int] = {}

        # Initialize distribution tracking for dynamic mode
        if self.config.mode == 'dynamic':
            self.premature_layer_dist = {l: 0 for l in self.config.candidate_premature_layers}

        # Get the lm_head for projecting hidden states to vocabulary
        self.lm_head = model.lm_head

    def get_relative_top_filter(
        self,
        scores: torch.FloatTensor,
        relative_top: float = 0.1,
        min_tokens_to_keep: int = 1,
    ) -> torch.BoolTensor:
        """
        Create a mask for tokens that fall below the relative_top threshold.

        Args:
            scores: Log-softmax normalized scores
            relative_top: Threshold as a fraction of the max probability
            min_tokens_to_keep: Minimum number of tokens to keep

        Returns:
            Boolean mask where True indicates tokens to filter out
        """
        scores_normalized = scores.log_softmax(dim=-1)
        sorted_logits, sorted_indices = torch.sort(scores_normalized, descending=True)
        min_thresh = sorted_logits[..., min_tokens_to_keep - 1]
        probs_max = torch.max(scores_normalized, dim=-1).values
        probs_thresh = probs_max + np.log(relative_top)
        probs_thresh = torch.min(min_thresh, probs_thresh)
        probs_thresh = probs_thresh.unsqueeze(-1)
        return scores_normalized < probs_thresh

    def compute_js_divergence(
        self,
        mature_logits: torch.FloatTensor,
        premature_logits_list: List[torch.FloatTensor],
    ) -> torch.FloatTensor:
        """
        Compute JS divergence between mature layer and each premature layer.

        Args:
            mature_logits: Logits from the mature layer [batch, vocab]
            premature_logits_list: List of logits from premature layers

        Returns:
            JS divergence for each premature layer [num_premature_layers]
        """
        # Stack premature logits: [num_layers, batch, vocab]
        stacked_premature = torch.stack(premature_logits_list, dim=0)

        # Compute softmax
        softmax_mature = F.softmax(mature_logits, dim=-1)  # [batch, vocab]
        softmax_premature = F.softmax(stacked_premature, dim=-1)  # [num_layers, batch, vocab]

        # Compute M = 0.5 * (P + Q) for JS divergence
        M = 0.5 * (softmax_mature[None, :, :] + softmax_premature)  # [num_layers, batch, vocab]

        # Compute log softmax
        log_softmax_mature = F.log_softmax(mature_logits, dim=-1)  # [batch, vocab]
        log_softmax_premature = F.log_softmax(stacked_premature, dim=-1)  # [num_layers, batch, vocab]

        # Compute KL divergences
        kl1 = F.kl_div(log_softmax_mature[None, :, :], M, reduction='none').mean(-1)  # [num_layers, batch]
        kl2 = F.kl_div(log_softmax_premature, M, reduction='none').mean(-1)  # [num_layers, batch]

        # JS divergence = 0.5 * (KL1 + KL2)
        js_divs = 0.5 * (kl1 + kl2)  # [num_layers, batch]

        # Average over batch
        js_divs = js_divs.mean(-1)  # [num_layers]

        return js_divs

    def __call__(
        self,
        hidden_states_dict: Dict[int, torch.FloatTensor],
    ) -> torch.FloatTensor:
        """
        Compute DoLa-adjusted logits from hidden states of different layers.

        Args:
            hidden_states_dict: Dictionary mapping layer index to hidden states
                               Each hidden state has shape [batch, seq_len, hidden_dim]

        Returns:
            DoLa-adjusted logits [batch, vocab_size]
        """
        # Get mature layer index (handle negative indexing)
        mature_idx = self.config.mature_layer
        if mature_idx < 0:
            mature_idx = self.num_layers + mature_idx

        # Get mature layer hidden states (last token)
        mature_hidden = hidden_states_dict[mature_idx][:, -1, :]  # [batch, hidden_dim]
        mature_logits = self.lm_head(mature_hidden)  # [batch, vocab]

        if self.config.mode == 'static':
            # Static mode: use fixed premature layer
            premature_idx = self.config.premature_layer
            premature_hidden = hidden_states_dict[premature_idx][:, -1, :]
            base_logits = self.lm_head(premature_hidden)

        else:
            # Dynamic mode: select premature layer based on JS divergence
            premature_logits_list = []
            for layer_idx in self.config.candidate_premature_layers:
                if layer_idx in hidden_states_dict:
                    h = hidden_states_dict[layer_idx][:, -1, :]
                    logits = self.lm_head(h)
                    premature_logits_list.append(logits)

            # Compute JS divergence and select best premature layer
            js_divs = self.compute_js_divergence(mature_logits, premature_logits_list)
            best_idx = int(js_divs.argmax().cpu().item())
            premature_layer = self.config.candidate_premature_layers[best_idx]

            # Track distribution
            self.premature_layer_dist[premature_layer] += 1

            # Get base logits from selected layer
            base_logits = premature_logits_list[best_idx]

        # Apply relative_top filter
        if self.config.relative_top > 0.0:
            # Get mask for low-probability tokens
            mask = self.get_relative_top_filter(mature_logits, self.config.relative_top)

            # Convert to log space
            mature_logits_filtered = mature_logits.clone()
            base_logits_log = base_logits.log_softmax(dim=-1)

            # Mask out low-probability tokens in base logits
            base_logits_log[mask] = -1e3

            # Compute contrast: final - base (in log space for base)
            dola_logits = mature_logits_filtered - base_logits_log
        else:
            # Simple contrast without filtering
            dola_logits = mature_logits - base_logits

        return dola_logits


def apply_dola_decode(
    model,
    dola_config: DoLaConfig,
) -> DoLaLogitsProcessor:
    """
    Create a DoLa logits processor for the model.

    Args:
        model: The LLaVA model
        dola_config: DoLa configuration

    Returns:
        DoLaLogitsProcessor instance
    """
    # Get number of layers
    num_layers = len(model.model.layers)

    return DoLaLogitsProcessor(model, dola_config, num_layers)


def dola_generate(
    model,
    input_ids: torch.LongTensor,
    dola_config: DoLaConfig,
    images: Optional[torch.FloatTensor] = None,
    image_sizes: Optional[List] = None,
    max_new_tokens: int = 128,
    temperature: float = 0.0,
    top_p: float = 1.0,
    do_sample: bool = False,
    **kwargs,
) -> Tuple[torch.LongTensor, Dict[int, int]]:
    """
    Generate text using DoLa decoding.

    This function performs token-by-token generation with DoLa contrast.

    Args:
        model: The LLaVA model
        input_ids: Input token IDs [batch, seq_len]
        dola_config: DoLa configuration
        images: Optional image tensors
        image_sizes: Optional image sizes
        max_new_tokens: Maximum tokens to generate
        temperature: Sampling temperature
        top_p: Nucleus sampling parameter
        do_sample: Whether to use sampling

    Returns:
        Tuple of (generated token IDs, premature layer distribution)
    """
    device = input_ids.device
    batch_size = input_ids.shape[0]

    # Get number of layers
    num_layers = len(model.model.layers)

    # Determine which layers we need hidden states from
    mature_idx = dola_config.mature_layer
    if mature_idx < 0:
        mature_idx = num_layers + mature_idx

    if dola_config.mode == 'static':
        early_exit_layers = [dola_config.premature_layer, mature_idx]
    else:
        early_exit_layers = dola_config.candidate_premature_layers + [mature_idx]

    # Initialize
    premature_layer_dist = {l: 0 for l in dola_config.candidate_premature_layers} if dola_config.mode == 'dynamic' else {}
    generated_ids = input_ids.clone()

    # Get lm_head
    lm_head = model.lm_head

    # Latency tracking for DoLa (uses CUDA events like model.forward)
    track_latency = getattr(model, 'start_latency', False)
    if track_latency:
        prefill_event_start = torch.cuda.Event(enable_timing=True)
        prefill_event_end = torch.cuda.Event(enable_timing=True)
        decode_event_start = torch.cuda.Event(enable_timing=True)
        decode_event_end = torch.cuda.Event(enable_timing=True)
        dola_prefill_latency = 0.0
        dola_decode_latency = 0.0

    # Prepare image inputs for first forward pass
    first_pass = True

    for step in range(max_new_tokens):
        # Forward pass with hidden states
        with torch.no_grad():
            # Start timing for this step
            if track_latency:
                if first_pass:
                    prefill_event_start.record()
                else:
                    decode_event_start.record()

            if first_pass and images is not None:
                outputs = model.model(
                    input_ids=generated_ids,
                    images=images,
                    image_sizes=image_sizes,
                    output_hidden_states=True,
                    return_dict=True,
                    use_cache=True,
                )
                # End prefill timing
                if track_latency:
                    prefill_event_end.record()
                    torch.cuda.synchronize()
                    dola_prefill_latency = prefill_event_start.elapsed_time(prefill_event_end)
                first_pass = False
            else:
                outputs = model.model(
                    input_ids=generated_ids[:, -1:] if not first_pass else generated_ids,
                    output_hidden_states=True,
                    return_dict=True,
                    use_cache=True,
                    past_key_values=outputs.past_key_values if not first_pass else None,
                )
                # End decode timing
                if track_latency and not first_pass:
                    decode_event_end.record()
                    torch.cuda.synchronize()
                    dola_decode_latency += decode_event_start.elapsed_time(decode_event_end)
                if first_pass:
                    first_pass = False

        # Get hidden states from required layers
        all_hidden_states = outputs.hidden_states  # Tuple of [batch, seq, hidden]

        # Get logits from mature layer
        mature_hidden = all_hidden_states[mature_idx][:, -1, :]
        mature_logits = lm_head(mature_hidden)

        if dola_config.mode == 'static':
            # Static mode
            premature_hidden = all_hidden_states[dola_config.premature_layer][:, -1, :]
            base_logits = lm_head(premature_hidden)
        else:
            # Dynamic mode: compute JS divergence
            premature_logits_list = []
            for layer_idx in dola_config.candidate_premature_layers:
                if layer_idx < len(all_hidden_states):
                    h = all_hidden_states[layer_idx][:, -1, :]
                    logits = lm_head(h)
                    premature_logits_list.append(logits)

            # Stack and compute JS divergence
            stacked_premature = torch.stack(premature_logits_list, dim=0)
            softmax_mature = F.softmax(mature_logits, dim=-1)
            softmax_premature = F.softmax(stacked_premature, dim=-1)
            M = 0.5 * (softmax_mature[None, :, :] + softmax_premature)

            log_softmax_mature = F.log_softmax(mature_logits, dim=-1)
            log_softmax_premature = F.log_softmax(stacked_premature, dim=-1)

            kl1 = F.kl_div(log_softmax_mature[None, :, :], M, reduction='none').mean(-1)
            kl2 = F.kl_div(log_softmax_premature, M, reduction='none').mean(-1)
            js_divs = 0.5 * (kl1 + kl2)
            js_divs = js_divs.mean(-1)

            best_idx = int(js_divs.argmax().cpu().item())
            premature_layer = dola_config.candidate_premature_layers[best_idx]
            premature_layer_dist[premature_layer] += 1

            base_logits = premature_logits_list[best_idx]

        # Apply relative_top filter and compute DoLa logits
        if dola_config.relative_top > 0.0:
            scores_normalized = mature_logits.log_softmax(dim=-1)
            sorted_logits, _ = torch.sort(scores_normalized, descending=True)
            min_thresh = sorted_logits[..., 0]  # min_tokens_to_keep=1
            probs_max = torch.max(scores_normalized, dim=-1).values
            probs_thresh = probs_max + np.log(dola_config.relative_top)
            probs_thresh = torch.min(min_thresh, probs_thresh).unsqueeze(-1)
            mask = scores_normalized < probs_thresh

            base_logits_log = base_logits.log_softmax(dim=-1)
            base_logits_log[mask] = -1e3

            dola_logits = mature_logits - base_logits_log
        else:
            dola_logits = mature_logits - base_logits

        # Apply temperature and sampling
        if temperature > 0 and do_sample:
            dola_logits = dola_logits / temperature
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(dola_logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                dola_logits[indices_to_remove] = float('-inf')

            probs = F.softmax(dola_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
        else:
            next_token = torch.argmax(dola_logits, dim=-1, keepdim=True)

        # Append token
        generated_ids = torch.cat([generated_ids, next_token], dim=-1)

        # Check for EOS
        if hasattr(model.config, 'eos_token_id'):
            eos_token_id = model.config.eos_token_id
            if isinstance(eos_token_id, list):
                if next_token.item() in eos_token_id:
                    break
            elif next_token.item() == eos_token_id:
                break

    # Accumulate latency to model for reporting (use += for cumulative stats)
    if track_latency:
        model.prefill_latency += dola_prefill_latency
        model.decode_latency += dola_decode_latency

    return generated_ids, premature_layer_dist

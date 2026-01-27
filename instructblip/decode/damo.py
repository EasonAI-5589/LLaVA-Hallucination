"""
DAMO (Decoding by Accumulating Activations Momentum) for InstructBLIP

DAMO (ICLR 2025) - Mitigating Hallucinations by accumulating activation momentum.

Key insight: LVLMs tend to "overthink" in later layers, causing prediction shifts
that lead to hallucinations. DAMO uses momentum to maintain decoding consistency.

================================================================================
⚠️ IMPORTANT: This is a SELF-PORTED implementation for InstructBLIP!
================================================================================

The DAMO paper (ICLR 2025) only tested these models:
    - LLaVA-1.5 (7B)     ✅ Official
    - mPLUG-Owl2 (7B)    ✅ Official
    - INF-MLLM (7B)      ✅ Official
    - InstructBLIP       ❌ NOT TESTED in paper

This implementation is our own adaptation. We use LLaVA's hyperparameters because:
    1. Both InstructBLIP and LLaVA use Vicuna-7B as the LLM backbone
    2. Both have similar decoder architecture (LlamaForCausalLM)
    3. LLaVA's settings are well-documented in the paper

Official hyperparameters from Table 6 (POPE tasks):
    ┌─────────────┬───────┬───────┬───────┬────────┐
    │ Model       │ alpha │ beta1 │ beta2 │ tau    │
    ├─────────────┼───────┼───────┼───────┼────────┤
    │ LLaVA-1.5   │ 0.7   │ 0.20  │ 0.40  │ -0.30  │  ← We use this
    │ mPLUG-Owl2  │ 0.7   │ 0.40  │ 0.60  │ -0.30  │
    └─────────────┴───────┴───────┴───────┴────────┘

InstructBLIP Adaptation Notes:
    - start_layer: We use 16 (paper shows hallucination surges in later layers,
      Figure 3 suggests monitoring from middle-to-late layers)
    - Vicuna-7B has 32 layers, so start_layer=16 monitors the second half

Reference: https://github.com/tunantu/DAMO
Paper: "DAMO: Decoding by Accumulating Activations Momentum for Mitigating
        Hallucinations in Vision-Language Models" (ICLR 2025)
================================================================================
"""

import torch
from torch import nn
from torch.nn import functional as F
from dataclasses import dataclass, field
from typing import Optional, List, Callable


@dataclass
class DAMOConfig:
    """Configuration for DAMO decoding (InstructBLIP self-ported version).

    ⚠️ These are LLaVA's hyperparameters from Table 6, adapted for InstructBLIP.

    Hyperparameters (from LLaVA-1.5 POPE in Table 6):
        alpha = 0.7   - Exponential decay for momentum accumulation
        beta1 = 0.20  - Hidden state momentum weight (normal case)
        beta2 = 0.40  - Hidden state momentum weight (hallucination detected)
        tau = -0.30   - Cosine similarity threshold for hallucination detection

    Why LLaVA's hyperparameters?
        - InstructBLIP uses Vicuna-7B (same as LLaVA-1.5)
        - Both use LlamaForCausalLM with 32 layers
        - Similar visual-text fusion architecture

    start_layer rationale:
        - Paper Figure 3 shows hallucination "surges" occur in later layers
        - We use start_layer=16 to monitor the second half of the 32-layer LLM
        - This is different from LLaVA scripts (start_layer=1), but aligns
          with the paper's insight about "overthinking" in later layers

    The adaptive mechanism:
        1. Compute early exit distributions P^j at each layer
        2. Track momentum of distribution changes ∇P^j
        3. When cos_sim(∇P^j, momentum) < tau, trigger correction
        4. Switch from beta1 to beta2 for stronger historical preservation
    """
    # Hyperparameters from LLaVA-1.5 (Table 6)
    alpha: float = 0.7      # Momentum decay for distribution tracking
    beta1: float = 0.20     # Normal momentum weight (when cos_sim >= tau)
    beta2: float = 0.40     # Hallucination-triggered weight (when cos_sim < tau)
    tau: float = -0.30      # Cosine similarity threshold

    # InstructBLIP-specific adaptation
    # start_layer=16 monitors second half of 32-layer Vicuna LLM
    # Based on paper's finding that hallucinations surge in later layers (Figure 3)
    start_layer: int = 16


@dataclass
class DAMOState:
    """State for tracking DAMO across layers during forward pass."""
    # Hidden states momentum
    prev_hidden_states: float = 0
    delta_hidden_states: float = 0
    momentum_decoding_flag: bool = False

    # All hidden states for early exit
    all_hidden_states: List[torch.Tensor] = field(default_factory=list)

    # Config
    alpha: float = 0.7
    beta1: float = 0.20
    beta2: float = 0.40
    tau: float = -0.30
    start_layer: int = 16

    # LM head reference (needed for early exit logits)
    lm_head: Optional[nn.Module] = None
    norm: Optional[nn.Module] = None

    def reset(self):
        """Reset state for new forward pass."""
        self.prev_hidden_states = 0
        self.delta_hidden_states = 0
        self.momentum_decoding_flag = False
        self.all_hidden_states = []


def custom_cosine_similarity(vec1: torch.Tensor, vec2: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Compute cosine similarity with numerical stability."""
    norm_vec1 = torch.sqrt(torch.sum(vec1 ** 2, dim=-1))
    norm_vec2 = torch.sqrt(torch.sum(vec2 ** 2, dim=-1))
    norm_vec1 = torch.clamp(norm_vec1, min=eps)
    norm_vec2 = torch.clamp(norm_vec2, min=eps)
    dot_product = torch.sum(vec1 * vec2, dim=-1)
    cosine_sim = dot_product / (norm_vec1 * norm_vec2)

    # Handle NaN/Inf
    if torch.isinf(cosine_sim).any() or torch.isnan(cosine_sim).any():
        cosine_sim = torch.where(
            torch.isinf(cosine_sim) | torch.isnan(cosine_sim),
            torch.zeros_like(cosine_sim),
            cosine_sim
        )
    return cosine_sim


class DAMOLayerHook:
    """
    Forward hook for DAMO layer-wise correction.

    This implements the full DAMO algorithm from the paper:
    1. Track hidden states and compute early exit logits
    2. Compute delta_p (change in probability distribution)
    3. Accumulate momentum of delta_p
    4. When cosine similarity drops below tau, trigger correction
    """

    def __init__(self, damo_state: DAMOState, layer_idx: int, num_layers: int):
        self.damo_state = damo_state
        self.layer_idx = layer_idx
        self.num_layers = num_layers

    def __call__(self, module, input, output):
        """Hook called after each transformer layer."""
        # Get hidden states from output
        if isinstance(output, tuple):
            hidden_states = output[0]
            rest = output[1:]
        else:
            hidden_states = output
            rest = ()

        # Reset state at the start of each forward pass (layer 0)
        if self.layer_idx == 0:
            self.damo_state.prev_hidden_states = 0
            self.damo_state.delta_hidden_states = 0
            self.damo_state.momentum_decoding_flag = False
            self.damo_state.all_hidden_states = []

        # Store hidden states for early exit computation
        self.damo_state.all_hidden_states.append(hidden_states.detach())

        # Skip if before start layer or not enough hidden states
        if self.layer_idx < self.damo_state.start_layer:
            return output

        if len(self.damo_state.all_hidden_states) < 3:
            return output

        # Get lm_head and norm for early exit
        lm_head = self.damo_state.lm_head
        norm = self.damo_state.norm

        if lm_head is None:
            return output

        # Compute current increment (for hidden states only, last token)
        current_increasement = hidden_states[:, -1:, :] - self.damo_state.all_hidden_states[-2][:, -1:, :]

        # Compute early exit logits for adaptive refinement
        with torch.no_grad():
            # Get last 3 hidden states for delta_p computation
            h3 = hidden_states[:, -1:, :]
            h2 = self.damo_state.all_hidden_states[-2][:, -1:, :]
            h1 = self.damo_state.all_hidden_states[-3][:, -1:, :]

            # Apply norm before lm_head (as in Vicuna)
            if norm is not None:
                h3_normed = norm(h3)
                h2_normed = norm(h2)
                h1_normed = norm(h1)
            else:
                h3_normed, h2_normed, h1_normed = h3, h2, h1

            # Compute logits
            logits_3 = lm_head(h3_normed)
            logits_2 = lm_head(h2_normed)
            logits_1 = lm_head(h1_normed)

            # Compute probability distributions
            P_3 = F.softmax(logits_3, dim=-1)
            P_2 = F.softmax(logits_2, dim=-1)
            P_1 = F.softmax(logits_1, dim=-1)

            # Compute delta_p
            delta_p2 = P_3 - P_2
            delta_p1 = P_2 - P_1

            # Update momentum of delta_p
            alpha = self.damo_state.alpha
            self.damo_state.delta_hidden_states = (
                alpha * self.damo_state.delta_hidden_states +
                (1 - alpha) * delta_p1
            )

            # Compute cosine similarity between current delta and momentum
            cosine_similarity = custom_cosine_similarity(
                delta_p2.view(delta_p2.size(0), -1),
                self.damo_state.delta_hidden_states.view(
                    self.damo_state.delta_hidden_states.size(0), -1
                ) if isinstance(self.damo_state.delta_hidden_states, torch.Tensor)
                else delta_p1.view(delta_p1.size(0), -1)
            )

        # Check if hallucination surge is detected
        tau = self.damo_state.tau
        beta1 = self.damo_state.beta1
        beta2 = self.damo_state.beta2

        if cosine_similarity.mean().item() < tau:
            self.damo_state.momentum_decoding_flag = True
            prev_hidden_states_momentum = beta2
        else:
            prev_hidden_states_momentum = beta1

        # Update hidden states momentum
        self.damo_state.prev_hidden_states = (
            prev_hidden_states_momentum * self.damo_state.prev_hidden_states +
            (1 - prev_hidden_states_momentum) * current_increasement
        )

        # Apply correction if hallucination was detected
        if self.damo_state.momentum_decoding_flag:
            corrected_hidden = hidden_states.clone()
            corrected_hidden[:, -1:, :] = (
                hidden_states[:, -1:, :] -
                current_increasement +
                self.damo_state.prev_hidden_states
            )

            if rest:
                return (corrected_hidden,) + rest
            else:
                return corrected_hidden

        return output


# Store hooks globally for cleanup
_damo_hooks: List = []


def get_llm_layers(model):
    """Get the transformer layers from InstructBLIP's Vicuna LLM."""
    llm_model = model.llm_model
    if hasattr(llm_model, 'model') and hasattr(llm_model.model, 'layers'):
        return llm_model.model.layers
    raise ValueError("Could not find transformer layers in InstructBLIP's LLM")


def get_llm_head_and_norm(model):
    """Get lm_head and norm from InstructBLIP's Vicuna LLM."""
    llm_model = model.llm_model
    lm_head = llm_model.lm_head if hasattr(llm_model, 'lm_head') else None
    norm = llm_model.model.norm if hasattr(llm_model.model, 'norm') else None
    return lm_head, norm


def add_damo_hooks(model, damo_state: DAMOState):
    """Add DAMO hooks to InstructBLIP's LLM layers."""
    global _damo_hooks
    _damo_hooks = []

    layers = get_llm_layers(model)
    num_layers = len(layers)

    # Get lm_head and norm for early exit computation
    lm_head, norm = get_llm_head_and_norm(model)
    damo_state.lm_head = lm_head
    damo_state.norm = norm

    damo_state.reset()

    for layer_idx, layer in enumerate(layers):
        hook = DAMOLayerHook(
            damo_state=damo_state,
            layer_idx=layer_idx,
            num_layers=num_layers
        )
        handle = layer.register_forward_hook(hook)
        _damo_hooks.append(handle)


def remove_damo_hooks():
    """Remove DAMO hooks from model."""
    global _damo_hooks
    for handle in _damo_hooks:
        handle.remove()
    _damo_hooks = []


def apply_damo_decode_instructblip(model, damo_config: DAMOConfig) -> Callable:
    """
    Apply DAMO decoding to InstructBLIP.

    Args:
        model: The InstructBLIP model (Blip2VicunaInstruct)
        damo_config: DAMO configuration

    Returns:
        cleanup_fn: Function to call after generation to remove hooks
    """
    damo_state = DAMOState(
        alpha=damo_config.alpha,
        beta1=damo_config.beta1,
        beta2=damo_config.beta2,
        tau=damo_config.tau,
        start_layer=damo_config.start_layer,
    )

    add_damo_hooks(model, damo_state)

    def cleanup():
        """Cleanup function to remove DAMO hooks."""
        remove_damo_hooks()
        damo_state.reset()

    return cleanup

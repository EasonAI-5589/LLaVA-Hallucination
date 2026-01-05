"""
FFN Weakening Module for mPLUG-Owl2

Migrated from LLaVA implementation. Based on the residual analysis report findings:
- FFN in specific layers is the key decision layer
- Weakening FFN output reduces over-correction and mitigates hallucinations

This module weakens FFN output at a specified layer by a given factor.
"""

import types
from dataclasses import dataclass
from typing import Optional, Callable


@dataclass
class FFNWeakenConfig:
    """
    Configuration for FFN Weakening intervention.

    Attributes:
        target_layer: Layer index to apply weakening (default: 18 for LLaMA-2-7B)
        strength: Weakening factor, 0.5 means reduce FFN by 50% (default: 0.5)
    """
    target_layer: int = 18
    strength: float = 0.5


def create_weakened_mlp_forward(original_forward: Callable, strength: float):
    """
    Create a new forward function that weakens FFN output.

    Args:
        original_forward: The original MLP forward function
        strength: How much to weaken (0.5 = reduce by 50%)

    Returns:
        New forward function with weakened output
    """
    def new_forward(self, x):
        # Call original forward
        output = original_forward(x)
        # Weaken the output by the specified factor
        # strength=0.5 means output = output * 0.5 (reduce by 50%)
        return output * (1.0 - strength)

    return new_forward


def apply_ffn_weaken(
    model,
    config: FFNWeakenConfig,
) -> Callable:
    """
    Apply FFN weakening to a specific layer in mPLUG-Owl2.

    Args:
        model: The mPLUG-Owl2 model (MPLUGOwl2LlamaForCausalLM)
        config: FFN weakening configuration

    Returns:
        Cleanup function to restore original behavior
    """
    target_layer = config.target_layer
    strength = config.strength

    # mPLUG-Owl2 model structure: model.model.layers[layer_idx].mlp
    # Same as LLaVA since both are based on LLaMA
    original_forward = model.model.layers[target_layer].mlp.forward

    # Create and apply weakened forward
    weakened_forward = create_weakened_mlp_forward(original_forward, strength)
    model.model.layers[target_layer].mlp.forward = types.MethodType(
        weakened_forward,
        model.model.layers[target_layer].mlp
    )

    print(f"[FFN-Weaken] Applied {strength*100:.0f}% weakening to Layer {target_layer} FFN (mPLUG-Owl2)")

    def cleanup():
        """Restore original MLP forward"""
        model.model.layers[target_layer].mlp.forward = original_forward
        print(f"[FFN-Weaken] Restored Layer {target_layer} FFN to original")

    return cleanup


def remove_ffn_weaken(model, target_layer: int, original_forward: Callable):
    """
    Remove FFN weakening and restore original behavior.

    Args:
        model: The mPLUG-Owl2 model
        target_layer: Layer index that was modified
        original_forward: The original forward function to restore
    """
    model.model.layers[target_layer].mlp.forward = original_forward

"""
FFN Weakening Module for mPLUG-Owl2

Migrated from LLaVA implementation. Based on the residual analysis report findings:
- FFN in specific layers is the key decision layer
- Weakening FFN output reduces over-correction and mitigates hallucinations

This module weakens FFN output at specified layer(s) by a given factor.
Supports both single-layer and multi-layer intervention.
"""

import types
from dataclasses import dataclass, field
from typing import Optional, Callable, List, Union


@dataclass
class FFNWeakenConfig:
    """
    Configuration for FFN Weakening intervention.

    Attributes:
        target_layer: Layer index or list of layer indices to apply weakening
        strength: Weakening factor or list of factors (0.5 means reduce FFN by 50%)
    """
    target_layer: Union[int, List[int]] = 18
    strength: Union[float, List[float]] = 0.5

    def get_layers(self) -> List[int]:
        """Return target layers as a list"""
        if isinstance(self.target_layer, int):
            return [self.target_layer]
        return self.target_layer

    def get_strengths(self) -> List[float]:
        """Return strengths as a list matching layers"""
        layers = self.get_layers()
        if isinstance(self.strength, float):
            return [self.strength] * len(layers)
        return self.strength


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
    Apply FFN weakening to one or more layers in mPLUG-Owl2.

    Args:
        model: The mPLUG-Owl2 model (MPLUGOwl2LlamaForCausalLM)
        config: FFN weakening configuration (supports single or multi-layer)

    Returns:
        Cleanup function to restore original behavior
    """
    layers = config.get_layers()
    strengths = config.get_strengths()

    # Store original forwards for cleanup
    original_forwards = {}

    # mPLUG-Owl2 model structure: model.model.layers[layer_idx].mlp
    # Same as LLaVA since both are based on LLaMA
    for layer_idx, strength in zip(layers, strengths):
        original_forwards[layer_idx] = model.model.layers[layer_idx].mlp.forward

        # Create and apply weakened forward
        weakened_forward = create_weakened_mlp_forward(original_forwards[layer_idx], strength)
        model.model.layers[layer_idx].mlp.forward = types.MethodType(
            weakened_forward,
            model.model.layers[layer_idx].mlp
        )

    # Print config info
    if len(layers) == 1:
        print(f"[FFN-Weaken] Applied {strengths[0]*100:.0f}% weakening to Layer {layers[0]} FFN (mPLUG-Owl2)")
    else:
        layer_str = ",".join(map(str, layers))
        strength_str = ",".join([f"{s*100:.0f}%" for s in strengths])
        print(f"[FFN-Weaken] Applied multi-layer weakening: Layers [{layer_str}], Strengths [{strength_str}] (mPLUG-Owl2)")

    print(f"[FFN-Weaken] Config: layer={config.target_layer}, strength={config.strength}")

    def cleanup():
        """Restore original MLP forwards"""
        for layer_idx, orig_fwd in original_forwards.items():
            model.model.layers[layer_idx].mlp.forward = orig_fwd
        if len(layers) == 1:
            print(f"[FFN-Weaken] Restored Layer {layers[0]} FFN to original")
        else:
            print(f"[FFN-Weaken] Restored Layers {layers} FFN to original")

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

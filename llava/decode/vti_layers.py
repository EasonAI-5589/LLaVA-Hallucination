"""
VTI (Visual and Textual Intervention) Layer Implementation
From: https://github.com/shengliu66/VTI
Paper: Reducing Hallucinations in Vision-Language Models via Latent Space Steering
"""

import torch
from torch import nn, Tensor
from torch.nn import functional as F
from transformers import PreTrainedModel


class VTILayer(nn.Module):
    """
    VTI Direction Injection Layer.
    Injects pre-computed steering vector into MLP output.
    """

    def __init__(self, vti_direction, lam):
        super(VTILayer, self).__init__()
        self.vti_direction = vti_direction  # Pre-computed direction vector
        self.lam = lam                       # Injection strength (alpha)

    def forward(self, x):
        if self.vti_direction is not None:
            # Save original norm
            norm = torch.norm(x.float(), dim=-1).unsqueeze(-1)
            y = 0

            for i in range(len(self.vti_direction)):
                if x.size(1) < 2:
                    # Single token case (Vision Encoder)
                    lambda_sim = 1.0
                    y += self.lam[i] * lambda_sim * F.normalize(
                        self.vti_direction[i], dim=-1
                    ).repeat(1, x.shape[1], 1)
                else:
                    # Multi-token case (LLM Decoder)
                    lambda_sim = 1.0
                    y += self.lam[i] * lambda_sim * F.normalize(
                        self.vti_direction[i], dim=-1
                    )

            y = y / len(self.vti_direction)

            # Normalize + inject direction + restore norm
            # The 0.1 factor controls the injection step size
            x = F.normalize(
                F.normalize(x.float(), dim=-1) + 0.1 * y,
                dim=-1
            ) * norm

            return x.half()
        else:
            return x


def get_nested_attr(obj, attr_path):
    """Get nested attribute from object using dot-separated path."""
    attrs = attr_path.split(".")
    for attr in attrs:
        obj = getattr(obj, attr)
    return obj


def set_nested_attr(obj, attr_path, value):
    """Set nested attribute on object using dot-separated path."""
    attrs = attr_path.split(".")
    parent = get_nested_attr(obj, ".".join(attrs[:-1]))
    setattr(parent, attrs[-1], value)


def find_longest_modulelist(model, path=""):
    """
    Recursively find the longest nn.ModuleList in a PyTorch model.
    Returns: Tuple with path and length of the longest nn.ModuleList found.
    """
    longest_path = path
    longest_len = 0

    for name, child in model.named_children():
        if isinstance(child, nn.ModuleList) and len(child) > longest_len:
            longest_len = len(child)
            longest_path = f"{path}.{name}" if path else name

        child_path, child_len = find_longest_modulelist(
            child, f"{path}.{name}" if path else name
        )
        if child_len > longest_len:
            longest_len = child_len
            longest_path = child_path

    return longest_path, longest_len


def find_module(block, keywords):
    """
    Find a module in a transformer block by keywords.
    """
    for name, module in block.named_modules():
        if any(keyword in name for keyword in keywords):
            return module
    submodule_names = [name for name, _ in block.named_modules()]
    raise ValueError(f"Could not find keywords {keywords} in: {submodule_names}")


def get_layers_path(model: PreTrainedModel):
    """Get the path to the transformer layers."""
    longest_path, _ = find_longest_modulelist(model)
    return longest_path


def get_layers(model: PreTrainedModel):
    """Get the transformer layers from model."""
    longest_path = get_layers_path(model)
    return get_nested_attr(model, longest_path)


def add_vti_layers(model: PreTrainedModel, vti_directions: Tensor, alpha: list):
    """
    Add VTI layers to model's MLP outputs.

    Args:
        model: The model (Vision Encoder or LLM)
        vti_directions: Direction vectors, shape (num_layers, 1, hidden_dim) or (num_layers, n_tokens, hidden_dim)
        alpha: Lambda values for injection strength
    """
    layers = get_layers(model)
    mlp_keywords = ["mlp", "feedforward", "ffn"]

    assert len(vti_directions) == len(layers), \
        f"VTI directions length {len(vti_directions)} != layers length {len(layers)}"

    for i, layer in enumerate(layers):
        original_mlp = find_module(layer, mlp_keywords)
        layer.mlp = nn.Sequential(original_mlp, VTILayer(vti_directions[i], alpha))


def remove_vti_layers(model: PreTrainedModel):
    """
    Remove VTI layers from model, restoring original MLP.
    """
    layers = get_layers(model)
    mlp_keywords = ["mlp", "feedforward", "ffn"]

    for layer in layers:
        tar_mlp = find_module(layer, mlp_keywords)
        if isinstance(tar_mlp, nn.Sequential):
            layer.mlp = tar_mlp[0]

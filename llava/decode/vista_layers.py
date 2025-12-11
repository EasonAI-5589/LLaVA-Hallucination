"""
VISTA Visual Steering Vector Layer Implementation
From: https://github.com/LzVv123456/VISTA
"""

import torch
from torch import nn, Tensor
from torch.nn import functional as F
from transformers import PreTrainedModel


class VSVLayer(nn.Module):
    """
    Visual Steering Vector Layer.
    Injects steering vector into MLP output to reinforce visual information.
    """
    def __init__(self, vsv, lam, simple_mode=False):
        super(VSVLayer, self).__init__()
        self.vsv = vsv  # steering vector (1, hidden_dim)
        self.lam = lam  # lambda strength
        self.simple_mode = simple_mode

    def forward(self, x):
        if self.vsv is not None:
            x = x.float()
            original_norm = torch.norm(x, p=2, dim=-1, keepdim=True)
            y = 0
            if self.simple_mode:
                vsv = self.vsv[0]
                lam_schedule = self.lam[0]
                y = lam_schedule * F.normalize(vsv, dim=-1).repeat(1, x.shape[1], 1)
                x = F.normalize(F.normalize(x, p=2, dim=-1) + y, p=2, dim=-1) * original_norm
            else:
                for i in range(len(self.vsv)):
                    lambda_sim = 1.0 + torch.max(
                        torch.tensor([0.]).to(x.device),
                        F.cosine_similarity(x, -self.vsv[i][None, None, :], dim=-1)
                    ).unsqueeze(-1)
                    y += self.lam[i] * lambda_sim * F.normalize(self.vsv[i], dim=-1).repeat(1, x.shape[1], 1)
                y = y / len(self.vsv)
                x = F.normalize(F.normalize(x.float(), p=2, dim=-1) + y, p=2, dim=-1) * original_norm
            return x.half()
        else:
            return x


def get_nested_attr(obj, attr_path):
    """Get nested attribute from object using dot-separated path."""
    attrs = attr_path.split(".")
    for attr in attrs:
        obj = getattr(obj, attr)
    return obj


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

        child_path, child_len = find_longest_modulelist(child, f"{path}.{name}" if path else name)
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


def get_lm_pipeline(model: PreTrainedModel):
    """Get the LM head pipeline (norm + lm_head)."""
    model_class = model.__class__.__name__

    if "Llama" in model_class or "Llava" in model_class:
        return nn.Sequential(model.model.norm, model.lm_head)
    elif model_class == "RWForCausalLM":
        return nn.Sequential(model.transformer.ln_f, model.lm_head)
    elif model_class == "GPTNeoForCausalLM":
        return nn.Sequential(model.transformer.ln_f, model.lm_head)
    elif model_class == "GPTNeoXForCausalLM":
        return nn.Sequential(model.gpt_neox.final_layer_norm, model.embed_out)

    # Fallback: try to find lm_head
    keywords = ["lm_head", "embed_out"]
    return find_module(model, keywords)


def add_vsv_layers(model: PreTrainedModel, vsv: Tensor, alpha: list, tar_layers=None):
    """
    Add VSV layers to model's MLP outputs.

    Args:
        model: The language model
        vsv: Visual steering vectors, shape (num_layers, hidden_dim)
        alpha: Lambda values for each VSV
        tar_layers: Target layers string, e.g., "2,32" for layers 2-32
    """
    layers = get_layers(model)
    mlp_keywords = ["mlp", "feedforward", "ffn"]

    assert len(vsv) == len(layers), f"VSV length {len(vsv)} != layers length {len(layers)}"

    if tar_layers is not None:
        tar_layers = tar_layers.split(",")
        if len(tar_layers) == 2:
            s_idx, e_idx = int(tar_layers[0]), int(tar_layers[1])
            layers = layers[s_idx:e_idx]
            vsv = vsv[s_idx:e_idx]
        elif len(tar_layers) == 4:
            s_s_idx, s_e_idx, t_s_idx, t_e_idx = tuple(map(int, tar_layers))
            layers = layers[s_s_idx:s_e_idx]
            vsv = vsv[t_s_idx:t_e_idx]
        else:
            raise ValueError("Invalid target layers format. Use '2,32' or '2,16,2,16'")

    for i, layer in enumerate(layers):
        original_mlp = find_module(layer, mlp_keywords)
        layer.mlp = nn.Sequential(original_mlp, VSVLayer(vsv[i], alpha))


def remove_vsv_layers(model: PreTrainedModel):
    """
    Remove VSV layers from model, restoring original MLP.
    """
    layers = get_layers(model)
    mlp_keywords = ["mlp", "feedforward", "ffn"]

    for layer in layers:
        tar_mlp = find_module(layer, mlp_keywords)
        if isinstance(tar_mlp, nn.Sequential):
            layer.mlp = tar_mlp[0]

"""
VISTA (Visual Information Steering) for mPLUG-Owl2

Adapted for mPLUG-Owl2 architecture.

Reference: VISTA: Visual Information Steering through Training-Free Attention Modulation

Components:
- VSV (Visual Steering Vector): Reinforces visual information in MLP outputs
- SLA (Self-Logits Augmentation): Uses early layer logits to guide generation
"""

import torch
from torch import nn, Tensor
from torch.nn import functional as F
from dataclasses import dataclass
from typing import Optional, List
from transformers import PreTrainedModel


@dataclass
class VISTAConfig:
    """Configuration for VISTA decoding."""
    # VSV parameters
    use_vsv: bool = False
    vsv_lambda: float = 0.1
    vsv_layers: Optional[str] = None  # e.g., "2,32" or None for all layers

    # SLA parameters
    use_sla: bool = False
    sla_layers: str = "25,30"  # Early layers for logits
    sla_alpha: float = 0.3     # Mix weight for early layer logits


# ============== PCA Implementation ==============

def svd_flip(u, v):
    """Sign correction for SVD."""
    max_abs_cols = torch.argmax(torch.abs(u), 0)
    i = torch.arange(u.shape[1]).to(u.device)
    signs = torch.sign(u[max_abs_cols, i])
    u *= signs
    v *= signs.view(-1, 1)
    return u, v


class PCA(nn.Module):
    """PCA implementation using SVD."""
    def __init__(self, n_components):
        super().__init__()
        self.n_components = n_components

    @torch.no_grad()
    def fit(self, X):
        n, d = X.size()
        if self.n_components is not None:
            d = min(self.n_components, d)
        self.register_buffer("mean_", X.mean(0, keepdim=True))
        Z = X - self.mean_
        U, S, Vh = torch.linalg.svd(Z, full_matrices=False)
        Vt = Vh
        U, Vt = svd_flip(U, Vt)
        self.register_buffer("components_", Vt[:d])
        return self

    def transform(self, X):
        return torch.matmul(X - self.mean_, self.components_.t())


# ============== VSV Layer ==============

class VSVLayer(nn.Module):
    """Visual Steering Vector Layer.

    Injects a steering vector into MLP outputs to reinforce visual information.

    Args:
        vsv: Steering vector of shape [hidden_dim]
        lam: Lambda scaling factor (float)
    """
    def __init__(self, vsv, lam):
        super().__init__()
        # vsv should be [hidden_dim]
        self.register_buffer('vsv', vsv)
        self.lam = lam

    def forward(self, x):
        if self.vsv is not None:
            # x shape: [batch, seq_len, hidden_dim]
            x = x.float()
            original_norm = torch.norm(x, p=2, dim=-1, keepdim=True)

            # Normalize vsv and expand to match x shape
            vsv_normalized = F.normalize(self.vsv, dim=-1)  # [hidden_dim]
            vsv_expanded = vsv_normalized.unsqueeze(0).unsqueeze(0)  # [1, 1, hidden_dim]

            # Apply steering: x' = normalize(normalize(x) + lambda * vsv) * ||x||
            x_normalized = F.normalize(x, p=2, dim=-1)
            x_steered = F.normalize(x_normalized + self.lam * vsv_expanded, p=2, dim=-1)
            x = x_steered * original_norm

            return x.half()
        return x


# ============== mPLUG-Owl2 Specific Functions ==============

def get_mplug_owl2_layers(model):
    """Get transformer layers from mPLUG-Owl2."""
    if hasattr(model, 'model') and hasattr(model.model, 'layers'):
        return model.model.layers
    raise ValueError("Could not find transformer layers in mPLUG-Owl2 model")


def get_mplug_owl2_lm_pipeline(model):
    """Get LM head pipeline for mPLUG-Owl2."""
    return nn.Sequential(model.model.norm, model.lm_head)


def find_mlp_module(block):
    """Find MLP module in a transformer block."""
    # mPLUG-Owl2 uses 'mlp' attribute directly
    if hasattr(block, 'mlp'):
        return block.mlp
    # Fallback: search for mlp-like modules
    for name, module in block.named_modules():
        if 'mlp' in name.lower() or 'feedforward' in name.lower():
            return module
    raise ValueError("Could not find MLP module in block")


# ============== Forward Tracing ==============

@dataclass
class ResidualStream:
    hidden: list


class ForwardTrace:
    def __init__(self):
        self.residual_stream = ResidualStream(hidden=[])


class ForwardTracer:
    """Context manager to trace hidden states."""
    def __init__(self, model, forward_trace: ForwardTrace):
        self._model = model
        self._forward_trace = forward_trace
        self._layers = get_mplug_owl2_layers(model)
        self._hooks = []

    def __enter__(self):
        self._register_forward_hooks()

    def __exit__(self, exc_type, exc_value, traceback):
        for hook in self._hooks:
            hook.remove()

        if exc_type is None:
            residual_stream = self._forward_trace.residual_stream
            if residual_stream.hidden and residual_stream.hidden[0] == []:
                residual_stream.hidden.pop(0)

            for key in residual_stream.__dataclass_fields__.keys():
                acts = getattr(residual_stream, key)
                nonempty_layer_acts = [la for la in acts if la != []]
                if not nonempty_layer_acts:
                    continue
                final_shape = torch.cat(nonempty_layer_acts[0], dim=0).shape
                for i, layer_acts in enumerate(acts):
                    if layer_acts == []:
                        acts[i] = torch.zeros(final_shape)
                    else:
                        acts[i] = torch.cat(layer_acts, dim=0)
                acts = torch.stack(acts).transpose(0, 1)
                setattr(residual_stream, key, acts)

    def _register_forward_hooks(self):
        residual_stream = self._forward_trace.residual_stream

        def store_activations(rs, layer_num):
            def hook(model, inp, out):
                if isinstance(out, tuple):
                    out = out[0]
                out = out.float().to("cpu", non_blocking=True)
                while len(rs.hidden) < layer_num + 1:
                    rs.hidden.append([])
                rs.hidden[layer_num].append(out)
            return hook

        for i, layer in enumerate(self._layers):
            handle = layer.register_forward_hook(store_activations(residual_stream, i + 1))
            self._hooks.append(handle)


# ============== VSV Computation ==============

def get_hiddenstates(model, kwargs_list):
    """Get hidden states for inputs.

    Returns list of tuples (neg_hidden, pos_hidden) where each is
    a tensor of shape [num_layers, hidden_dim] representing the last token.
    """
    h_all = []
    for example_id in range(len(kwargs_list)):
        embeddings_for_all_styles = []
        for style_id in range(len(kwargs_list[example_id])):
            forward_trace = ForwardTrace()
            context_manager = ForwardTracer(model, forward_trace)
            with context_manager:
                _ = model(use_cache=True, **kwargs_list[example_id][style_id])
                # Access hidden states INSIDE the with block, before __exit__ processes them
                h = forward_trace.residual_stream.hidden

            # h is a list of lists after __exit__, but we need to extract before processing
            # Actually after __exit__, h is processed. Let's handle the tensor format.
            # After transpose in __exit__, shape is [batch, layers, seq_len, hidden_dim]
            # We want [layers, hidden_dim] for the last token
            if isinstance(h, torch.Tensor):
                # Shape: [batch, layers, seq_len, hidden_dim]
                embedding_token = h[0, :, -1, :]  # [layers, hidden_dim]
            else:
                # h is still a list (shouldn't happen after __exit__, but handle it)
                embedding_token = []
                for layer in range(len(h)):
                    if isinstance(h[layer], torch.Tensor):
                        embedding_token.append(h[layer][0, -1, :])  # [hidden_dim]
                    elif isinstance(h[layer], list) and len(h[layer]) > 0:
                        embedding_token.append(h[layer][0][0, -1, :])
                embedding_token = torch.stack(embedding_token)  # [layers, hidden_dim]

            embeddings_for_all_styles.append(embedding_token.cpu().clone())
        h_all.append(tuple(embeddings_for_all_styles))
    return h_all


def obtain_vsv(model, kwargs_list, rank=1):
    """
    Compute Visual Steering Vector using PCA.

    Args:
        model: mPLUG-Owl2 model
        kwargs_list: List of [neg_kwargs, pos_kwargs] pairs
        rank: PCA rank (default 1)

    Returns:
        direction: The visual steering direction (num_layers, hidden_dim)
        neg_emb: Mean negative embedding
    """
    hidden_states = get_hiddenstates(model, kwargs_list)
    num_demonstration = len(hidden_states)

    neg_all = []
    pos_all = []
    hidden_states_all = []

    for demonstration_id in range(num_demonstration):
        # pos - neg difference (hidden_states[demo_id] is tuple of (neg, pos))
        # Each is tensor of shape [num_layers, hidden_dim]
        neg_emb_flat = hidden_states[demonstration_id][0].view(-1)
        pos_emb_flat = hidden_states[demonstration_id][1].view(-1)
        h = pos_emb_flat - neg_emb_flat
        hidden_states_all.append(h)
        neg_all.append(neg_emb_flat)
        pos_all.append(pos_emb_flat)

    fit_data = torch.stack(hidden_states_all)
    neg_emb = torch.stack(neg_all).mean(0)

    pca = PCA(n_components=rank).to(fit_data.device).fit(fit_data.float())
    direction = (
        pca.components_.sum(dim=0, keepdim=True) + pca.mean_
    ).mean(0).view(
        hidden_states[demonstration_id][0].size(0),
        hidden_states[demonstration_id][0].size(1)
    )

    return direction, neg_emb.view(
        hidden_states[demonstration_id][0].size(0),
        hidden_states[demonstration_id][0].size(1)
    )


# ============== VSV Layer Management ==============

_original_mlps = {}


def add_vsv_layers(model, vsv: Tensor, lam: float, tar_layers=None):
    """Add VSV layers to model's MLP outputs.

    Args:
        model: mPLUG-Owl2 model
        vsv: Visual steering vector of shape [num_layers, hidden_dim]
        lam: Lambda scaling factor
        tar_layers: Target layers string, e.g., "2,32" for layers 2-31
    """
    global _original_mlps
    _original_mlps = {}

    layers = get_mplug_owl2_layers(model)
    num_model_layers = len(layers)

    # Determine which layers to apply VSV to
    if tar_layers is not None:
        tar_layers_split = tar_layers.split(",")
        if len(tar_layers_split) == 2:
            s_idx, e_idx = int(tar_layers_split[0]), int(tar_layers_split[1])
            layer_indices = list(range(s_idx, min(e_idx, num_model_layers)))
        else:
            layer_indices = list(range(num_model_layers))
    else:
        layer_indices = list(range(num_model_layers))

    # vsv shape: [num_layers, hidden_dim]
    for i in layer_indices:
        if i < num_model_layers and i < vsv.size(0):
            layer = layers[i]
            _original_mlps[i] = layer.mlp
            # vsv[i] is [hidden_dim]
            layer.mlp = nn.Sequential(layer.mlp, VSVLayer(vsv[i].cuda(), lam))


def remove_vsv_layers(model):
    """Remove VSV layers from model."""
    global _original_mlps
    layers = get_mplug_owl2_layers(model)

    for i, original_mlp in _original_mlps.items():
        if i < len(layers):
            layers[i].mlp = original_mlp

    _original_mlps = {}


# ============== SLA (Self-Logits Augmentation) ==============

_sla_hooks = []
_sla_logits = {}


def add_logits_flag(model, flag: bool, sla_layers: str, sla_alpha: float):
    """Add hooks to capture early layer logits for SLA."""
    global _sla_hooks, _sla_logits
    _sla_hooks = []
    _sla_logits = {'layers': [], 'alpha': sla_alpha}

    layers = get_mplug_owl2_layers(model)
    lm_pipeline = get_mplug_owl2_lm_pipeline(model)

    layer_indices = [int(x) for x in sla_layers.split(",")]

    def capture_logits(layer_idx):
        def hook(module, input, output):
            if isinstance(output, tuple):
                hidden = output[0]
            else:
                hidden = output
            # Compute logits from this layer
            with torch.no_grad():
                logits = lm_pipeline(hidden)
            _sla_logits['layers'].append((layer_idx, logits))
        return hook

    for layer_idx in layer_indices:
        if layer_idx < len(layers):
            handle = layers[layer_idx].register_forward_hook(capture_logits(layer_idx))
            _sla_hooks.append(handle)


def remove_logits_flag(model):
    """Remove SLA hooks."""
    global _sla_hooks, _sla_logits
    for hook in _sla_hooks:
        hook.remove()
    _sla_hooks = []
    _sla_logits = {}


def get_sla_logits():
    """Get captured SLA logits."""
    return _sla_logits

"""
VISTA Visual Steering Vector Computation for InstructBLIP

From: https://github.com/LzVv123456/VISTA

Adapted for InstructBLIP architecture:
- Works on the Vicuna LLM layers (same as LLaVA)
- Uses inputs_embeds instead of input_ids + images
"""

from dataclasses import dataclass
from typing import Optional
import torch
import torch.nn as nn
from transformers import PreTrainedModel
from .vista_layers import get_layers


# ============== PCA Implementation ==============

def svd_flip(u, v):
    """Sign correction for SVD to ensure deterministic output."""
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

    def forward(self, X):
        return self.transform(X)

    def transform(self, X):
        assert hasattr(self, "components_"), "PCA must be fit before use."
        return torch.matmul(X - self.mean_, self.components_.t())


# ============== Forward Tracing ==============

@dataclass
class ResidualStream:
    hidden: list


class ForwardTrace:
    def __init__(self):
        self.residual_stream: Optional[ResidualStream] = ResidualStream(hidden=[])
        self.attentions: Optional[torch.Tensor] = None


class ForwardTracer:
    """
    Context manager to trace hidden states through model layers.
    """

    def __init__(self, model: PreTrainedModel, forward_trace: ForwardTrace):
        self._model = model
        self._forward_trace = forward_trace
        self._layers = get_layers(model)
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

                nonempty_layer_acts = [layer_acts for layer_acts in acts if layer_acts != []]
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
        hooks = self._hooks
        residual_stream = self._forward_trace.residual_stream

        def store_activations(residual_stream: ResidualStream, acts_type: str, layer_num: int):
            def hook(model, inp, out):
                if isinstance(out, tuple):
                    out = out[0]
                out = out.float().to("cpu", non_blocking=True)

                acts = getattr(residual_stream, acts_type)
                while len(acts) < layer_num + 1:
                    acts.append([])
                try:
                    acts[layer_num].append(out)
                except IndexError:
                    print(len(acts), layer_num)
            return hook

        for i, layer in enumerate(self._layers):
            hidden_states_hook = layer.register_forward_hook(
                store_activations(residual_stream, "hidden", i + 1)
            )
            hooks.append(hidden_states_hook)


# ============== VSV Computation ==============

def get_hiddenstates(model, kwargs_list):
    """
    Get hidden states for a list of inputs.
    Returns list of tuples (neg_hidden, pos_hidden) for each example.

    For InstructBLIP, model should be the llm_model (Vicuna).
    """
    h_all = []
    for example_id in range(len(kwargs_list)):
        embeddings_for_all_styles = []
        for style_id in range(len(kwargs_list[example_id])):
            forward_trace = ForwardTrace()
            context_manager = ForwardTracer(model, forward_trace)
            with context_manager:
                _ = model(
                    use_cache=True,
                    **kwargs_list[example_id][style_id],
                )
                h = forward_trace.residual_stream.hidden
            embedding_token = []
            for layer in range(len(h)):
                embedding_token.append(h[layer][:, -1])
            embedding_token = torch.cat(embedding_token, dim=0).cpu().clone()
            embeddings_for_all_styles.append(embedding_token)
        h_all.append(tuple(embeddings_for_all_styles))
    return h_all


def obtain_vsv(model, kwargs_list, rank=1):
    """
    Compute Visual Steering Vector.

    For InstructBLIP, model should be the llm_model (Vicuna).

    Args:
        model: The Vicuna LLM (LlamaForCausalLM)
        kwargs_list: List of [neg_kwargs, pos_kwargs] pairs
                     Each kwargs should contain inputs_embeds and attention_mask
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
        # pos - neg difference
        h = hidden_states[demonstration_id][1].view(-1) - hidden_states[demonstration_id][0].view(-1)
        hidden_states_all.append(h)
        neg_all.append(hidden_states[demonstration_id][0].view(-1))
        pos_all.append(hidden_states[demonstration_id][1].view(-1))

    fit_data = torch.stack(hidden_states_all)
    neg_emb = torch.stack(neg_all).mean(0)
    pos_emb = torch.stack(pos_all).mean(0)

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


# ============== SLA (Self-Logits Augmentation) Flags ==============

def add_logits_flag(model, logits_aug: bool, logits_layers: str, logits_alpha: float):
    """
    Add SLA flags to model for logits augmentation.
    """
    assert not hasattr(model, 'logits_aug'), "logits_aug already set"
    assert not hasattr(model, 'logits_layers'), "logits_layers already set"
    assert not hasattr(model, 'logits_alpha'), "logits_alpha already set"

    model.logits_aug = logits_aug
    model.logits_layers = logits_layers
    model.logits_alpha = logits_alpha


def remove_logits_flag(model):
    """
    Remove SLA flags from model.
    """
    if hasattr(model, 'logits_aug'):
        del model.logits_aug
    if hasattr(model, 'logits_layers'):
        del model.logits_layers
    if hasattr(model, 'logits_alpha'):
        del model.logits_alpha

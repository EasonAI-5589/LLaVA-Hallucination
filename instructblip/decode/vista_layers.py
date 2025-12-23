"""
VISTA Visual Steering Vector Layer Implementation for InstructBLIP

From: https://github.com/LzVv123456/VISTA

Note: VISTA operates on the LLM (Vicuna) layers, so the implementation
is similar to LLaVA since both use Vicuna as the language model.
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
    """
    Get the LM head pipeline (norm + lm_head) for InstructBLIP's Vicuna LLM.
    """
    # For InstructBLIP, we need to access the LLM model
    # model here is the llm_model (LlamaForCausalLM)
    model_class = model.__class__.__name__

    if "Llama" in model_class:
        return nn.Sequential(model.model.norm, model.lm_head)

    # Fallback
    keywords = ["lm_head", "embed_out"]
    return find_module(model, keywords)


def add_vsv_layers(model: PreTrainedModel, vsv: Tensor, alpha: list, tar_layers=None):
    """
    Add VSV layers to model's MLP outputs.

    For InstructBLIP, this should be called on the llm_model (Vicuna).

    Args:
        model: The Vicuna LLM (LlamaForCausalLM)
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


# ============== SLA (Self-Logits Augmentation) Implementation ==============
# Reference: https://github.com/LzVv123456/VISTA
# SLA mixes early layer logits with final layer logits to reduce hallucination

class SLALogitsProcessor:
    """
    SLA Logits Processor for InstructBLIP.

    This processor captures hidden states from early layers and mixes their
    logits with the final layer logits.

    Usage:
        1. Create processor before generation
        2. Pass output_hidden_states=True to generate()
        3. Call apply_sla() on the outputs
    """

    def __init__(self, llm_model, sla_layers: str, sla_alpha: float):
        """
        Args:
            llm_model: The Vicuna LLM (LlamaForCausalLM)
            sla_layers: Comma-separated layer indices, e.g., "25,30"
            sla_alpha: Mix weight for early layer logits
        """
        self.llm_model = llm_model
        self.sla_layers = sla_layers
        self.sla_alpha = sla_alpha
        self.lm_pipeline = get_lm_pipeline(llm_model)

    def apply_sla(self, outputs, final_logits: torch.Tensor) -> torch.Tensor:
        """
        Apply SLA to mix early layer logits with final logits.

        Args:
            outputs: Model outputs with hidden_states
            final_logits: Logits from the final layer

        Returns:
            Mixed logits
        """
        if not hasattr(outputs, 'hidden_states') or outputs.hidden_states is None:
            return final_logits

        # Get all hidden states (tuple of tensors, one per layer)
        # Index 0 is embedding layer, so we skip it
        all_hidden_states = outputs.hidden_states[1:]

        # Parse layer range from sla_layers (e.g., "25,30")
        s_idx, e_idx = tuple(self.sla_layers.split(','))
        tar_layers = list(range(int(s_idx), int(e_idx) + 1))

        # Compute logits from early layers
        aug_logits_list = []
        for idx in tar_layers:
            if idx < len(all_hidden_states):
                # Apply LM head pipeline (norm + lm_head) to early layer hidden states
                with torch.no_grad():
                    early_logits = self.lm_pipeline(all_hidden_states[idx])
                aug_logits_list.append(early_logits)

        if not aug_logits_list:
            return final_logits

        # Average logits from target layers
        aug_logits = torch.stack(aug_logits_list).mean(dim=0)

        # Mix with final logits: alpha * early + (1-alpha) * final
        mixed_logits = self.sla_alpha * aug_logits + (1 - self.sla_alpha) * final_logits

        return mixed_logits


def create_sla_forward_hook(llm_model, sla_layers: str, sla_alpha: float):
    """
    Create a forward hook that applies SLA during generation.

    This modifies the model's forward method to apply SLA automatically
    when output_hidden_states=True.

    Args:
        llm_model: The Vicuna LLM (LlamaForCausalLM)
        sla_layers: Comma-separated layer indices
        sla_alpha: Mix weight for early layer logits

    Returns:
        cleanup function to restore original forward
    """
    import types
    from transformers.modeling_outputs import CausalLMOutputWithPast

    original_forward = llm_model.forward
    lm_pipeline = get_lm_pipeline(llm_model)

    def sla_forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        **kwargs,
    ):
        # Force output_hidden_states=True for SLA
        output_hidden_states = True

        # Call original forward
        outputs = original_forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
            **kwargs,
        )

        # Apply SLA to logits
        if outputs.hidden_states is not None:
            # Get all hidden states (skip embedding layer at index 0)
            all_hidden_states = outputs.hidden_states[1:]

            # Parse layer range
            s_idx, e_idx = tuple(sla_layers.split(','))
            tar_layers = list(range(int(s_idx), int(e_idx) + 1))

            # Compute logits from early layers
            aug_logits_list = []
            for idx in tar_layers:
                if idx < len(all_hidden_states):
                    early_logits = lm_pipeline(all_hidden_states[idx])
                    aug_logits_list.append(early_logits)

            if aug_logits_list:
                # Average logits from target layers
                aug_logits = torch.stack(aug_logits_list).mean(dim=0)

                # Mix with final logits
                mixed_logits = sla_alpha * aug_logits + (1 - sla_alpha) * outputs.logits

                # Return modified outputs
                return CausalLMOutputWithPast(
                    loss=outputs.loss,
                    logits=mixed_logits,
                    past_key_values=outputs.past_key_values,
                    hidden_states=outputs.hidden_states,
                    attentions=outputs.attentions,
                )

        return outputs

    # Bind the new forward method
    llm_model.forward = types.MethodType(sla_forward, llm_model)

    def cleanup():
        llm_model.forward = original_forward

    return cleanup


def add_sla_hook(llm_model, sla_layers: str, sla_alpha: float):
    """
    Add SLA hook to the LLM model.

    Args:
        llm_model: The Vicuna LLM
        sla_layers: Comma-separated layer indices, e.g., "25,30"
        sla_alpha: Mix weight for early layer logits

    Returns:
        cleanup function to remove the hook
    """
    return create_sla_forward_hook(llm_model, sla_layers, sla_alpha)


def remove_sla_hook(llm_model):
    """
    Remove SLA hook from the model.
    Note: This is handled by the cleanup function returned by add_sla_hook.
    """
    pass

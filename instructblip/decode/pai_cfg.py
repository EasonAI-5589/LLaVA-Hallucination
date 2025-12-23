"""
PAI (Paying More Attention to Image) - Classifier-Free Guidance (CFG) Module for InstructBLIP

Reference: "Paying More Attention to Image: A Training-Free Method for
Alleviating Hallucination in LVLMs" (ECCV 2024)

Adapted for InstructBLIP architecture:
- Uses inputs_embeds instead of input_ids for generation
- 32 visual tokens from Q-Former prepended to text embeddings
"""

import torch
import torch.nn.functional as F
from transformers import LogitsProcessor


class CFGLogitsInstructBLIP(LogitsProcessor):
    """
    Classifier-Free Guidance LogitsProcessor for InstructBLIP.

    This processor computes the difference between conditional (with image) and
    unconditional (without image) logits, then applies guidance scaling.

    CFG Formula: guidance_scale * (cond_logits - uncond_logits) + uncond_logits

    For InstructBLIP:
    - Conditional: inputs_embeds = [visual_tokens, text_tokens]
    - Unconditional: inputs_embeds = [text_tokens] only
    """

    def __init__(
        self,
        guidance_scale,
        uncond_embeds,
        uncond_attn_mask,
        llm_model,
        start_layer=0,
        end_layer=32,
    ):
        """
        Initialize CFGLogits processor for InstructBLIP.

        Args:
            guidance_scale: CFG guidance strength (gamma). Values > 1 enhance
                           conditional logits. Recommended: 1.1 for resampler models
            uncond_embeds: Unconditional input embeddings (text only, without visual tokens)
            uncond_attn_mask: Attention mask for unconditional embeddings
            llm_model: The Vicuna LLM (LlamaForCausalLM)
            start_layer: Starting layer for CFG mode toggle
            end_layer: Ending layer for CFG mode toggle
        """
        self.guidance_scale = guidance_scale
        self.uncond_embeds = uncond_embeds
        self.uncond_attn_mask = uncond_attn_mask
        self.llm_model = llm_model
        self.out = None
        self.start_layer = start_layer
        self.end_layer = end_layer

    def __call__(self, input_ids, scores):
        scores = F.log_softmax(scores, dim=-1)
        if self.guidance_scale == 1:
            return scores

        # Enable CFG mode in attention layers
        for i in range(self.start_layer, self.end_layer):
            self.llm_model.model.layers[i].self_attn.use_cfg = True

        # Compute unconditional logits
        if self.out is None:
            self.out = self.llm_model(
                inputs_embeds=self.uncond_embeds,
                attention_mask=self.uncond_attn_mask,
                use_cache=True
            )
        else:
            # For subsequent tokens, use cached key-values and generate next token embedding
            # Get the embedding of the last generated token
            next_token_embed = self.llm_model.get_input_embeddings()(input_ids[:, -1:])
            self.out = self.llm_model(
                inputs_embeds=next_token_embed,
                use_cache=True,
                past_key_values=self.out.past_key_values,
            )

        # Disable CFG mode
        for i in range(self.start_layer, self.end_layer):
            self.llm_model.model.layers[i].self_attn.use_cfg = False

        unconditional_logits = F.log_softmax(self.out.logits[:, -1, :], dim=-1)

        # Apply CFG formula with truncation
        cutoff = torch.log(torch.tensor(0.1)) + scores.max(dim=-1, keepdim=True).values
        out = (
            self.guidance_scale * (scores - unconditional_logits) + unconditional_logits
        )
        cd_logits = out.masked_fill(scores < cutoff, -float("inf"))
        return cd_logits

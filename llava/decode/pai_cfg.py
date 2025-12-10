"""
PAI (Paying More Attention to Image) - Classifier-Free Guidance (CFG) Module

Reference: "Paying More Attention to Image: A Training-Free Method for
Alleviating Hallucination in LVLMs" (ECCV 2024)

This module implements CFG-based logits refinement to reduce text inertia
by contrasting conditional (with image) and unconditional (without image) logits.
"""

import torch
import torch.nn.functional as F
from transformers import LogitsProcessor


class CFGLogits(LogitsProcessor):
    """
    Classifier-Free Guidance LogitsProcessor for reducing hallucination.

    This processor computes the difference between conditional (with image) and
    unconditional (without image) logits, then applies guidance scaling to
    enhance the influence of visual information.

    CFG Formula: guidance_scale * (cond_logits - uncond_logits) + uncond_logits
    """

    def __init__(
        self,
        guidance_scale,
        uncond,
        model,
        image=None,
        input_type="inputs_ids",
        start_layer=0,
        end_layer=32,
    ):
        """
        Initialize CFGLogits processor.

        Args:
            guidance_scale: CFG guidance strength (gamma). Values > 1 enhance
                           conditional logits. Recommended: 1.1 - 2.0
            uncond: Unconditional input_ids (without image token)
            model: The LLaVA model
            image: Optional image tensor (not used in current implementation)
            input_type: Type of input ("inputs_ids" or "inputs_embeds")
            start_layer: Starting layer for CFG mode toggle
            end_layer: Ending layer for CFG mode toggle
        """
        self.guidance_scale = guidance_scale
        self.uncond = uncond
        self.model = model
        self.image = image
        self.out = None
        self.input_type = input_type
        self.start_layer = start_layer
        self.end_layer = end_layer

    def __call__(self, input_ids, scores):
        scores = F.log_softmax(scores, dim=-1)
        if self.guidance_scale == 1:
            return scores

        # Enable CFG mode in attention layers
        for i in range(self.start_layer, self.end_layer):
            self.model.model.layers[i].self_attn.use_cfg = True

        # Compute unconditional logits
        if self.out is None:
            if self.input_type == "inputs_ids":
                self.out = self.model(self.uncond, use_cache=True)
            elif self.input_type == "inputs_embeds":
                self.out = self.model(inputs_embeds=self.uncond, use_cache=True)
            else:
                print("Neither input_ids nor inputs_embeds is provided.")
        else:
            self.out = self.model(
                input_ids[:, -1:],
                use_cache=True,
                past_key_values=self.out.past_key_values,
            )

        # Disable CFG mode
        for i in range(self.start_layer, self.end_layer):
            self.model.model.layers[i].self_attn.use_cfg = False

        unconditional_logits = F.log_softmax(self.out.logits[:, -1, :], dim=-1)

        # Apply CFG formula with truncation
        cutoff = torch.log(torch.tensor(0.1)) + scores.max(dim=-1, keepdim=True).values
        out = (
            self.guidance_scale * (scores - unconditional_logits) + unconditional_logits
        )
        cd_logits = out.masked_fill(scores < cutoff, -float("inf"))
        return cd_logits

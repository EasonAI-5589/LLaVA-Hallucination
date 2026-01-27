"""
BLIP-2 Base Model for InstructBLIP.
Copyright (c) 2023, salesforce.com, inc.
All rights reserved.
SPDX-License-Identifier: BSD-3-Clause
"""
import contextlib
import logging
import os

import torch
import torch.nn as nn
from transformers import BertTokenizer

from instructblip.common.utils import is_url, download_cached_file
from instructblip.model.Qformer import BertConfig, BertLMHeadModel
from instructblip.model.eva_vit import create_eva_vit_g


# Local bert-base-uncased path (avoid network issues)
BERT_BASE_UNCASED_PATH = "/share/project/guoyichen/models/AI-ModelScope/bert-base-uncased"


class LayerNorm(nn.LayerNorm):
    """Subclass torch's LayerNorm to handle fp16."""

    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        ret = super().forward(x.type(torch.float32))
        return ret.type(orig_type)


def disabled_train(self, mode=True):
    """Overwrite model.train with this function to freeze train/eval mode."""
    return self


class BaseModel(nn.Module):
    """Base class for all models."""

    def __init__(self):
        super().__init__()

    @property
    def device(self):
        return list(self.parameters())[0].device

    def load_checkpoint(self, url_or_filename):
        """Load checkpoint from url or local file."""
        if is_url(url_or_filename):
            cached_file = download_cached_file(
                url_or_filename, check_hash=False, progress=True
            )
            checkpoint = torch.load(cached_file, map_location="cpu")
        elif os.path.isfile(url_or_filename):
            checkpoint = torch.load(url_or_filename, map_location="cpu")
        else:
            raise RuntimeError("checkpoint url or path is invalid")

        if "model" in checkpoint:
            state_dict = checkpoint["model"]
        else:
            state_dict = checkpoint

        msg = self.load_state_dict(state_dict, strict=False)
        logging.info("load checkpoint from %s" % url_or_filename)
        return msg


class Blip2Base(BaseModel):
    """Base class for BLIP-2 models."""

    @classmethod
    def init_tokenizer(cls, truncation_side="right"):
        """Initialize BERT tokenizer for Q-Former."""
        tokenizer = BertTokenizer.from_pretrained(
            BERT_BASE_UNCASED_PATH, truncation_side=truncation_side
        )
        tokenizer.add_special_tokens({"bos_token": "[DEC]"})
        return tokenizer

    def maybe_autocast(self, dtype=torch.float16):
        """Context manager for automatic mixed precision."""
        enable_autocast = self.device != torch.device("cpu")

        if enable_autocast:
            return torch.cuda.amp.autocast(dtype=dtype)
        else:
            return contextlib.nullcontext()

    @classmethod
    def init_Qformer(cls, num_query_token, vision_width, cross_attention_freq=2):
        """Initialize Q-Former with learnable query tokens."""
        encoder_config = BertConfig.from_pretrained(BERT_BASE_UNCASED_PATH)
        encoder_config.encoder_width = vision_width
        encoder_config.add_cross_attention = True
        encoder_config.cross_attention_freq = cross_attention_freq
        encoder_config.query_length = num_query_token

        Qformer = BertLMHeadModel.from_pretrained(
            BERT_BASE_UNCASED_PATH, config=encoder_config
        )
        query_tokens = nn.Parameter(
            torch.zeros(1, num_query_token, encoder_config.hidden_size)
        )
        query_tokens.data.normal_(mean=0.0, std=encoder_config.initializer_range)
        return Qformer, query_tokens

    def init_vision_encoder(
        self,
        model_name,
        img_size,
        drop_path_rate,
        use_grad_checkpoint,
        precision,
    ):
        """Initialize vision encoder (EVA-CLIP ViT-g)."""
        assert model_name == "eva_clip_g", "Only eva_clip_g is supported"

        visual_encoder = create_eva_vit_g(
            img_size, drop_path_rate, use_grad_checkpoint, precision
        )
        ln_vision = LayerNorm(visual_encoder.num_features)
        self.vit_name = model_name
        return visual_encoder, ln_vision

    def load_from_pretrained(self, url_or_filename):
        """Load pretrained weights."""
        if is_url(url_or_filename):
            cached_file = download_cached_file(
                url_or_filename, check_hash=False, progress=True
            )
            checkpoint = torch.load(cached_file, map_location="cpu")
        elif os.path.isfile(url_or_filename):
            checkpoint = torch.load(url_or_filename, map_location="cpu")
        else:
            raise RuntimeError("checkpoint url or path is invalid")

        state_dict = checkpoint["model"]
        msg = self.load_state_dict(state_dict, strict=False)
        logging.info("load checkpoint from %s" % url_or_filename)
        return msg

    def get_optimizer_params(self, weight_decay, lr_scale=1):
        """Get optimizer parameters with layer-wise learning rate decay."""
        vit_num_layers = self.visual_encoder.get_num_layer()
        lr_scales = list(
            lr_scale ** (vit_num_layers + 1 - i) for i in range(vit_num_layers + 2)
        )

        parameter_group_names = {}
        parameter_group_vars = {}

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue

            if len(param.shape) == 1 or name.endswith(".bias"):
                group_name = "no_decay"
                this_weight_decay = 0.0
            else:
                group_name = "decay"
                this_weight_decay = weight_decay

            if "visual_encoder" in name:
                layer_id = self.visual_encoder.get_num_layer(
                    name.replace("visual_encoder.", "")
                )
                group_name = "vit_layer_%d_%s" % (layer_id, group_name)
            else:
                layer_id = None

            if group_name not in parameter_group_names:
                if layer_id is not None:
                    scale = lr_scales[layer_id]
                else:
                    scale = 1
                parameter_group_names[group_name] = {
                    "weight_decay": this_weight_decay,
                    "params": [],
                    "lr_scale": scale,
                }
                parameter_group_vars[group_name] = {
                    "weight_decay": this_weight_decay,
                    "params": [],
                    "lr_scale": scale,
                }

            parameter_group_vars[group_name]["params"].append(param)
            parameter_group_names[group_name]["params"].append(name)

        optim_params = list(parameter_group_vars.values())
        return optim_params

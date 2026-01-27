"""
InstructBLIP integration for hallucination mitigation benchmark.

Based on LAVIS: https://github.com/salesforce/LAVIS
"""

from instructblip.model.builder import (
    load_instructblip_model,
    create_vis_processor,
    get_instructblip_processor,
)
from instructblip.model.blip2_vicuna_instruct import Blip2VicunaInstruct
from instructblip.constants import (
    IMAGE_TOKEN_INDEX,
    DEFAULT_IMAGE_TOKEN,
    VISUAL_TOKEN_NUM,
    MODEL_CONFIGS,
)

__all__ = [
    "load_instructblip_model",
    "create_vis_processor",
    "get_instructblip_processor",
    "Blip2VicunaInstruct",
    "IMAGE_TOKEN_INDEX",
    "DEFAULT_IMAGE_TOKEN",
    "VISUAL_TOKEN_NUM",
    "MODEL_CONFIGS",
]

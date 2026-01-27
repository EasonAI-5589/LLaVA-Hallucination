"""
Constants for InstructBLIP model.
"""

# InstructBLIP uses Q-Former with 32 query tokens
VISUAL_TOKEN_NUM = 32

# Image token placeholder (not used directly in InstructBLIP, but for compatibility)
IMAGE_TOKEN_INDEX = -200
DEFAULT_IMAGE_TOKEN = "<image>"

# Model configurations
MODEL_CONFIGS = {
    "vicuna7b": {
        "name": "blip2_vicuna_instruct",
        "model_type": "vicuna7b",
        "visual_tokens": 32,
    },
    "vicuna13b": {
        "name": "blip2_vicuna_instruct",
        "model_type": "vicuna13b",
        "visual_tokens": 32,
    },
    "flant5xl": {
        "name": "blip2_t5_instruct",
        "model_type": "flant5xl",
        "visual_tokens": 32,
    },
    "flant5xxl": {
        "name": "blip2_t5_instruct",
        "model_type": "flant5xxl",
        "visual_tokens": 32,
    },
}

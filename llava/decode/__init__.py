# PAI
from .pai_attention import llama_modify
from .pai_cfg import CFGLogits
from .decode_utils import PAIConfig, apply_pai_decode

# VISTA
from .vista_steering import obtain_vsv, add_logits_flag, remove_logits_flag
from .vista_layers import VSVLayer, add_vsv_layers, remove_vsv_layers
from .vista_utils import VISTAConfig, apply_vista_decode

# VTI
from .vti_steering import obtain_visual_vti, obtain_textual_vti, create_corrupted_image
from .vti_layers import VTILayer, add_vti_layers, remove_vti_layers
from .vti_utils import VTIConfig, compute_vti_directions, apply_vti_decode, save_vti_directions

# OPERA
from .opera_utils import (
    OPERAConfig, apply_opera_decode, compute_key_position,
    get_opera_generate_kwargs, run_opera_generate, check_opera_availability
)
from .opera_beamsearch import opera_beam_search, opera_generate

# DAMO
from .damo_utils import DAMOConfig, apply_damo_decode
from .damo_layers import DAMOState, add_damo_hooks, remove_damo_hooks
from .layer_aggregator import SoftWeightAggregator

# VCD
from .vcd_noise import add_diffusion_noise, create_distorted_image
from .vcd_utils import VCDConfig, VCDLogitsProcessor, prepare_vcd_inputs, apply_vcd_decode, vcd_generate

__all__ = [
    # PAI
    'llama_modify', 'CFGLogits', 'PAIConfig', 'apply_pai_decode',
    # VISTA
    'obtain_vsv', 'add_logits_flag', 'remove_logits_flag',
    'VSVLayer', 'add_vsv_layers', 'remove_vsv_layers',
    'VISTAConfig', 'apply_vista_decode',
    # VTI
    'obtain_visual_vti', 'obtain_textual_vti', 'create_corrupted_image',
    'VTILayer', 'add_vti_layers', 'remove_vti_layers',
    'VTIConfig', 'compute_vti_directions', 'apply_vti_decode', 'save_vti_directions',
    # OPERA
    'OPERAConfig', 'apply_opera_decode', 'compute_key_position', 'get_opera_generate_kwargs',
    'run_opera_generate', 'check_opera_availability', 'opera_beam_search', 'opera_generate',
    # DAMO
    'DAMOConfig', 'apply_damo_decode',
    'DAMOState', 'add_damo_hooks', 'remove_damo_hooks',
    'SoftWeightAggregator',
    # VCD
    'add_diffusion_noise', 'create_distorted_image',
    'VCDConfig', 'VCDLogitsProcessor', 'prepare_vcd_inputs', 'apply_vcd_decode', 'vcd_generate',
]

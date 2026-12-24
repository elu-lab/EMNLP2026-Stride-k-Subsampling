"""Stride-k subsampling: train-free audio token reduction for Whisper encoders."""
from .encoder import apply_stride_k, encode
from .frontend import PHI4_MM, RAW_WAVEFORM, WHISPER, Frontend
from .ops import stride_k, strided_length
from .slm import num_audio_tokens, slm_generate, slm_inputs

__all__ = [
    "stride_k",
    "strided_length",
    "encode",
    "apply_stride_k",
    "slm_generate",
    "slm_inputs",
    "num_audio_tokens",
    "Frontend",
    "WHISPER",
    "PHI4_MM",
    "RAW_WAVEFORM",
]

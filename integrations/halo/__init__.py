"""Integration patches for the Halo training stack. Importing this package does not import Halo."""

from integrations.halo.runtime_patch import (
    DENSE_GEMMA4_TOWER,
    GEMMA4_AUDIO_ATTN,
    GEMMA4_VISION_ATTN,
    SnappingClient,
    dense_gemma4_sync_enabled,
    enable_dense_gemma4_sync,
    enable_gemma4_audio_eager_attn,
    gemma4_attn_conversions,
    gemma4_attn_implementation,
    gemma4_audio_eager_attn_enabled,
    has_gemma4_audio_tower,
    install_snapping_weight_sync,
    tower_attn_implementations,
)
from integrations.halo.snapping_sender import SnappingSender

__all__ = [
    "DENSE_GEMMA4_TOWER",
    "GEMMA4_AUDIO_ATTN",
    "GEMMA4_VISION_ATTN",
    "SnappingClient",
    "SnappingSender",
    "dense_gemma4_sync_enabled",
    "enable_dense_gemma4_sync",
    "enable_gemma4_audio_eager_attn",
    "gemma4_attn_conversions",
    "gemma4_attn_implementation",
    "gemma4_audio_eager_attn_enabled",
    "has_gemma4_audio_tower",
    "install_snapping_weight_sync",
    "tower_attn_implementations",
]

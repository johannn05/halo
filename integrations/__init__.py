"""Integrations with external training and rollout systems."""

from integrations.policy_audit import (
    MismatchTolerance,
    RolloutEngineProtocol,
    StatefulPrefixCacheEngine,
    audit_shadow_to_quantized_reference,
    audit_staleness,
    audit_trainer_to_engine,
    build_snapped_model,
    check_mismatch_within_tolerance,
    compute_parameter_checksum,
    compute_policy_mismatch_metrics,
    compute_weight_grid_checksum,
    run_four_path_policy_audit,
    snapshot_trainer_layers,
    verify_frozen_teacher_checksum,
    verify_kv_cache_invalidation,
    verify_sampling_and_stop_parity,
)

__all__ = [
    "MismatchTolerance",
    "RolloutEngineProtocol",
    "StatefulPrefixCacheEngine",
    "audit_shadow_to_quantized_reference",
    "audit_staleness",
    "audit_trainer_to_engine",
    "build_snapped_model",
    "check_mismatch_within_tolerance",
    "compute_parameter_checksum",
    "compute_policy_mismatch_metrics",
    "compute_weight_grid_checksum",
    "run_four_path_policy_audit",
    "snapshot_trainer_layers",
    "verify_frozen_teacher_checksum",
    "verify_kv_cache_invalidation",
    "verify_sampling_and_stop_parity",
]

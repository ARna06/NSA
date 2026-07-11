"""Phase 3 A1 compact reverse-query prototype."""

from .implementation import (
    A1_DEVELOPMENT_FLAG,
    ReverseQueryMap,
    build_reverse_query_map,
    launch_a1_dkv,
    parallel_nsa_bwd_a1,
    validate_reverse_query_map,
)

__all__ = [
    "A1_DEVELOPMENT_FLAG",
    "ReverseQueryMap",
    "build_reverse_query_map",
    "launch_a1_dkv",
    "parallel_nsa_bwd_a1",
    "validate_reverse_query_map",
]

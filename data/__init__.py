"""Dataset construction, splits and deduplication manifests."""

from data.dedup import (
    DEDUP_DISCLOSURE,
    DEDUP_NGRAM_SIZE,
    DEV_MATH_SIZE,
    SEALED_PRIMARY,
    SEALED_SECONDARY,
    TRAIN_MATH_SIZE,
    deduplicate_against_sealed,
    normalize_prompt_text,
    word_ngrams,
    write_dedup_report,
)
from data.teacher_cache import (
    CACHE_DTYPES,
    CACHE_MANIFEST_NAME,
    CACHE_STORAGE_BACKENDS,
    CACHE_STORAGE_FORMAT,
    TeacherCacheReader,
    TeacherCacheWriter,
    safetensors_available,
)

__all__ = [
    "CACHE_DTYPES",
    "CACHE_MANIFEST_NAME",
    "CACHE_STORAGE_BACKENDS",
    "CACHE_STORAGE_FORMAT",
    "DEDUP_DISCLOSURE",
    "DEDUP_NGRAM_SIZE",
    "DEV_MATH_SIZE",
    "SEALED_PRIMARY",
    "SEALED_SECONDARY",
    "TRAIN_MATH_SIZE",
    "TeacherCacheReader",
    "TeacherCacheWriter",
    "deduplicate_against_sealed",
    "normalize_prompt_text",
    "safetensors_available",
    "word_ngrams",
    "write_dedup_report",
]

"""Branded checkpoint filenames and a read-only compatibility boundary.

Old packed tensor files and their original manifest checksums remain valid.
New exports use the new names. No compatibility read mutates model assets.
"""
import json
from pathlib import Path

FORMAT = "isocline-infer-packed-v1"
WEIGHTS = "isocline_infer.safetensors"
MANIFEST = "isocline_infer_checkpoint.json"
DEFAULT_ROOT = "isocline_infer_v9"
# Only compatibility code recognizes the old identifiers.
LEGACY_FORMAT = "nanoserve-packed-v1"
LEGACY_WEIGHTS = "nanoserve.safetensors"
LEGACY_MANIFEST = "nanoserve_checkpoint.json"
LEGACY_ROOT = "nanoserve_v9"
LEGACY_ENV_PREFIX = "NANOSERVE_"
ENV_PREFIX = "ISOCLINE_INFER_"


def is_project_env(key):
    return key.upper().startswith((ENV_PREFIX, LEGACY_ENV_PREFIX))


def resolve_checkpoint_path(path):
    """Fallback only for the named default checkpoint root when it is absent."""
    p = Path(path)
    if p.exists():
        return p
    if p.name == DEFAULT_ROOT:
        candidate = p.with_name(LEGACY_ROOT)
    elif p.parent.name == DEFAULT_ROOT and not p.parent.exists():
        candidate = p.parent.with_name(LEGACY_ROOT) / p.name
    else:
        return p
    return candidate if candidate.exists() else p


def checkpoint_files(path):
    """Resolve one complete layout, rejecting partial or ambiguous pairs."""
    path = resolve_checkpoint_path(path)
    modern = path / MANIFEST, path / WEIGHTS
    legacy = path / LEGACY_MANIFEST, path / LEGACY_WEIGHTS
    any_modern = any(p.exists() for p in modern)
    any_legacy = any(p.exists() for p in legacy)
    if any_modern and any_legacy:
        raise ValueError("Ambiguous packed checkpoint layouts")
    manifest, weights = legacy if any_legacy else modern
    if not manifest.is_file() or not weights.is_file():
        raise FileNotFoundError(f"Incomplete packed checkpoint: {path}")
    return manifest, weights


def read_checkpoint_metadata(path):
    """Read and normalize the format identifier in memory; preserve raw bytes."""
    manifest, weights = checkpoint_files(path)
    data = json.loads(manifest.read_text(encoding="utf-8-sig"))
    legacy = manifest.name == LEGACY_MANIFEST
    expected = LEGACY_FORMAT if legacy else FORMAT
    if not isinstance(data, dict) or data.get("format") != expected:
        raise ValueError("Unexpected packed checkpoint format")
    return {**data, "format": FORMAT}, weights

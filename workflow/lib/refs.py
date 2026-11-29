from __future__ import annotations

import re
from pathlib import Path
from typing import Any


def project_root(config: dict[str, Any]) -> Path:
    return Path(config.get("_simflow", {}).get("project_root", ".")).resolve()


def resolve_ref_path(config: dict[str, Any], value: str | None) -> Path | None:
    if not value or not str(value).strip():
        return None
    p = Path(str(value).strip())
    return p if p.is_absolute() else (project_root(config) / p).resolve()


def genome_slug(config: dict[str, Any]) -> str:
    raw = str((config.get("reference") or {}).get("name") or "genome")
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", raw)


def transcriptome_cache_path(config: dict[str, Any], results_dir: str) -> str:
    caches = (config.get("reference") or {}).get("caches", {}) or {}
    configured = str(caches.get("transcriptome") or "").strip()
    if configured:
        return configured
    return f"{results_dir}/cache/{genome_slug(config)}.transcriptome.pkl.gz"


def salmon_index_dir(config: dict[str, Any], results_dir: str) -> str:
    caches = (config.get("reference") or {}).get("caches", {}) or {}
    configured = str(caches.get("salmon_index") or "").strip()
    if configured:
        return configured
    return f"{results_dir}/cache/{genome_slug(config)}_salmon_index"


def accessibility_cache_path(config: dict[str, Any], results_dir: str) -> str:
    caches = (config.get("reference") or {}).get("caches", {}) or {}
    configured = str(caches.get("accessibility_cache") or "").strip()
    if configured:
        return configured
    return f"{results_dir}/cache/{genome_slug(config)}.rnaplfold.npz"


def needs_rnaplfold(config: dict[str, Any]) -> bool:
    reg = config.get("regulatory_config") or {}
    struct = reg.get("structure") or {}
    return str(struct.get("mode", "none")).lower() == "rnaplfold"


def rnaplfold_requires_build(config: dict[str, Any], results_dir: str) -> bool:
    if not needs_rnaplfold(config):
        return False
    target = resolve_ref_path(config, accessibility_cache_path(config, results_dir))
    return target is None or not target.exists()


def needs_salmon_quant(config: dict[str, Any]) -> bool:
    ab = (config.get("reference") or {}).get("abundance_source", {}) or {}
    return str(ab.get("mode", "table")).lower() == "fastq"

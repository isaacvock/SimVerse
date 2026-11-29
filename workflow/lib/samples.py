from __future__ import annotations

import csv
import io
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

REQUIRED_COLUMNS_BY_MODALITY: dict[str, list[str]] = {
    "nrseq": [
        "sample_id",
        "unit_id",
        "condition",
        "replicate",
        "library_type",
        "label_time_hr",
        "active_labels",
        "n_reads",
    ],
    "eclip": [
        "sample_id",
        "unit_id",
        "condition",
        "replicate",
        "library_type",
        "target",
        "n_reads",
    ],
    "mutational_profiling": [
        "sample_id",
        "unit_id",
        "condition",
        "replicate",
        "library_type",
        "target",
        "n_reads",
    ],
    "riboseq": [
        "sample_id",
        "unit_id",
        "condition",
        "replicate",
        "library_type",
        "n_reads",
    ],
    "rnaseq": [
        "sample_id",
        "unit_id",
        "condition",
        "replicate",
        "n_reads",
    ],
}


def required_columns_for_modality(modality: str) -> list[str]:
    if modality not in REQUIRED_COLUMNS_BY_MODALITY:
        raise ValueError(f"Unsupported modality: {modality}")
    return REQUIRED_COLUMNS_BY_MODALITY[modality]


def project_path(path: str | Path, project_root: str | Path | None = None) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    root = Path(project_root) if project_root else Path.cwd()
    return (root / candidate).resolve()


def parse_inline_barcodes(value: str) -> list[tuple[str, str]]:
    """Parse a comma-separated Name=SEQUENCE list (matching SnakeVerse syntax)."""
    if not value or not value.strip():
        return []
    result: list[tuple[str, str]] = []
    for item in value.split(","):
        pieces = item.strip().split("=", 1)
        if len(pieces) != 2 or not all(pieces):
            raise ValueError(
                f"Invalid inline barcode '{item}'; expected comma-separated Name=SEQUENCE values"
            )
        name, sequence = pieces[0].strip(), pieces[1].strip().upper()
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
            raise ValueError(f"Invalid inline barcode name '{name}'")
        if not re.fullmatch(r"[ACGTN]+", sequence):
            raise ValueError(f"Invalid inline barcode sequence for {name}: {sequence}")
        result.append((name, sequence))
    if len({name for name, _ in result}) != len(result):
        raise ValueError("Inline barcode names must be unique within a sample unit")
    return result


def unit_key(row: dict[str, str]) -> str:
    return f"{row['sample_id']}__{row['unit_id']}"


def load_samples(
    path: str | Path, modality: str, project_root: str | Path | None = None
) -> list[dict[str, str]]:
    sample_path = project_path(path, project_root)
    if not sample_path.exists():
        raise FileNotFoundError(f"Samples file does not exist: {sample_path}")

    with sample_path.open("r", encoding="utf-8", newline="") as handle:
        text = "".join(line for line in handle if not line.lstrip().startswith("#"))
        reader = csv.DictReader(io.StringIO(text), delimiter="\t")
        fieldnames = reader.fieldnames or []
        missing = [
            col for col in required_columns_for_modality(modality) if col not in fieldnames
        ]
        if missing:
            raise ValueError(
                f"Samples file {sample_path} is missing required columns for {modality}: "
                + ", ".join(missing)
            )
        rows = [
            {key: (value or "").strip() for key, value in row.items()}
            for row in reader
            if any((value or "").strip() for value in row.values())
        ]

    if not rows:
        raise ValueError(f"Samples file {sample_path} contains zero sample rows")

    seen_units: set[str] = set()
    for row in rows:
        row.setdefault("pool_id", "")
        row.setdefault("inline_barcodes", "")
        row.setdefault("input_sample_id", "")
        row.setdefault("library_type", "standard")
        row.setdefault("target", "")
        row.setdefault("label_time_hr", "0.0")
        row.setdefault("active_labels", "")
        if (
            modality == "mutational_profiling"
            and row["library_type"].lower() == "negative control"
        ):
            row["library_type"] = "negative_control"
        ukey = unit_key(row)
        if ukey in seen_units:
            raise ValueError(f"Duplicate sample/unit combination in samples file: {ukey}")
        seen_units.add(ukey)
    return rows


def sample_ids(samples: list[dict[str, str]]) -> list[str]:
    return sorted({row["sample_id"] for row in samples})


def unit_ids(samples: list[dict[str, str]]) -> list[str]:
    return [unit_key(row) for row in samples]


def sample_by_unit(samples: list[dict[str, str]], unit: str) -> dict[str, str]:
    for row in samples:
        if unit_key(row) == unit:
            return row
    raise KeyError(f"Unknown sample unit: {unit}")


def units_by_sample(samples: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in samples:
        grouped[row["sample_id"]].append(row)
    return dict(grouped)


def pooled_raw_active(config: dict[str, Any], samples: list[dict[str, str]]) -> bool:
    lib = (config.get("modules") or {}).get("library_prep", {}) or {}
    ib = lib.get("inline_barcodes", {}) or {}
    if not (bool(ib.get("enabled", False)) and bool(ib.get("pool_raw_fastqs", True))):
        return False
    return any(bool(row.get("pool_id")) and bool(row.get("inline_barcodes")) for row in samples)


def pool_groups(
    config: dict[str, Any], samples: list[dict[str, str]]
) -> dict[str, list[dict[str, str]]]:
    """Return pool_id -> list of sample rows multiplexed into one raw FASTQ file/pair."""
    if not pooled_raw_active(config, samples):
        return {}
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in samples:
        if row.get("pool_id") and row.get("inline_barcodes"):
            grouped[row["pool_id"]].append(row)
    return dict(grouped)


def unpooled_units(config: dict[str, Any], samples: list[dict[str, str]]) -> list[str]:
    """Return unit keys that emit dedicated per-unit FASTQ files."""
    if not pooled_raw_active(config, samples):
        return unit_ids(samples)
    return [
        unit_key(row)
        for row in samples
        if not (row.get("pool_id") and row.get("inline_barcodes"))
    ]


def is_paired_run(config: dict[str, Any]) -> bool:
    lib = (config.get("modules") or {}).get("library_prep", {}) or {}
    return str(lib.get("layout", "paired")).lower() == "paired"


def fastq_paths_for_row(
    config: dict[str, Any],
    samples: list[dict[str, str]],
    row: dict[str, str],
    results_dir: str,
) -> tuple[str, str]:
    """Return (fastq_1, fastq_2) emitted by SimVerse for a given sample row."""
    paired = is_paired_run(config)
    if pooled_raw_active(config, samples) and row.get("pool_id") and row.get("inline_barcodes"):
        pool = row["pool_id"]
        if paired:
            return (
                f"{results_dir}/fastq/pools/{pool}_R1.fastq.gz",
                f"{results_dir}/fastq/pools/{pool}_R2.fastq.gz",
            )
        return (f"{results_dir}/fastq/pools/{pool}.fastq.gz", "")
    ukey = unit_key(row)
    if paired:
        return (
            f"{results_dir}/fastq/samples/{ukey}_R1.fastq.gz",
            f"{results_dir}/fastq/samples/{ukey}_R2.fastq.gz",
        )
    return (f"{results_dir}/fastq/samples/{ukey}.fastq.gz", "")


def all_fastq_targets(
    config: dict[str, Any], samples: list[dict[str, str]], results_dir: str
) -> list[str]:
    targets: list[str] = []
    seen: set[str] = set()
    for row in samples:
        r1, r2 = fastq_paths_for_row(config, samples, row, results_dir)
        for p in (r1, r2):
            if p and p not in seen:
                seen.add(p)
                targets.append(p)
    return targets

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from samples import fastq_paths_for_row


def _write_tsv(path: Path, columns: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=columns, delimiter="\t", extrasaction="ignore"
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in columns})


def export_downstream_manifests(
    config: dict[str, Any],
    samples: list[dict[str, str]],
    results_dir: str | Path,
) -> dict[str, str]:
    """Emit ready-to-run SnakeVerse sample sheets (and fastq2EZbakR table for NR-seq)."""
    res_path = Path(results_dir)
    sv_dir = res_path / "snakeverse"
    sv_dir.mkdir(parents=True, exist_ok=True)

    modality = str(config.get("modality") or "")
    lib = (config.get("modules") or {}).get("library_prep", {}) or {}
    strandedness = str(lib.get("strandedness", "reverse")).lower()
    sv_cfg = (config.get("modules") or {}).get("snakeverse_export", {}) or {}
    sv_assay = str(sv_cfg.get("assay") or "generic")
    recipe_hint = str(sv_cfg.get("recipe_hint") or "")

    abs_res = res_path.resolve().as_posix()
    written: dict[str, str] = {}

    if sv_assay == "eclip" or modality == "eclip" and sv_assay == "eclip":
        cols = [
            "sample_id",
            "unit_id",
            "fastq_1",
            "fastq_2",
            "condition",
            "replicate",
            "library_type",
            "target",
            "pool_id",
            "input_sample_id",
            "inline_barcodes",
        ]
        out_rows = []
        for row in samples:
            r1, r2 = fastq_paths_for_row(config, samples, row, abs_res)
            out_rows.append(
                {
                    "sample_id": row["sample_id"],
                    "unit_id": row["unit_id"],
                    "fastq_1": r1,
                    "fastq_2": r2,
                    "condition": row["condition"],
                    "replicate": row["replicate"],
                    "library_type": row["library_type"],
                    "target": row.get("target", ""),
                    "pool_id": row.get("pool_id", ""),
                    "input_sample_id": row.get("input_sample_id", ""),
                    "inline_barcodes": row.get("inline_barcodes", ""),
                }
            )
        target_tsv = sv_dir / "samples.tsv"
        _write_tsv(target_tsv, cols, out_rows)
        written["snakeverse_samples"] = target_tsv.as_posix()

    elif sv_assay == "mutational_profiling":
        cols = [
            "sample_id",
            "unit_id",
            "fastq_1",
            "fastq_2",
            "condition",
            "replicate",
            "strandedness",
            "library_type",
            "target",
        ]
        out_rows = []
        for row in samples:
            r1, r2 = fastq_paths_for_row(config, samples, row, abs_res)
            out_rows.append(
                {
                    "sample_id": row["sample_id"],
                    "unit_id": row["unit_id"],
                    "fastq_1": r1,
                    "fastq_2": r2,
                    "condition": row["condition"],
                    "replicate": row["replicate"],
                    "strandedness": strandedness,
                    "library_type": row["library_type"],
                    "target": row.get("target", ""),
                }
            )
        target_tsv = sv_dir / "samples.tsv"
        _write_tsv(target_tsv, cols, out_rows)
        written["snakeverse_samples"] = target_tsv.as_posix()

    elif sv_assay == "rnaseq":
        cols = [
            "sample_id",
            "unit_id",
            "fastq_1",
            "fastq_2",
            "condition",
            "replicate",
            "strandedness",
        ]
        out_rows = []
        for row in samples:
            r1, r2 = fastq_paths_for_row(config, samples, row, abs_res)
            out_rows.append(
                {
                    "sample_id": row["sample_id"],
                    "unit_id": row["unit_id"],
                    "fastq_1": r1,
                    "fastq_2": r2,
                    "condition": row["condition"],
                    "replicate": row["replicate"],
                    "strandedness": strandedness,
                }
            )
        target_tsv = sv_dir / "samples.tsv"
        _write_tsv(target_tsv, cols, out_rows)
        written["snakeverse_samples"] = target_tsv.as_posix()

        if modality == "riboseq":
            for sub_type in ("rpf", "rnaseq"):
                sub_rows = [
                    r
                    for r, src in zip(out_rows, samples)
                    if src.get("library_type") == sub_type
                ]
                if sub_rows:
                    sub_path = sv_dir / f"samples_{sub_type}.tsv"
                    _write_tsv(sub_path, cols, sub_rows)
                    written[f"snakeverse_samples_{sub_type}"] = sub_path.as_posix()

    else:
        # Generic SnakeVerse FASTQ-to-BAM sample sheet
        cols = ["sample_id", "unit_id", "fastq_1", "fastq_2", "condition", "replicate"]
        out_rows = []
        for row in samples:
            r1, r2 = fastq_paths_for_row(config, samples, row, abs_res)
            out_rows.append(
                {
                    "sample_id": row["sample_id"],
                    "unit_id": row["unit_id"],
                    "fastq_1": r1,
                    "fastq_2": r2,
                    "condition": row["condition"],
                    "replicate": row["replicate"],
                }
            )
        target_tsv = sv_dir / "samples.tsv"
        _write_tsv(target_tsv, cols, out_rows)
        written["snakeverse_samples"] = target_tsv.as_posix()

    # For NR-seq, also write a fastq2EZbakR-friendly sample metadata CSV
    if modality == "nrseq":
        ez_path = sv_dir / "fastq2ezbakr_samples.csv"
        with ez_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "sample",
                    "unit_id",
                    "fastq_1",
                    "fastq_2",
                    "tl",
                    "condition",
                    "replicate",
                    "active_labels",
                ],
            )
            writer.writeheader()
            for row in samples:
                r1, r2 = fastq_paths_for_row(config, samples, row, abs_res)
                writer.writerow(
                    {
                        "sample": row["sample_id"],
                        "unit_id": row["unit_id"],
                        "fastq_1": r1,
                        "fastq_2": r2,
                        "tl": row.get("label_time_hr", "0.0"),
                        "condition": row["condition"],
                        "replicate": row["replicate"],
                        "active_labels": row.get("active_labels", ""),
                    }
                )
        written["fastq2ezbakr_samples"] = ez_path.as_posix()

    # Write a concise SnakeVerse handoff README
    run_name = (config.get("project") or {}).get("run_name", "sim_run")
    genome = (config.get("reference") or {}).get("name", "hg38")
    recipe_arg = recipe_hint or (
        "star_featurecounts"
        if sv_assay == "rnaseq"
        else "encode_eclip"
        if sv_assay == "eclip"
        else "hypertribe"
        if sv_assay == "mutational_profiling"
        else "fastq_to_bam"
    )
    readme_text = (
        f"# SnakeVerse Handoff for `{run_name}`\n\n"
        f"Initialize a matching SnakeVerse run and copy `samples.tsv`:\n\n"
        f"```bash\n"
        f"python config/bin/ngsflow.py init-run \\\n"
        f"  --assay {sv_assay} \\\n"
        f"  --recipe {recipe_arg} \\\n"
        f"  --genome {genome} \\\n"
        f"  --run-name {run_name}\n\n"
        f"cp { (sv_dir / 'samples.tsv').resolve().as_posix() } config/samples/{run_name}.tsv\n"
        f"python config/bin/ngsflow.py validate\n"
        f"```\n"
    )
    (sv_dir / "README.md").write_text(readme_text, encoding="utf-8")
    return written

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from simverse.transcriptome import TranscriptomeBundle


def _read_empirical_quant_table(path: Path) -> pd.DataFrame:
    """Parse Salmon quant.sf, RSEM *.isoforms.results, or generic CSV/TSV into (transcript_id, TPM, intron_tpm)."""
    if not path.exists():
        raise FileNotFoundError(f"Empirical abundance table not found: {path}")
    name = path.name.lower()
    sep = "\t" if (name.endswith(".sf") or name.endswith(".tsv") or name.endswith(".tsv.gz") or name.endswith(".results")) else ","
    df = pd.read_csv(path, sep=sep)

    # Normalize column names
    col_map = {c.lower(): c for c in df.columns}
    if "name" in col_map and "tpm" in col_map:
        # Salmon quant.sf
        tid_col = col_map["name"]
        tpm_col = col_map["tpm"]
    elif "transcript_id" in col_map and "tpm" in col_map:
        tid_col = col_map["transcript_id"]
        tpm_col = col_map["tpm"]
    else:
        raise ValueError(
            f"Unsupported abundance table columns in {path}: {list(df.columns)}. "
            "Expected Salmon (Name, TPM), RSEM (transcript_id, TPM), or CSV/TSV with transcript_id and TPM."
        )

    out = pd.DataFrame(
        {
            "transcript_id": df[tid_col].astype(str).str.strip(),
            "TPM": pd.to_numeric(df[tpm_col], errors="coerce").fillna(0.0).clip(lower=0.0),
        }
    )
    if "intron_tpm" in col_map:
        out["intron_tpm"] = (
            pd.to_numeric(df[col_map["intron_tpm"]], errors="coerce")
            .fillna(0.0)
            .clip(lower=0.0)
        )
    return out


def build_abundance_table(
    bundle: TranscriptomeBundle,
    config: dict[str, Any],
    seed: int = 42,
    override_quant_path: str | Path | None = None,
) -> pd.DataFrame:
    """Build single-condition mature (M_i) and pre-mRNA (P_g) abundance table.

    Mature mRNA TPMs (M_i) and pre-mRNA TPMs (P_g) come directly from empirical source data
    (or synthetic log-normal distributions in uniform_test mode) and are NEVER modified by
    downstream simulated k_deg values.
    """
    ref = config.get("reference") or {}
    ab_src = ref.get("abundance_source") or {}
    mode = str(ab_src.get("mode", "table")).lower()
    min_tpm = float(ab_src.get("min_tpm", 0.0))

    ab_mod = (config.get("modules") or {}).get("abundance") or {}
    simulate_premrna = bool(ab_mod.get("simulate_premrna", True))
    raw_tpm_ratio = ab_mod.get("max_premrna_tpm_ratio", 0.15)
    max_premrna_tpm_ratio = (
        float(raw_tpm_ratio) if raw_tpm_ratio is not None else None
    )
    root = Path((config.get("_simflow") or {}).get("project_root", ".")).resolve()

    mature_ids = sorted(bundle.mature_ids())
    premrna_ids = sorted(bundle.premrna_ids())
    mature_by_gene: dict[str, list[str]] = {}
    for tid in mature_ids:
        mature_by_gene.setdefault(bundle.transcripts[tid].gene_id, []).append(tid)

    rng = np.random.default_rng(seed + 17)

    if mode == "uniform_test":
        # Reproducible realistic log-normal TPMs for standalone testing
        raw_weights = rng.lognormal(mean=2.5, sigma=1.1, size=len(mature_ids))
        mature_tpm_map = dict(
            zip(mature_ids, (raw_weights / raw_weights.sum()) * 1_000_000.0)
        )
        raw_premrna_tpm_map: dict[str, float] = {}
        if simulate_premrna:
            for pid in premrna_ids:
                gid = bundle.transcripts[pid].gene_id
                gene_mat_sum = sum(
                    mature_tpm_map[tid] for tid in mature_by_gene.get(gid, ())
                )
                # Empirical-like 3%..12% pre-mRNA to mature mRNA molecule ratio
                raw_premrna_tpm_map[pid] = (
                    gene_mat_sum * float(rng.uniform(0.03, 0.12))
                    if gene_mat_sum > 0.0
                    else 0.0
                )
    else:
        qpath_raw = override_quant_path or ab_src.get("quant_file")
        if not qpath_raw:
            raise ValueError("Empirical quant_file path is required for abundance loading")
        qpath = Path(str(qpath_raw))
        if not qpath.is_absolute():
            qpath = (root / qpath).resolve()
        emp_df = _read_empirical_quant_table(qpath)

        # Match exact IDs first; if version suffixes (.1) differ, allow unversioned fallback
        emp_lookup = dict(zip(emp_df["transcript_id"], emp_df["TPM"]))
        emp_nover = {k.split(".")[0]: v for k, v in emp_lookup.items() if not k.endswith(".I")}

        mature_tpm_map = {}
        for tid in mature_ids:
            val = emp_lookup.get(tid)
            if val is None:
                val = emp_nover.get(tid.split(".")[0], 0.0)
            mature_tpm_map[tid] = float(val) if val >= min_tpm else 0.0

        if sum(mature_tpm_map.values()) <= 0.0:
            raise ValueError(
                f"Zero mature transcripts survived min_tpm={min_tpm} matching {qpath}; "
                "check transcript_id conventions between GTF and abundance table."
            )

        raw_premrna_tpm_map = {}
        if simulate_premrna:
            has_explicit_intron_col = "intron_tpm" in emp_df.columns
            intron_col_map = (
                dict(zip(emp_df["transcript_id"], emp_df["intron_tpm"]))
                if has_explicit_intron_col
                else {}
            )
            for pid in premrna_ids:
                gid = bundle.transcripts[pid].gene_id
                if pid in emp_lookup:
                    # Direct .I pre-mRNA row from Salmon quant
                    raw_premrna_tpm_map[pid] = float(emp_lookup[pid])
                elif has_explicit_intron_col:
                    raw_premrna_tpm_map[pid] = float(
                        sum(
                            intron_col_map.get(tid, 0.0)
                            for tid in mature_by_gene.get(gid, ())
                        )
                    )
                else:
                    # Standard isoform-only quant.sf supplied: assign modest empirical-scale nascent fraction (5%)
                    gene_mat = sum(
                        mature_tpm_map[tid] for tid in mature_by_gene.get(gid, ())
                    )
                    raw_premrna_tpm_map[pid] = 0.05 * gene_mat if gene_mat > 0.0 else 0.0

    # Enforce per-gene intronic guardrails:
    # 1. Zero exonic mature expression -> strictly zero pre-mRNA expression.
    # 2. Cap pre-mRNA per-base coverage (TPM) at max_premrna_tpm_ratio * gene_mature_tpm.
    premrna_tpm_map: dict[str, float] = {}
    if simulate_premrna:
        for pid in premrna_ids:
            pre_rec = bundle.transcripts[pid]
            gid = pre_rec.gene_id
            gene_tids = mature_by_gene.get(gid, [])
            gene_mat_tpm = sum(mature_tpm_map[tid] for tid in gene_tids)
            if gene_mat_tpm <= 0.0:
                premrna_tpm_map[pid] = 0.0
                continue

            clamped = max(0.0, float(raw_premrna_tpm_map.get(pid, 0.0)))
            if max_premrna_tpm_ratio is not None:
                clamped = min(clamped, max_premrna_tpm_ratio * gene_mat_tpm)
            premrna_tpm_map[pid] = clamped

    rows: list[dict[str, Any]] = []
    all_ids = mature_ids + (premrna_ids if simulate_premrna else [])
    for tid in all_ids:
        rec = bundle.transcripts[tid]
        tpm_val = premrna_tpm_map.get(tid, 0.0) if rec.is_premrna else mature_tpm_map.get(tid, 0.0)
        eff_len = max(float(rec.length) - 180.0, 35.0)
        rows.append(
            {
                "transcript_id": tid,
                "gene_id": rec.gene_id,
                "chrom": rec.chrom,
                "strand": rec.strand,
                "is_premrna": rec.is_premrna,
                "is_coding": rec.is_coding,
                "length": rec.length,
                "effective_length": eff_len,
                "tpm": float(tpm_val),
                # Expected read mass in standard RNA-seq scales with molecule abundance * effective_length
                "length_weighted_mass": float(tpm_val) * eff_len,
            }
        )

    table = pd.DataFrame(rows)
    total_tpm = float(table["tpm"].sum())
    if total_tpm > 0:
        table["tpm"] = (table["tpm"] / total_tpm) * 1_000_000.0
        table["length_weighted_mass"] = table["tpm"] * table["effective_length"]
    total_mass = float(table["length_weighted_mass"].sum())
    table["read_prob"] = (
        table["length_weighted_mass"] / total_mass
        if total_mass > 0
        else np.zeros(len(table), dtype=np.float64)
    )
    return table


def sample_replicate_read_probs(
    base_probs: np.ndarray,
    dispersion: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw biological replicate transcript probabilities via Gamma-Dirichlet overdispersion."""
    if dispersion <= 0.0:
        return base_probs.copy()
    pos = base_probs > 0
    out = np.zeros_like(base_probs, dtype=np.float64)
    shape = 1.0 / float(dispersion)
    gamma_factors = rng.gamma(shape=shape, scale=float(dispersion), size=int(pos.sum()))
    out[pos] = base_probs[pos] * gamma_factors
    s = out.sum()
    return (out / s) if s > 0 else base_probs.copy()

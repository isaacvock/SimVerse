from __future__ import annotations

import math
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import fftconvolve

from simverse.engine.numba_kernels import solve_1d_rbp_occupancy
from simverse.grammar import (
    load_custom_hook,
    min_distance_to_junctions,
    scan_motifs_in_sequence,
)
from simverse.io_utils import write_stranded_signal_tracks, write_table
from simverse.structure import StructureProvider
from simverse.transcriptome import TranscriptomeBundle, encode_rna


def _build_reach_kernel(kernel_cfg: dict[str, Any]) -> np.ndarray:
    """Build 1D spatial deamination reach kernel K(delta) for delta in [-max_d .. +max_d]."""
    max_d = int(kernel_cfg.get("max_distance_nt", 150))
    excl = int(kernel_cfg.get("footprint_exclusion_nt", 4))
    up_peak = float(kernel_cfg.get("upstream_peak_nt", -25.0))
    dn_peak = float(kernel_cfg.get("downstream_peak_nt", 30.0))
    sigma = max(float(kernel_cfg.get("sigma_nt", 35.0)), 2.0)

    offsets = np.arange(-max_d, max_d + 1, dtype=np.float64)
    kernel = np.zeros_like(offsets)
    up_mask = offsets < -excl
    dn_mask = offsets > excl
    kernel[up_mask] = np.exp(-0.5 * ((offsets[up_mask] - up_peak) / sigma) ** 2)
    kernel[dn_mask] = np.exp(-0.5 * ((offsets[dn_mask] - dn_peak) / sigma) ** 2)
    peak_val = kernel.max()
    if peak_val > 0:
        kernel /= peak_val
    return kernel


def _compute_editor_context_weights(
    tid: str,
    rna_seq: str,
    seq_arr: np.ndarray,
    target_rna_base: str,
    ctx_cfg: dict[str, Any],
    structure_provider: StructureProvider,
) -> np.ndarray:
    """Compute per-nucleotide enzyme substrate preference gamma_enz(y) (0 on non-target bases)."""
    n = len(rna_seq)
    weights = np.zeros(n, dtype=np.float64)
    if n == 0:
        return weights

    target_code = 0 if target_rna_base == "A" else 1  # A=0 (ADAR), C=1 (APOBEC1)
    w5_map = ctx_cfg.get("five_prime_weights") or {"A": 1.0, "C": 1.0, "G": 1.0, "U": 1.0}
    w3_map = ctx_cfg.get("three_prime_weights") or {"A": 1.0, "C": 1.0, "G": 1.0, "U": 1.0}
    code_to_base = {0: "A", 1: "C", 2: "G", 3: "U", 4: "N"}
    w5_arr = np.array([float(w5_map.get(code_to_base[c], 1.0)) for c in range(5)], dtype=np.float64)
    w3_arr = np.array([float(w3_map.get(code_to_base[c], 1.0)) for c in range(5)], dtype=np.float64)

    cand_idx = np.flatnonzero(seq_arr == target_code)
    if len(cand_idx) == 0:
        return weights

    vals = np.ones(len(cand_idx), dtype=np.float64)
    has_5 = cand_idx > 0
    has_3 = cand_idx < (n - 1)
    vals[has_5] *= w5_arr[seq_arr[cand_idx[has_5] - 1]]
    vals[has_3] *= w3_arr[seq_arr[cand_idx[has_3] + 1]]

    struct_pref = str(ctx_cfg.get("structure_preference", "none")).lower()
    if struct_pref in {"unpaired", "paired"} and structure_provider.mode != "none":
        u_prof = structure_provider.unpaired_profile(tid, seq_arr, kmer=False)
        u_vals = u_prof[cand_idx]
        if struct_pref == "unpaired":
            vals *= np.clip(u_vals, 0.02, 1.0)
        else:
            vals *= np.clip(1.0 - u_vals, 0.02, 1.0)

    weights[cand_idx] = vals
    return weights


def _make_rbp_plots(
    out_dir: Path,
    summary_df: pd.DataFrame,
    site_df: pd.DataFrame,
) -> None:
    os.environ.setdefault(
        "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib-simverse")
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir = out_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    occ_cols = [c for c in summary_df.columns if c.startswith("integrated_occupancy_")]
    for col in occ_cols:
        axes[0].hist(
            np.log1p(summary_df[col].to_numpy()),
            bins=45,
            alpha=0.65,
            label=col.removeprefix("integrated_occupancy_"),
        )
    axes[0].set(xlabel="log1p(Integrated RBP occupancy)", ylabel="Transcripts", title="Transcript RBP occupancy")
    if occ_cols:
        axes[0].legend(fontsize=8)

    if not site_df.empty:
        axes[1].hist(site_df["peak_occupancy"].to_numpy(), bins=40, color="#9e3d52", alpha=0.85)
    axes[1].set(xlabel="Site peak occupancy θ(x)", ylabel="Motif sites", title="Motif equilibrium occupancy")
    fig.tight_layout()
    fig.savefig(plot_dir / "rbp_occupancy_diagnostics.png", dpi=150)
    plt.close(fig)


def simulate_rbp_occupancy_and_tracks(
    bundle: TranscriptomeBundle,
    abundance_df: pd.DataFrame,
    config: dict[str, Any],
    structure_provider: StructureProvider,
    out_dir: Path,
) -> dict[str, Any]:
    """Compute 1D equilibrium RBP occupancy θ_f(x) and derive CLIP crosslink or deaminase editing profiles."""
    reg = config.get("regulatory_config") or {}
    modality = str(config.get("modality") or "")
    seed = int(config.get("seed", 42))
    root = Path((config.get("_simflow") or {}).get("project_root", ".")).resolve()
    rng = np.random.default_rng(seed + 29)

    gt_dir = out_dir / "ground_truth"
    gt_dir.mkdir(parents=True, exist_ok=True)

    factors_cfg: dict[str, dict[str, Any]] = reg.get("factors") or {}
    hetero_rules: list[dict[str, Any]] = reg.get("heterotypic_interactions") or []
    hook_fn, _ = load_custom_hook(reg.get("custom_hook"), root)

    # Active transcripts with positive abundance
    active_ab = abundance_df.loc[abundance_df["tpm"] > 0].copy()
    tpm_map = dict(zip(active_ab["transcript_id"], active_ab["tpm"]))

    # Per-transcript occupancy arrays: tid -> factor -> covered_prob[L]
    occupancy_by_tx: dict[str, dict[str, np.ndarray]] = {}
    # For CLIP: tid -> (ip_xl_weights[L], bg_xl_weights[L])
    clip_profiles_by_tx: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    # For mutational profiling: tid -> mut_type ('AG'|'CT') -> (treated_prob[L], control_prob[L])
    edit_profiles_by_tx: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}

    summary_rows: list[dict[str, Any]] = []
    binding_site_rows: list[dict[str, Any]] = []
    editing_site_rows: list[dict[str, Any]] = []

    clip_cfg = (config.get("modules") or {}).get("clip_physics") or {}
    uv_map = clip_cfg.get("uv_bias") or {"U": 1.0, "G": 0.25, "C": 0.15, "A": 0.10}
    uv_by_code = np.array(
        [
            float(uv_map.get("A", 0.1)),
            float(uv_map.get("C", 0.15)),
            float(uv_map.get("G", 0.25)),
            float(uv_map.get("U", 1.0)),
            0.05,
        ],
        dtype=np.float64,
    )

    deam_cfg = (config.get("modules") or {}).get("deaminase_physics") or {}
    editors_cfg: dict[str, dict[str, Any]] = deam_cfg.get("editors") or {}
    editor_kernels = {
        ename: _build_reach_kernel(ecfg.get("reach_kernel") or {})
        for ename, ecfg in editors_cfg.items()
    }

    # Accumulate genomic crosslink density per (strand, chrom) -> dict[pos_0, value]
    genomic_xl: dict[str, dict[str, dict[int, float]]] = {"+": {}, "-": {}}

    for tid in active_ab["transcript_id"]:
        rec = bundle.transcripts[tid]
        n = rec.length
        if n == 0:
            continue
        seq_arr = encode_rna(rec.rna_sequence)
        reg_codes = rec.region_mask_codes()  # 0=utr5, 1=cds, 2=utr3, 3=intron, 4=noncoding_exon

        raw_weights_by_factor: dict[str, np.ndarray] = {}
        tx_factor_sites: dict[str, list[dict[str, Any]]] = {}

        for fname, fcfg in factors_cfg.items():
            compartment = str(fcfg.get("compartment", "cytoplasmic")).lower()
            if rec.is_premrna and compartment == "cytoplasmic":
                raw_weights_by_factor[fname] = np.zeros(n, dtype=np.float64)
                tx_factor_sites[fname] = []
                continue

            conc = float(fcfg.get("concentration", 1.0))
            bg_aff = float(fcfg.get("background_affinity", 0.0004))
            cds_evict = float(fcfg.get("cds_ribosome_eviction", 0.65))
            r_weights = fcfg.get("region_weights") or {}
            rw_table = np.array(
                [
                    float(r_weights.get("utr5", 0.4)),
                    float(r_weights.get("cds", 0.35)) * (1.0 - cds_evict),
                    float(r_weights.get("utr3", 1.0)),
                    float(r_weights.get("intron", 0.05 if compartment == "cytoplasmic" else 0.85)),
                    float(r_weights.get("utr3", 1.0)),
                ],
                dtype=np.float64,
            )
            pos_mult = rw_table[reg_codes]

            # Optional splice-junction proximity multiplier
            lm = fcfg.get("landmark_rules") or {}
            j_mult = float(lm.get("junction_multiplier", 1.0))
            j_win = int(lm.get("junction_window_nt", 80))
            if abs(j_mult - 1.0) > 1e-6 and rec.junctions_tx:
                for j_pos in rec.junctions_tx:
                    lo = max(0, j_pos - j_win)
                    hi = min(n, j_pos + j_win)
                    pos_mult[lo:hi] *= j_mult

            z = conc * bg_aff * pos_mult
            m_list = fcfg.get("motifs") or []
            m_defs = {
                str(m.get("name") or f"m{idx}"): m for idx, m in enumerate(m_list)
            }
            hits = scan_motifs_in_sequence(
                tid=tid,
                rna_seq=rec.rna_sequence,
                motif_defs=m_defs,
                structure_provider=structure_provider,
                seq_offset_in_tx=0,
                full_tx_encoded=seq_arr,
            )
            for h in hits:
                mcfg = m_defs[h["motif"]]
                ddg = float(mcfg.get("ddg", -5.0))
                affinity_boost = math.exp(-ddg) * h["structure_multiplier"]
                start_i = h["start"]
                if start_i < n:
                    z[start_i] += conc * pos_mult[start_i] * affinity_boost
            raw_weights_by_factor[fname] = z
            tx_factor_sites[fname] = hits

        # First-pass 1D statistical-mechanics occupancy per factor
        tx_occ: dict[str, np.ndarray] = {}
        for fname, fcfg in factors_cfg.items():
            w = int(fcfg.get("footprint_nt", 6))
            coop = fcfg.get("cooperativity") or {}
            c_win = int(coop.get("window_nt", 0))
            c_ddg = float(coop.get("interaction_ddg", 0.0))
            c_boltz = math.exp(-c_ddg) if c_win > w else 1.0
            _, cov = solve_1d_rbp_occupancy(
                raw_weights_by_factor[fname], w, c_win, c_boltz
            )
            tx_occ[fname] = cov

        # Second-pass coupled competition & heterotypic cooperativity when multiple factors exist
        if len(factors_cfg) > 1:
            updated_occ: dict[str, np.ndarray] = {}
            for fname, fcfg in factors_cfg.items():
                z_mod = raw_weights_by_factor[fname].copy()
                # Steric competition from other bound RBPs: scale by (1 - 0.85 * other_occ)
                for other_name, other_cov in tx_occ.items():
                    if other_name != fname:
                        z_mod *= np.clip(1.0 - 0.85 * other_cov, 0.05, 1.0)
                # Heterotypic cooperativity rules
                for hrule in hetero_rules:
                    fa, fb = str(hrule.get("factor_a")), str(hrule.get("factor_b"))
                    partner = fb if fa == fname else (fa if fb == fname else None)
                    if partner and partner in tx_occ:
                        h_win = int(hrule.get("window_nt", 80))
                        h_ddg = float(hrule.get("interaction_ddg", -1.0))
                        box = np.ones(2 * h_win + 1, dtype=np.float64)
                        neigh_occ = np.clip(
                            fftconvolve(tx_occ[partner], box, mode="same"), 0.0, 1.0
                        )
                        z_mod *= 1.0 + (math.exp(-h_ddg) - 1.0) * neigh_occ

                w = int(fcfg.get("footprint_nt", 6))
                coop = fcfg.get("cooperativity") or {}
                c_win = int(coop.get("window_nt", 0))
                c_ddg = float(coop.get("interaction_ddg", 0.0))
                c_boltz = math.exp(-c_ddg) if c_win > w else 1.0
                _, cov2 = solve_1d_rbp_occupancy(z_mod, w, c_win, c_boltz)
                updated_occ[fname] = cov2
            tx_occ = updated_occ

        if hook_fn is not None:
            tx_occ = hook_fn(rec, tx_occ, rng)

        occupancy_by_tx[tid] = tx_occ

        row_sum: dict[str, Any] = {
            "transcript_id": tid,
            "gene_id": rec.gene_id,
            "is_premrna": rec.is_premrna,
            "length": n,
            "tpm": tpm_map[tid],
        }
        for fname, cov in tx_occ.items():
            row_sum[f"integrated_occupancy_{fname}"] = float(cov.sum())
            row_sum[f"max_occupancy_{fname}"] = float(cov.max()) if len(cov) else 0.0
            for h in tx_factor_sites.get(fname, []):
                s_a, s_b = h["start"], min(n, h["end"])
                peak_theta = float(cov[s_a:s_b].max()) if s_b > s_a else 0.0
                g_pos = rec.tx_to_genomic(s_a)
                binding_site_rows.append(
                    {
                        "chrom": rec.chrom,
                        "genomic_start_0": g_pos,
                        "genomic_end_0": g_pos + 1,
                        "strand": rec.strand,
                        "transcript_id": tid,
                        "factor": fname,
                        "motif": h["motif"],
                        "tx_start": s_a,
                        "tx_end": s_b,
                        "sequence": h["sequence"],
                        "peak_occupancy": peak_theta,
                    }
                )
        summary_rows.append(row_sum)

        # Modality-specific track construction
        if modality == "eclip":
            # Primary IP factor is the first configured factor
            primary_factor = next(iter(factors_cfg))
            theta = tx_occ[primary_factor]
            uv_vec = uv_by_code[seq_arr]
            ip_xl = theta * uv_vec
            bg_xl = uv_vec * 0.2 + 0.05
            clip_profiles_by_tx[tid] = (ip_xl, bg_xl)

            # Accumulate expected crosslink signal in genomic coordinates (TPM * ip_xl)
            sig_idx = np.flatnonzero(ip_xl > 0.01)
            if len(sig_idx) > 0:
                g_coords = rec.tx_array_to_genomic(sig_idx)
                vals = tpm_map[tid] * ip_xl[sig_idx]
                cmap = genomic_xl[rec.strand].setdefault(rec.chrom, {})
                for gp, val in zip(g_coords, vals):
                    gp_i = int(gp)
                    cmap[gp_i] = cmap.get(gp_i, 0.0) + float(val)

        elif modality == "mutational_profiling":
            tx_edits: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            for ename, ecfg in editors_cfg.items():
                f_ref = str(ecfg["factor"])
                mtype = str(ecfg["mut_type"])  # AG or CT
                target_base = "A" if mtype == "AG" else "C"
                max_rate = float(ecfg.get("max_bound_rate", 0.32))
                bg_rate = float(ecfg.get("background_rate", 0.0025))

                theta = tx_occ[f_ref]
                kern = editor_kernels[ename]
                reach_drive = np.clip(fftconvolve(theta, kern, mode="same"), 0.0, None)
                ctx_w = _compute_editor_context_weights(
                    tid,
                    rec.rna_sequence,
                    seq_arr,
                    target_base,
                    ecfg.get("context_preference") or {},
                    structure_provider,
                )
                # Poisson-exponential saturation to [0, 1): p_edit = 1 - exp(-(bg + max_rate * reach) * ctx)
                hazard_treat = (bg_rate + max_rate * reach_drive) * ctx_w
                hazard_ctrl = bg_rate * ctx_w
                p_treat = -np.expm1(-hazard_treat)
                p_ctrl = -np.expm1(-hazard_ctrl)

                if mtype in tx_edits:
                    prev_t, prev_c = tx_edits[mtype]
                    p_treat = 1.0 - (1.0 - prev_t) * (1.0 - p_treat)
                    p_ctrl = 1.0 - (1.0 - prev_c) * (1.0 - p_ctrl)
                tx_edits[mtype] = (p_treat, p_ctrl)

                # Record significant true editing sites + check motif substrate blind spots
                ed_idx = np.flatnonzero(p_treat >= 0.02)
                if len(ed_idx) > 0:
                    g_coords = rec.tx_array_to_genomic(ed_idx)
                    for tp, gp in zip(ed_idx, g_coords):
                        editing_site_rows.append(
                            {
                                "chrom": rec.chrom,
                                "pos_1": int(gp) + 1,
                                "strand": rec.strand,
                                "transcript_id": tid,
                                "tx_pos_0": int(tp),
                                "editor": ename,
                                "mut_type": mtype,
                                "true_treated_rate": float(p_treat[tp]),
                                "true_control_rate": float(p_ctrl[tp]),
                            }
                        )
            edit_profiles_by_tx[tid] = tx_edits

    summary_df = pd.DataFrame(summary_rows)
    sites_df = pd.DataFrame(binding_site_rows)
    write_table(summary_df, gt_dir / "transcript_rbp_summary.tsv.gz")
    if not sites_df.empty:
        write_table(sites_df, gt_dir / "binding_sites.tsv.gz")

    if modality == "eclip":
        formatted_xl: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {"+": {}, "-": {}}
        for st in ("+", "-"):
            for chrom, pos_dict in genomic_xl[st].items():
                if pos_dict:
                    ks = np.array(sorted(pos_dict.keys()), dtype=np.int64)
                    vs = np.array([pos_dict[k] for k in ks], dtype=np.float64)
                    formatted_xl[st][chrom] = (ks, vs)
        write_stranded_signal_tracks(
            gt_dir / "crosslinks" / "true_crosslink_density",
            bundle.chrom_sizes,
            formatted_xl,
            emit_bedgraph=True,
        )

    if modality == "mutational_profiling":
        if editing_site_rows:
            write_table(pd.DataFrame(editing_site_rows), gt_dir / "editing_sites.tsv.gz")
        # Always write ground_truth/snps.txt in exact SnakeVerse REF:ALT:CHR:POS format
        snps_txt = "\n".join(v.snp_tag() for v in bundle.variants)
        (gt_dir / "snps.txt").write_text(
            (snps_txt + "\n") if snps_txt else "", encoding="utf-8"
        )

    diag_cfg = (config.get("modules") or {}).get("diagnostics") or {}
    if bool(diag_cfg.get("enabled", True)) and bool(diag_cfg.get("plots", True)) and not summary_df.empty:
        _make_rbp_plots(out_dir, summary_df, sites_df)

    return {
        "summary_df": summary_df,
        "occupancy_by_tx": occupancy_by_tx,
        "clip_profiles_by_tx": clip_profiles_by_tx,
        "edit_profiles_by_tx": edit_profiles_by_tx,
    }

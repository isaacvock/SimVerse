from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import tempfile
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from simverse.counterfactuals import compute_stability_counterfactuals
from simverse.grammar import (
    CODON_FEATURES,
    compute_codon_features,
    frozen_spline_length_correction,
    load_custom_hook,
    min_distance_to_junctions,
    position_weight,
    saturate,
    scan_motifs_in_sequence,
)
from simverse.io_utils import write_table
from simverse.structure import StructureProvider
from simverse.transcriptome import TranscriptomeBundle, encode_rna

JUNCTION_FEATURE = "log_cds_junction_density"
OLS_FEATURES = CODON_FEATURES + [JUNCTION_FEATURE]


def _metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, Any]:
    corr = (
        float(np.corrcoef(actual, predicted)[0, 1])
        if len(actual) > 1 and np.std(predicted) > 0 and np.std(actual) > 0
        else None
    )
    return {
        "n": int(len(actual)),
        "r2": float(r2_score(actual, predicted)) if len(actual) > 1 else None,
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "pearson": corr,
    }


def _fit_ols_baseline(
    features_df: pd.DataFrame, targets_path: Path, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    targets = pd.read_csv(targets_path, usecols=["transcript_id", "log_kdeg"])
    observed = features_df[["transcript_id"]].merge(
        targets, how="left", on="transcript_id"
    )
    measured = observed["log_kdeg"].notna().to_numpy()
    x = features_df[OLS_FEATURES].to_numpy(dtype=np.float64)
    y = observed.loc[measured, "log_kdeg"].to_numpy(dtype=np.float64)
    if len(y) < 10:
        raise ValueError(
            f"At least 10 matching measured transcripts required for baseline OLS CV; found {len(y)}"
        )

    n_splits = min(5, len(y))
    train_x = x[measured]
    oof = np.empty(len(y), dtype=np.float64)
    fold_ids = np.empty(len(y), dtype=np.int32)
    fold_metrics: list[dict[str, Any]] = []
    for fold, (tr, te) in enumerate(
        KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(train_x), 1
    ):
        pipe = make_pipeline(StandardScaler(), LinearRegression())
        pipe.fit(train_x[tr], y[tr])
        oof[te] = pipe.predict(train_x[te])
        fold_ids[te] = fold
        fold_metrics.append({"fold": fold, **_metrics(y[te], oof[te])})

    pipe = make_pipeline(StandardScaler(), LinearRegression())
    pipe.fit(train_x, y)
    scaler, model = pipe.steps[0][1], pipe.steps[1][1]
    std_x = scaler.transform(x)
    baseline = pipe.predict(x)

    base_df = pd.DataFrame(
        {
            "transcript_id": features_df["transcript_id"],
            "baseline_intercept": float(model.intercept_),
            "codon_contribution": std_x[:, :-1] @ model.coef_[:-1],
            "m6a_or_junction_contribution": std_x[:, -1] * model.coef_[-1],
            "nmd_contribution": 0.0,
            "baseline": baseline,
            "is_measured": measured,
            "measured_log_kdeg": observed["log_kdeg"],
        }
    )
    coef_df = pd.DataFrame(
        {
            "feature": OLS_FEATURES,
            "training_mean": scaler.mean_,
            "training_scale": scaler.scale_,
            "standardized_coefficient": model.coef_,
            "raw_feature_coefficient": model.coef_ / scaler.scale_,
        }
    )
    cv_df = pd.DataFrame(
        {
            "transcript_id": features_df.loc[measured, "transcript_id"],
            "log_kdeg": y,
            "oof_prediction": oof,
            "fold": fold_ids,
        }
    )
    fit_meta = {
        "mode": "fitted_ols",
        "fitted": True,
        "training_n": int(len(y)),
        "out_of_fold": _metrics(y, oof),
        "training": _metrics(y, baseline[measured]),
        "folds": fold_metrics,
    }
    return base_df, coef_df, cv_df, fit_meta


def _safe_zscore(values: np.ndarray) -> np.ndarray:
    if len(values) == 0:
        return values.copy()
    sd = float(values.std(ddof=0))
    if sd <= 1e-12:
        return np.zeros(len(values), dtype=np.float64)
    return (values - float(values.mean())) / sd


def _compute_mechanistic_baseline(
    bundle: TranscriptomeBundle,
    features_df: pd.DataFrame,
    mech_cfg: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """First-principles EJC-unoccluded DRACH m6A density + empirical human CSC + NMD."""
    drach_pat = str(mech_cfg.get("drach_pattern", "[AGU][AG]AC[ACU]")).upper().replace("T", "U")
    drach_re = re.compile(f"(?=({drach_pat}))")
    ejc_excl = int(mech_cfg.get("ejc_exclusion_nt", 100))
    pseudo_kb = float(mech_cfg.get("density_pseudolength_kb", 0.50))
    std_comps = bool(mech_cfg.get("standardize_components", True))
    m6a_sd_w = float(mech_cfg.get("m6a_sd_weight", 0.52))
    codon_sd_w = float(
        mech_cfg.get("codon_sd_weight", mech_cfg.get("codon_optimality_weight", 0.32))
    )
    legacy_drach_scale = float(mech_cfg.get("drach_per_site_effect", 0.04))

    sc_cfg = mech_cfg.get("stop_codon_preference") or {}
    sc_enabled = bool(sc_cfg.get("enabled", False)) if isinstance(sc_cfg, dict) else False
    sc_decay = float(sc_cfg.get("decay_length_nt", 400.0)) if isinstance(sc_cfg, dict) else 400.0
    sc_max_mult = float(sc_cfg.get("max_multiplier", 2.5)) if isinstance(sc_cfg, dict) else 2.5

    sat_cfg = mech_cfg.get("m6a_saturation") or {}
    sat_enabled = bool(sat_cfg.get("enabled", False)) if isinstance(sat_cfg, dict) else False
    sat_mode = str(sat_cfg.get("mode", "count_blend")).lower() if isinstance(sat_cfg, dict) else "count_blend"
    half_sat = float(sat_cfg.get("half_sat", 25.0)) if isinstance(sat_cfg, dict) else 25.0
    blend_w = float(sat_cfg.get("blend_weight", 0.30)) if isinstance(sat_cfg, dict) else 0.30

    nmd_dist = int(mech_cfg.get("nmd_ejc_downstream_nt", 55))
    nmd_boost = float(mech_cfg.get("nmd_log_kdeg_boost", 1.10))

    n_tx = len(features_df)
    codon_csc = features_df["mean_codon_optimality"].to_numpy(dtype=np.float64)
    nmd_contrib = np.zeros(n_tx, dtype=np.float64)
    active_m6a_counts = np.zeros(n_tx, dtype=np.int32)
    occluded_m6a_counts = np.zeros(n_tx, dtype=np.int32)
    weighted_m6a_sites = np.zeros(n_tx, dtype=np.float64)
    drach_density = np.zeros(n_tx, dtype=np.float64)

    for idx, tid in enumerate(features_df["transcript_id"]):
        rec = bundle.transcripts[tid]
        active_cnt = 0
        occl_cnt = 0
        w_sum = 0.0
        for hit in drach_re.finditer(rec.rna_sequence):
            a_pos = hit.start() + 2  # central methylated A in DRACH
            if rec.is_coding and a_pos < rec.cds_start:
                continue
            if min_distance_to_junctions(a_pos, rec.junctions_tx) < ejc_excl:
                occl_cnt += 1
            else:
                active_cnt += 1
                if sc_enabled:
                    d_stop = abs(a_pos - rec.utr3_start)
                    w_sum += 1.0 + (sc_max_mult - 1.0) * math.exp(-d_stop / sc_decay)
                else:
                    w_sum += 1.0

        active_m6a_counts[idx] = active_cnt
        occluded_m6a_counts[idx] = occl_cnt
        weighted_m6a_sites[idx] = w_sum
        eff_len_kb = ((rec.cds_length + rec.utr3_length) / 1000.0) + max(pseudo_kb, 1e-3)
        drach_density[idx] = w_sum / eff_len_kb

        # Nonsense-mediated decay (NMD): stop codon > nmd_dist upstream of the 3'-most exon-exon junction
        if rec.is_coding and rec.junctions_tx:
            last_junc = max(rec.junctions_tx)
            if (last_junc - rec.utr3_start) > nmd_dist:
                nmd_contrib[idx] = nmd_boost

    # Optional saturation response on m6A burden
    if not sat_enabled:
        m6a_signal = drach_density.copy()
    elif sat_mode == "density_cap":
        m6a_signal = -half_sat * np.expm1(-drach_density / half_sat)
    else:
        # count_blend: combine EJC-unoccluded DRACH density with saturating total site count
        sat_cnt = -np.expm1(-weighted_m6a_sites / half_sat)
        m6a_signal = (1.0 - blend_w) * _safe_zscore(drach_density) + blend_w * _safe_zscore(sat_cnt)

    if std_comps:
        # Optimal codons (positive CSC) stabilize mRNA -> negative contribution to log_kdeg
        codon_contrib = -codon_sd_w * _safe_zscore(codon_csc)
        m6a_contrib = m6a_sd_w * _safe_zscore(m6a_signal)
        intercept = 0.0
    else:
        codon_contrib = -codon_sd_w * codon_csc
        m6a_contrib = legacy_drach_scale * m6a_signal
        raw_cm = codon_contrib + m6a_contrib
        intercept = -float(raw_cm.mean()) if len(raw_cm) else 0.0

    baseline = intercept + codon_contrib + m6a_contrib + nmd_contrib

    base_df = pd.DataFrame(
        {
            "transcript_id": features_df["transcript_id"],
            "baseline_intercept": intercept,
            "codon_contribution": codon_contrib,
            "m6a_or_junction_contribution": m6a_contrib,
            "nmd_contribution": nmd_contrib,
            "active_drach_count": active_m6a_counts,
            "weighted_active_drach": weighted_m6a_sites,
            "unoccluded_drach_density_per_kb": drach_density,
            "ejc_occluded_drach_count": occluded_m6a_counts,
            "baseline": baseline,
            "is_measured": True,
            "measured_log_kdeg": np.nan,
        }
    )
    meta = {
        "mode": "mechanistic_m6a_codon",
        "fitted": False,
        "ejc_exclusion_nt": ejc_excl,
        "density_pseudolength_kb": pseudo_kb,
        "standardize_components": std_comps,
        "m6a_sd_weight": m6a_sd_w,
        "codon_sd_weight": codon_sd_w,
        "stop_codon_preference": {
            "enabled": sc_enabled,
            "decay_length_nt": sc_decay,
            "max_multiplier": sc_max_mult,
        },
        "m6a_saturation": {
            "enabled": sat_enabled,
            "mode": sat_mode,
            "half_sat": half_sat,
            "blend_weight": blend_w,
        },
        "nmd_triggered_transcripts": int((nmd_contrib > 0).sum()),
    }
    return base_df, meta


def _make_stability_plots(
    out_dir: Path,
    features_df: pd.DataFrame,
    components_df: pd.DataFrame,
    phys_cfg: dict[str, Any],
    latent_sd: float,
    measured_kdeg_path: Path | None = None,
) -> None:
    """Render 4-panel stability diagnostics across all simulated coding genes."""
    os.environ.setdefault(
        "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib-simverse")
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker

    plot_dir = out_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    med_hl = float(phys_cfg.get("median_half_life_hr", 3.5))
    nat_sd = float(phys_cfg.get("log_kdeg_sd_natural", 0.55))
    min_kdeg = float(phys_cfg.get("min_kdeg", 0.015))
    max_kdeg = float(phys_cfg.get("max_kdeg", 4.00))
    base_kdeg = math.log(2.0) / med_hl

    sim_y = components_df["simulated_log_kdeg"].to_numpy(dtype=np.float64)
    raw_kdeg = base_kdeg * np.exp(sim_y * nat_sd)
    clipped_kdeg = np.clip(raw_kdeg, min_kdeg, max_kdeg)
    half_lives = np.log(2.0) / np.clip(clipped_kdeg, 1e-6, None)
    pct_clipped = float(((raw_kdeg <= min_kdeg) | (raw_kdeg >= max_kdeg)).mean() * 100.0)
    n_genes = len(sim_y)

    # Optional empirical reference overlay if a valid measured_kdeg_table is configured
    emp_df: pd.DataFrame | None = None
    emp_vals: np.ndarray | None = None
    emp_r: float | None = None
    if measured_kdeg_path is not None and measured_kdeg_path.is_file():
        try:
            raw_emp = pd.read_csv(measured_kdeg_path, usecols=["transcript_id", "log_kdeg"]).dropna()
            merged_emp = components_df[["transcript_id", "simulated_log_kdeg"]].merge(
                features_df[["transcript_id", "utr3_length"]], on="transcript_id", how="inner"
            ).merge(raw_emp, on="transcript_id", how="inner")
            if len(merged_emp) >= 10:
                emp_df = merged_emp
                emp_vals = merged_emp["log_kdeg"].to_numpy(dtype=np.float64)
                if np.std(emp_vals) > 0 and np.std(merged_emp["simulated_log_kdeg"]) > 0:
                    emp_r = float(
                        np.corrcoef(merged_emp["simulated_log_kdeg"].to_numpy(), emp_vals)[0, 1]
                    )
        except Exception:
            emp_df = None

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.8))

    # Panel (0, 0): Unclipped latent log_kdeg distribution across all genes
    ax00 = axes[0, 0]
    pooled_y = np.concatenate([sim_y, emp_vals]) if emp_vals is not None else sim_y
    y_lo, y_hi = float(np.min(pooled_y)), float(np.max(pooled_y))
    if y_lo == y_hi:
        y_lo, y_hi = y_lo - 1.0, y_hi + 1.0
    y_bins = np.linspace(y_lo, y_hi, 55)
    sim_label = f"Simulated (n={n_genes:,}, SD={np.std(sim_y):.2f})"
    if emp_r is not None:
        sim_label = f"Simulated (n={n_genes:,}, r={emp_r:.2f})"
    ax00.hist(sim_y, bins=y_bins, density=True, color="#2b5c8f", alpha=0.72, label=sim_label)
    if emp_vals is not None:
        ax00.hist(
            emp_vals,
            bins=y_bins,
            density=True,
            histtype="step",
            color="#d95f02",
            lw=2.0,
            label=f"Empirical ref (n={len(emp_vals):,})",
        )
    ax00.set(
        xlabel="Simulated log_kdeg (standardized, unclipped)",
        ylabel="Density",
        title="Latent log_kdeg distribution (all coding genes)",
    )
    ax00.legend(fontsize=8.5, loc="upper right")

    # Panel (0, 1): Log-scale physical mRNA half-lives across all coding genes
    ax01 = axes[0, 1]
    hl_lo = min(0.20, float(np.min(half_lives)) * 0.90)
    hl_hi = max(48.0, float(np.max(half_lives)) * 1.08)
    hl_bins = np.geomspace(max(hl_lo, 1e-3), hl_hi, 55)
    ax01.hist(
        half_lives,
        bins=hl_bins,
        color="#3b8c66",
        alpha=0.78,
        label=f"Simulated (median={np.median(half_lives):.2f}h)",
    )
    if emp_vals is not None:
        emp_hl = np.log(2.0) / np.clip(base_kdeg * np.exp(emp_vals * nat_sd), min_kdeg, max_kdeg)
        emp_cnt, _ = np.histogram(emp_hl, bins=hl_bins)
        ax01.stairs(
            emp_cnt * (n_genes / max(len(emp_hl), 1)),
            hl_bins,
            color="#d95f02",
            lw=2.0,
            label="Implied empirical ref",
        )
    ax01.set_xscale("log")
    ticks = [t for t in (0.125, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64) if hl_lo <= t <= hl_hi]
    if ticks:
        ax01.set_xticks(ticks)
    ax01.xaxis.set_major_formatter(mticker.ScalarFormatter())
    ax01.set(
        xlabel="Physical mRNA half-life (hr, log scale)",
        ylabel="Transcripts",
        title=f"Physical mRNA half-lives (all coding genes; clipped: {pct_clipped:.2f}%)",
    )
    ax01.legend(fontsize=8.5, loc="upper right")

    # Panel (1, 0): Additive component SD breakdown
    ax10 = axes[1, 0]
    comp_specs: list[tuple[str, np.ndarray]] = []
    if "codon_contribution" in components_df:
        comp_specs.append(("Codon", components_df["codon_contribution"].to_numpy(dtype=np.float64)))
    if "m6a_or_junction_contribution" in components_df:
        comp_specs.append(("m6A / Junc", components_df["m6a_or_junction_contribution"].to_numpy(dtype=np.float64)))
    if "raw_utr_effect" in components_df:
        comp_specs.append(("Raw UTR", components_df["raw_utr_effect"].to_numpy(dtype=np.float64)))
    if "adjusted_utr_effect" in components_df:
        adj_arr = components_df["adjusted_utr_effect"].to_numpy(dtype=np.float64)
        comp_specs.append(("Adj UTR", adj_arr - float(np.mean(adj_arr))))
    if "standard_normal_noise" in components_df:
        comp_specs.append(("Noise", latent_sd * components_df["standard_normal_noise"].to_numpy(dtype=np.float64)))
    comp_specs.append(("Total log_kdeg", sim_y))

    box_vals = [arr for _, arr in comp_specs]
    box_labels = [f"{lbl}\n(SD={ np.std(arr):.2f})" for lbl, arr in comp_specs]
    bp = ax10.boxplot(box_vals, tick_labels=box_labels, showfliers=False, patch_artist=True)
    for patch in bp["boxes"]:
        patch.set_facecolor("#dce6f2")
        patch.set_edgecolor("#2b5c8f")
    ax10.axhline(0.0, color="gray", ls="--", lw=0.9, alpha=0.7)
    ax10.set(
        ylabel="Contribution (standardized log_kdeg units)",
        title="Latent component contributions (outliers omitted)",
    )
    ax10.tick_params(axis="x", labelsize=8.5)

    # Panel (1, 1): 3' UTR length dependence (UTR motifs + total simulated log_kdeg + empirical)
    ax11 = axes[1, 1]
    lengths = features_df["utr3_length"].to_numpy(dtype=np.float64)
    if len(lengths) >= 10 and np.ptp(lengths) > 0:
        order = np.argsort(lengths, kind="stable")
        bins = [b for b in np.array_split(order, min(20, len(order))) if len(b)]
        x_m = [lengths[b].mean() for b in bins]
        adj_arr = components_df["adjusted_utr_effect"].to_numpy(dtype=np.float64)
        adj_centered = adj_arr - float(np.mean(adj_arr))
        ax11.plot(
            x_m,
            [components_df["raw_utr_effect"].to_numpy(dtype=np.float64)[b].mean() for b in bins],
            "o--",
            color="#6c8ebf",
            ms=4,
            alpha=0.85,
            label="Raw UTR motif effect",
        )
        ax11.plot(
            x_m,
            [adj_centered[b].mean() for b in bins],
            "s-",
            color="#2ca02c",
            ms=4,
            alpha=0.85,
            label="Length-adjusted UTR (centered)",
        )
        ax11.plot(
            x_m,
            [sim_y[b].mean() for b in bins],
            "^-",
            color="#1f4e78",
            lw=2.0,
            ms=4.5,
            label="Total simulated log_kdeg",
        )
        if emp_df is not None and np.ptp(emp_df["utr3_length"].to_numpy()) > 0:
            el = emp_df["utr3_length"].to_numpy(dtype=np.float64)
            ey = emp_df["log_kdeg"].to_numpy(dtype=np.float64)
            e_ord = np.argsort(el, kind="stable")
            e_bins = [b for b in np.array_split(e_ord, min(20, len(e_ord))) if len(b)]
            ax11.plot(
                [el[b].mean() for b in e_bins],
                [ey[b].mean() for b in e_bins],
                "d--",
                color="#d95f02",
                lw=1.7,
                ms=4,
                label="Empirical ref log_kdeg",
            )
        ax11.set_xscale("symlog", linthresh=100)
        ax11.legend(fontsize=8.0, loc="best")
    ax11.axhline(0.0, color="gray", ls=":", lw=0.8, alpha=0.7)
    ax11.set(
        xlabel="3' UTR length (nt, equal-count bins)",
        ylabel="Mean effect / log_kdeg",
        title="3' UTR length dependence (all coding genes)",
    )

    fig.tight_layout()
    fig.savefig(plot_dir / "stability_diagnostics.png", dpi=150)
    plt.close(fig)


def simulate_stability_and_kinetics(
    bundle: TranscriptomeBundle,
    abundance_df: pd.DataFrame,
    config: dict[str, Any],
    samples: list[dict[str, str]],
    structure_provider: StructureProvider,
    out_dir: Path,
) -> dict[str, Any]:
    """Evaluate sequence-to-stability grammar and solve steady-state k_syn, k_proc, and f_new."""
    reg = config.get("regulatory_config") or {}
    seed = int(config.get("seed", 42))
    root = Path((config.get("_simflow") or {}).get("project_root", ".")).resolve()
    rng = np.random.default_rng(seed)

    domain = str(reg.get("domain", "stability"))
    gt_dir = out_dir / "ground_truth"
    gt_dir.mkdir(parents=True, exist_ok=True)

    # Extract coding mature transcripts for sequence-to-stability modeling
    coding_ids = sorted(bundle.coding_mature_ids())
    base_cfg = reg.get("baseline") or {}
    codon_pseudo = float(base_cfg.get("codon_pseudocount", 0.5))
    junc_pseudo = float(base_cfg.get("junction_pseudocount", 1.0))

    motifs_block = reg.get("motifs") or {}
    multiplier = float(motifs_block.get("global_multiplier", 1.0))
    motif_defs: dict[str, dict[str, Any]] = motifs_block.get("definitions") or {}

    pos_cfg = reg.get("position_rule") or {}
    pos_enabled = bool(pos_cfg.get("enabled", True))
    pos_landmark = str(pos_cfg.get("landmark", "utr3_3prime"))
    pos_floor = float(pos_cfg.get("floor", 0.10))
    pos_decay = float(pos_cfg.get("decay_length_nt", 500.0))

    coop_rules: list[dict[str, Any]] = reg.get("cooperativity") or []
    sat_cap = reg.get("saturation_cap")
    sat_cap_val = float(sat_cap) if sat_cap is not None else None

    lnorm_cfg = reg.get("length_normalization") or {}
    lnorm_mode = str(lnorm_cfg.get("mode", "utr"))
    lnorm_knots = int(lnorm_cfg.get("knots", 6))
    center_pop = str(lnorm_cfg.get("centering_population", "all"))

    noise_cfg = reg.get("noise") or {}
    latent_sd = float(noise_cfg.get("latent_sd", 0.65))
    out_scale = str(noise_cfg.get("output_scale", "zscore"))

    feature_rows: list[dict[str, Any]] = []
    comp_rows: list[dict[str, Any]] = []
    site_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []

    if domain == "stability" and coding_ids:
        for tid in coding_ids:
            rec = bundle.transcripts[tid]
            c_feats, c_qual = compute_codon_features(rec.cds_in_frame, codon_pseudo)
            c_feats[JUNCTION_FEATURE] = math.log(
                (rec.cds_junction_count + junc_pseudo) / max(rec.cds_length / 1000.0, 1e-3)
            )
            feature_rows.append(
                {
                    "transcript_id": tid,
                    "gene_id": rec.gene_id,
                    "chrom": rec.chrom,
                    "strand": rec.strand,
                    "transcript_length": rec.length,
                    "cds_length": rec.cds_length,
                    "utr3_length": rec.utr3_length,
                    "cds_junction_count": rec.cds_junction_count,
                    **c_qual,
                    **c_feats,
                }
            )

            tx_enc = encode_rna(rec.rna_sequence)
            utr3_defs = {
                k: v for k, v in motif_defs.items() if str(v.get("region", "utr3")) == "utr3"
            }
            sites = scan_motifs_in_sequence(
                tid=tid,
                rna_seq=rec.utr3,
                motif_defs=utr3_defs,
                structure_provider=structure_provider,
                seq_offset_in_tx=rec.utr3_start,
                full_tx_encoded=tx_enc,
            )

            totals: dict[str, Any] = {f"count_{m}": 0 for m in motif_defs}
            totals.update({f"effect_{m}": 0.0 for m in motif_defs})
            site_sum = 0.0
            for s in sites:
                mname = s["motif"]
                dist_val = (
                    s["start"]
                    if pos_landmark == "stop_codon"
                    else s["distance_to_region_3end"]
                )
                p_w = (
                    float(position_weight(dist_val, pos_floor, pos_decay))
                    if pos_enabled
                    else 1.0
                )
                raw_eff = float(motif_defs[mname].get("effect", 0.0)) * multiplier * s["structure_multiplier"]
                applied_eff = raw_eff * p_w
                s["position_weight"] = p_w
                s["additive_effect"] = raw_eff
                s["applied_effect"] = applied_eff
                totals[f"count_{mname}"] += 1
                totals[f"effect_{mname}"] += applied_eff
                site_sum += applied_eff
                site_rows.append({"transcript_id": tid, **s})

            pair_sum = 0.0
            pair_count = 0
            for rule in coop_rules:
                ma = str(rule.get("motif_a", ""))
                mb = str(rule.get("motif_b", ""))
                max_sep = int(rule.get("max_separation_nt", 200))
                bonus_base = float(rule.get("bonus", 0.0)) * multiplier
                sites_a = [s for s in sites if s["motif"] == ma]
                sites_b = [s for s in sites if s["motif"] == mb]
                if ma == mb:
                    for i_idx, sa in enumerate(sites_a):
                        for sb in sites_a[i_idx + 1 :]:
                            sep = sb["start"] - sa["start"]
                            if sep >= max_sep:
                                break
                            if sb["start"] < sa["end"]:
                                continue
                            pw = math.sqrt(sa["position_weight"] * sb["position_weight"])
                            b_val = bonus_base * pw
                            pair_sum += b_val
                            pair_count += 1
                            pair_rows.append(
                                {
                                    "transcript_id": tid,
                                    "motif_a": ma,
                                    "motif_b": mb,
                                    "first_start": sa["start"],
                                    "second_start": sb["start"],
                                    "separation_nt": sep,
                                    "pair_bonus": b_val,
                                }
                            )
                else:
                    for sa in sites_a:
                        for sb in sites_b:
                            if sb["end"] <= sa["start"] or sa["end"] <= sb["start"]:
                                sep = abs(sb["start"] - sa["start"])
                                if sep < max_sep:
                                    pw = math.sqrt(sa["position_weight"] * sb["position_weight"])
                                    b_val = bonus_base * pw
                                    pair_sum += b_val
                                    pair_count += 1
                                    pair_rows.append(
                                        {
                                            "transcript_id": tid,
                                            "motif_a": ma,
                                            "motif_b": mb,
                                            "first_start": min(sa["start"], sb["start"]),
                                            "second_start": max(sa["start"], sb["start"]),
                                            "separation_nt": sep,
                                            "pair_bonus": b_val,
                                        }
                                    )

            totals["site_effect_sum"] = site_sum
            totals["cooperativity_pair_count"] = pair_count
            totals["cooperativity_bonus_sum"] = pair_sum
            totals["unsat_utr_effect"] = site_sum + pair_sum
            comp_rows.append({"transcript_id": tid, **totals})

        features_df = pd.DataFrame(feature_rows)
        comp_df = pd.DataFrame(comp_rows)

        bmode = str(base_cfg.get("mode", "mechanistic_m6a_codon"))
        if bmode == "fitted_ols":
            tpath = Path(str((config.get("reference") or {}).get("measured_kdeg_table")))
            if not tpath.is_absolute():
                tpath = (root / tpath).resolve()
            base_df, coef_df, cv_df, fit_meta = _fit_ols_baseline(features_df, tpath, seed)
            write_table(coef_df, gt_dir / "baseline_coefficients.csv")
            write_table(cv_df, gt_dir / "cross_validation.csv")
        elif bmode == "mechanistic_m6a_codon":
            base_df, fit_meta = _compute_mechanistic_baseline(
                bundle, features_df, base_cfg.get("mechanistic_params") or {}
            )
        else:
            base_df = pd.DataFrame(
                {
                    "transcript_id": features_df["transcript_id"],
                    "baseline_intercept": 0.0,
                    "codon_contribution": 0.0,
                    "m6a_or_junction_contribution": 0.0,
                    "nmd_contribution": 0.0,
                    "baseline": 0.0,
                    "is_measured": True,
                    "measured_log_kdeg": np.nan,
                }
            )
            fit_meta = {"mode": "none", "fitted": False}

        comp_df = base_df.merge(comp_df, on="transcript_id", validate="one_to_one", sort=False)
        raw_utr = comp_df["unsat_utr_effect"].to_numpy(dtype=np.float64)
        sat_utr = saturate(raw_utr, sat_cap_val)
        comp_df["raw_utr_effect"] = raw_utr
        comp_df["utr_effect"] = sat_utr

        lengths = features_df["utr3_length"].to_numpy(dtype=np.float64)
        c_mask = (
            np.ones(len(features_df), dtype=bool)
            if center_pop == "all"
            else comp_df["is_measured"].to_numpy(dtype=bool)
        )
        trend_input = (
            comp_df["baseline"].to_numpy(dtype=np.float64) + sat_utr
            if lnorm_mode == "target"
            else sat_utr
        )
        l_corr, l_meta = frozen_spline_length_correction(
            lengths, trend_input, c_mask, mode=lnorm_mode, n_knots=lnorm_knots
        )
        adj_utr = sat_utr - l_corr
        comp_df["length_correction"] = l_corr
        comp_df["adjusted_utr_effect"] = adj_utr

        std_noise = rng.standard_normal(len(features_df))
        comp_df["standard_normal_noise"] = std_noise
        noise_vec = latent_sd * std_noise

        utr_center = float(adj_utr[c_mask].mean()) if out_scale == "center" and np.any(c_mask) else 0.0
        pre_z = comp_df["baseline"].to_numpy(dtype=np.float64) + adj_utr - utr_center + noise_vec
        z_mean = float(pre_z.mean()) if out_scale == "zscore" else 0.0
        z_sd = float(pre_z.std(ddof=0)) if out_scale == "zscore" and pre_z.std(ddof=0) > 0 else 1.0
        sim_log_kdeg = (pre_z - z_mean) / z_sd
        comp_df["utr_center"] = utr_center
        comp_df["zscore_mean"] = z_mean
        comp_df["zscore_sd"] = z_sd
        comp_df["simulated_log_kdeg"] = sim_log_kdeg

        # Optional custom hook escape hatch
        hook_fn, hook_meta = load_custom_hook(reg.get("custom_hook"), root)
        if hook_fn is not None:
            comp_df["simulated_log_kdeg"] = hook_fn(bundle, features_df, comp_df, rng)
    else:
        # Domain == 'none' or no coding transcripts: neutral log_kdeg = 0
        features_df = pd.DataFrame(columns=["transcript_id", "utr3_length"])
        comp_df = pd.DataFrame(
            {
                "transcript_id": sorted(bundle.mature_ids()),
                "simulated_log_kdeg": 0.0,
                "raw_utr_effect": 0.0,
                "adjusted_utr_effect": 0.0,
            }
        )
        fit_meta = {"mode": "none", "fitted": False}
        l_meta = {"mode": "none", "applied": False}
        hook_meta = None

    # Physical rate mapping (k_deg in hr^-1) & steady-state k_syn, k_proc reconciliation
    phys_cfg = reg.get("physical_rate_mapping") or {}
    med_hl = float(phys_cfg.get("median_half_life_hr", 3.5))
    nat_sd = float(phys_cfg.get("log_kdeg_sd_natural", 0.55))
    min_kdeg = float(phys_cfg.get("min_kdeg", 0.015))
    max_kdeg = float(phys_cfg.get("max_kdeg", 4.00))

    log_kdeg_lookup = dict(zip(comp_df["transcript_id"], comp_df["simulated_log_kdeg"]))
    base_kdeg = math.log(2.0) / med_hl

    kin_df = abundance_df.copy()
    kin_df["simulated_log_kdeg"] = [
        float(log_kdeg_lookup.get(tid, 0.0)) if not is_pre else np.nan
        for tid, is_pre in zip(kin_df["transcript_id"], kin_df["is_premrna"])
    ]
    kin_df["kdeg_hr"] = np.where(
        kin_df["is_premrna"],
        np.nan,
        np.clip(
            base_kdeg * np.exp(kin_df["simulated_log_kdeg"].fillna(0.0).to_numpy() * nat_sd),
            min_kdeg,
            max_kdeg,
        ),
    )
    # Mature steady state: k_syn_i = M_i * k_deg_i
    kin_df["ksyn_tpm_hr"] = np.where(
        kin_df["is_premrna"], 0.0, kin_df["tpm"] * kin_df["kdeg_hr"]
    )

    # Pre-mRNA steady state at gene level: k_proc_g = (sum_{j in g} M_{g,j} * k_deg_{g,j}) / P_g
    gene_ksyn = (
        kin_df.loc[~kin_df["is_premrna"]]
        .groupby("gene_id")["ksyn_tpm_hr"]
        .sum()
        .to_dict()
    )
    pre_tpm_by_gene = (
        kin_df.loc[kin_df["is_premrna"]]
        .set_index("gene_id")["tpm"]
        .to_dict()
    )
    gene_kproc: dict[str, float] = {}
    for gid, ksyn_sum in gene_ksyn.items():
        p_g = pre_tpm_by_gene.get(gid, 0.0)
        gene_kproc[gid] = (ksyn_sum / p_g) if p_g > 0.0 else np.nan

    kin_df["gene_ksyn_tpm_hr"] = [gene_ksyn.get(g, 0.0) for g in kin_df["gene_id"]]
    kin_df["kproc_hr"] = [gene_kproc.get(g, np.nan) for g in kin_df["gene_id"]]

    # Compute fraction-new (fn) columns for each unique positive label_time_hr in NR-seq samples
    kin_mod = (config.get("modules") or {}).get("kinetics") or {}
    k_model = str(kin_mod.get("kinetic_model", "simple"))
    min_kproc = float(kin_mod.get("min_kproc", 0.25))

    unique_tls = sorted(
        {
            float(r.get("label_time_hr", 0.0))
            for r in samples
            if float(r.get("label_time_hr", 0.0)) > 0.0
        }
    )
    for tl in unique_tls:
        col_name = f"fn_tl_{tl:g}h"
        fn_vals = np.zeros(len(kin_df), dtype=np.float64)
        for i_row, row in kin_df.iterrows():
            if k_model == "simple":
                if row["is_premrna"]:
                    fn_vals[i_row] = 1.0
                else:
                    fn_vals[i_row] = 1.0 - math.exp(-float(row["kdeg_hr"]) * tl)
            else:
                # Exact 2-step Bateman precursor-product ODE: 0 -> P -(kp)-> M -(kd)-> 0
                kp_raw = row["kproc_hr"]
                kp = max(float(kp_raw) if np.isfinite(kp_raw) else 6.0, min_kproc)
                if row["is_premrna"]:
                    fn_vals[i_row] = 1.0 - math.exp(-kp * tl)
                else:
                    kd = float(row["kdeg_hr"])
                    if abs(kp - kd) < 1e-6:
                        fn_vals[i_row] = 1.0 - (1.0 + kd * tl) * math.exp(-kd * tl)
                    else:
                        fn_vals[i_row] = 1.0 - (
                            kp * math.exp(-kd * tl) - kd * math.exp(-kp * tl)
                        ) / (kp - kd)
        kin_df[col_name] = np.clip(fn_vals, 0.0, 1.0)

    # Write ground-truth tables
    if not features_df.empty:
        write_table(features_df, gt_dir / "transcript_features.csv.gz")
    write_table(comp_df, gt_dir / "transcript_components.csv.gz")
    write_table(
        comp_df[["transcript_id", "simulated_log_kdeg"]].rename(
            columns={"simulated_log_kdeg": "log_kdeg"}
        ),
        gt_dir / "simulated_stabilities.csv",
    )
    write_table(kin_df, gt_dir / "kinetics.tsv.gz")
    site_df_out = pd.DataFrame(site_rows) if site_rows else None
    pair_df_out = pd.DataFrame(pair_rows) if pair_rows else None
    if site_df_out is not None:
        write_table(site_df_out, gt_dir / "motif_sites.csv.gz")
    if pair_df_out is not None:
        write_table(pair_df_out, gt_dir / "cooperativity_pairs.csv.gz")

    cf_cfg = reg.get("counterfactuals") or {}
    cf_meta: dict[str, Any] = {"enabled": False}
    if domain == "stability" and coding_ids and bool(cf_cfg.get("enabled", True)):
        cf_res = compute_stability_counterfactuals(
            bundle=bundle,
            config=config,
            comp_df=comp_df,
            site_df=site_df_out,
            pair_df=pair_df_out,
            structure_provider=structure_provider,
            out_dir=out_dir,
        )
        cf_meta = {
            "enabled": True,
            "effect_definition": cf_res["effect_definition"],
            "numba_accelerated": cf_res["numba_accelerated"],
            "motif_ablation": cf_res["motif_ablation"],
            "utr3_shuffle": cf_res["utr3_shuffle"],
        }

    diag_cfg = (config.get("modules") or {}).get("diagnostics") or {}
    if bool(diag_cfg.get("enabled", True)) and bool(diag_cfg.get("plots", True)) and not features_df.empty:
        raw_mpath = str((config.get("reference") or {}).get("measured_kdeg_table") or "").strip()
        meas_path: Path | None = None
        if raw_mpath:
            mp = Path(raw_mpath)
            meas_path = mp if mp.is_absolute() else (root / mp).resolve()
        _make_stability_plots(out_dir, features_df, comp_df, phys_cfg, latent_sd, meas_path)

    (gt_dir / "stability_model_metadata.json").write_text(
        json.dumps(
            {
                "baseline_fit": fit_meta,
                "length_normalization": l_meta,
                "kinetic_model": k_model,
                "counterfactuals": cf_meta,
                "custom_hook": hook_meta,
                "reconstruction_formula": (
                    "(baseline + utr_effect - length_correction - utr_center "
                    "+ latent_sd * standard_normal_noise - zscore_mean) / zscore_sd"
                ),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    return {
        "kinetics_df": kin_df,
        "components_df": comp_df,
        "features_df": features_df,
    }

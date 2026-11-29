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


def _compute_mechanistic_baseline(
    bundle: TranscriptomeBundle,
    features_df: pd.DataFrame,
    mech_cfg: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """First-principles EJC-occluded DRACH m6A decay + sense-codon optimality + NMD."""
    drach_pat = str(mech_cfg.get("drach_pattern", "[AGU][AG]AC[ACU]")).upper().replace("T", "U")
    drach_re = re.compile(f"(?=({drach_pat}))")
    ejc_excl = int(mech_cfg.get("ejc_exclusion_nt", 100))
    drach_eff = float(mech_cfg.get("drach_per_site_effect", 0.12))
    codon_w = float(mech_cfg.get("codon_optimality_weight", 0.35))
    nmd_dist = int(mech_cfg.get("nmd_ejc_downstream_nt", 55))
    nmd_boost = float(mech_cfg.get("nmd_log_kdeg_boost", 1.10))

    codon_contrib = np.zeros(len(features_df), dtype=np.float64)
    m6a_contrib = np.zeros(len(features_df), dtype=np.float64)
    nmd_contrib = np.zeros(len(features_df), dtype=np.float64)
    active_m6a_counts = np.zeros(len(features_df), dtype=np.int32)
    occluded_m6a_counts = np.zeros(len(features_df), dtype=np.int32)

    for idx, tid in enumerate(features_df["transcript_id"]):
        rec = bundle.transcripts[tid]
        # Optimal codons stabilize mRNA (negative contribution to log_kdeg)
        opt_val = float(features_df["mean_codon_optimality"].iloc[idx])
        codon_contrib[idx] = -codon_w * opt_val

        # Scan DRACH sites across internal exons / CDS + 3'UTR, occluded within ejc_excl of any splice junction
        active_cnt = 0
        occl_cnt = 0
        for hit in drach_re.finditer(rec.rna_sequence):
            a_pos = hit.start() + 2  # central methylated A in DRACH
            if rec.is_coding and a_pos < rec.cds_start:
                continue
            if min_distance_to_junctions(a_pos, rec.junctions_tx) < ejc_excl:
                occl_cnt += 1
            else:
                active_cnt += 1
        active_m6a_counts[idx] = active_cnt
        occluded_m6a_counts[idx] = occl_cnt
        m6a_contrib[idx] = active_cnt * drach_eff

        # Nonsense-mediated decay (NMD): stop codon > nmd_dist upstream of the 3'-most exon-exon junction
        if rec.is_coding and rec.junctions_tx:
            last_junc = max(rec.junctions_tx)
            if (last_junc - rec.utr3_start) > nmd_dist:
                nmd_contrib[idx] = nmd_boost

    # Center codon + m6A baseline so baseline mean is 0 (NMD remains a positive destabilizing spike)
    raw_cm = codon_contrib + m6a_contrib
    intercept = -float(raw_cm.mean()) if len(raw_cm) else 0.0
    baseline = intercept + raw_cm + nmd_contrib

    base_df = pd.DataFrame(
        {
            "transcript_id": features_df["transcript_id"],
            "baseline_intercept": intercept,
            "codon_contribution": codon_contrib,
            "m6a_or_junction_contribution": m6a_contrib,
            "nmd_contribution": nmd_contrib,
            "active_drach_count": active_m6a_counts,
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
        "drach_per_site_effect": drach_eff,
        "codon_optimality_weight": codon_w,
        "nmd_triggered_transcripts": int((nmd_contrib > 0).sum()),
    }
    return base_df, meta


def _make_stability_plots(
    out_dir: Path,
    features_df: pd.DataFrame,
    components_df: pd.DataFrame,
    kinetics_df: pd.DataFrame,
) -> None:
    os.environ.setdefault(
        "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib-simverse")
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir = out_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    axes[0].hist(components_df["simulated_log_kdeg"], bins=50, color="#2b5c8f", alpha=0.85)
    axes[0].set(xlabel="Simulated log_kdeg (standardized)", ylabel="Transcripts", title="Latent log_kdeg distribution")

    mat_kin = kinetics_df.loc[~kinetics_df["is_premrna"]]
    half_lives = np.log(2.0) / np.clip(mat_kin["kdeg_hr"].to_numpy(), 1e-6, None)
    axes[1].hist(np.clip(half_lives, 0, 24), bins=50, color="#3b8c66", alpha=0.85)
    axes[1].set(xlabel="Simulated half-life (hr, clipped at 24h)", ylabel="Transcripts", title="Physical mRNA half-lives")

    lengths = features_df["utr3_length"].to_numpy()
    if len(lengths) >= 10 and np.ptp(lengths) > 0:
        order = np.argsort(lengths, kind="stable")
        bins = [b for b in np.array_split(order, min(20, len(order))) if len(b)]
        x_m = [lengths[b].mean() for b in bins]
        axes[2].plot(x_m, [components_df["raw_utr_effect"].to_numpy()[b].mean() for b in bins], "o--", label="Raw UTR effect")
        axes[2].plot(x_m, [components_df["adjusted_utr_effect"].to_numpy()[b].mean() for b in bins], "s-", label="Length-adjusted UTR")
        axes[2].set_xscale("symlog", linthresh=100)
        axes[2].legend(fontsize=8)
    axes[2].set(xlabel="3' UTR length (nt)", ylabel="Mean effect", title="3' UTR length dependence")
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
    latent_sd = float(noise_cfg.get("latent_sd", 0.15))
    out_scale = str(noise_cfg.get("output_scale", "center"))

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
                p_w = (
                    float(position_weight(s["distance_to_region_3end"], pos_floor, pos_decay))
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
    nat_sd = float(phys_cfg.get("log_kdeg_sd_natural", 0.60))
    min_kdeg = float(phys_cfg.get("min_kdeg", 0.02))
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
    if site_rows:
        write_table(pd.DataFrame(site_rows), gt_dir / "motif_sites.csv.gz")
    if pair_rows:
        write_table(pd.DataFrame(pair_rows), gt_dir / "cooperativity_pairs.csv.gz")

    diag_cfg = (config.get("modules") or {}).get("diagnostics") or {}
    if bool(diag_cfg.get("enabled", True)) and bool(diag_cfg.get("plots", True)) and not features_df.empty:
        _make_stability_plots(out_dir, features_df, comp_df, kin_df)

    (gt_dir / "stability_model_metadata.json").write_text(
        json.dumps(
            {
                "baseline_fit": fit_meta,
                "length_normalization": l_meta,
                "kinetic_model": k_model,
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

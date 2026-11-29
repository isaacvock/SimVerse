from __future__ import annotations

import math
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
import pandas as pd

from simverse.engine.numba_kernels import run_stochastic_tasep
from simverse.grammar import HUMAN_CODON_OPTIMALITY, STOP_CODONS, load_custom_hook
from simverse.io_utils import write_table
from simverse.structure import StructureProvider
from simverse.transcriptome import TranscriptomeBundle, encode_rna

PROLINE_CODONS = {"CCU", "CCC", "CCA", "CCG"}
BASIC_CODONS = {"AAA", "AAG", "CGU", "CGC", "CGA", "CGG", "AGA", "AGG"}


def _kozak_score(rna_seq: str, aug_pos: int, init_cfg: dict[str, Any]) -> float:
    """Return log-fold Kozak efficiency score around a start codon at aug_pos."""
    score = 0.0
    if aug_pos >= 3 and rna_seq[aug_pos - 3] in {"A", "G"}:
        score += float(init_cfg.get("kozak_minus3_purine_bonus", 0.45))
    else:
        score -= 0.25
    if aug_pos + 3 < len(rna_seq) and rna_seq[aug_pos + 3] == "G":
        score += float(init_cfg.get("kozak_plus4_guanine_bonus", 0.25))
    leader = rna_seq[max(0, aug_pos - 6) : aug_pos]
    if leader and (leader.count("C") / len(leader)) >= 0.5:
        score += float(init_cfg.get("kozak_c_rich_leader_bonus", 0.10))
    return score


def _scan_uorfs_and_compute_kinit(
    tid: str,
    rna_seq: str,
    cds_start: int,
    init_cfg: dict[str, Any],
    structure_provider: StructureProvider,
) -> tuple[float, list[dict[str, Any]]]:
    """Simulate 43S cap loading, 5'UTR hairpin barrier, and uORF/oORF leaky scanning + re-initiation."""
    base_kinit = float(init_cfg.get("base_kinit", 0.08))
    max_kinit = float(init_cfg.get("max_kinit", 0.35))
    seq_arr = encode_rna(rna_seq)

    # Cap-proximal secondary structure barrier
    cap_win = min(int(init_cfg.get("cap_structure_window_nt", 50)), max(cds_start, 1))
    cap_pen_w = float(init_cfg.get("cap_hairpin_repressive_weight", 0.50))
    if structure_provider.mode != "none" and cap_win > 5:
        u_prof = structure_provider.unpaired_profile(tid, seq_arr, kmer=False)
        mean_cap_unpaired = float(np.mean(u_prof[:cap_win]))
        cap_factor = max(mean_cap_unpaired, 0.05) ** cap_pen_w
    else:
        cap_factor = 1.0

    uorf_cfg = init_cfg.get("uorf_scanning") or {}
    uorfs_found: list[dict[str, Any]] = []
    surviving_flux = 1.0  # fraction of loaded 43S complexes reaching main CDS AUG

    if bool(uorf_cfg.get("enabled", True)) and cds_start >= 3:
        near_cognates = (
            set(uorf_cfg.get("near_cognate_codons") or ["CUG", "GUG"])
            if bool(uorf_cfg.get("include_near_cognate", True))
            else set()
        )
        valid_starts = {"AUG"} | near_cognates
        aug_base_cap = float(uorf_cfg.get("aug_base_capture_prob", 0.55))
        nc_scale = float(uorf_cfg.get("near_cognate_capture_scale", 0.18))
        reinit_max = float(uorf_cfg.get("reinitiation_max_prob", 0.40))
        reinit_uorf_decay = float(uorf_cfg.get("reinitiation_uorf_decay_nt", 90.0))
        reinit_spacer_scale = float(uorf_cfg.get("reinitiation_spacer_scale_nt", 50.0))

        # Track ribosomes currently translating an upstream ORF that has not yet terminated
        # (so scanning vs translating complexes are handled mechanistically)
        reinit_pool: list[tuple[int, float]] = []  # (uorf_stop_pos, reinit_flux)

        for pos in range(0, cds_start - 2):
            # Add back any re-initiating 40S subunits whose uORF terminated prior to pos
            still_translating: list[tuple[int, float]] = []
            for stop_p, r_flux in reinit_pool:
                if stop_p <= pos:
                    surviving_flux += r_flux
                else:
                    still_translating.append((stop_p, r_flux))
            reinit_pool = still_translating

            codon = rna_seq[pos : pos + 3]
            if codon not in valid_starts:
                continue

            koz = _kozak_score(rna_seq, pos, init_cfg)
            raw_cap = aug_base_cap * math.exp(0.55 * koz)
            if codon != "AUG":
                raw_cap *= nc_scale
            p_cap = min(max(raw_cap, 0.01), 0.92)

            captured = surviving_flux * p_cap
            surviving_flux *= 1.0 - p_cap

            # Trace reading frame from pos to first in-frame stop codon
            stop_end = len(rna_seq)
            found_stop = False
            for c_pos in range(pos + 3, len(rna_seq) - 2, 3):
                if rna_seq[c_pos : c_pos + 3] in STOP_CODONS:
                    stop_end = c_pos + 3
                    found_stop = True
                    break

            uorf_len_nt = stop_end - pos
            if stop_end <= cds_start:
                uorf_class = "terminated_uorf"
                spacer = cds_start - stop_end
                # Short uORF + sufficient intercistronic spacer enables eIF2-TC reacquisition & re-initiation
                p_reinit = (
                    reinit_max
                    * math.exp(-uorf_len_nt / reinit_uorf_decay)
                    * (1.0 - math.exp(-max(spacer, 1) / reinit_spacer_scale))
                )
                reinit_pool.append((stop_end, captured * p_reinit))
            elif (cds_start - pos) % 3 == 0:
                uorf_class = "in_frame_n_terminal_extension"
            else:
                # Out-of-frame overlapping uORF (oORF): siphons ribosomes past main AUG!
                uorf_class = "overlapping_out_of_frame_oorf"

            uorfs_found.append(
                {
                    "transcript_id": tid,
                    "start_codon": codon,
                    "tx_start": pos,
                    "tx_end": stop_end,
                    "has_stop": found_stop,
                    "uorf_class": uorf_class,
                    "capture_prob": p_cap,
                    "captured_flux_fraction": captured,
                }
            )

        # Any uORF terminating right at cds_start contributes minimally
        for stop_p, r_flux in reinit_pool:
            if stop_p <= cds_start:
                surviving_flux += r_flux * 0.2

    main_kozak = _kozak_score(rna_seq, cds_start, init_cfg)
    raw_kinit = base_kinit * cap_factor * surviving_flux * math.exp(main_kozak)
    eff_kinit = float(min(max(raw_kinit, 1e-4), max_kinit))

    for u in uorfs_found:
        u["uorf_kinit"] = float(
            min(base_kinit * cap_factor * u["captured_flux_fraction"], max_kinit)
        )
    return eff_kinit, uorfs_found


def _build_kelong_vector(cds_in_frame: str, elong_cfg: dict[str, Any]) -> np.ndarray:
    """Compute codon-by-codon elongation rates (codons/sec) across an in-frame CDS."""
    rna = cds_in_frame.upper().replace("T", "U")
    n_codons = len(rna) // 3
    if n_codons == 0:
        return np.empty(0, dtype=np.float64)

    mean_k = float(elong_cfg.get("mean_kelong", 5.5))
    spread = float(elong_cfg.get("codon_optimality_spread", 0.35))
    pp_factor = float(elong_cfg.get("poly_proline_stall_factor", 0.22))
    basic_factor = float(elong_cfg.get("poly_basic_stall_factor", 0.45))
    start_dwell = float(elong_cfg.get("start_codon_dwell_factor", 0.30))

    k_elong = np.empty(n_codons, dtype=np.float64)
    codons = [rna[3 * c : 3 * c + 3] for c in range(n_codons)]

    for c_idx, cod in enumerate(codons):
        opt = HUMAN_CODON_OPTIMALITY.get(cod, 0.0)
        rate = mean_k * math.exp(spread * opt)
        # Poly-proline peptidyl-transferase stall (PP or PPP)
        if cod in PROLINE_CODONS and c_idx >= 1 and codons[c_idx - 1] in PROLINE_CODONS:
            rate *= pp_factor
        # Positively charged nascent-chain exit-tunnel stall (window -8..-2 codons)
        if c_idx >= 4:
            tunnel = codons[max(0, c_idx - 8) : c_idx - 1]
            if sum(tc in BASIC_CODONS for tc in tunnel) >= 3:
                rate *= basic_factor
        k_elong[c_idx] = max(rate, 0.05)

    k_elong[0] *= start_dwell
    return k_elong


def _solve_analytic_queue(
    k_init: float,
    k_elong: np.ndarray,
    k_term: float,
    footprint_codons: int,
) -> tuple[np.ndarray, float, float]:
    """Fast analytic TASEP queuing solver with backward steric pileup behind bottleneck stalls."""
    n = len(k_elong)
    if n == 0 or k_init <= 0.0:
        return np.zeros(n, dtype=np.float64), 0.0, 0.0

    service_rates = k_elong.copy()
    service_rates[-1] = min(service_rates[-1], k_term)

    # Effective current J is bounded by entry (with steric entry occlusion) and bottleneck capacity
    bottleneck_cap = float(np.min(service_rates)) / (1.0 + 0.25 * footprint_codons * float(np.min(service_rates)) / float(np.mean(service_rates)))
    entry_cap = k_init / (1.0 + k_init * sum(1.0 / service_rates[: min(n, footprint_codons)]))
    flux = min(entry_cap, bottleneck_cap, float(np.min(service_rates)) * 0.92)

    occ = np.clip(flux / service_rates, 0.0, 0.95)
    # Propagate backward steric queue at -footprint_codons upstream of high-occupancy stalls
    collisions = 0.0
    for c in range(n - 1, footprint_codons - 1, -1):
        if occ[c] > 0.25:
            trail = c - footprint_codons
            jam_prob = occ[c] * (flux / service_rates[trail])
            occ[trail] = min(0.95, occ[trail] + 0.65 * jam_prob)
            collisions += flux * occ[c] * occ[trail]

    return occ, float(flux), float(collisions)


def _make_translation_plots(out_dir: Path, summary_df: pd.DataFrame) -> None:
    os.environ.setdefault(
        "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib-simverse")
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir = out_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    coding = summary_df.loc[summary_df["is_coding"]]
    if not coding.empty:
        axes[0].hist(coding["kinit_per_sec"], bins=45, color="#356288", alpha=0.85)
        axes[1].scatter(
            coding["uorf_count"],
            coding["protein_flux_per_sec"],
            s=10,
            alpha=0.45,
            color="#b85435",
        )
    axes[0].set(xlabel="Effective k_init (1/s)", ylabel="Transcripts", title="CDS initiation rates")
    axes[1].set(xlabel="5' UTR uORF/oORF count", ylabel="Protein synthesis flux J (1/s)", title="uORF repression of CDS flux")
    fig.tight_layout()
    fig.savefig(plot_dir / "translation_diagnostics.png", dpi=150)
    plt.close(fig)


def simulate_translation_and_ribosomes(
    bundle: TranscriptomeBundle,
    abundance_df: pd.DataFrame,
    config: dict[str, Any],
    structure_provider: StructureProvider,
    out_dir: Path,
) -> dict[str, Any]:
    """Evaluate translation initiation (Kozak, 5'UTR structure, uORFs) & CDS TASEP codon occupancy."""
    reg = config.get("regulatory_config") or {}
    seed = int(config.get("seed", 42))
    root = Path((config.get("_simflow") or {}).get("project_root", ".")).resolve()
    rng = np.random.default_rng(seed + 53)

    gt_dir = out_dir / "ground_truth"
    gt_dir.mkdir(parents=True, exist_ok=True)

    init_cfg = reg.get("initiation") or {}
    elong_cfg = reg.get("elongation") or {}
    noise_cfg = reg.get("noise") or {}
    kinit_log_sd = float(noise_cfg.get("kinit_log_sd", 0.12))

    solver = str(elong_cfg.get("solver", "analytic_queue"))
    w_codons = int(elong_cfg.get("ribosome_footprint_codons", 10))
    k_term = float(elong_cfg.get("stop_termination_rate", 0.85))
    warmup = int(elong_cfg.get("tasep_warmup_steps", 3000))
    s_steps = int(elong_cfg.get("tasep_sample_steps", 3000))

    hook_fn, _ = load_custom_hook(reg.get("custom_hook"), root)

    # Per-transcript P-site nucleotide weights (length = rec.length) for RPF sampling
    psite_weights_by_tx: dict[str, np.ndarray] = {}
    codon_occ_arrays: dict[str, np.ndarray] = {}
    summary_rows: list[dict[str, Any]] = []
    uorf_rows: list[dict[str, Any]] = []

    mature_ab = abundance_df.loc[~abundance_df["is_premrna"]].copy()
    for idx, row in mature_ab.iterrows():
        tid = row["transcript_id"]
        rec = bundle.transcripts[tid]
        psite_nt = np.zeros(rec.length, dtype=np.float64)

        if not rec.is_coding:
            psite_weights_by_tx[tid] = psite_nt
            summary_rows.append(
                {
                    "transcript_id": tid,
                    "gene_id": rec.gene_id,
                    "is_coding": False,
                    "tpm": row["tpm"],
                    "uorf_count": 0,
                    "oorf_count": 0,
                    "kinit_per_sec": 0.0,
                    "protein_flux_per_sec": 0.0,
                    "mean_ribosome_load": 0.0,
                    "collision_rate_per_sec": 0.0,
                }
            )
            continue

        eff_kinit, uorfs = _scan_uorfs_and_compute_kinit(
            tid, rec.rna_sequence, rec.cds_start, init_cfg, structure_provider
        )
        if kinit_log_sd > 0:
            eff_kinit *= math.exp(float(rng.normal(0.0, kinit_log_sd)))
        uorf_rows.extend(uorfs)

        # Include stop codon at the end of CDS as the termination codon in TASEP
        cds_seq = rec.cds_in_frame
        k_elong = _build_kelong_vector(cds_seq, elong_cfg)
        # Append 1 stop-codon slot so stop-codon termination dwell creates realistic 3'-CDS peak
        k_elong_with_stop = np.append(k_elong, k_term)

        if solver == "stochastic_tasep":
            c_occ, flux, coll = run_stochastic_tasep(
                eff_kinit,
                k_elong_with_stop,
                k_term,
                w_codons,
                warmup,
                s_steps,
                seed + int(idx) * 13 + 7,
            )
        else:
            c_occ, flux, coll = _solve_analytic_queue(
                eff_kinit, k_elong_with_stop, k_term, w_codons
            )

        if hook_fn is not None:
            c_occ = hook_fn(rec, c_occ, rng)

        codon_occ_arrays[tid] = c_occ.astype(np.float32)

        # Place CDS + stop P-site occupancy at exact 3-nt codon starts in spliced transcript coordinates!
        cds_0 = rec.cds_start + rec.initial_phase
        for c_i, occ_val in enumerate(c_occ):
            tx_p = cds_0 + 3 * c_i
            if tx_p + 2 < rec.length:
                psite_nt[tx_p] += float(occ_val)

        # Also place authentic 5'UTR / oORF ribosome footprints for active uORFs!
        mean_uorf_k = float(elong_cfg.get("mean_kelong", 5.5))
        for u in uorfs:
            u_flux = float(u.get("uorf_kinit", 0.0))
            if u_flux <= 0:
                continue
            for tx_p in range(int(u["tx_start"]), min(int(u["tx_end"]), rec.length - 2), 3):
                psite_nt[tx_p] += min(u_flux / mean_uorf_k, 0.5)

        psite_weights_by_tx[tid] = psite_nt
        summary_rows.append(
            {
                "transcript_id": tid,
                "gene_id": rec.gene_id,
                "is_coding": True,
                "tpm": row["tpm"],
                "uorf_count": len(uorfs),
                "oorf_count": sum(
                    u["uorf_class"] == "overlapping_out_of_frame_oorf" for u in uorfs
                ),
                "kinit_per_sec": eff_kinit,
                "protein_flux_per_sec": flux,
                "mean_ribosome_load": float(c_occ.sum()),
                "collision_rate_per_sec": coll,
                "expected_rpf_mass": float(row["tpm"]) * float(psite_nt.sum()),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    write_table(summary_df, gt_dir / "translation_summary.tsv.gz")
    if uorf_rows:
        write_table(pd.DataFrame(uorf_rows), gt_dir / "uorfs.tsv.gz")
    if codon_occ_arrays:
        np.savez_compressed(gt_dir / "codon_occupancy.npz", **codon_occ_arrays)

    diag_cfg = (config.get("modules") or {}).get("diagnostics") or {}
    if bool(diag_cfg.get("enabled", True)) and bool(diag_cfg.get("plots", True)) and not summary_df.empty:
        _make_translation_plots(out_dir, summary_df)

    return {
        "summary_df": summary_df,
        "psite_weights_by_tx": psite_weights_by_tx,
    }

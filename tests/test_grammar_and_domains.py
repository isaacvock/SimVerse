from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pytest

from simverse.abundance import build_abundance_table
from simverse.domains.rbp import simulate_rbp_occupancy_and_tracks
from simverse.domains.stability import simulate_stability_and_kinetics
from simverse.domains.translation import simulate_translation_and_ribosomes
from simverse.engine.numba_kernels import solve_1d_rbp_occupancy
from simverse.grammar import HUMAN_CSC, compute_codon_features
from simverse.structure import StructureProvider, has_flanking_stem_loop
from simverse.transcriptome import build_transcriptome_bundle, encode_rna


def _brute_force_1d_occupancy(
    z: np.ndarray, w: int, coop_win: int, coop_boltz: float
) -> tuple[np.ndarray, np.ndarray]:
    """Exact O(2^N) enumeration on small lattices to verify the DP transfer-matrix kernel."""
    n = len(z)
    valid_starts = n - w + 1
    start_mass = np.zeros(n, dtype=np.float64)
    cov_mass = np.zeros(n, dtype=np.float64)
    total_Z = 0.0

    for bits in itertools.product((0, 1), repeat=valid_starts):
        starts = [i for i, b in enumerate(bits) if b == 1]
        # Reject overlapping footprints
        if any(b - a < w for a, b in zip(starts, starts[1:])):
            continue
        weight = 1.0
        for idx, s in enumerate(starts):
            weight *= z[s]
            if idx > 0 and coop_win > w and (s - starts[idx - 1]) <= coop_win:
                weight *= coop_boltz
        total_Z += weight
        for s in starts:
            start_mass[s] += weight
            cov_mass[s : s + w] += weight

    return start_mass / total_Z, cov_mass / total_Z


@pytest.mark.parametrize(
    "w,coop_win,coop_boltz",
    [
        (1, 0, 1.0),
        (3, 0, 1.0),
        (1, 2, 3.5),
        (2, 5, 4.2),
        (3, 6, 2.8),
    ],
)
def test_numba_1d_occupancy_matches_exact_enumeration(
    w: int, coop_win: int, coop_boltz: float
) -> None:
    rng = np.random.default_rng(123 + w * 17 + coop_win)
    z = rng.uniform(0.05, 1.8, size=11)
    sp_dp, cov_dp = solve_1d_rbp_occupancy(z, w, coop_win, coop_boltz)
    sp_bf, cov_bf = _brute_force_1d_occupancy(z, w, coop_win, coop_boltz)
    np.testing.assert_allclose(sp_dp, sp_bf, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(cov_dp, cov_bf, rtol=1e-11, atol=1e-12)


def test_stem_loop_scanner_detects_covariation_epistasis() -> None:
    # Wildtype 5-bp stem + 9-nt CDE loop: GCGCU - UUCUUAGAA - AGCGC
    wt = encode_rna("AAAAAGCGCT" "TTCTTAGAA" "AGCGCTTTTT")
    assert has_flanking_stem_loop(wt, 10, 19, min_stem_bp=5) > 0.0

    # Disrupt 5' stem with 3 mismatches (GCGCT -> TTTCT): abolishes stem-loop
    broken = encode_rna("AAAAATTTCT" "TTCTTAGAA" "AGCGCTTTTT")
    assert has_flanking_stem_loop(broken, 10, 19, min_stem_bp=5) == 0.0

    # Compensatory 3' stem rescue (TTTCT pairs with AGAAA!): restores stem-loop!
    rescued = encode_rna("AAAAATTTCT" "TTCTTAGAA" "AGAAATTTTT")
    assert has_flanking_stem_loop(rescued, 10, 19, min_stem_bp=5) > 0.0


def test_minus_strand_splicing_and_genomic_coordinate_mapping(
    mini_reference_dir: Path,
) -> None:
    bundle = build_transcriptome_bundle(
        mini_reference_dir / "genome.fa",
        mini_reference_dir / "genes.gtf",
        include_premrna=True,
        variants_cfg={"planted_snp_rate": 0.002},
        seed=7,
    )
    tx2 = bundle.transcripts["TX2_nmd"]
    assert tx2.strand == "-"
    assert tx2.is_coding
    assert tx2.cds_in_frame.startswith("AUG")
    assert len(tx2.variants if hasattr(tx2, "variants") else bundle.variants) > 0

    # Verify vectorized genomic mapping equals scalar tx_to_genomic at every single base
    all_tx_pos = np.arange(tx2.length, dtype=np.int64)
    vec_g = tx2.tx_array_to_genomic(all_tx_pos)
    scalar_g = np.array([tx2.tx_to_genomic(int(p)) for p in all_tx_pos], dtype=np.int64)
    np.testing.assert_array_equal(vec_g, scalar_g)


def test_stability_exact_reconstruction_and_premrna_steady_state(
    tmp_path: Path, mini_reference_dir: Path
) -> None:
    bundle = build_transcriptome_bundle(
        mini_reference_dir / "genome.fa",
        mini_reference_dir / "genes.gtf",
        include_premrna=True,
    )
    cfg = {
        "seed": 42,
        "modality": "nrseq",
        "_simflow": {"project_root": tmp_path.as_posix()},
        "reference": {
            "fasta": (mini_reference_dir / "genome.fa").as_posix(),
            "gtf": (mini_reference_dir / "genes.gtf").as_posix(),
            "abundance_source": {
                "mode": "table",
                "quant_file": (mini_reference_dir / "quant.sf").as_posix(),
                "min_tpm": 1.0,
            },
            "measured_kdeg_table": (mini_reference_dir / "measured_kdegs.csv").as_posix(),
        },
        "modules": {
            "abundance": {"enabled": True, "simulate_premrna": True},
            "kinetics": {"enabled": True, "kinetic_model": "simple", "min_kproc": 0.25},
            "diagnostics": {"enabled": True, "plots": True},
        },
        "regulatory_config": {
            "schema_version": 2,
            "domain": "stability",
            "structure": {"mode": "stem_loop_scanner", "stem_min_bp": 4},
            "baseline": {"mode": "mechanistic_m6a_codon"},
            "motifs": {
                "global_multiplier": 1.0,
                "definitions": {
                    "PRE": {"pattern": "UGUA[AUC]AUA", "effect": 0.25, "region": "utr3"},
                    "ARE_nonamer": {"pattern": "UUAUUUAUU", "effect": 0.30, "region": "utr3", "family": "ARE", "priority": 3},
                    "ARE_heptamer": {"pattern": "UAUUUAU", "effect": 0.12, "region": "utr3", "family": "ARE", "priority": 2},
                    "ARE_pentamer": {"pattern": "AUUUA", "effect": 0.05, "region": "utr3", "family": "ARE", "priority": 1},
                    "CDE_hairpin": {"pattern": "UUC[CU][AG][CU]GAA", "effect": 0.35, "region": "utr3", "structure_gate": "stem_loop"},
                },
            },
            "position_rule": {"enabled": True, "floor": 0.1, "decay_length_nt": 500.0},
            "cooperativity": [{"motif_a": "PRE", "motif_b": "PRE", "max_separation_nt": 200, "bonus": 0.10}],
            "saturation_cap": None,
            "length_normalization": {"mode": "utr", "knots": 5, "centering_population": "all"},
            "noise": {"latent_sd": 0.2, "output_scale": "center"},
            "physical_rate_mapping": {"median_half_life_hr": 3.5, "log_kdeg_sd_natural": 0.6},
        },
    }
    ab_df = build_abundance_table(bundle, cfg, seed=42)
    sp = StructureProvider(cfg["regulatory_config"]["structure"])
    samples = [{"sample_id": "S1", "unit_id": "L1", "library_type": "labeled", "label_time_hr": "2.0", "active_labels": "s4U"}]

    out = simulate_stability_and_kinetics(bundle, ab_df, cfg, samples, sp, tmp_path / "stab_out")
    comp = out["components_df"].set_index("transcript_id")
    kin = out["kinetics_df"].set_index("transcript_id")

    # 1. Exact algebraic target reconstruction across all coding transcripts
    reconstructed = (
        comp["baseline"]
        + comp["utr_effect"]
        - comp["length_correction"]
        - comp["utr_center"]
        + 0.2 * comp["standard_normal_noise"]
        - comp["zscore_mean"]
    ) / comp["zscore_sd"]
    np.testing.assert_allclose(reconstructed.to_numpy(), comp["simulated_log_kdeg"].to_numpy(), atol=1e-12)

    # 2. ARE nonamer hierarchy: TX1_long has 1 UUAUUUAUU core -> 1 nonamer, 0 heptamer, 0 pentamer!
    assert comp.loc["TX1_long", "count_ARE_nonamer"] == 1
    assert comp.loc["TX1_long", "count_ARE_heptamer"] == 0
    assert comp.loc["TX1_long", "count_ARE_pentamer"] == 0
    assert comp.loc["TX1_long", "cooperativity_pair_count"] >= 1
    assert comp.loc["TX1_long", "count_CDE_hairpin"] == 1
    assert comp.loc["TX2_nmd", "nmd_contribution"] > 0.5

    # 3. Length-adjusted UTR effect has ~zero linear correlation with raw UTR length
    lengths = out["features_df"]["utr3_length"].to_numpy(dtype=np.float64)
    r_after = np.corrcoef(lengths, comp["adjusted_utr_effect"].to_numpy())[0, 1]
    assert abs(r_after) < 1e-10

    # 4. Steady-state M_i, P_g, k_syn, and k_proc reconciliation on GENE1 (2 APA isoforms + GENE1.I)
    expected_gene1_ksyn = (
        kin.loc["TX1_short", "tpm"] * kin.loc["TX1_short", "kdeg_hr"]
        + kin.loc["TX1_long", "tpm"] * kin.loc["TX1_long", "kdeg_hr"]
    )
    assert np.isclose(
        kin.loc["GENE1.I", "kproc_hr"],
        expected_gene1_ksyn / kin.loc["GENE1.I", "tpm"],
    )
    assert np.isclose(kin.loc["GENE1.I", "fn_tl_2h"], 1.0)
    assert np.isclose(
        kin.loc["TX1_long", "fn_tl_2h"],
        1.0 - np.exp(-2.0 * kin.loc["TX1_long", "kdeg_hr"]),
    )

    # 5. Also verify fitted_ols baseline mode runs cleanly
    cfg["regulatory_config"]["baseline"]["mode"] = "fitted_ols"
    out_ols = simulate_stability_and_kinetics(bundle, ab_df, cfg, samples, sp, tmp_path / "stab_ols")
    assert (tmp_path / "stab_ols" / "ground_truth" / "cross_validation.csv").exists()
    assert len(out_ols["components_df"]) == len(comp)


def test_translation_uorf_repression_and_tasep_stall(
    tmp_path: Path, mini_reference_dir: Path
) -> None:
    bundle = build_transcriptome_bundle(
        mini_reference_dir / "genome.fa",
        mini_reference_dir / "genes.gtf",
        include_premrna=False,
    )
    base_cfg = {
        "seed": 11,
        "modality": "riboseq",
        "_simflow": {"project_root": tmp_path.as_posix()},
        "reference": {
            "abundance_source": {
                "mode": "table",
                "quant_file": (mini_reference_dir / "quant.sf").as_posix(),
                "min_tpm": 1.0,
            }
        },
        "modules": {
            "abundance": {"enabled": True, "simulate_premrna": False},
            "diagnostics": {"enabled": False},
        },
        "regulatory_config": {
            "schema_version": 2,
            "domain": "translation",
            "structure": {"mode": "none"},
            "initiation": {"base_kinit": 0.12, "uorf_scanning": {"enabled": True}},
            "elongation": {
                "solver": "stochastic_tasep",
                "ribosome_footprint_codons": 10,
                "mean_kelong": 5.5,
                "poly_proline_stall_factor": 0.10,
                "tasep_warmup_steps": 2500,
                "tasep_sample_steps": 3500,
            },
            "noise": {"kinit_log_sd": 0.0},
        },
    }
    ab_df = build_abundance_table(bundle, base_cfg, seed=11)
    sp = StructureProvider({"mode": "none"})
    res = simulate_translation_and_ribosomes(bundle, ab_df, base_cfg, sp, tmp_path / "tr_tasep")
    summ = res["summary_df"].set_index("transcript_id")

    # Overlapping oORF represses TX3_uorf_stall initiation & protein flux strongly relative to TX3_clean
    assert summ.loc["TX3_uorf_stall", "oorf_count"] >= 1
    assert summ.loc["TX3_uorf_stall", "kinit_per_sec"] < 0.55 * summ.loc["TX3_clean", "kinit_per_sec"]

    # Check poly-proline stall at codons 50..52 produces local occupancy spike vs smooth flanking CDS
    c_occ = np.load(tmp_path / "tr_tasep" / "ground_truth" / "codon_occupancy.npz")["TX3_uorf_stall"]
    assert c_occ[51] > 2.0 * float(np.median(c_occ[15:35]))


def test_dual_rbp_competition_and_editing_profiles(
    tmp_path: Path, mini_reference_dir: Path
) -> None:
    bundle = build_transcriptome_bundle(
        mini_reference_dir / "genome.fa",
        mini_reference_dir / "genes.gtf",
        include_premrna=False,
        variants_cfg={"planted_snp_rate": 0.002},
        seed=99,
    )
    cfg = {
        "seed": 99,
        "modality": "mutational_profiling",
        "_simflow": {"project_root": tmp_path.as_posix()},
        "reference": {
            "abundance_source": {
                "mode": "table",
                "quant_file": (mini_reference_dir / "quant.sf").as_posix(),
            }
        },
        "modules": {
            "abundance": {"enabled": True, "simulate_premrna": False},
            "deaminase_physics": {
                "enabled": True,
                "editors": {
                    "ADAR": {"factor": "RBP_A", "mut_type": "AG", "max_bound_rate": 0.40, "background_rate": 0.002},
                    "APOBEC1": {"factor": "RBP_B", "mut_type": "CT", "max_bound_rate": 0.35, "background_rate": 0.002},
                },
            },
            "diagnostics": {"enabled": False},
        },
        "regulatory_config": {
            "schema_version": 2,
            "domain": "rbp_binding",
            "structure": {"mode": "none"},
            "factors": {
                "RBP_A": {
                    "footprint_nt": 8,
                    "concentration": 1.0,
                    "motifs": [{"name": "PRE", "pattern": "UGUA[AUC]AUA", "ddg": -6.5}],
                },
                "RBP_B": {
                    "footprint_nt": 6,
                    "concentration": 1.0,
                    "motifs": [{"name": "FOX", "pattern": "UGCAUG", "ddg": -6.2}],
                },
            },
            "heterotypic_interactions": [
                {"factor_a": "RBP_A", "factor_b": "RBP_B", "window_nt": 100, "interaction_ddg": -1.5}
            ],
        },
    }
    ab_df = build_abundance_table(bundle, cfg, seed=99)
    res = simulate_rbp_occupancy_and_tracks(
        bundle, ab_df, cfg, StructureProvider({"mode": "none"}), tmp_path / "rbp_out"
    )
    tx2_edits = res["edit_profiles_by_tx"]["TX2_nmd"]
    assert float(tx2_edits["AG"][0].max()) > 0.15
    assert float(tx2_edits["CT"][0].max()) > 0.15
    assert float(tx2_edits["AG"][1].max()) < 0.02
    assert (tmp_path / "rbp_out" / "ground_truth" / "snps.txt").exists()


def test_empirical_human_csc_and_mechanistic_m6a_switches(
    tmp_path: Path, mini_reference_dir: Path
) -> None:
    # 1. Empirical human CSC directions match human NR-seq (Ile/Val/Ala/Asp > 0; Pro/Ser/His/Cys < 0)
    for stab_codon in ("AUC", "GUG", "GCU", "GAU"):
        assert HUMAN_CSC[stab_codon] > 0.05
    for destab_codon in ("CAC", "CCC", "UCG", "UGU"):
        assert HUMAN_CSC[destab_codon] < -0.08

    f_opt, _ = compute_codon_features("AUCGUGGCUGAU" * 10)
    f_non, _ = compute_codon_features("CACCCCUCGUGU" * 10)
    assert f_opt["mean_codon_optimality"] > f_non["mean_codon_optimality"]

    # 2. Mechanistic m6A stop_codon_preference, m6a_saturation, standardization, and diagnostics
    bundle = build_transcriptome_bundle(
        mini_reference_dir / "genome.fa",
        mini_reference_dir / "genes.gtf",
        include_premrna=False,
    )
    base_run_cfg = {
        "seed": 7,
        "modality": "nrseq",
        "_simflow": {"project_root": tmp_path.as_posix()},
        "reference": {
            "fasta": (mini_reference_dir / "genome.fa").as_posix(),
            "gtf": (mini_reference_dir / "genes.gtf").as_posix(),
            "abundance_source": {
                "mode": "table",
                "quant_file": (mini_reference_dir / "quant.sf").as_posix(),
                "min_tpm": 1.0,
            },
            "measured_kdeg_table": (mini_reference_dir / "measured_kdegs.csv").as_posix(),
        },
        "modules": {
            "abundance": {"enabled": True, "simulate_premrna": False},
            "kinetics": {"enabled": True, "kinetic_model": "simple"},
            "diagnostics": {"enabled": True, "plots": True},
        },
        "regulatory_config": {
            "schema_version": 2,
            "domain": "stability",
            "structure": {"mode": "none"},
            "baseline": {
                "mode": "mechanistic_m6a_codon",
                "mechanistic_params": {
                    "standardize_components": True,
                    "m6a_sd_weight": 0.50,
                    "codon_sd_weight": 0.30,
                    "stop_codon_preference": {"enabled": False, "decay_length_nt": 400.0, "max_multiplier": 2.5},
                    "m6a_saturation": {"enabled": False, "mode": "count_blend", "half_sat": 25.0, "blend_weight": 0.30},
                },
            },
            "motifs": {"global_multiplier": 1.0, "definitions": {}},
            "length_normalization": {"mode": "none"},
            "noise": {"latent_sd": 0.5, "output_scale": "zscore"},
        },
    }
    ab_df = build_abundance_table(bundle, base_run_cfg, seed=7)
    sp = StructureProvider({"mode": "none"})
    samples = [{"sample_id": "S1", "unit_id": "L1", "library_type": "labeled", "label_time_hr": "2.0", "active_labels": "s4U"}]

    out_default = simulate_stability_and_kinetics(
        bundle, ab_df, base_run_cfg, samples, sp, tmp_path / "mech_default"
    )
    comp_def = out_default["components_df"]
    assert np.isclose(comp_def["m6a_or_junction_contribution"].std(ddof=0), 0.50, atol=1e-9)
    assert np.isclose(comp_def["codon_contribution"].std(ddof=0), 0.30, atol=1e-9)
    assert np.allclose(comp_def["weighted_active_drach"], comp_def["active_drach_count"])
    assert (tmp_path / "mech_default" / "plots" / "stability_diagnostics.png").exists()

    # Enable both stop_codon_preference and m6a_saturation switches
    mparams = base_run_cfg["regulatory_config"]["baseline"]["mechanistic_params"]
    mparams["stop_codon_preference"]["enabled"] = True
    mparams["m6a_saturation"]["enabled"] = True
    out_toggled = simulate_stability_and_kinetics(
        bundle, ab_df, base_run_cfg, samples, sp, tmp_path / "mech_toggled"
    )
    comp_tog = out_toggled["components_df"]
    has_active = comp_tog["active_drach_count"] > 0
    assert np.all(comp_tog.loc[has_active, "weighted_active_drach"] > comp_tog.loc[has_active, "active_drach_count"])
    assert np.isclose(comp_tog["simulated_log_kdeg"].std(ddof=0), 1.0, atol=1e-9)

    # Also test density_cap mode for m6a_saturation
    mparams["m6a_saturation"]["mode"] = "density_cap"
    out_cap = simulate_stability_and_kinetics(
        bundle, ab_df, base_run_cfg, samples, sp, tmp_path / "mech_cap"
    )
    assert np.isfinite(out_cap["components_df"]["simulated_log_kdeg"].to_numpy()).all()


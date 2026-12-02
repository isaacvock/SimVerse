from __future__ import annotations

from pathlib import Path
import re
from typing import Any

from refs import needs_rnaplfold, needs_salmon_quant, resolve_ref_path
from samples import (
    parse_inline_barcodes,
    sample_ids,
    unit_key,
    units_by_sample,
)

ALLOWED_MODALITIES = {
    "nrseq",
    "eclip",
    "mutational_profiling",
    "riboseq",
    "rnaseq",
}
ALLOWED_TIERS = {"latent_biology", "counts_and_tracks", "raw_fastq"}
MODALITY_TO_EXPECTED_DOMAIN = {
    "nrseq": {"stability", "none"},
    "eclip": {"rbp_binding"},
    "mutational_profiling": {"rbp_binding"},
    "riboseq": {"translation"},
    "rnaseq": {"none", "stability"},
}
VALID_MUT_TYPES = {"TC", "CT", "AG", "GA"}


def _module(config: dict[str, Any], name: str) -> dict[str, Any]:
    val = (config.get("modules") or {}).get(name, {})
    return val if isinstance(val, dict) else {}


def _enabled(config: dict[str, Any], name: str) -> bool:
    return bool(_module(config, name).get("enabled", False))


def required_profiles(config: dict[str, Any]) -> list[str]:
    tier = str(config.get("simulation_tier", "raw_fastq"))
    profiles: list[str] = []
    if needs_salmon_quant(config):
        profiles.append("salmon")
    if tier != "raw_fastq":
        return sorted(set(profiles))

    lib = _module(config, "library_prep")
    if _enabled(config, "library_prep"):
        frag = str(lib.get("profile_fragmentation") or "fragmentation")
        profiles.append(frag)
        pcr = lib.get("pcr_amplification") or {}
        if isinstance(pcr, dict) and pcr.get("enabled", False):
            profiles.append(str(pcr.get("profile") or "pcr_umi"))
    seq = _module(config, "sequencing")
    if _enabled(config, "sequencing"):
        profiles.append(str(seq.get("profile") or "illumina_novaseq"))
    return sorted({p for p in profiles if p})


def validate_resolved_config(
    config: dict[str, Any], samples: list[dict[str, str]]
) -> tuple[list[str], list[str]]:
    """Contextual validation across run, regulatory, reference, profile, and sample files."""
    errors: list[str] = []
    warnings: list[str] = []

    if config.get("schema_version") != 2:
        errors.append("Run config must set schema_version: 2")

    modality = str(config.get("modality") or "")
    if modality not in ALLOWED_MODALITIES:
        errors.append(
            f"Unsupported modality '{modality}' (expected one of {sorted(ALLOWED_MODALITIES)})"
        )
        return errors, warnings

    tier = str(config.get("simulation_tier") or "")
    if tier not in ALLOWED_TIERS:
        errors.append(
            f"Unsupported simulation_tier '{tier}' (expected one of {sorted(ALLOWED_TIERS)})"
        )

    try:
        seed = int(config.get("seed", 42))
        if not (0 <= seed < 2**32):
            raise ValueError
    except (TypeError, ValueError):
        errors.append("seed must be an integer in [0, 2^32)")

    reg = config.get("regulatory_config") or {}
    domain = str(reg.get("domain") or "")
    if domain not in MODALITY_TO_EXPECTED_DOMAIN[modality]:
        errors.append(
            f"Modality '{modality}' requires regulatory domain in "
            f"{sorted(MODALITY_TO_EXPECTED_DOMAIN[modality])}, got '{domain}'"
        )

    struct_mode = str((reg.get("structure") or {}).get("mode", "none"))
    if struct_mode not in {"none", "stem_loop_scanner", "rnaplfold"}:
        errors.append("regulatory.structure.mode must be none, stem_loop_scanner, or rnaplfold")

    # Enforce single biological condition across the sample sheet
    conditions = {row.get("condition", "") for row in samples if row.get("condition", "")}
    if len(conditions) > 1:
        errors.append(
            f"SimVerse v1 simulates a single biological condition per run; "
            f"samples.tsv specifies multiple conditions: {sorted(conditions)}"
        )

    # Validate sample read counts and consistent per-sample metadata
    for row in samples:
        ukey = unit_key(row)
        try:
            n_reads = int(row.get("n_reads", "0"))
            if n_reads <= 0:
                raise ValueError
        except (TypeError, ValueError):
            errors.append(f"Sample unit {ukey} n_reads must be a positive integer")

    # Validate active profiles
    active_profiles = config.get("profiles") or {}
    missing_profiles = [
        name for name in required_profiles(config) if name not in active_profiles
    ]
    if missing_profiles:
        errors.append(
            "Missing technical profile(s): "
            + ", ".join(missing_profiles)
            + ". Add each with: python config/bin/simflow.py add-profile <name>"
        )

    # Validate reference requirements
    ref = config.get("reference") or {}
    if not ref.get("fasta"):
        errors.append("reference.fasta is required")
    elif not (resolve_ref_path(config, str(ref["fasta"])) or Path("")).exists():
        warnings.append(f"Reference FASTA path does not exist yet: {ref['fasta']}")

    if not ref.get("gtf"):
        errors.append("reference.gtf is required")
    elif not (resolve_ref_path(config, str(ref["gtf"])) or Path("")).exists():
        warnings.append(f"Reference GTF path does not exist yet: {ref['gtf']}")

    ab_src = ref.get("abundance_source") or {}
    ab_mode = str(ab_src.get("mode", "table")).lower()
    if ab_mode not in {"table", "fastq", "uniform_test"}:
        errors.append("reference.abundance_source.mode must be table, fastq, or uniform_test")
    elif ab_mode == "table":
        if not ab_src.get("quant_file"):
            errors.append(
                "reference.abundance_source.quant_file is required when mode is 'table' "
                "(or set mode: uniform_test for synthetic testing)"
            )
        elif not (resolve_ref_path(config, str(ab_src["quant_file"])) or Path("")).exists():
            warnings.append(
                f"Empirical abundance table does not exist yet: {ab_src['quant_file']}"
            )
    elif ab_mode == "fastq":
        if not ab_src.get("fastq_1"):
            errors.append("reference.abundance_source.fastq_1 is required when mode is 'fastq'")

    ab_mod = _module(config, "abundance")
    if ab_mod.get("max_premrna_tpm_ratio") is not None:
        if float(ab_mod["max_premrna_tpm_ratio"]) < 0.0:
            errors.append("modules.abundance.max_premrna_tpm_ratio must be >= 0 (or null)")

    # Validate domain-specific regulatory settings
    if domain == "stability":
        base_cfg = reg.get("baseline") or {}
        bmode = str(base_cfg.get("mode", "mechanistic_m6a_codon"))
        if bmode not in {"mechanistic_m6a_codon", "fitted_ols", "none"}:
            errors.append(
                "stability baseline.mode must be mechanistic_m6a_codon, fitted_ols, or none"
            )
        if bmode == "fitted_ols" and not ref.get("measured_kdeg_table"):
            errors.append(
                "stability baseline.mode 'fitted_ols' requires reference.measured_kdeg_table"
            )
        if bmode == "mechanistic_m6a_codon":
            mparams = base_cfg.get("mechanistic_params") or {}
            if float(mparams.get("density_pseudolength_kb", 0.5)) <= 0:
                errors.append(
                    "stability baseline.mechanistic_params.density_pseudolength_kb must be > 0"
                )
            sc_pref = mparams.get("stop_codon_preference") or {}
            if isinstance(sc_pref, dict):
                if float(sc_pref.get("decay_length_nt", 400.0)) <= 0:
                    errors.append(
                        "stability stop_codon_preference.decay_length_nt must be > 0"
                    )
                if float(sc_pref.get("max_multiplier", 2.0)) <= 0:
                    errors.append(
                        "stability stop_codon_preference.max_multiplier must be > 0"
                    )
            m6a_sat = mparams.get("m6a_saturation") or {}
            if isinstance(m6a_sat, dict):
                sat_mode = str(m6a_sat.get("mode", "count_blend"))
                if sat_mode not in {"count_blend", "density_cap"}:
                    errors.append(
                        "stability m6a_saturation.mode must be count_blend or density_cap"
                    )
                if float(m6a_sat.get("half_sat", 25.0)) <= 0:
                    errors.append("stability m6a_saturation.half_sat must be > 0")
                bw = float(m6a_sat.get("blend_weight", 0.30))
                if not (0.0 <= bw <= 1.0):
                    errors.append(
                        "stability m6a_saturation.blend_weight must lie in [0, 1]"
                    )
        lnorm = str((reg.get("length_normalization") or {}).get("mode", "utr"))
        if lnorm not in {"none", "utr", "target"}:
            errors.append("stability length_normalization.mode must be none, utr, or target")
        cf_cfg = reg.get("counterfactuals") or {}
        if isinstance(cf_cfg, dict):
            mab = cf_cfg.get("motif_ablation") or {}
            if isinstance(mab, dict) and int(mab.get("n_scrambles", 20)) < 0:
                errors.append("stability counterfactuals.motif_ablation.n_scrambles must be >= 0")
            ush = cf_cfg.get("utr3_shuffle") or {}
            if isinstance(ush, dict) and int(ush.get("n_shuffles", 100)) < 0:
                errors.append("stability counterfactuals.utr3_shuffle.n_shuffles must be >= 0")

    if domain == "rbp_binding":
        factors = reg.get("factors") or {}
        if not isinstance(factors, dict) or not factors:
            errors.append("rbp_binding regulatory config must define at least one factor")
        else:
            for fname, fcfg in factors.items():
                if int(fcfg.get("footprint_nt", 6)) < 1:
                    errors.append(f"Factor {fname} footprint_nt must be >= 1")
                if float(fcfg.get("concentration", 1.0)) <= 0:
                    errors.append(f"Factor {fname} concentration must be > 0")

    if domain == "translation":
        solver = str((reg.get("elongation") or {}).get("solver", "analytic_queue"))
        if solver not in {"analytic_queue", "stochastic_tasep"}:
            errors.append("translation elongation.solver must be analytic_queue or stochastic_tasep")

    # Modality-specific checks
    if modality == "nrseq":
        kin = _module(config, "kinetics")
        if not _enabled(config, "kinetics"):
            errors.append("nrseq requires modules.kinetics.enabled: true")
        kmodel = str(kin.get("kinetic_model", "simple"))
        if kmodel not in {"simple", "two_step_ode"}:
            errors.append("modules.kinetics.kinetic_model must be simple or two_step_ode")
        labels = ((kin.get("recoding") or {}).get("labels")) or {}
        if not labels:
            errors.append("modules.kinetics.recoding.labels must define at least one label")
        for lname, lcfg in labels.items():
            mtype = str(lcfg.get("mut_type", ""))
            if mtype not in VALID_MUT_TYPES:
                errors.append(f"Label {lname} mut_type must be one of {sorted(VALID_MUT_TYPES)}")
        for row in samples:
            ltype = row.get("library_type", "")
            if ltype not in {"labeled", "unlabeled"}:
                errors.append(
                    f"NR-seq sample {unit_key(row)} library_type must be labeled or unlabeled"
                )
            try:
                tl = float(row.get("label_time_hr", "0"))
                if tl < 0 or (ltype == "labeled" and tl <= 0):
                    raise ValueError
            except ValueError:
                errors.append(
                    f"NR-seq sample {unit_key(row)} has invalid label_time_hr '{row.get('label_time_hr')}'"
                )
            act = [x.strip() for x in row.get("active_labels", "").split(",") if x.strip()]
            if ltype == "labeled" and not act:
                errors.append(f"Labeled NR-seq sample {unit_key(row)} must specify active_labels")
            unknown_lbls = sorted(set(act).difference(labels))
            if unknown_lbls:
                errors.append(
                    f"Sample {unit_key(row)} references undefined label(s): {', '.join(unknown_lbls)}"
                )

    elif modality == "eclip":
        if not _enabled(config, "clip_physics"):
            errors.append("eclip requires modules.clip_physics.enabled: true")
        known = set(sample_ids(samples))
        lib = _module(config, "library_prep")
        ib = lib.get("inline_barcodes") or {}
        demux_pooled = bool(ib.get("enabled", False)) and bool(ib.get("pool_raw_fastqs", True))
        pool_barcode_names: dict[tuple[str, str], str] = {}
        pool_barcode_seqs: dict[tuple[str, str], str] = {}

        for s_id, s_rows in units_by_sample(samples).items():
            ltypes = {r.get("library_type", "") for r in s_rows}
            if len(ltypes) != 1:
                errors.append(f"Sample {s_id} mixes library_type values")
                continue
            ltype = next(iter(ltypes))
            if ltype not in {"ip", "sm_input", "tag_control"}:
                errors.append(
                    f"eCLIP sample {s_id} library_type must be ip, sm_input, or tag_control"
                )
            controls = {r.get("input_sample_id", "") for r in s_rows}
            if len(controls) > 1:
                errors.append(f"Sample {s_id} has inconsistent input_sample_id across units")
            ctrl = next(iter(controls))
            if ltype != "ip" and ctrl:
                errors.append(f"Only IP samples may set input_sample_id: {s_id}")
            if ctrl:
                if ctrl == s_id or ctrl not in known:
                    errors.append(f"IP sample {s_id} has invalid input_sample_id '{ctrl}'")
                else:
                    ctrl_types = {r["library_type"] for r in units_by_sample(samples)[ctrl]}
                    if ctrl_types != {"sm_input"}:
                        errors.append(
                            f"IP sample {s_id} input_sample_id '{ctrl}' must be an sm_input"
                        )

        for row in samples:
            ukey = unit_key(row)
            try:
                barcodes = parse_inline_barcodes(row.get("inline_barcodes", ""))
            except ValueError as exc:
                errors.append(f"Sample unit {ukey}: {exc}")
                continue
            pool = row.get("pool_id", "")
            if demux_pooled and barcodes and not pool:
                errors.append(f"Barcoded unit {ukey} requires a pool_id when pool_raw_fastqs is true")
            if pool and demux_pooled and not barcodes:
                errors.append(f"Pooled unit {ukey} in pool '{pool}' must specify inline_barcodes")
            if pool:
                for bname, bseq in barcodes:
                    if (pool, bname) in pool_barcode_names and pool_barcode_names[(pool, bname)] != ukey:
                        errors.append(f"Duplicate barcode name {bname} in pool {pool}")
                    pool_barcode_names[(pool, bname)] = ukey
                    if (pool, bseq) in pool_barcode_seqs and pool_barcode_seqs[(pool, bseq)] != ukey:
                        errors.append(f"Duplicate barcode sequence {bseq} in pool {pool}")
                    pool_barcode_seqs[(pool, bseq)] = ukey

    elif modality == "mutational_profiling":
        deam = _module(config, "deaminase_physics")
        if not _enabled(config, "deaminase_physics"):
            errors.append("mutational_profiling requires modules.deaminase_physics.enabled: true")
        editors = deam.get("editors") or {}
        if not editors:
            errors.append("modules.deaminase_physics.editors must define at least one editor")
        factors = (reg.get("factors") or {}) if domain == "rbp_binding" else {}
        for ename, ecfg in editors.items():
            f_ref = str(ecfg.get("factor") or "")
            if f_ref not in factors:
                errors.append(
                    f"Editor '{ename}' references unknown factor '{f_ref}' (defined: {sorted(factors)})"
                )
            if str(ecfg.get("mut_type") or "") not in {"AG", "CT"}:
                errors.append(f"Editor '{ename}' mut_type must be AG or CT")
        for row in samples:
            if row.get("library_type") not in {"treated", "negative_control"}:
                errors.append(
                    f"Mutational profiling sample {unit_key(row)} library_type must be treated or negative_control"
                )

    elif modality == "riboseq":
        if not _enabled(config, "riboseq_physics"):
            errors.append("riboseq requires modules.riboseq_physics.enabled: true")
        for row in samples:
            if row.get("library_type") not in {"rpf", "rnaseq"}:
                errors.append(
                    f"Ribo-seq sample {unit_key(row)} library_type must be rpf or rnaseq"
                )

    # Library prep layout / UMI / strandedness checks
    if tier == "raw_fastq":
        lib = _module(config, "library_prep")
        layout = str(lib.get("layout", "paired")).lower()
        if layout not in {"paired", "single"}:
            errors.append("modules.library_prep.layout must be paired or single")
        strand = str(lib.get("strandedness", "reverse")).lower()
        if strand not in {"reverse", "forward", "unstranded"}:
            errors.append("modules.library_prep.strandedness must be reverse, forward, or unstranded")
        try:
            if int(lib.get("read_length", 100)) < 20:
                raise ValueError
        except (TypeError, ValueError):
            errors.append("modules.library_prep.read_length must be an integer >= 20")

        umi = lib.get("umi") or {}
        if isinstance(umi, dict) and umi.get("enabled", False):
            r1_u = umi.get("read1") or {}
            r2_u = umi.get("read2") or {}
            if layout == "single" and (r2_u.get("pattern") or r2_u.get("role") == "umi_only"):
                errors.append("R2 UMI configuration requires modules.library_prep.layout: paired")
            for rname, rcfg in (("read1", r1_u), ("read2", r2_u)):
                pat = str(rcfg.get("pattern") or "")
                if pat and not re.fullmatch(r"[NCX]+", pat):
                    errors.append(f"UMI {rname}.pattern must contain only N, C, or X")
                if str(rcfg.get("role", "biological")) not in {"biological", "umi_only"}:
                    errors.append(f"UMI {rname}.role must be biological or umi_only")

    if needs_rnaplfold(config):
        caches = (ref.get("caches") or {})
        acc_path = resolve_ref_path(config, str(caches.get("accessibility_cache") or ""))
        if acc_path is None or not acc_path.exists():
            warnings.append(
                "regulatory.structure.mode is 'rnaplfold' and accessibility_cache is absent; "
                "Snakemake will build it automatically via ViennaRNA."
            )

    return errors, warnings

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from samples import (
    fastq_paths_for_row,
    is_paired_run,
    parse_inline_barcodes,
    pool_groups,
    unit_key,
    unpooled_units,
)
from simverse.abundance import sample_replicate_read_probs
from simverse.engine.numba_kernels import (
    apply_molecule_substitutions_ascii,
    apply_site_specific_edits_ascii,
    generate_phred_and_sequencing_errors,
)
from simverse.io_utils import open_gzip_write
from simverse.transcriptome import TranscriptomeBundle, reverse_complement_dna

DNA_BASES = np.array(list("ACGT"))
SYNTHETIC_RRNA_CONTAMINANT = (
    "TACCTGGTTGATCCTGCCAGTAGCATATGCTTGTCTCAAAGATTAAGCCATGCATGTCTAAGTACGCACGGCCGGTACAGTGAAACTGCGAATGGCTCATTAAATCAGTTATGGTTCCTTTGGTCGCTCGCTCCTCTCCTACTTGGATAACTGTGGTAATTCTAGAGCTAATACATGCCGACGGGCGCTGACCCCCTTCGCGGGGGGGATGCGTGCATTTATCAGATCAAAACCAACCCGGTCAGCCCCT"
)


def _sample_umi_strings(pattern: str, n: int, rng: np.random.Generator) -> list[str]:
    if not pattern or n <= 0:
        return [""] * max(n, 0)
    k = len(pattern)
    mat = rng.choice(DNA_BASES, size=(n, k))
    return ["".join(row) for row in mat]


def _mutate_short_tag(seq: str, err_rate: float, rng: np.random.Generator) -> str:
    if not seq or err_rate <= 0.0:
        return seq
    chars = list(seq)
    for idx, ch in enumerate(chars):
        if rng.random() < err_rate:
            alts = [b for b in ("A", "C", "G", "T") if b != ch]
            chars[idx] = alts[int(rng.integers(0, len(alts)))]
    return "".join(chars)


def _slice_or_pad_read(template: str, read_len: int, adapter_fallback: str) -> str:
    if len(template) >= read_len:
        return template[:read_len]
    pad_src = adapter_fallback if adapter_fallback else "A" * read_len
    while len(template) < read_len:
        template = template + pad_src
    return template[:read_len]


def _construct_amplicon_mates(
    mol_dna: str,
    paired: bool,
    read_len_r1: int,
    read_len_r2: int,
    strandedness: str,
    r1_barcode: str,
    r2_barcode: str,
    r1_umi: str,
    r2_umi: str,
    r1_role: str,
    r2_role: str,
    r1_prefix: str,
    poly_a_tail: str,
    adapter_r1: str,
    adapter_r2: str,
    rng: np.random.Generator,
) -> tuple[str, str]:
    """Build exact sequenced R1 (and R2 if paired) strings from a sense 5'->3' cDNA molecule."""
    eff_strand = strandedness
    if eff_strand == "unstranded":
        eff_strand = "forward" if rng.random() < 0.5 else "reverse"

    ad1 = adapter_r1 or "AGATCGGAAGAGCACACGTCTGAACTCCAGTCAC"
    ad2 = adapter_r2 or "AGATCGGAAGAGCGTCGTGTAGGGAAAGAGTGT"

    if eff_strand == "reverse":
        # R1 is antisense (5'->3' of cDNA 1st strand); R2 is sense (5'->3' of original RNA)
        rc_mol = reverse_complement_dna(mol_dna)
        rc_r2_umi = reverse_complement_dna(r2_umi) if r2_umi else ""
        rc_r1_bc = reverse_complement_dna(r1_barcode) if r1_barcode else ""

        if r1_role == "umi_only":
            r1_full = r1_umi + ad1
        else:
            r1_full = r1_barcode + r1_umi + r1_prefix + rc_mol + rc_r2_umi + ad1
        r1_seq = _slice_or_pad_read(r1_full, read_len_r1, ad1)

        if not paired:
            return r1_seq, ""
        if r2_role == "umi_only":
            r2_full = r2_umi + ad2
        else:
            r2_full = r2_barcode + r2_umi + mol_dna + poly_a_tail + rc_r1_bc + ad2
        r2_seq = _slice_or_pad_read(r2_full, read_len_r2, ad2)
        return r1_seq, r2_seq

    # eff_strand == 'forward': R1 is sense (5'->3' of original RNA); R2 is antisense
    rc_mol = reverse_complement_dna(mol_dna)
    rc_r2_umi = reverse_complement_dna(r2_umi) if r2_umi else ""
    rc_r1_bc = reverse_complement_dna(r1_barcode) if r1_barcode else ""
    rc_r1_pref = reverse_complement_dna(r1_prefix) if r1_prefix else ""

    if r1_role == "umi_only":
        r1_full = r1_umi + ad1
    else:
        r1_full = r1_barcode + r1_umi + r1_prefix + mol_dna + poly_a_tail + rc_r2_umi + ad1
    r1_seq = _slice_or_pad_read(r1_full, read_len_r1, ad1)

    if not paired:
        return r1_seq, ""
    if r2_role == "umi_only":
        # e.g., Karimzadeh ecCLIP: R2 carries the 8-nt 5' UMI followed by adapter/template
        r2_full = r2_umi + rc_mol + ad2
    else:
        r2_full = r2_barcode + r2_umi + rc_mol + rc_r1_pref + rc_r1_bc + ad2
    r2_seq = _slice_or_pad_read(r2_full, read_len_r2, ad2)
    return r1_seq, r2_seq


def _generate_reads_for_unit(
    row: dict[str, str],
    bundle: TranscriptomeBundle,
    abundance_df: pd.DataFrame,
    latent_state: dict[str, Any],
    config: dict[str, Any],
    rng_seed: int,
) -> tuple[list[bytes], list[bytes], dict[str, Any]]:
    """Generate shuffled FASTQ byte records (R1_records, R2_records) and truth stats for one sample unit."""
    rng = np.random.default_rng(rng_seed)
    np.random.seed(int(rng.integers(1, 2**31 - 1)))

    modality = str(config.get("modality") or "")
    ukey = unit_key(row)
    target_reads = int(row["n_reads"])

    lib_cfg = (config.get("modules") or {}).get("library_prep") or {}
    paired = is_paired_run(config)
    strandedness = str(lib_cfg.get("strandedness", "reverse")).lower()
    base_read_len = int(lib_cfg.get("read_length", 100))

    # Modality read-length overrides (e.g., Ribo-seq RPF vs matched RNA-seq)
    if modality == "riboseq":
        ribo_phys = (config.get("modules") or {}).get("riboseq_physics") or {}
        if row.get("library_type") == "rpf":
            read_len_r1 = int(ribo_phys.get("rpf_read_length", base_read_len))
        else:
            read_len_r1 = int(ribo_phys.get("rnaseq_read_length", base_read_len))
    else:
        read_len_r1 = base_read_len
    read_len_r2 = read_len_r1

    # Profiles
    profiles = config.get("profiles") or {}
    frag_prof = (profiles.get(str(lib_cfg.get("profile_fragmentation") or "fragmentation")) or {}).get("params") or {}
    seq_prof_name = str(((config.get("modules") or {}).get("sequencing") or {}).get("profile") or "illumina_novaseq")
    seq_prof = (profiles.get(seq_prof_name) or {}).get("params") or {}

    pcr_cfg = lib_cfg.get("pcr_amplification") or {}
    pcr_enabled = bool(pcr_cfg.get("enabled", False))
    pcr_prof = (profiles.get(str(pcr_cfg.get("profile") or "pcr_umi")) or {}).get("params") or {}

    # Inline barcode & UMI configuration
    ib_cfg = lib_cfg.get("inline_barcodes") or {}
    ib_enabled = bool(ib_cfg.get("enabled", False))
    ib_read = str(ib_cfg.get("read", "R1")).upper()
    unit_barcodes = parse_inline_barcodes(row.get("inline_barcodes", "")) if ib_enabled else []

    umi_cfg = lib_cfg.get("umi") or {}
    umi_enabled = bool(umi_cfg.get("enabled", False))
    u1_cfg = (umi_cfg.get("read1") or {}) if umi_enabled else {}
    u2_cfg = (umi_cfg.get("read2") or {}) if umi_enabled else {}
    u1_pat = str(u1_cfg.get("pattern") or "")
    u2_pat = str(u2_cfg.get("pattern") or "")
    u1_role = str(u1_cfg.get("role", "biological"))
    u2_role = str(u2_cfg.get("role", "biological"))

    r1_prefix = str(lib_cfg.get("r1_5prime_prefix") or "").upper()
    poly_a_prob = float(lib_cfg.get("poly_a_tail_prob") or 0.0)
    ad_cfg = lib_cfg.get("adapters") or {}
    ad_enabled = bool(ad_cfg.get("enabled", True))
    ad1 = str(ad_cfg.get("read1") or "") if ad_enabled else ""
    ad2 = str(ad_cfg.get("read2") or "") if ad_enabled else ""

    # Determine number of unique founder cDNA molecules before PCR expansion
    mean_fam = float(pcr_prof.get("mean_family_size", 2.5))
    fam_disp = float(pcr_prof.get("family_dispersion", 1.2))
    max_fam = int(pcr_prof.get("max_family_size", 64))
    umi_err = float(pcr_prof.get("umi_error_rate", 0.002))
    bc_err = float(pcr_prof.get("barcode_error_rate", 0.0005))
    pcr_base_err = float(pcr_prof.get("pcr_base_error_rate", 0.0001))

    if not (
        pcr_enabled
        and str(pcr_prof.get("amplification_model", "negative_binomial")) != "none"
        and mean_fam > 1.05
    ):
        pcr_enabled = False

    # Phred parameters
    q_mode_const = str(seq_prof.get("quality_model", "markov_novaseq")) == "constant"
    const_phred = int(seq_prof.get("constant_phred", 40))
    r1_mean_q = float(seq_prof.get("r1_mean_phred", 36.0))
    r2_mean_q = float(seq_prof.get("r2_mean_phred", 34.0))
    q_decay = float(seq_prof.get("cycle_decay_slope", 0.035))
    err_scale = float(seq_prof.get("error_scale", 1.0))

    # Abundance & replicate dispersion
    ab_mod = (config.get("modules") or {}).get("abundance") or {}
    rep_disp = float(ab_mod.get("replicate_dispersion", 0.02))
    tids = abundance_df["transcript_id"].tolist()
    is_pre_arr = abundance_df["is_premrna"].to_numpy(dtype=bool)
    base_probs = abundance_df["read_prob"].to_numpy(dtype=np.float64)

    # Pre-fetch Ribo-seq offset tables if needed
    off5_dict = frag_prof.get("riboseq_5p_offsets") or {11: 0.10, 12: 0.76, 13: 0.14}
    off5_vals = np.array([int(k) for k in off5_dict.keys()], dtype=np.int32)
    off5_p = np.array([float(v) for v in off5_dict.values()], dtype=np.float64)
    off5_p /= off5_p.sum()

    off3_dict = frag_prof.get("riboseq_3p_offsets") or {16: 0.15, 17: 0.50, 18: 0.25, 19: 0.10}
    off3_vals = np.array([int(k) for k in off3_dict.keys()], dtype=np.int32)
    off3_p = np.array([float(v) for v in off3_dict.values()], dtype=np.float64)
    off3_p /= off3_p.sum()

    # Modality-specific molecule sampling setup
    is_rpf = modality == "riboseq" and row.get("library_type") == "rpf"
    rrna_frac = 0.0
    if is_rpf:
        ribo_phys = (config.get("modules") or {}).get("riboseq_physics") or {}
        rrna_frac = float(ribo_phys.get("contaminant_rrna_fraction", 0.15))
        psite_map: dict[str, np.ndarray] = latent_state["psite_weights_by_tx"]
        rpf_masses = np.array(
            [
                0.0
                if is_p
                else float(abundance_df["tpm"].iloc[i]) * float(psite_map[tid].sum())
                for i, (tid, is_p) in enumerate(zip(tids, is_pre_arr))
            ],
            dtype=np.float64,
        )
        mol_probs = (
            sample_replicate_read_probs(rpf_masses / rpf_masses.sum(), rep_disp, rng)
            if rpf_masses.sum() > 0
            else sample_replicate_read_probs(base_probs, rep_disp, rng)
        )
    elif modality == "eclip":
        clip_cfg = (config.get("modules") or {}).get("clip_physics") or {}
        clip_profs: dict[str, tuple[np.ndarray, np.ndarray]] = latent_state["clip_profiles_by_tx"]
        ltype = row.get("library_type", "ip")
        sig_frac = (
            float(clip_cfg.get("ip_signal_fraction", 0.72))
            if ltype == "ip"
            else (
                float(clip_cfg.get("sminput_signal_leakage", 0.03))
                if ltype == "sm_input"
                else 0.0
            )
        )
        # Transcript selection weights reflect integrated IP vs background mass
        clip_masses = np.zeros(len(tids), dtype=np.float64)
        for i, tid in enumerate(tids):
            if tid in clip_profs:
                ip_w, bg_w = clip_profs[tid]
                tpm_i = float(abundance_df["tpm"].iloc[i])
                clip_masses[i] = tpm_i * float(sig_frac * ip_w.sum() + (1.0 - sig_frac) * bg_w.sum())
        mol_probs = (
            sample_replicate_read_probs(clip_masses / clip_masses.sum(), rep_disp, rng)
            if clip_masses.sum() > 0
            else sample_replicate_read_probs(base_probs, rep_disp, rng)
        )
    else:
        mol_probs = sample_replicate_read_probs(base_probs, rep_disp, rng)

    valid_tx_mask = np.ones(len(tids), dtype=bool)
    for i, tid in enumerate(tids):
        rec = bundle.transcripts.get(tid)
        if rec is None or rec.length < 20:
            valid_tx_mask[i] = False
        elif is_rpf:
            ps_w = latent_state["psite_weights_by_tx"].get(tid)
            if ps_w is None or ps_w.sum() <= 0:
                valid_tx_mask[i] = False
    mol_probs = np.where(valid_tx_mask, mol_probs, 0.0)
    prob_sum = float(mol_probs.sum())
    if prob_sum > 0:
        mol_probs = mol_probs / prob_sum

    # Fragmentation parameters
    ins_mean = float(frag_prof.get("insert_mean", 220.0))
    ins_sd = float(frag_prof.get("insert_sd", 45.0))
    ins_min = int(frag_prof.get("insert_min", 60))
    ins_max = int(frag_prof.get("insert_max", 600))

    clip_mean = float(frag_prof.get("clip_insert_mean", 55.0))
    clip_sd = float(frag_prof.get("clip_insert_sd", 18.0))
    clip_min = int(frag_prof.get("clip_insert_min", 20))
    clip_max = int(frag_prof.get("clip_insert_max", 140))

    # NR-seq label config
    kin_mod = (config.get("modules") or {}).get("kinetics") or {}
    nr_labels_cfg = ((kin_mod.get("recoding") or {}).get("labels")) or {}
    nr_active_labels = (
        [x.strip() for x in row.get("active_labels", "").split(",") if x.strip()]
        if (modality == "nrseq" and row.get("library_type") == "labeled")
        else []
    )
    nr_tl = float(row.get("label_time_hr", 0.0))
    fn_col = f"fn_tl_{nr_tl:g}h"
    fn_array = (
        latent_state["kinetics_df"][fn_col].to_numpy(dtype=np.float64)
        if (modality == "nrseq" and nr_active_labels and fn_col in latent_state["kinetics_df"].columns)
        else np.zeros(len(tids), dtype=np.float64)
    )

    r1_records: list[bytes] = []
    r2_records: list[bytes] = []
    read_counter = 0
    unique_molecules_emitted = 0
    new_molecules_emitted = 0
    truncated_clip_molecules = 0

    def emit_molecule_family(
        mol_dna_str: str,
        header_tag: str,
    ) -> int:
        nonlocal read_counter, unique_molecules_emitted
        if len(mol_dna_str) < 15:
            return 0

        unique_molecules_emitted += 1
        u1_orig = _sample_umi_strings(u1_pat, 1, rng)[0] if u1_pat else ""
        u2_orig = _sample_umi_strings(u2_pat, 1, rng)[0] if u2_pat else ""

        bc_name, bc_seq = "", ""
        if unit_barcodes:
            bc_name, bc_seq = unit_barcodes[int(rng.integers(0, len(unit_barcodes)))]

        poly_a = "A" * int(rng.integers(12, 28)) if (poly_a_prob > 0 and rng.random() < poly_a_prob) else ""

        if pcr_enabled:
            # Shifted NB >= 1 clone count
            p_nb = fam_disp / (fam_disp + max(mean_fam - 1.0, 0.1))
            clones = min(1 + int(rng.negative_binomial(fam_disp, p_nb)), max_fam)
        else:
            clones = 1

        for clone_idx in range(clones):
            cur_mol = mol_dna_str
            cur_u1 = u1_orig
            cur_u2 = u2_orig
            cur_bc = bc_seq
            if clone_idx > 0:
                if pcr_base_err > 0:
                    cur_mol = _mutate_short_tag(cur_mol, pcr_base_err, rng)
                cur_u1 = _mutate_short_tag(cur_u1, umi_err, rng)
                cur_u2 = _mutate_short_tag(cur_u2, umi_err, rng)
                cur_bc = _mutate_short_tag(cur_bc, bc_err, rng)

            r1_bc = cur_bc if ib_read == "R1" else ""
            r2_bc = cur_bc if ib_read == "R2" else ""

            r1_s, r2_s = _construct_amplicon_mates(
                mol_dna=cur_mol,
                paired=paired,
                read_len_r1=read_len_r1,
                read_len_r2=read_len_r2,
                strandedness=strandedness,
                r1_barcode=r1_bc,
                r2_barcode=r2_bc,
                r1_umi=cur_u1,
                r2_umi=cur_u2,
                r1_role=u1_role,
                r2_role=u2_role,
                r1_prefix=r1_prefix,
                poly_a_tail=poly_a,
                adapter_r1=ad1,
                adapter_r2=ad2,
                rng=rng,
            )

            r1_b = np.frombuffer(r1_s.encode("ascii"), dtype=np.uint8).copy()
            q1_b = np.empty(len(r1_b), dtype=np.uint8)
            generate_phred_and_sequencing_errors(
                r1_b, q1_b, r1_mean_q, q_decay, err_scale, q_mode_const, const_phred
            )

            read_counter += 1
            bc_note = f":BC={bc_name}" if bc_name else ""
            qname = f"@{ukey}:r{read_counter}:{header_tag}{bc_note}"
            r1_records.append(
                f"{qname}\n{r1_b.tobytes().decode('ascii')}\n+\n{q1_b.tobytes().decode('ascii')}\n".encode(
                    "ascii"
                )
            )

            if paired:
                r2_b = np.frombuffer(r2_s.encode("ascii"), dtype=np.uint8).copy()
                q2_b = np.empty(len(r2_b), dtype=np.uint8)
                generate_phred_and_sequencing_errors(
                    r2_b, q2_b, r2_mean_q, q_decay, err_scale, q_mode_const, const_phred
                )
                r2_records.append(
                    f"{qname}\n{r2_b.tobytes().decode('ascii')}\n+\n{q2_b.tobytes().decode('ascii')}\n".encode(
                        "ascii"
                    )
                )
        return clones

    # 1. Contaminant rRNA reads (if Ribo-seq rpf)
    n_rrna_target = min(target_reads, int(round(target_reads * rrna_frac))) if rrna_frac > 0 else 0
    if n_rrna_target > 0:
        while len(r1_records) < n_rrna_target:
            deficit_rrna = n_rrna_target - len(r1_records)
            n_rrna_batch = (
                max(1, int(np.ceil(deficit_rrna / max(mean_fam, 1.0))))
                if pcr_enabled
                else deficit_rrna
            )
            for _ in range(n_rrna_batch):
                start = int(rng.integers(0, len(SYNTHETIC_RRNA_CONTAMINANT) - 32))
                ln = int(rng.integers(27, 34))
                emit_molecule_family(
                    SYNTHETIC_RRNA_CONTAMINANT[start : start + ln], "rRNA_contaminant"
                )
        if len(r1_records) > n_rrna_target:
            perm_r = rng.permutation(len(r1_records))[:n_rrna_target]
            r1_records = [r1_records[i] for i in perm_r]
            if paired:
                r2_records = [r2_records[i] for i in perm_r]

    # Pre-fetch eCLIP physics constants if needed
    clip_cfg = (config.get("modules") or {}).get("clip_physics") or {}
    p_trunc = float(clip_cfg.get("rt_truncation_prob", 0.80))
    p_del = float(clip_cfg.get("readthrough_deletion_prob", 0.04))
    rt_mut_type = str(clip_cfg.get("readthrough_mut_type", "none"))
    rt_mut_prob = float(clip_cfg.get("readthrough_mut_prob", 0.0))
    ltype_clip = row.get("library_type", "ip")
    sig_f_clip = (
        float(clip_cfg.get("ip_signal_fraction", 0.72))
        if ltype_clip == "ip"
        else (
            float(clip_cfg.get("sminput_signal_leakage", 0.03))
            if ltype_clip == "sm_input"
            else 0.0
        )
    )

    # 2. Transcriptome & Pre-mRNA molecules: draw exact deficit batches across all transcripts
    #    without mid-pass truncation so no transcript is ever artificially dropped out.
    stalled_passes = 0
    while len(r1_records) < target_reads and prob_sum > 0:
        prev_len = len(r1_records)
        deficit_reads = target_reads - prev_len
        n_batch_mols = (
            max(1, int(np.ceil(deficit_reads / max(mean_fam, 1.0))))
            if pcr_enabled
            else deficit_reads
        )
        mol_counts_per_tx = rng.multinomial(n_batch_mols, mol_probs)
        active_tx = np.flatnonzero(mol_counts_per_tx)
        if len(active_tx) > 1:
            active_tx = rng.permutation(active_tx)

        for i_tx_np in active_tx:
            i_tx = int(i_tx_np)
            m_cnt = int(mol_counts_per_tx[i_tx])
            tid = tids[i_tx]
            rec = bundle.transcripts[tid]
            tx_len = rec.length

            base_dna_bytes = np.frombuffer(rec.dna_sequence.encode("ascii"), dtype=np.uint8)
            tx_vars = bundle.tx_variants.get(tid, [])

            # Pre-fetch modality per-transcript structures
            if is_rpf:
                ps_w = latent_state["psite_weights_by_tx"][tid]
                ps_prob = ps_w / ps_w.sum()
                chosen_psites = rng.choice(tx_len, size=m_cnt, p=ps_prob)
                d5_draws = rng.choice(off5_vals, size=m_cnt, p=off5_p)
                d3_draws = rng.choice(off3_vals, size=m_cnt, p=off3_p)
            elif modality == "eclip":
                ip_w, bg_w = latent_state["clip_profiles_by_tx"].get(
                    tid, (np.ones(tx_len), np.ones(tx_len))
                )
                xl_mix = sig_f_clip * ip_w + (1.0 - sig_f_clip) * bg_w
                xl_prob = (
                    xl_mix / xl_mix.sum()
                    if xl_mix.sum() > 0
                    else np.full(tx_len, 1.0 / tx_len)
                )
                chosen_xls = rng.choice(tx_len, size=m_cnt, p=xl_prob)

            for m_i in range(m_cnt):
                # Fragment selection
                if is_rpf:
                    ps = int(chosen_psites[m_i])
                    f_start = max(0, ps - int(d5_draws[m_i]))
                    f_end = min(tx_len, ps + int(d3_draws[m_i]))
                    if f_end - f_start < 18:
                        continue
                    tag = f"{tid}:psite={ps}:{f_start}-{f_end}"
                    mol_bytes = base_dna_bytes[f_start:f_end].copy()
                elif modality == "eclip":
                    xl_pos = int(chosen_xls[m_i])
                    ins_l = int(np.clip(rng.normal(clip_mean, clip_sd), clip_min, clip_max))
                    f_end = min(tx_len, xl_pos + ins_l)
                    is_trunc = rng.random() < p_trunc
                    if is_trunc:
                        # RT stops 1 nt downstream of crosslink -> sense 5' starts at xl_pos + 1
                        f_start = min(xl_pos + 1, f_end)
                    else:
                        # Read-through upstream of xl_pos
                        up_ext = int(rng.integers(8, 35))
                        f_start = max(0, xl_pos - up_ext)
                    if f_end - f_start < 18:
                        f_end = min(tx_len, f_start + 25)
                    if f_end - f_start < 16:
                        continue
                    if is_trunc:
                        truncated_clip_molecules += 1
                    mol_bytes = base_dna_bytes[f_start:f_end].copy()
                    # Read-through scar (PAR-CLIP T->C or micro-deletion)
                    rel_xl = xl_pos - f_start
                    if not is_trunc and 0 <= rel_xl < len(mol_bytes):
                        if (
                            rt_mut_type == "TC"
                            and mol_bytes[rel_xl] == ord("T")
                            and rng.random() < rt_mut_prob
                        ):
                            mol_bytes[rel_xl] = ord("C")
                        elif (
                            rt_mut_type == "GA"
                            and mol_bytes[rel_xl] == ord("G")
                            and rng.random() < rt_mut_prob
                        ):
                            mol_bytes[rel_xl] = ord("A")
                        elif p_del > 0 and rng.random() < p_del and len(mol_bytes) > 20:
                            mol_bytes = np.delete(mol_bytes, rel_xl)
                    tag = f"{tid}:xl={xl_pos}:trunc={int(is_trunc)}:{f_start}-{f_end}"
                else:
                    ins_l = int(np.clip(rng.normal(ins_mean, ins_sd), ins_min, min(ins_max, tx_len)))
                    max_s = max(0, tx_len - ins_l)
                    f_start = int(rng.integers(0, max_s + 1))
                    f_end = min(tx_len, f_start + ins_l)
                    mol_bytes = base_dna_bytes[f_start:f_end].copy()
                    tag = f"{tid}:{f_start}-{f_end}"

                # Apply diploid variants phased across the molecule
                if tx_vars:
                    use_alt_hap = rng.random() < 0.5
                    for v_pos, v_alt, v_prob in tx_vars:
                        if f_start <= v_pos < f_start + len(mol_bytes):
                            if v_prob >= 0.999 or use_alt_hap:
                                mol_bytes[v_pos - f_start] = ord(v_alt)

                # Apply molecule-level nucleotide recoding / deamination BEFORE mate slicing!
                if modality == "nrseq":
                    is_new = (len(nr_active_labels) > 0) and (rng.random() < fn_array[i_tx])
                    dropped_by_4su = False
                    for lname, lcfg in nr_labels_cfg.items():
                        mtype = str(lcfg.get("mut_type", "TC"))
                        from_b = np.uint8(ord(mtype[0]))
                        to_b = np.uint8(ord(mtype[1]))
                        if is_new and lname in nr_active_labels:
                            p_mean = float(lcfg.get("p_new_mean", 0.055))
                            conc = float(lcfg.get("p_new_concentration") or 0.0)
                            if conc > 0:
                                a_b = max(p_mean * conc, 1e-3)
                                b_b = max((1.0 - p_mean) * conc, 1e-3)
                                p_mol = float(rng.beta(a_b, b_b))
                            else:
                                p_mol = p_mean
                        else:
                            p_mol = float(lcfg.get("p_old", 0.0015))
                        n_conv = apply_molecule_substitutions_ascii(mol_bytes, from_b, to_b, p_mol)
                        drop_p = float(lcfg.get("dropout_per_conv") or 0.0)
                        if drop_p > 0 and n_conv > 0:
                            if rng.random() > ((1.0 - drop_p) ** n_conv):
                                dropped_by_4su = True
                                break
                    if dropped_by_4su:
                        continue
                    if is_new:
                        new_molecules_emitted += 1
                    tag = f"{tag}:new={int(is_new)}"

                elif modality == "mutational_profiling":
                    is_treated = row.get("library_type") == "treated"
                    tx_edits = latent_state["edit_profiles_by_tx"].get(tid, {})
                    for mtype, (p_tr, p_ct) in tx_edits.items():
                        probs = p_tr if is_treated else p_ct
                        apply_site_specific_edits_ascii(
                            mol_bytes,
                            f_start,
                            probs,
                            np.uint8(ord(mtype[0])),
                            np.uint8(ord(mtype[1])),
                        )

                emit_molecule_family(mol_bytes.tobytes().decode("ascii"), tag)

        if len(r1_records) == prev_len:
            stalled_passes += 1
            if stalled_passes >= 32:
                break
        else:
            stalled_passes = 0

    # Shuffle read order identically across R1 and R2 (and subsample uniformly if PCR slightly overshot target_reads)
    n_generated = len(r1_records)
    if n_generated > 1:
        perm = rng.permutation(n_generated)
        if n_generated > target_reads:
            perm = perm[:target_reads]
        r1_records = [r1_records[i] for i in perm]
        if paired:
            r2_records = [r2_records[i] for i in perm]
    n_out = len(r1_records)

    stats = {
        "unit": ukey,
        "sample_id": row["sample_id"],
        "requested_reads": target_reads,
        "emitted_reads": n_out,
        "unique_molecules": unique_molecules_emitted,
        "new_molecules": new_molecules_emitted,
        "truncated_clip_molecules": truncated_clip_molecules,
    }
    return r1_records, r2_records, stats


def _write_records_gzip(path: str | Path, records: list[bytes]) -> None:
    with open_gzip_write(path) as handle:
        # Write in 16k-record blocks for minimal syscall overhead
        step = 16384
        for i in range(0, len(records), step):
            handle.write(b"".join(records[i : i + step]))


def simulate_fastqs(
    bundle: TranscriptomeBundle,
    abundance_df: pd.DataFrame,
    latent_state: dict[str, Any],
    config: dict[str, Any],
    samples: list[dict[str, str]],
    out_dir: Path,
    target_unit: str | None = None,
    target_pool: str | None = None,
) -> list[dict[str, Any]]:
    """Simulate raw FASTQ.gz files for one unit, one multiplexed barcode pool, or the entire run."""
    seed = int(config.get("seed", 42))
    paired = is_paired_run(config)
    res_str = out_dir.as_posix()
    all_stats: list[dict[str, Any]] = []

    unit_index_map = {unit_key(r): idx for idx, r in enumerate(samples)}
    pools = pool_groups(config, samples)
    solo_units = set(unpooled_units(config, samples))

    # 1. Multiplexed inline-barcode pools (e.g., ENCODE eCLIP raw pools)
    for pool_id, p_rows in sorted(pools.items()):
        if target_unit is not None:
            continue
        if target_pool is not None and pool_id != target_pool:
            continue
        merged_r1: list[bytes] = []
        merged_r2: list[bytes] = []
        for r in p_rows:
            idx = unit_index_map[unit_key(r)]
            r1_rec, r2_rec, st = _generate_reads_for_unit(
                r, bundle, abundance_df, latent_state, config, seed + 5000 + idx * 97
            )
            merged_r1.extend(r1_rec)
            merged_r2.extend(r2_rec)
            st["pool_id"] = pool_id
            all_stats.append(st)

        # Shuffle multiplexed pool together so barcodes are interleaved just like an Illumina lane
        rng_pool = np.random.default_rng(seed + abs(hash(pool_id)) % 100000)
        perm = rng_pool.permutation(len(merged_r1))
        merged_r1 = [merged_r1[i] for i in perm]
        if paired:
            merged_r2 = [merged_r2[i] for i in perm]

        out_r1, out_r2 = fastq_paths_for_row(config, samples, p_rows[0], res_str)
        _write_records_gzip(out_r1, merged_r1)
        if paired and out_r2:
            _write_records_gzip(out_r2, merged_r2)

    # 2. Dedicated per-unit FASTQ files
    for r in samples:
        ukey = unit_key(r)
        if ukey not in solo_units:
            continue
        if target_pool is not None:
            continue
        if target_unit is not None and ukey != target_unit:
            continue

        idx = unit_index_map[ukey]
        r1_rec, r2_rec, st = _generate_reads_for_unit(
            r, bundle, abundance_df, latent_state, config, seed + 5000 + idx * 97
        )
        out_r1, out_r2 = fastq_paths_for_row(config, samples, r, res_str)
        _write_records_gzip(out_r1, r1_rec)
        if paired and out_r2:
            _write_records_gzip(out_r2, r2_rec)
        all_stats.append(st)

    return all_stats

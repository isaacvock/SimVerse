from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from samples import unit_key
from simverse.abundance import sample_replicate_read_probs
from simverse.io_utils import write_stranded_signal_tracks, write_table
from simverse.transcriptome import TranscriptomeBundle


def simulate_tier2_counts_and_tracks(
    bundle: TranscriptomeBundle,
    abundance_df: pd.DataFrame,
    latent_state: dict[str, Any],
    config: dict[str, Any],
    samples: list[dict[str, str]],
    out_dir: Path,
) -> dict[str, str]:
    """Fast FASTQ-free count & pileup sampling directly from technical distributions."""
    modality = str(config.get("modality") or "")
    seed = int(config.get("seed", 42))
    ab_mod = (config.get("modules") or {}).get("abundance") or {}
    dispersion = float(ab_mod.get("replicate_dispersion", 0.02))
    read_len = int(((config.get("modules") or {}).get("library_prep") or {}).get("read_length", 100))

    counts_dir = out_dir / "counts"
    counts_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, str] = {}

    tids = abundance_df["transcript_id"].tolist()
    gids = abundance_df["gene_id"].tolist()
    is_pre_arr = abundance_df["is_premrna"].to_numpy(dtype=bool)
    base_probs = abundance_df["read_prob"].to_numpy(dtype=np.float64)

    tx_count_cols: dict[str, Any] = {
        "transcript_id": tids,
        "gene_id": gids,
        "is_premrna": is_pre_arr,
    }
    nrseq_cb_rows: list[dict[str, Any]] = []
    riboseq_rows: list[dict[str, Any]] = []

    for s_idx, row in enumerate(samples):
        ukey = unit_key(row)
        sname = row["sample_id"]
        n_reads = int(row["n_reads"])
        rng = np.random.default_rng(seed + 1000 + s_idx * 37)

        # Modality-specific sampling weights
        if modality == "riboseq" and row.get("library_type") == "rpf":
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
            rpf_prob = (
                rpf_masses / rpf_masses.sum()
                if rpf_masses.sum() > 0
                else base_probs
            )
            rrna_frac = float(
                ((config.get("modules") or {}).get("riboseq_physics") or {}).get(
                    "contaminant_rrna_fraction", 0.15
                )
            )
            eff_reads = int(round(n_reads * (1.0 - rrna_frac)))
            rep_probs = sample_replicate_read_probs(rpf_prob, dispersion, rng)
            sampled_counts = rng.multinomial(max(eff_reads, 0), rep_probs)
        else:
            rep_probs = sample_replicate_read_probs(base_probs, dispersion, rng)
            sampled_counts = rng.multinomial(n_reads, rep_probs)

        tx_count_cols[ukey] = sampled_counts

        # Modality-specific Tier-2 tables
        if modality == "nrseq":
            kin_df: pd.DataFrame = latent_state["kinetics_df"]
            kin_mod = (config.get("modules") or {}).get("kinetics") or {}
            labels_cfg = ((kin_mod.get("recoding") or {}).get("labels")) or {}
            ltype = row.get("library_type", "labeled")
            tl = float(row.get("label_time_hr", 0.0))
            fn_col = f"fn_tl_{tl:g}h"
            fn_vec = (
                kin_df[fn_col].to_numpy(dtype=np.float64)
                if (ltype == "labeled" and fn_col in kin_df.columns)
                else np.zeros(len(kin_df), dtype=np.float64)
            )
            active_lbls = (
                [x.strip() for x in row.get("active_labels", "").split(",") if x.strip()]
                if ltype == "labeled"
                else []
            )
            # Sample EZbakR-compatible cB summary rows (focusing on primary TC and optional GA)
            primary_lbl = next(iter(labels_cfg.keys()))
            l_cfg = labels_cfg[primary_lbl]
            p_new = float(l_cfg.get("p_new_mean", 0.055))
            conc = float(l_cfg.get("p_new_concentration") or 0.0)
            p_old = float(l_cfg.get("p_old", 0.0015))
            mut_col = str(l_cfg.get("mut_type", "TC"))
            ref_nt = "T" if mut_col == "TC" else "G"
            is_active = primary_lbl in active_lbls

            for i_tx, r_cnt in enumerate(sampled_counts):
                if r_cnt <= 0:
                    continue
                tid = tids[i_tx]
                rec = bundle.transcripts[tid]
                # Expected mutable bases per read (or PE pair) on this transcript
                base_frac = max(rec.dna_sequence.count(ref_nt) / max(rec.length, 1), 0.05)
                n_mut_opp = max(1, int(round(read_len * base_frac)))
                fn_i = fn_vec[i_tx] if is_active else 0.0
                n_new_reads = rng.binomial(int(r_cnt), fn_i) if fn_i > 0 else 0
                n_old_reads = int(r_cnt) - n_new_reads

                conv_counts: Counter[int] = Counter()
                if n_new_reads > 0:
                    if conc > 0:
                        a_b = max(p_new * conc, 1e-3)
                        b_b = max((1.0 - p_new) * conc, 1e-3)
                        p_mols = rng.beta(a_b, b_b, size=n_new_reads)
                        new_muts = rng.binomial(n_mut_opp, p_mols)
                    else:
                        new_muts = rng.binomial(n_mut_opp, p_new, size=n_new_reads)
                    conv_counts.update(int(x) for x in new_muts)
                if n_old_reads > 0:
                    old_muts = rng.binomial(n_mut_opp, p_old, size=n_old_reads)
                    conv_counts.update(int(x) for x in old_muts)

                for k_mut, n_obs in sorted(conv_counts.items()):
                    nrseq_cb_rows.append(
                        {
                            "sample": sname,
                            "unit_id": row["unit_id"],
                            "transcript_id": tid,
                            "gene_id": rec.gene_id,
                            "is_premrna": rec.is_premrna,
                            f"n{ref_nt}": n_mut_opp,
                            mut_col: k_mut,
                            "n": n_obs,
                        }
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
            xl_by_strand: dict[str, dict[str, dict[int, float]]] = {"+": {}, "-": {}}
            for i_tx, r_cnt in enumerate(sampled_counts):
                if r_cnt <= 0:
                    continue
                tid = tids[i_tx]
                if tid not in clip_profs:
                    continue
                rec = bundle.transcripts[tid]
                ip_w, bg_w = clip_profs[tid]
                mix_w = sig_frac * ip_w + (1.0 - sig_frac) * bg_w
                w_sum = mix_w.sum()
                if w_sum <= 0:
                    continue
                chosen_tx_pos = rng.choice(len(mix_w), size=int(r_cnt), p=mix_w / w_sum)
                uniq_p, uniq_c = np.unique(chosen_tx_pos, return_counts=True)
                g_pos = rec.tx_array_to_genomic(uniq_p)
                cmap = xl_by_strand[rec.strand].setdefault(rec.chrom, {})
                for gp, cnt in zip(g_pos, uniq_c):
                    gp_i = int(gp)
                    cmap[gp_i] = cmap.get(gp_i, 0.0) + float(cnt)

            formatted_xl: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {"+": {}, "-": {}}
            for st in ("+", "-"):
                for chrom, pdict in xl_by_strand[st].items():
                    ks = np.array(sorted(pdict.keys()), dtype=np.int64)
                    vs = np.array([pdict[k] for k in ks], dtype=np.float64)
                    formatted_xl[st][chrom] = (ks, vs)
            write_stranded_signal_tracks(
                counts_dir / "crosslinks" / ukey,
                bundle.chrom_sizes,
                formatted_xl,
                emit_bedgraph=True,
            )

        elif modality == "mutational_profiling":
            # Emit SnakeVerse-formatted per_base/<sample>.tsv.gz (chrom, pos, strand, ref_base, depth, A, C, G, T)
            edit_profs: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = latent_state["edit_profiles_by_tx"]
            is_treated = row.get("library_type") == "treated"
            pileup: dict[tuple[str, int, str, str], np.ndarray] = {}
            base_idx = {"A": 0, "C": 1, "G": 2, "T": 3}

            for i_tx, r_cnt in enumerate(sampled_counts):
                if r_cnt <= 0:
                    continue
                tid = tids[i_tx]
                rec = bundle.transcripts[tid]
                if rec.length == 0:
                    continue
                # Uniformly distribute fragment coverage across transcript positions
                mean_cov = max(1, int(round((r_cnt * read_len) / max(rec.length, 1))))
                tx_edits = edit_profs.get(tid, {})
                var_map = {vp: (valt, vprob) for vp, valt, vprob in bundle.tx_variants.get(tid, [])}

                # Sample active candidate positions (edited sites + planted SNPs + subsampled background)
                interesting = set(var_map.keys())
                for mtype, (pt, pc) in tx_edits.items():
                    arr = pt if is_treated else pc
                    interesting.update(int(x) for x in np.flatnonzero(arr >= 0.005))
                # Also include every 25th base so unedited reference positions are represented
                interesting.update(range(0, rec.length, 25))
                pos_arr = np.array(sorted(interesting), dtype=np.int64)
                g_arr = rec.tx_array_to_genomic(pos_arr)

                for tp, gp in zip(pos_arr, g_arr):
                    tp_i, gp_i = int(tp), int(gp)
                    ref_b = rec.dna_sequence[tp_i]
                    if ref_b not in base_idx:
                        continue
                    depth = int(rng.poisson(mean_cov))
                    if depth <= 0:
                        continue
                    key = (rec.chrom, gp_i + 1, rec.strand, ref_b)
                    counts_4 = pileup.setdefault(key, np.zeros(4, dtype=np.int64))

                    # Check diploid SNP first
                    rem = depth
                    if tp_i in var_map:
                        alt_b, alt_p = var_map[tp_i]
                        n_alt = int(rng.binomial(rem, alt_p))
                        counts_4[base_idx[alt_b]] += n_alt
                        rem -= n_alt

                    # Apply deaminase editing on remaining reference-allele molecules
                    edited_n = 0
                    if ref_b == "A" and "AG" in tx_edits:
                        p_e = float(tx_edits["AG"][0 if is_treated else 1][tp_i])
                        edited_n = int(rng.binomial(rem, p_e))
                        counts_4[base_idx["G"]] += edited_n
                    elif ref_b == "C" and "CT" in tx_edits:
                        p_e = float(tx_edits["CT"][0 if is_treated else 1][tp_i])
                        edited_n = int(rng.binomial(rem, p_e))
                        counts_4[base_idx["T"]] += edited_n
                    counts_4[base_idx[ref_b]] += rem - edited_n

            pb_rows = [
                {
                    "chrom": ch,
                    "pos": p1,
                    "strand": st,
                    "ref_base": rb,
                    "depth": int(c4.sum()),
                    "A": int(c4[0]),
                    "C": int(c4[1]),
                    "G": int(c4[2]),
                    "T": int(c4[3]),
                }
                for (ch, p1, st, rb), c4 in sorted(pileup.items())
            ]
            pb_df = pd.DataFrame(
                pb_rows,
                columns=["chrom", "pos", "strand", "ref_base", "depth", "A", "C", "G", "T"],
            )
            pb_out = counts_dir / "per_base" / f"{sname}.tsv.gz"
            write_table(pb_df, pb_out, sep="\t")
            written[f"per_base_{sname}"] = pb_out.as_posix()

        elif modality == "riboseq":
            for i_tx, r_cnt in enumerate(sampled_counts):
                riboseq_rows.append(
                    {
                        "sample_id": sname,
                        "unit_id": row["unit_id"],
                        "library_type": row["library_type"],
                        "transcript_id": tids[i_tx],
                        "gene_id": gids[i_tx],
                        "count": int(r_cnt),
                    }
                )

    tx_counts_df = pd.DataFrame(tx_count_cols)
    sample_cols = [unit_key(r) for r in samples]
    gene_counts_df = (
        tx_counts_df.loc[~tx_counts_df["is_premrna"]]
        .groupby("gene_id", as_index=False)[sample_cols]
        .sum()
    )
    write_table(tx_counts_df, counts_dir / "transcript_counts.tsv.gz")
    write_table(gene_counts_df, counts_dir / "gene_counts.tsv.gz")
    written["transcript_counts"] = (counts_dir / "transcript_counts.tsv.gz").as_posix()
    written["gene_counts"] = (counts_dir / "gene_counts.tsv.gz").as_posix()

    if nrseq_cb_rows:
        cb_path = counts_dir / "nrseq_cB.tsv.gz"
        write_table(pd.DataFrame(nrseq_cb_rows), cb_path)
        written["nrseq_cB"] = cb_path.as_posix()

    if riboseq_rows:
        ribo_path = counts_dir / "riboseq_counts.tsv.gz"
        write_table(pd.DataFrame(riboseq_rows), ribo_path)
        written["riboseq_counts"] = ribo_path.as_posix()

    return written

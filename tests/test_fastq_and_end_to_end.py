from __future__ import annotations

import gzip
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pandas as pd
import yaml

from simverse.cli import run_pipeline_inprocess
from simverse.transcriptome import build_transcriptome_bundle, reverse_complement_dna

SIMVERSE_ROOT = Path(__file__).resolve().parents[1]


def _parse_fastq_gz(path: Path) -> list[tuple[str, str, str]]:
    records: list[tuple[str, str, str]] = []
    with gzip.open(path, "rt", encoding="ascii") as handle:
        while True:
            h = handle.readline().strip()
            if not h:
                break
            seq = handle.readline().strip()
            handle.readline()
            qual = handle.readline().strip()
            records.append((h, seq, qual))
    return records


def _init_project_run(
    ws: Path,
    mini_ref: Path,
    modality: str,
    recipe: str,
    run_name: str,
    n_reads: int = 800,
) -> Path:
    if not (ws / "config" / "_catalog").exists():
        (ws / "config").mkdir(parents=True, exist_ok=True)
        shutil.copytree(SIMVERSE_ROOT / "config" / "_catalog", ws / "config" / "_catalog")
        shutil.copytree(SIMVERSE_ROOT / "config" / "bin", ws / "config" / "bin")
        shutil.copy2(SIMVERSE_ROOT / "config" / "config.yaml", ws / "config" / "config.yaml")
        (ws / "workflow").mkdir(parents=True, exist_ok=True)
        shutil.copytree(SIMVERSE_ROOT / "workflow" / "lib", ws / "workflow" / "lib")

    res = subprocess.run(
        [
            sys.executable,
            str(ws / "config" / "bin" / "simflow.py"),
            "init-run",
            "--modality",
            modality,
            "--recipe",
            recipe,
            "--genome",
            "mini",
            "--run-name",
            run_name,
            "--overwrite",
        ],
        cwd=ws,
        text=True,
        capture_output=True,
        check=True,
    )
    assert res.returncode == 0

    # Configure reference paths
    ref_file = ws / "config" / "references" / "mini.yaml"
    ref_doc = yaml.safe_load(ref_file.read_text(encoding="utf-8"))
    ref_doc["reference"]["fasta"] = (mini_ref / "genome.fa").as_posix()
    ref_doc["reference"]["gtf"] = (mini_ref / "genes.gtf").as_posix()
    ref_doc["reference"]["abundance_source"]["quant_file"] = (mini_ref / "quant.sf").as_posix()
    ref_doc["reference"]["variants"]["planted_snp_rate"] = 0.002
    ref_file.write_text(yaml.safe_dump(ref_doc, sort_keys=False), encoding="utf-8")

    # Reduce sample read depths for fast <2s execution
    sample_file = ws / "config" / "samples" / f"{run_name}.tsv"
    lines = sample_file.read_text(encoding="utf-8").splitlines()
    updated: list[str] = []
    for line in lines:
        if not line.strip() or line.startswith("#") or line.startswith("sample_id"):
            updated.append(line)
        else:
            parts = line.split("\t")
            parts[-1] = str(n_reads)
            updated.append("\t".join(parts))
    sample_file.write_text("\n".join(updated) + "\n", encoding="utf-8")
    return ws / "config" / "config.yaml"


def test_nrseq_end_to_end_and_overlapping_pe_mate_concordance(
    tmp_path: Path, mini_reference_dir: Path
) -> None:
    """Verify NR-seq full pipeline AND 100% conversion concordance across overlapping PE mates!"""
    ws = tmp_path / "nr_ws"
    pointer = _init_project_run(ws, mini_reference_dir, "nrseq", "slam_seq", "slam_test", n_reads=600)

    # Set short insert length (130 nt) with 100-nt PE reads & zero base-call error so R1/R2 overlap by ~70 bp!
    frag_p = ws / "config" / "profiles" / "fragmentation.yaml"
    fdoc = yaml.safe_load(frag_p.read_text(encoding="utf-8"))
    fdoc["params"]["insert_mean"] = 130.0
    fdoc["params"]["insert_sd"] = 5.0
    fdoc["params"]["insert_min"] = 120
    fdoc["params"]["insert_max"] = 140
    frag_p.write_text(yaml.safe_dump(fdoc, sort_keys=False), encoding="utf-8")

    seq_p = ws / "config" / "profiles" / "illumina_novaseq.yaml"
    sdoc = yaml.safe_load(seq_p.read_text(encoding="utf-8"))
    sdoc["params"]["error_scale"] = 0.0  # isolate molecular conversions from Illumina errors
    seq_p.write_text(yaml.safe_dump(sdoc, sort_keys=False), encoding="utf-8")

    run_p = ws / "config" / "runs" / "slam_test.yaml"
    rdoc = yaml.safe_load(run_p.read_text(encoding="utf-8"))
    rdoc["modules"]["kinetics"]["recoding"]["labels"]["s4U"]["p_new_mean"] = 0.12
    run_p.write_text(yaml.safe_dump(rdoc, sort_keys=False), encoding="utf-8")

    res_dir = run_pipeline_inprocess(pointer)
    assert (res_dir / "ground_truth" / "kinetics.tsv.gz").exists()
    assert (res_dir / "counts" / "nrseq_cB.tsv.gz").exists()
    assert (res_dir / "snakeverse" / "fastq2ezbakr_samples.csv").exists()

    r1 = _parse_fastq_gz(res_dir / "fastq" / "samples" / "NR_s4U_1__L001_R1.fastq.gz")
    r2 = _parse_fastq_gz(res_dir / "fastq" / "samples" / "NR_s4U_1__L001_R2.fastq.gz")
    assert len(r1) == 600 and len(r2) == 600

    overlap_bases_checked = 0
    conversions_seen_in_overlap = 0
    bundle = build_transcriptome_bundle(mini_reference_dir / "genome.fa", mini_reference_dir / "genes.gtf")

    for (h1, s1, _), (h2, s2, _) in zip(r1, r2):
        assert h1 == h2
        m = re.search(r":([^:]+):(\d+)-(\d+):new=(\d)", h1)
        assert m is not None
        tid, f_start, f_end = m.group(1), int(m.group(2)), int(m.group(3))
        L = f_end - f_start
        if 105 <= L <= 190:
            # In reverse-stranded PE with read_len=100 and insert L < 200:
            # R2[0..100] is sense mol[0..100]; R1[0..100] is rc(mol[L-100..L]) -> rc(R1) is sense mol[L-100..L]!
            ov_len = 200 - L
            r2_ov = s2[L - 100 : 100]
            r1_sense_ov = reverse_complement_dna(s1)[:ov_len]
            assert r2_ov == r1_sense_ov, f"Overlapping PE mate mismatch on {h1}!"
            overlap_bases_checked += ov_len
            ref_slice = bundle.transcripts[tid].dna_sequence[f_start + (L - 100) : f_start + 100]
            conversions_seen_in_overlap += sum(
                rb == "T" and ob == "C" for rb, ob in zip(ref_slice, r2_ov)
            )

    assert overlap_bases_checked > 10_000
    assert conversions_seen_in_overlap > 25

    # Check unlabeled control has minimal background T->C rate compared to labeled sample
    ctl_r2 = _parse_fastq_gz(res_dir / "fastq" / "samples" / "NR_ctl_1__L001_R2.fastq.gz")
    ctl_new = sum(":new=1" in h for h, _, _ in ctl_r2)
    assert ctl_new == 0


def test_encode_eclip_and_ecclip_barcodes_umis_and_truncations(
    tmp_path: Path, mini_reference_dir: Path
) -> None:
    # 1. ENCODE eCLIP
    ws_e = tmp_path / "eclip_ws"
    ptr_e = _init_project_run(ws_e, mini_reference_dir, "eclip", "encode_eclip", "eclip_run", n_reads=500)
    res_e = run_pipeline_inprocess(ptr_e)

    pool_r1 = res_e / "fastq" / "pools" / "pool_1_R1.fastq.gz"
    pool_r2 = res_e / "fastq" / "pools" / "pool_1_R2.fastq.gz"
    smi_r1 = res_e / "fastq" / "samples" / "PUM2_SMI_1__L001_R1.fastq.gz"
    assert pool_r1.exists() and pool_r2.exists() and smi_r1.exists()

    recs_r1 = _parse_fastq_gz(pool_r1)
    recs_r2 = _parse_fastq_gz(pool_r2)
    # 2 pooled IP units * 500 reads = 1000 multiplexed reads in pool_1!
    assert len(recs_r1) == 1000 and len(recs_r2) == 1000
    seen_barcodes = {h.split(":BC=")[-1] for h, _, _ in recs_r1 if ":BC=" in h}
    assert seen_barcodes == {"A01", "B06", "C01", "D08"}
    trunc_frac = sum(":trunc=1:" in h for h, _, _ in recs_r2) / len(recs_r2)
    assert trunc_frac > 0.60

    # 2. Karimzadeh ecCLIP (8-nt UMI-only R2 + GGG R1 prefix)
    ws_ec = tmp_path / "ecclip_ws"
    ptr_ec = _init_project_run(
        ws_ec, mini_reference_dir, "eclip", "karimzadeh_ecclip_2026", "ecclip_run", n_reads=300
    )
    # Disable sequencing errors briefly to verify exact GGG prefix on R1
    seq_p = ws_ec / "config" / "profiles" / "illumina_novaseq.yaml"
    sdoc = yaml.safe_load(seq_p.read_text(encoding="utf-8"))
    sdoc["params"]["error_scale"] = 0.0
    seq_p.write_text(yaml.safe_dump(sdoc, sort_keys=False), encoding="utf-8")

    res_ec = run_pipeline_inprocess(ptr_ec)
    ec_r1 = _parse_fastq_gz(res_ec / "fastq" / "samples" / "PUM2_ecIP_1__L001_R1.fastq.gz")
    ec_r2 = _parse_fastq_gz(res_ec / "fastq" / "samples" / "PUM2_ecIP_1__L001_R2.fastq.gz")
    assert len(ec_r1) == 300 and len(ec_r2) == 300
    # Almost all R1 reads start with GGG (aside from rare PCR errors on clones)
    assert sum(seq.startswith("GGG") for _, seq, _ in ec_r1) > 280


def test_mutational_profiling_riboseq_and_rnaseq_end_to_end(
    tmp_path: Path, mini_reference_dir: Path
) -> None:
    # 1. Dual-deaminase mutational profiling
    ws_mp = tmp_path / "mp_ws"
    ptr_mp = _init_project_run(
        ws_mp, mini_reference_dir, "mutational_profiling", "dual_deaminase", "mp_run", n_reads=400
    )
    res_mp = run_pipeline_inprocess(ptr_mp)
    assert (res_mp / "ground_truth" / "snps.txt").exists()
    pb_treat = pd.read_csv(res_mp / "counts" / "per_base" / "RBP_rep1.tsv.gz", sep="\t")
    assert list(pb_treat.columns) == ["chrom", "pos", "strand", "ref_base", "depth", "A", "C", "G", "T"]
    assert len(pb_treat) > 10

    # 2. Ribo-seq + matched RNA-seq: verify 3-nt periodicity & 3' adapter read-through!
    ws_rb = tmp_path / "ribo_ws"
    ptr_rb = _init_project_run(
        ws_rb, mini_reference_dir, "riboseq", "riboseq_matched_rnaseq", "ribo_run", n_reads=600
    )
    res_rb = run_pipeline_inprocess(ptr_rb)
    rpf_reads = _parse_fastq_gz(res_rb / "fastq" / "samples" / "RIBO_rep1__L001.fastq.gz")
    rna_reads = _parse_fastq_gz(res_rb / "fastq" / "samples" / "RNA_rep1__L001.fastq.gz")
    assert len(rpf_reads) == 600 and len(rna_reads) == 600
    assert len(rpf_reads[0][1]) == 50
    assert len(rna_reads[0][1]) == 100

    # Verify RPF P-sites align to frame 0 of CDS!
    bundle = build_transcriptome_bundle(mini_reference_dir / "genome.fa", mini_reference_dir / "genes.gtf")
    frame_0 = 0
    cds_rpfs = 0
    adapter_hits = 0
    for h, seq, _ in rpf_reads:
        if "AGATCGGAAG" in seq:
            adapter_hits += 1
        m = re.search(r":([^:]+):psite=(\d+):", h)
        if m:
            tid, ps = m.group(1), int(m.group(2))
            rec = bundle.transcripts[tid]
            if rec.is_coding and rec.cds_start <= ps < rec.cds_end:
                cds_rpfs += 1
                if (ps - (rec.cds_start + rec.initial_phase)) % 3 == 0:
                    frame_0 += 1
    assert adapter_hits > 450  # 28-32 nt footprints in 50-nt reads carry ~18-22 nt 3' adapter!
    assert cds_rpfs > 200
    assert (frame_0 / cds_rpfs) > 0.95  # True P-site codons sit strictly in frame 0 (digest jitter shifts 5' cut by +/-1 nt!)

    # 3. Bulk RNA-seq
    ws_rn = tmp_path / "rnaseq_ws"
    ptr_rn = _init_project_run(ws_rn, mini_reference_dir, "rnaseq", "bulk_rnaseq", "rnaseq_run", n_reads=400)
    res_rn = run_pipeline_inprocess(ptr_rn)
    assert (res_rn / "fastq" / "samples" / "RNA_rep1__L001_R1.fastq.gz").exists()
    assert (res_rn / "snakeverse" / "samples.tsv").exists()


def test_nrseq_zero_concentration_default_and_no_transcript_truncation_dropout(
    tmp_path: Path, mini_reference_dir: Path
) -> None:
    """Ensure NR-seq defaults to exact Binomial (p_new_concentration=0) and never truncates transcripts per sample."""
    ws = tmp_path / "no_drop_ws"
    _init_project_run(ws, mini_reference_dir, "nrseq", "tilac_dual_label", "tilac_chk", n_reads=200)
    tilac_doc = yaml.safe_load((ws / "config" / "runs" / "tilac_chk.yaml").read_text(encoding="utf-8"))
    for lbl_cfg in tilac_doc["modules"]["kinetics"]["recoding"]["labels"].values():
        assert (lbl_cfg.get("p_new_concentration") or 0) == 0

    ptr = _init_project_run(ws, mini_reference_dir, "nrseq", "slam_seq", "slam_nodrop", n_reads=6000)
    run_file = ws / "config" / "runs" / "slam_nodrop.yaml"
    rdoc = yaml.safe_load(run_file.read_text(encoding="utf-8"))
    assert (rdoc["modules"]["kinetics"]["recoding"]["labels"]["s4U"].get("p_new_concentration") or 0) == 0

    # Also enable modest 4sU dropout on run 1 to verify iterative top-up passes preserve all transcripts
    rdoc["modules"]["kinetics"]["recoding"]["labels"]["s4U"]["dropout_per_conv"] = 0.03
    run_file.write_text(yaml.safe_dump(rdoc, sort_keys=False), encoding="utf-8")

    res_dir = run_pipeline_inprocess(ptr)
    ab_df = pd.read_csv(res_dir / "ground_truth" / "abundances.tsv.gz", sep="\t")
    mature_tids = set(ab_df.loc[(~ab_df["is_premrna"]) & (ab_df["tpm"] >= 10.0), "transcript_id"].unique())
    assert len(mature_tids) == 15

    for fq_path in sorted((res_dir / "fastq" / "samples").glob("*_R1.fastq.gz")):
        recs = _parse_fastq_gz(fq_path)
        assert len(recs) == 6000
        tx_counts: dict[str, int] = {t: 0 for t in mature_tids}
        for h, _, _ in recs:
            m = re.search(r":r\d+:([^:]+):\d+-\d+", h)
            assert m is not None
            tid = m.group(1)
            if tid in tx_counts:
                tx_counts[tid] += 1
        # Every expressed mature transcript (~200-550 expected reads) must be present without per-sample dropout
        missing = [t for t, c in tx_counts.items() if c < 50]
        assert missing == [], f"Unexpected transcript dropout in {fq_path.name}: {tx_counts}"

    # Verify PCR-amplified mode also emits exact target_reads without dropping tail transcripts
    subprocess.run(
        [sys.executable, str(ws / "config" / "bin" / "simflow.py"), "add-profile", "pcr_umi"],
        cwd=ws,
        check=True,
        capture_output=True,
    )
    rdoc["results_dir"] = "results/slam_pcr_nodrop"
    rdoc["modules"]["library_prep"]["pcr_amplification"]["enabled"] = True
    rdoc["modules"]["kinetics"]["recoding"]["labels"]["s4U"]["dropout_per_conv"] = 0.0
    run_file.write_text(yaml.safe_dump(rdoc, sort_keys=False), encoding="utf-8")
    res_pcr = run_pipeline_inprocess(ptr)
    for fq_path in sorted((res_pcr / "fastq" / "samples").glob("*_R1.fastq.gz")):
        recs = _parse_fastq_gz(fq_path)
        assert len(recs) == 6000
        tx_counts_pcr: dict[str, int] = {t: 0 for t in mature_tids}
        for h, _, _ in recs:
            m = re.search(r":r\d+:([^:]+):\d+-\d+", h)
            if m and m.group(1) in tx_counts_pcr:
                tx_counts_pcr[m.group(1)] += 1
        missing_pcr = [t for t, c in tx_counts_pcr.items() if c < 30]
        assert missing_pcr == [], f"Unexpected PCR transcript dropout in {fq_path.name}: {tx_counts_pcr}"


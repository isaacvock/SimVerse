from __future__ import annotations

from pathlib import Path
import random
import sys

import pytest

SIMVERSE_ROOT = Path(__file__).resolve().parents[1]
for _p in (SIMVERSE_ROOT / "workflow" / "lib", SIMVERSE_ROOT / "workflow"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from simverse.transcriptome import reverse_complement_dna  # noqa: E402


def _make_clean_coding_cds(n_sense_codons: int, rng: random.Random, optimal_bias: float = 0.5) -> str:
    opt_codons = ["CTG", "ATC", "GAC", "GAG", "TTC", "GGC", "GCC", "ACC", "AAG", "CAG"]
    nonopt_codons = ["TTA", "ATA", "CTA", "GTA", "TCA", "ACA", "TTT", "AAT", "TAT", "CAT"]
    codons = ["ATG"]
    for _ in range(n_sense_codons - 1):
        pool = opt_codons if rng.random() < optimal_bias else nonopt_codons
        codons.append(rng.choice(pool))
    return "".join(codons) + "TAA"


@pytest.fixture(scope="session")
def mini_reference_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create a rich synthetic 2-chromosome genome, GTF, empirical quant.sf, and kdeg CSV."""
    ref_dir = tmp_path_factory.mktemp("mini_ref")
    rng = random.Random(12345)

    def rand_dna(length: int) -> str:
        # Neutral Spacer avoiding accidental stop codons or canonical motifs
        alphabet = ["A", "C", "G", "T"]
        s = "".join(rng.choice(alphabet) for _ in range(length))
        for motif in ("ATTTA", "TGTAAATA", "TGTATATA", "TGTACATA", "TGCATG"):
            s = s.replace(motif, "CGCGC")
        return s

    chr1_chunks = [rand_dna(500)]
    chr2_chunks = [rand_dna(500)]
    gtf_lines: list[str] = []
    quant_rows: list[tuple[str, int, float]] = []
    kdeg_rows: list[tuple[str, float]] = []

    def append_plus_gene(
        chrom_chunks: list[str],
        chrom_name: str,
        gene_id: str,
        isoforms: list[tuple[str, list[str], int, int]],
        intron_seq: str,
    ) -> None:
        """isoforms: list of (tid, exon_dna_list, cds_tx_start, cds_tx_end_excl_stop)."""
        # Shared gene locus: lay out union or per-isoform exons cleanly
        cursor = sum(len(x) for x in chrom_chunks)
        # Isoforms share exons except possibly last 3'UTR extension
        max_exons = max(isoforms, key=lambda item: sum(len(e) for e in item[1]))[1]
        exon_coords: list[tuple[int, int]] = []
        for idx, ex_seq in enumerate(max_exons):
            start_0 = sum(len(x) for x in chrom_chunks)
            chrom_chunks.append(ex_seq)
            end_0 = sum(len(x) for x in chrom_chunks)
            exon_coords.append((start_0, end_0))
            if idx < len(max_exons) - 1:
                chrom_chunks.append(intron_seq)
        chrom_chunks.append(rand_dna(400))

        for tid, ex_seqs, cds_s, cds_e in isoforms:
            tx_cursor = 0
            for idx, ex_s in enumerate(ex_seqs):
                ga, _ = exon_coords[idx]
                gb = ga + len(ex_s)
                gtf_lines.append(
                    f'{chrom_name}\tSimTest\texon\t{ga + 1}\t{gb}\t.\t+\t.\tgene_id "{gene_id}"; transcript_id "{tid}";'
                )
                # Intersect spliced [cds_s, cds_e) with [tx_cursor, tx_cursor + len(ex_s))
                lo = max(cds_s, tx_cursor)
                hi = min(cds_e, tx_cursor + len(ex_s))
                if lo < hi:
                    phase = (3 - ((lo - cds_s) % 3)) % 3
                    c_ga = ga + (lo - tx_cursor)
                    c_gb = ga + (hi - tx_cursor)
                    gtf_lines.append(
                        f'{chrom_name}\tSimTest\tCDS\t{c_ga + 1}\t{c_gb}\t.\t+\t{phase}\tgene_id "{gene_id}"; transcript_id "{tid}";'
                    )
                # Stop codon [cds_e, cds_e + 3)
                slo = max(cds_e, tx_cursor)
                shi = min(cds_e + 3, tx_cursor + len(ex_s))
                if slo < shi and (shi - slo) == 3:
                    s_ga = ga + (slo - tx_cursor)
                    s_gb = ga + (shi - tx_cursor)
                    gtf_lines.append(
                        f'{chrom_name}\tSimTest\tstop_codon\t{s_ga + 1}\t{s_gb}\t.\t+\t0\tgene_id "{gene_id}"; transcript_id "{tid}";'
                    )
                tx_cursor += len(ex_s)

    # 1. GENE1 (+ strand, chr1): 2 APA isoforms (TX1_short vs TX1_long with PRE pair + ARE nonamer + CDE stem-loop + distal DRACH)
    utr5_1 = "GCCACC" + rand_dna(54)  # 60 nt
    cds_1 = _make_clean_coding_cds(120, rng, optimal_bias=0.7)  # 363 nt incl TAA stop
    ex1_seq = utr5_1 + cds_1[:180]  # 240 nt
    utr3_short = rand_dna(120).replace("ATTTA", "CGCGC")
    # Distal extension with PRE pair (30 nt apart), single isolated ARE nonamer, Roquin stem-loop (GCGCU + TTCTTAGAA + AGCGC), and distal GGACT
    utr3_ext = (
        rand_dna(40)
        + "TGTATATA"
        + rand_dna(22)
        + "TGTAAATA"
        + rand_dna(25)
        + "CCTTATTTATTCC"
        + rand_dna(30)
        + "GCGCTTTCTACGAAAGCGC"
        + rand_dna(60)
        + "GGACT"
        + rand_dna(40)
    )
    ex2_short = cds_1[180:] + utr3_short
    ex2_long = cds_1[180:] + utr3_short + utr3_ext
    intron_1 = "GTAAGT" + rand_dna(180) + "TGCATG" + rand_dna(80) + "CAG"

    append_plus_gene(
        chr1_chunks,
        "chr1",
        "GENE1",
        [
            ("TX1_short", [ex1_seq, ex2_short], 60, 60 + 360),
            ("TX1_long", [ex1_seq, ex2_long], 60, 60 + 360),
        ],
        intron_1,
    )
    quant_rows.extend([("TX1_short", 550, 120.0), ("TX1_long", 800, 140.0), ("GENE1.I", 1100, 15.0)])
    kdeg_rows.extend([("TX1_short", -0.6), ("TX1_long", 0.9)])

    # 2. GENE2 (- strand, chr1): multi-exon antisense gene with RBFOX2 + PRE + ADAR/APOBEC contexts + NMD isoform!
    utr5_2 = rand_dna(48) + "GCCACC"
    cds_2 = _make_clean_coding_cds(110, rng, optimal_bias=0.4)  # 333 nt incl TAA
    # Rich editing contexts (TAG for ADAR, TCA/TCT for APOBEC1) around PRE and TGCATG motifs!
    utr3_2 = (
        rand_dna(30)
        + "TTAG" * 5
        + "ATCACTCT" * 4
        + "TGTAATATA"
        + "TTAG" * 5
        + "ATCACTCT" * 4
        + "TGCATG"
        + rand_dna(80)
    )
    sense_g2_ex1 = utr5_2 + cds_2[:150]
    sense_g2_ex2 = cds_2[150:] + utr3_2[:100]
    sense_g2_ex3 = utr3_2[100:]
    intron_2 = "GTAAGT" + rand_dna(120) + "TGCATG" + rand_dna(100) + "CAG"
    # Lay out on chr1 minus strand: genomic order is rc(ex3) - rc(intron) - rc(ex2) - rc(intron) - rc(ex1)
    g2_e3_a = sum(len(x) for x in chr1_chunks)
    chr1_chunks.append(reverse_complement_dna(sense_g2_ex3))
    g2_e3_b = sum(len(x) for x in chr1_chunks)
    chr1_chunks.append(reverse_complement_dna(intron_2))
    g2_e2_a = sum(len(x) for x in chr1_chunks)
    chr1_chunks.append(reverse_complement_dna(sense_g2_ex2))
    g2_e2_b = sum(len(x) for x in chr1_chunks)
    chr1_chunks.append(reverse_complement_dna(intron_2))
    g2_e1_a = sum(len(x) for x in chr1_chunks)
    chr1_chunks.append(reverse_complement_dna(sense_g2_ex1))
    g2_e1_b = sum(len(x) for x in chr1_chunks)
    chr1_chunks.append(rand_dna(400))

    # Normal minus-strand TX2 (stop codon is in exon 2, 100 nt upstream of exon2-exon3 junction -> triggers NMD!)
    for ga, gb in ((g2_e1_a, g2_e1_b), (g2_e2_a, g2_e2_b), (g2_e3_a, g2_e3_b)):
        gtf_lines.append(
            f'chr1\tSimTest\texon\t{ga + 1}\t{gb}\t.\t-\t.\tgene_id "GENE2"; transcript_id "TX2_nmd";'
        )
    # Exon 1 sense [0..204): CDS starts at 54..204 (150 nt = 50 codons, phase 0)
    gtf_lines.append(
        f'chr1\tSimTest\tCDS\t{g2_e1_a + 1}\t{g2_e1_b - 54}\t.\t-\t0\tgene_id "GENE2"; transcript_id "TX2_nmd";'
    )
    # Exon 2 sense [204..487): remaining 180 nt sense CDS (+ 3 nt stop) at 5' end of exon 2 -> high genomic end of exon 2!
    gtf_lines.append(
        f'chr1\tSimTest\tCDS\t{g2_e2_b - 180 + 1}\t{g2_e2_b}\t.\t-\t0\tgene_id "GENE2"; transcript_id "TX2_nmd";'
    )
    gtf_lines.append(
        f'chr1\tSimTest\tstop_codon\t{g2_e2_b - 183 + 1}\t{g2_e2_b - 180}\t.\t-\t0\tgene_id "GENE2"; transcript_id "TX2_nmd";'
    )
    quant_rows.extend([("TX2_nmd", 600, 160.0), ("GENE2.I", 1000, 20.0)])
    kdeg_rows.append(("TX2_nmd", 1.2))

    # 3. GENE3 (+ strand, chr1): Translation benchmark pair (TX3_clean vs TX3_uorf_stall)
    utr5_clean = rand_dna(40).replace("ATG", "ACG").replace("CTG", "CCG").replace("GTG", "GCG") + "GCCACC"
    cds_clean = _make_clean_coding_cds(100, rng, optimal_bias=0.85)
    utr3_3 = rand_dna(150)
    append_plus_gene(
        chr1_chunks,
        "chr1",
        "GENE3A",
        [("TX3_clean", [utr5_clean + cds_clean + utr3_3], len(utr5_clean), len(utr5_clean) + 300)],
        intron_1,
    )
    # TX3_uorf_stall: strong overlapping out-of-frame ATG in 5'UTR + PPP stall at codon 50!
    # Make sure (len(utr5_uorf) - uorf_pos) % 3 != 0 and no stop codon before CDS!
    uorf_leader = "ACAGCCACCATG" + ("GCTGACGAG" * 4) + "GC" + "GCCACC"  # 12 + 36 + 2 + 6 = 56 nt; uORF at 9 -> 56-9=47 (47%3 == 2 != 0!)
    cds_stall = (
        cds_clean[:150] + "CCCCCTCCC" + cds_clean[159:]
    )  # 3 consecutive prolines at codon 50..52!
    append_plus_gene(
        chr1_chunks,
        "chr1",
        "GENE3B",
        [("TX3_uorf_stall", [uorf_leader + cds_stall + utr3_3], len(uorf_leader), len(uorf_leader) + 300)],
        intron_1,
    )
    quant_rows.extend([("TX3_clean", 500, 150.0), ("TX3_uorf_stall", 500, 150.0)])
    kdeg_rows.extend([("TX3_clean", -0.5), ("TX3_uorf_stall", 0.3)])

    # 4. Add 10 diverse coding genes on chr2 so OLS 5-fold CV (n >= 10) and spline knots have rich support
    for g_idx in range(4, 14):
        u5 = rand_dna(45) + "GCCACC"
        opt_b = 0.2 + 0.06 * (g_idx - 4)
        cds_g = _make_clean_coding_cds(90 + 5 * (g_idx - 4), rng, optimal_bias=opt_b)
        n_motifs = (g_idx - 4) % 4
        u3 = rand_dna(80 + 45 * (g_idx - 4)) + ("TGTAATATA" + rand_dna(30)) * n_motifs
        ex_a = u5 + cds_g[:150]
        ex_b = cds_g[150:] + u3
        tid = f"TX{g_idx}"
        gid = f"GENE{g_idx}"
        append_plus_gene(
            chr2_chunks,
            "chr2",
            gid,
            [(tid, [ex_a, ex_b], len(u5), len(u5) + len(cds_g) - 3)],
            "GTAAGT" + rand_dna(140) + "CAG",
        )
        quant_rows.extend([(tid, len(ex_a) + len(ex_b), 60.0 + 10.0 * (g_idx - 4)), (f"{gid}.I", 900, 5.0)])
        kdeg_rows.append((tid, -0.8 + 0.25 * n_motifs - 0.4 * opt_b))

    fasta_path = ref_dir / "genome.fa"
    fasta_path.write_text(
        f">chr1\n{''.join(chr1_chunks)}\n>chr2\n{''.join(chr2_chunks)}\n",
        encoding="utf-8",
    )
    gtf_path = ref_dir / "genes.gtf"
    gtf_path.write_text("\n".join(gtf_lines) + "\n", encoding="utf-8")

    quant_path = ref_dir / "quant.sf"
    with quant_path.open("w", encoding="utf-8") as qh:
        qh.write("Name\tLength\tEffectiveLength\tTPM\tNumReads\n")
        for name, ln, tpm in quant_rows:
            qh.write(f"{name}\t{ln}\t{max(ln - 150, 30)}\t{tpm}\t{tpm * 10}\n")

    kdeg_path = ref_dir / "measured_kdegs.csv"
    with kdeg_path.open("w", encoding="utf-8") as kh:
        kh.write("transcript_id,log_kdeg\n")
        for tid, lk in kdeg_rows:
            kh.write(f"{tid},{lk:.4f}\n")

    return ref_dir

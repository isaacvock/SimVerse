from __future__ import annotations

import bisect
from dataclasses import dataclass, field
import gzip
import hashlib
import pickle
import re
from pathlib import Path
from typing import Any

import numpy as np
import pysam

MAIN_CHROMS = (
    {f"chr{x}" for x in range(1, 23)}
    | {"chrX", "chrY", "chrM"}
    | {str(x) for x in range(1, 23)}
    | {"X", "Y", "MT"}
)
DNA_RC_TABLE = str.maketrans("ACGTRYMKBDHVNacgtrymkbdhvn", "TGCAYRKMVHDBNtgcayrkmvhdbn")
RNA_TO_INT = np.full(256, 4, dtype=np.uint8)
for _ch, _val in ((b"A", 0), (b"C", 1), (b"G", 2), (b"U", 3), (b"T", 3)):
    RNA_TO_INT[_ch[0]] = _val
    RNA_TO_INT[_ch.lower()[0]] = _val


def reverse_complement_dna(sequence: str) -> str:
    return sequence.translate(DNA_RC_TABLE)[::-1]


def encode_rna(seq: str) -> np.ndarray:
    """Encode an RNA/DNA string into uint8 array: A=0, C=1, G=2, U/T=3, other=4."""
    raw = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)
    return RNA_TO_INT[raw]


@dataclass
class TranscriptRecord:
    transcript_id: str
    gene_id: str
    chrom: str
    strand: str
    # Exon intervals ordered 5' -> 3' in RNA transcription order: (genomic_0start, genomic_0end, tx_offset)
    exon_blocks: list[tuple[int, int, int]]
    rna_sequence: str                      # uppercase A/C/G/U sense RNA sequence
    dna_sequence: str                      # uppercase A/C/G/T sense cDNA sequence
    is_coding: bool = False
    is_premrna: bool = False
    cds_start: int = 0                     # 0-based spliced transcript coordinates
    cds_end: int = 0
    initial_phase: int = 0
    utr3_start: int = 0
    phase_mismatches: int = 0
    missing_stop_annotation: int = 0
    junctions_tx: list[int] = field(default_factory=list)
    # For pre-mRNA records, 0-based [start, end) intervals within rna_sequence that are intronic
    intronic_tx_intervals: list[tuple[int, int]] = field(default_factory=list)
    sequence_sha256: str = ""

    @property
    def length(self) -> int:
        return len(self.rna_sequence)

    @property
    def utr5(self) -> str:
        return self.rna_sequence[: self.cds_start] if self.is_coding else ""

    @property
    def cds(self) -> str:
        return self.rna_sequence[self.cds_start : self.cds_end] if self.is_coding else ""

    @property
    def cds_in_frame(self) -> str:
        if not self.is_coding:
            return ""
        return self.rna_sequence[self.cds_start + self.initial_phase : self.cds_end]

    @property
    def utr3(self) -> str:
        return self.rna_sequence[self.utr3_start :] if self.is_coding else ""

    @property
    def utr3_length(self) -> int:
        return (self.length - self.utr3_start) if self.is_coding else 0

    @property
    def cds_length(self) -> int:
        return (self.cds_end - self.cds_start) if self.is_coding else 0

    @property
    def cds_junction_count(self) -> int:
        if not self.is_coding:
            return 0
        return sum(self.cds_start < j < self.cds_end for j in self.junctions_tx)

    def region_mask_codes(self) -> np.ndarray:
        """Return uint8 region code per base: 0=utr5, 1=cds, 2=utr3, 3=intron, 4=noncoding_exon."""
        n = self.length
        if self.is_premrna:
            codes = np.full(n, 4, dtype=np.uint8)
            for a, b in self.intronic_tx_intervals:
                codes[a:b] = 3
            return codes
        if not self.is_coding:
            return np.full(n, 4, dtype=np.uint8)
        codes = np.full(n, 2, dtype=np.uint8)
        codes[: self.cds_start] = 0
        codes[self.cds_start : self.utr3_start] = 1
        return codes

    def tx_to_genomic(self, tx_pos: int) -> int:
        """Map a 0-based sense transcript coordinate to its 0-based genomic coordinate."""
        if not (0 <= tx_pos < self.length):
            raise IndexError(f"tx_pos {tx_pos} out of bounds for {self.transcript_id} ({self.length})")
        # Binary search over exon_blocks tx_offsets
        offsets = [blk[2] for blk in self.exon_blocks]
        idx = bisect.bisect_right(offsets, tx_pos) - 1
        ga, gb, tx0 = self.exon_blocks[idx]
        rel = tx_pos - tx0
        return (ga + rel) if self.strand == "+" else (gb - 1 - rel)

    def tx_array_to_genomic(self, tx_positions: np.ndarray) -> np.ndarray:
        """Vectorized mapping from 0-based transcript positions to 0-based genomic coordinates."""
        if len(tx_positions) == 0:
            return np.empty(0, dtype=np.int64)
        if len(self.exon_blocks) == 1:
            ga, gb, _ = self.exon_blocks[0]
            return (
                (ga + tx_positions).astype(np.int64)
                if self.strand == "+"
                else (gb - 1 - tx_positions).astype(np.int64)
            )
        offsets = np.array([b[2] for b in self.exon_blocks], dtype=np.int64)
        gas = np.array([b[0] for b in self.exon_blocks], dtype=np.int64)
        gbs = np.array([b[1] for b in self.exon_blocks], dtype=np.int64)
        idx = np.searchsorted(offsets, tx_positions, side="right") - 1
        rel = tx_positions - offsets[idx]
        if self.strand == "+":
            return gas[idx] + rel
        return gbs[idx] - 1 - rel


@dataclass
class PlantedVariant:
    chrom: str
    pos_0: int            # 0-based genomic position
    ref_plus: str         # uppercase genomic + strand reference base (A/C/G/T)
    alt_plus: str         # uppercase genomic + strand alternate base (A/C/G/T)
    zygosity: str         # het | hom

    def snp_tag(self) -> str:
        """SnakeVerse-compatible 1-based REF:ALT:CHR:POS string."""
        return f"{self.ref_plus}:{self.alt_plus}:{self.chrom}:{self.pos_0 + 1}"


@dataclass
class TranscriptomeBundle:
    transcripts: dict[str, TranscriptRecord]      # mature isoforms + .I pre-mRNAs
    chrom_sizes: dict[str, int]
    excluded: list[dict[str, str]]
    variants: list[PlantedVariant]
    # Per transcript_id: list of (tx_pos_0, alt_dna_sense_base, alt_allele_prob)
    tx_variants: dict[str, list[tuple[int, str, float]]]
    spliced_sequences_sha256: str

    def mature_ids(self) -> list[str]:
        return [tid for tid, t in self.transcripts.items() if not t.is_premrna]

    def coding_mature_ids(self) -> list[str]:
        return [
            tid
            for tid, t in self.transcripts.items()
            if (not t.is_premrna) and t.is_coding
        ]

    def premrna_ids(self) -> list[str]:
        return [tid for tid, t in self.transcripts.items() if t.is_premrna]


@dataclass
class _RawGTFTranscript:
    chrom: str
    strand: str
    gene_id: str = ""
    exons: list[tuple[int, int]] = field(default_factory=list)
    cds: list[tuple[int, int, int]] = field(default_factory=list)
    stops: list[tuple[int, int]] = field(default_factory=list)


def _parse_gtf(gtf_path: Path) -> dict[str, _RawGTFTranscript]:
    attribute = re.compile(r'(\w+)\s+"([^"]*)"')
    raw: dict[str, _RawGTFTranscript] = {}
    opener = gzip.open if gtf_path.name.endswith(".gz") else open
    with opener(gtf_path, "rt", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line or line.startswith("#") or not line.strip():
                continue
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) != 9:
                raise ValueError(f"Invalid GTF record at line {line_no}")
            ftype = fields[2]
            if ftype not in {"exon", "CDS", "stop_codon"}:
                continue
            attrs = dict(attribute.findall(fields[8]))
            tid = attrs.get("transcript_id")
            if not tid:
                continue
            strand = fields[6]
            if strand not in {"+", "-"}:
                continue
            rec = raw.setdefault(tid, _RawGTFTranscript(fields[0], strand, attrs.get("gene_id", tid)))
            if (rec.chrom, rec.strand) != (fields[0], strand):
                raise ValueError(f"Conflicting chromosome or strand for transcript {tid}")
            a, b = int(fields[3]) - 1, int(fields[4])
            if not (0 <= a < b):
                raise ValueError(f"Invalid GTF interval [{a}, {b}) for {tid}")
            if ftype == "exon":
                rec.exons.append((a, b))
            elif ftype == "CDS":
                phase = int(fields[7]) if fields[7] in {"0", "1", "2"} else 0
                rec.cds.append((a, b, phase))
            elif ftype == "stop_codon":
                rec.stops.append((a, b))
    return {tid: r for tid, r in raw.items() if r.exons}


def _assemble_one_mature(
    tid: str, t: _RawGTFTranscript, fasta: pysam.FastaFile
) -> TranscriptRecord:
    genomic_exons = sorted(set(t.exons))
    # Merge adjacent/touching duplicate exons cleanly; reject overlapping mismatch
    merged_exons: list[tuple[int, int]] = []
    for a, b in genomic_exons:
        if merged_exons and a < merged_exons[-1][1]:
            merged_exons[-1] = (merged_exons[-1][0], max(merged_exons[-1][1], b))
        else:
            merged_exons.append((a, b))

    ordered_exons = sorted(merged_exons, reverse=(t.strand == "-"))
    exon_blocks: list[tuple[int, int, int]] = []
    dna_parts: list[str] = []
    offset = 0
    for a, b in ordered_exons:
        seq = fasta.fetch(t.chrom, a, b).upper()
        if len(seq) != b - a:
            raise ValueError(f"FASTA interval out of bounds for {tid} ({t.chrom}:{a}-{b})")
        dna_parts.append(reverse_complement_dna(seq) if t.strand == "-" else seq)
        exon_blocks.append((a, b, offset))
        offset += b - a

    dna_seq = "".join(dna_parts)
    rna_seq = dna_seq.replace("T", "U")
    seq_hash = hashlib.sha256(rna_seq.encode("ascii")).hexdigest()
    junctions = [tx for _, _, tx in exon_blocks[1:]]

    if not t.cds:
        return TranscriptRecord(
            transcript_id=tid,
            gene_id=t.gene_id or tid,
            chrom=t.chrom,
            strand=t.strand,
            exon_blocks=exon_blocks,
            rna_sequence=rna_seq,
            dna_sequence=dna_seq,
            is_coding=False,
            is_premrna=False,
            junctions_tx=junctions,
            sequence_sha256=seq_hash,
        )

    def map_interval(ia: int, ib: int) -> list[tuple[int, int]]:
        mapped: list[tuple[int, int]] = []
        for ea, eb, tx in exon_blocks:
            lo, hi = max(ia, ea), min(ib, eb)
            if lo < hi:
                start = tx + ((lo - ea) if t.strand == "+" else (eb - hi))
                mapped.append((start, start + (hi - lo)))
        if sum(y - x for x, y in mapped) != ib - ia:
            raise ValueError(f"CDS/stop extends outside exons in {tid}")
        return mapped

    ordered_cds = sorted(t.cds, reverse=(t.strand == "-"))
    ranges = sorted(iv for a, b, _ in ordered_cds for iv in map_interval(a, b))
    # Coalesce contiguous spliced CDS intervals
    coalesced: list[tuple[int, int]] = []
    for x, y in ranges:
        if coalesced and coalesced[-1][1] == x:
            coalesced[-1] = (coalesced[-1][0], y)
        else:
            coalesced.append((x, y))
    if len(coalesced) != 1:
        raise ValueError(f"Discontinuous spliced CDS in {tid}")

    cds_start, cds_end = coalesced[0]
    initial_phase = ordered_cds[0][2]
    if initial_phase > (cds_end - cds_start):
        initial_phase = 0
    phase_mismatches, used = 0, -initial_phase
    for a, b, phase in ordered_cds:
        if phase != (-used) % 3:
            phase_mismatches += 1
        used += b - a

    stop_ranges = [iv for a, b in t.stops for iv in map_interval(a, b)]
    utr3_start = max([cds_end] + [y for _, y in stop_ranges])
    # If stop codon was included inside CDS rather than annotated separately (e.g. GENCODE vs RefSeq),
    # check if last 3 bases of CDS are a stop codon so utr3_start stays accurate and cds_in_frame excludes stop.
    if not stop_ranges and (cds_end - cds_start - initial_phase) >= 3:
        tail_codon = rna_seq[cds_end - 3 : cds_end]
        if tail_codon in {"UAA", "UAG", "UGA"}:
            utr3_start = cds_end
            cds_end = cds_end - 3

    return TranscriptRecord(
        transcript_id=tid,
        gene_id=t.gene_id or tid,
        chrom=t.chrom,
        strand=t.strand,
        exon_blocks=exon_blocks,
        rna_sequence=rna_seq,
        dna_sequence=dna_seq,
        is_coding=(cds_end - cds_start - initial_phase) >= 3 and phase_mismatches == 0,
        is_premrna=False,
        cds_start=cds_start,
        cds_end=cds_end,
        initial_phase=initial_phase,
        utr3_start=utr3_start,
        phase_mismatches=phase_mismatches,
        missing_stop_annotation=int(not stop_ranges),
        junctions_tx=junctions,
        sequence_sha256=seq_hash,
    )


def _build_gene_premrnas(
    mature_records: dict[str, TranscriptRecord], fasta: pysam.FastaFile
) -> dict[str, TranscriptRecord]:
    """Build unspliced <gene_id>.I pre-mRNA records for multi-exon genes (matching NRsim)."""
    by_gene: dict[str, list[TranscriptRecord]] = {}
    for rec in mature_records.values():
        by_gene.setdefault(rec.gene_id, []).append(rec)

    premrnas: dict[str, TranscriptRecord] = {}
    for gene_id in sorted(by_gene):
        isoforms = by_gene[gene_id]
        # Only genes with at least one multi-exon isoform have intronic pre-mRNA distinct from mature RNA
        if all(len(iso.exon_blocks) <= 1 for iso in isoforms):
            continue
        chroms = {iso.chrom for iso in isoforms}
        strands = {iso.strand for iso in isoforms}
        if len(chroms) != 1 or len(strands) != 1:
            continue
        chrom = next(iter(chroms))
        strand = next(iter(strands))
        g_start = min(blk[0] for iso in isoforms for blk in iso.exon_blocks)
        g_end = max(blk[1] for iso in isoforms for blk in iso.exon_blocks)
        if g_end <= g_start:
            continue

        raw_seq = fasta.fetch(chrom, g_start, g_end).upper()
        dna_seq = reverse_complement_dna(raw_seq) if strand == "-" else raw_seq
        rna_seq = dna_seq.replace("T", "U")
        length = g_end - g_start

        # Compute union of exonic coordinates in pre-mRNA transcript coordinates so remaining spans are intronic
        exon_mask = np.zeros(length, dtype=bool)
        for iso in isoforms:
            for a, b, _ in iso.exon_blocks:
                if strand == "+":
                    tx_a, tx_b = a - g_start, b - g_start
                else:
                    tx_a, tx_b = g_end - b, g_end - a
                exon_mask[max(0, tx_a) : min(length, tx_b)] = True

        intronic_spans: list[tuple[int, int]] = []
        in_intron = False
        span_start = 0
        for idx, is_ex in enumerate(exon_mask):
            if not is_ex and not in_intron:
                in_intron = True
                span_start = idx
            elif is_ex and in_intron:
                in_intron = False
                intronic_spans.append((span_start, idx))
        if in_intron:
            intronic_spans.append((span_start, length))

        if not intronic_spans:
            continue

        pre_id = f"{gene_id}.I"
        premrnas[pre_id] = TranscriptRecord(
            transcript_id=pre_id,
            gene_id=gene_id,
            chrom=chrom,
            strand=strand,
            exon_blocks=[(g_start, g_end, 0)],
            rna_sequence=rna_seq,
            dna_sequence=dna_seq,
            is_coding=False,
            is_premrna=True,
            intronic_tx_intervals=intronic_spans,
            sequence_sha256=hashlib.sha256(rna_seq.encode("ascii")).hexdigest(),
        )
    return premrnas


def _load_or_plant_variants(
    records: dict[str, TranscriptRecord],
    fasta: pysam.FastaFile,
    variants_cfg: dict[str, Any],
    seed: int,
    project_root: Path,
) -> tuple[list[PlantedVariant], dict[str, list[tuple[int, str, float]]]]:
    snp_file_raw = str(variants_cfg.get("snp_file") or "").strip()
    snp_rate = float(variants_cfg.get("planted_snp_rate") or 0.0)
    het_fraction = float(variants_cfg.get("het_fraction", 0.65))
    rng = np.random.default_rng(seed + 101)

    by_genomic: dict[tuple[str, int], PlantedVariant] = {}
    if snp_file_raw:
        snp_path = Path(snp_file_raw)
        if not snp_path.is_absolute():
            snp_path = (project_root / snp_path).resolve()
        if snp_path.exists():
            with snp_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    s = line.strip()
                    if not s or s.startswith("#"):
                        continue
                    parts = s.split(":")
                    if len(parts) >= 4:
                        ref_b, alt_b = parts[0].upper(), parts[1].upper()
                        chrom = ":".join(parts[2:-1])
                        pos_0 = int(parts[-1]) - 1
                        by_genomic[(chrom, pos_0)] = PlantedVariant(
                            chrom=chrom,
                            pos_0=pos_0,
                            ref_plus=ref_b,
                            alt_plus=alt_b,
                            zygosity="het",
                        )

    if snp_rate > 0.0:
        # Plant SNPs uniformly across exonic union of mature transcripts
        exonic_loci: dict[str, set[int]] = {}
        for rec in records.values():
            if rec.is_premrna:
                continue
            cset = exonic_loci.setdefault(rec.chrom, set())
            for a, b, _ in rec.exon_blocks:
                cset.update(range(a, b))
        alt_choices = {"A": ("G", "C", "T"), "C": ("T", "A", "G"), "G": ("A", "T", "C"), "T": ("C", "G", "A")}
        for chrom in sorted(exonic_loci):
            positions = np.array(sorted(exonic_loci[chrom]), dtype=np.int64)
            if len(positions) == 0:
                continue
            mask = rng.random(len(positions)) < snp_rate
            chosen = positions[mask]
            for pos_0 in chosen:
                if (chrom, int(pos_0)) in by_genomic:
                    continue
                ref_b = fasta.fetch(chrom, int(pos_0), int(pos_0) + 1).upper()
                if ref_b not in alt_choices:
                    continue
                # Transition-enriched SNP choice (65% transition)
                u = float(rng.random())
                opts = alt_choices[ref_b]
                alt_b = opts[0] if u < 0.65 else (opts[1] if u < 0.825 else opts[2])
                zyg = "het" if float(rng.random()) < het_fraction else "hom"
                by_genomic[(chrom, int(pos_0))] = PlantedVariant(
                    chrom=chrom,
                    pos_0=int(pos_0),
                    ref_plus=ref_b,
                    alt_plus=alt_b,
                    zygosity=zyg,
                )

    variants = sorted(by_genomic.values(), key=lambda v: (v.chrom, v.pos_0))
    tx_variants: dict[str, list[tuple[int, str, float]]] = {}
    if not variants:
        return variants, tx_variants

    # Index variants by chromosome for fast overlap with transcript blocks
    vars_by_chrom: dict[str, list[PlantedVariant]] = {}
    for v in variants:
        vars_by_chrom.setdefault(v.chrom, []).append(v)

    comp = {"A": "T", "C": "G", "G": "C", "T": "A"}
    for tid, rec in records.items():
        cvars = vars_by_chrom.get(rec.chrom)
        if not cvars:
            continue
        c_positions = [v.pos_0 for v in cvars]
        t_list: list[tuple[int, str, float]] = []
        for ea, eb, tx0 in rec.exon_blocks:
            lo = bisect.bisect_left(c_positions, ea)
            hi = bisect.bisect_left(c_positions, eb)
            for idx in range(lo, hi):
                v = cvars[idx]
                tx_pos = tx0 + ((v.pos_0 - ea) if rec.strand == "+" else (eb - 1 - v.pos_0))
                alt_sense = v.alt_plus if rec.strand == "+" else comp[v.alt_plus]
                prob = 0.5 if v.zygosity == "het" else 1.0
                t_list.append((tx_pos, alt_sense, prob))
        if t_list:
            tx_variants[tid] = sorted(t_list, key=lambda item: item[0])

    return variants, tx_variants


def build_transcriptome_bundle(
    fasta_path: str | Path,
    gtf_path: str | Path,
    main_chromosomes_only: bool = True,
    include_premrna: bool = True,
    variants_cfg: dict[str, Any] | None = None,
    seed: int = 42,
    project_root: str | Path | None = None,
) -> TranscriptomeBundle:
    fasta_p = Path(fasta_path).resolve()
    gtf_p = Path(gtf_path).resolve()
    root_p = Path(project_root).resolve() if project_root else Path.cwd().resolve()

    if not fasta_p.is_file():
        raise FileNotFoundError(f"Genome FASTA not found: {fasta_p}")
    if not gtf_p.is_file():
        raise FileNotFoundError(f"Annotation GTF not found: {gtf_p}")

    # Automatically create .fai index if absent so users don't get tripped up on fresh FASTAs
    fai_p = Path(str(fasta_p) + ".fai")
    if not fai_p.exists():
        pysam.faidx(str(fasta_p))

    raw_tx = _parse_gtf(gtf_p)
    mature_records: dict[str, TranscriptRecord] = {}
    excluded: list[dict[str, str]] = []
    digest = hashlib.sha256()

    with pysam.FastaFile(str(fasta_p)) as fasta:
        chrom_sizes = {
            ref: int(length)
            for ref, length in zip(fasta.references, fasta.lengths)
        }
        # Only enforce MAIN_CHROMS filtering when the FASTA actually uses human/standard main contig names
        has_standard_main = any(c in MAIN_CHROMS for c in chrom_sizes)
        for tid in sorted(raw_tx):
            rt = raw_tx[tid]
            if main_chromosomes_only and has_standard_main and rt.chrom not in MAIN_CHROMS:
                excluded.append(
                    {"transcript_id": tid, "chrom": rt.chrom, "reason": "non_main_contig"}
                )
                continue
            if rt.chrom not in chrom_sizes:
                excluded.append(
                    {"transcript_id": tid, "chrom": rt.chrom, "reason": "missing_from_fasta"}
                )
                continue
            try:
                rec = _assemble_one_mature(tid, rt, fasta)
            except ValueError as exc:
                excluded.append(
                    {"transcript_id": tid, "chrom": rt.chrom, "reason": str(exc)}
                )
                continue
            mature_records[tid] = rec
            digest.update(f"{tid}\t{rec.sequence_sha256}\n".encode("ascii"))

        if not mature_records:
            raise ValueError("No eligible transcripts could be assembled from FASTA and GTF")

        all_records = dict(mature_records)
        if include_premrna:
            pre_records = _build_gene_premrnas(mature_records, fasta)
            all_records.update(pre_records)

        variants, tx_variants = _load_or_plant_variants(
            all_records,
            fasta,
            variants_cfg or {},
            seed=seed,
            project_root=root_p,
        )

    return TranscriptomeBundle(
        transcripts=all_records,
        chrom_sizes=chrom_sizes,
        excluded=excluded,
        variants=variants,
        tx_variants=tx_variants,
        spliced_sequences_sha256=digest.hexdigest(),
    )


def save_transcriptome_bundle(bundle: TranscriptomeBundle, path: str | Path) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out, "wb", compresslevel=3) as handle:
        pickle.dump(bundle, handle, protocol=pickle.HIGHEST_PROTOCOL)


def load_transcriptome_bundle(path: str | Path) -> TranscriptomeBundle:
    with gzip.open(Path(path), "rb") as handle:
        return pickle.load(handle)

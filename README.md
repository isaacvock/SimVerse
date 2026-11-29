# SimVerse

`SimVerse` is a modular, Snakemake-native framework for first-principles simulation of post-transcriptional RNA biology and raw NGS sequencing data. Modeled directly on `SnakeVerse`'s configuration grammar, `SimVerse` combines mechanistic sequence-to-function regulatory models with molecule-coherent library and sequencing physics across five modalities:

1. **`nrseq`** — Nucleotide-recoding RNA-seq (`slam_seq` single-label `s4U -> TC`; `tilac_dual_label` `s4U + s6G`) driven by sequence-to-stability regulatory logic (`k_deg`, implied `k_syn` and `k_proc`, plus mature and intronic pre-mRNA reads).
2. **`eclip`** — RBP crosslinking assays (`encode_eclip` with multiplexed 5' R1 inline barcodes, 5-nt biological R2 UMI, and RT truncation; `karimzadeh_ecclip_2026` with 8-nt UMI-only R2, 3-nt 5' R1 prefix, poly(A) tail, and MarathonRT read-through; `parclip_4su` with crosslink `T -> C` transitions).
3. **`mutational_profiling`** — Deaminase-fusion RBP binding assays (`hypertribe` ADAR `AG`, `stamp` APOBEC1 `CT`, and `dual_deaminase` MAPIT-seq/PIE-seq `AG + CT`) with spatial linker reach kernels, enzyme context preferences, diploid germline SNPs, and matched negative controls.
4. **`riboseq`** — Ribosome profiling (`riboseq_matched_rnaseq`) with Kozak scoring, 5'UTR secondary-structure barriers, mechanistic uORF/oORF scanning & re-initiation, codon/peptide-stall analytic queuing or stochastic 10-codon TASEP, 28–32 nt 3-nt phased footprints, rRNA contaminants, and matched RNA-seq.
5. **`rnaseq`** — Empirical-abundance bulk RNA-seq (`bulk_rnaseq`) across mature isoforms and nascent pre-mRNAs.

---

## Configuration in One Minute

Like `SnakeVerse`, one Snakemake invocation simulates one assay in a single biological condition. Snakemake is the runner; `config/bin/simflow.py` materializes, explains, and validates editable files from `config/_catalog/`:

```text
config/config.yaml              active-run pointer
config/runs/<run>.yaml          modality, simulation_tier, assay physics, library layout
config/samples/<run>.tsv        simulated sample units, technical controls, barcodes, read depths
config/regulatory/<run>.yaml    first-principles sequence-to-biology grammar & structure mode
config/references/<ref>.yaml    genome FASTA, GTF, empirical abundance source, optional caches
config/profiles/<prof>.yaml     reusable fragmentation, PCR/UMI, and Illumina Phred models
```

### Three Execution Tiers on Shared Ground Truth

Set `simulation_tier` in `config/runs/<run>.yaml`:
- **`latent_biology`** *(seconds)*: Assembles spliced isoforms + pre-mRNAs, evaluates sequence/structural regulatory grammar, and writes `ground_truth/` tables, component decompositions, and diagnostic plots (ideal for rapid ML iteration).
- **`counts_and_tracks`** *(seconds to ~1 min)*: Adds `counts/` tables and tracks sampled directly from technical distributions (`EZbakR`-ready `nrseq_cB.tsv.gz`, `SnakeVerse`-formatted `per_base/*.tsv.gz`, stranded crosslink tracks, and gene/isoform counts) without writing FASTQs.
- **`raw_fastq`** *(minutes)*: Runs the 5-stage Numba/`isal` Molecule-to-FASTQ engine and writes ready-to-run `results/<run>/snakeverse/samples.tsv` (plus `fastq2ezbakr_samples.csv` for `nrseq`).

---

## Quickstart

```bash
# 1. Inspect available modalities and recipes
python config/bin/simflow.py list modalities
python config/bin/simflow.py list recipes --modality nrseq

# 2. Initialize a complete editable run
python config/bin/simflow.py init-run \
  --modality nrseq \
  --recipe slam_seq \
  --genome hg38 \
  --run-name my_slam

# 3. Edit config/references/hg38.yaml (FASTA, GTF, empirical quant.sf or FASTQ),
#    then inspect and validate:
python config/bin/simflow.py explain
python config/bin/simflow.py validate

# 4. Dry-run and execute with Snakemake
snakemake --configfile config/config.yaml --use-conda --cores 8 --dry-run
snakemake --configfile config/config.yaml --use-conda --cores 8
```

### RNA Secondary Structure (`none` | `stem_loop_scanner` | `rnaplfold`)

By default, `regulatory.structure.mode` is `none` (primary sequence + topological splice/reading-frame landmarks).
- **`stem_loop_scanner`**: Zero-dependency Numba hairpin and local pairing scanner (evaluates base-paired flanking stems for motifs with `structure_gate: stem_loop` and 5'UTR cap hairpins in seconds).
- **`rnaplfold`**: Uses `ViennaRNA` local McCaskill unpaired probabilities (`reference.caches.accessibility_cache`). Following `SnakeVerse`'s index convention, if `accessibility_cache` does not exist yet, Snakemake automatically builds it via `workflow/envs/viennarna.yaml`; when `structure.mode` is not `rnaplfold`, `ViennaRNA` is never required.

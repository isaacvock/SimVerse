#set document(
  title: "SimVerse: First-Principles Regulatory Grammar and Domain Models",
  author: "SimVerse Technical Reference",
)

#set page(
  paper: "us-letter",
  margin: (top: 0.72in, bottom: 0.72in, left: 0.75in, right: 0.75in),
  header: context {
    if counter(page).get().first() > 1 [
      #set text(size: 8.5pt, fill: rgb("#555e68"))
      *SimVerse Technical Report* #h(1fr) First-Principles Regulatory Grammar & Domain Models
      #v(-4pt)
      #line(length: 100%, stroke: 0.4pt + rgb("#cbd5e1"))
    ]
  },
  footer: context [
    #set text(size: 8.5pt, fill: rgb("#555e68"))
    #line(length: 100%, stroke: 0.4pt + rgb("#cbd5e1"))
    #v(2pt)
    `config/regulatory/<run>.yaml` Specification & Mathematical Reference #h(1fr) Page #counter(page).display("1 of 1", both: true)
  ],
)

#set text(
  font: "Libertinus Serif",
  size: 9.7pt,
  fill: rgb("#1a202c"),
)

#set par(justify: true, leading: 0.55em, spacing: 0.76em)
#set heading(numbering: "1.1")

#show heading.where(level: 1): it => block(above: 1.25em, below: 0.55em, sticky: true)[
  #set text(size: 12.8pt, weight: "bold", fill: rgb("#0f2942"))
  #it
  #v(-3pt)
  #line(length: 100%, stroke: 0.7pt + rgb("#0f2942"))
]

#show heading.where(level: 2): it => block(above: 0.98em, below: 0.38em, sticky: true)[
  #set text(size: 10.6pt, weight: "bold", fill: rgb("#1e4976"))
  #it
]

#show heading.where(level: 3): it => block(above: 0.75em, below: 0.3em, sticky: true)[
  #set text(size: 9.7pt, weight: "bold", fill: rgb("#2d3748"))
  #it
]

#show raw.where(block: false): it => highlight(
  fill: rgb("#eef2f6"),
  radius: 2pt,
  extent: 1pt,
  text(fill: rgb("#0f172a"), size: 8.6pt, it),
)

#show raw.where(block: true): it => block(
  width: 100%,
  fill: rgb("#f8fafc"),
  stroke: (left: 2.5pt + rgb("#3b6e9c"), rest: 0.5pt + rgb("#e2e8f0")),
  inset: 6.5pt,
  radius: 3pt,
  breakable: false,
)[
  #set text(size: 7.7pt, fill: rgb("#0f172a"))
  #set par(leading: 0.42em)
  #it
]

#let callout(title, body, accent: rgb("#1e4976"), bg: rgb("#f0f6fc")) = block(
  width: 100%,
  fill: bg,
  stroke: (left: 3pt + accent, rest: 0.5pt + accent.lighten(65%)),
  inset: (x: 10pt, y: 7pt),
  radius: 3pt,
  breakable: false,
)[
  #text(weight: "bold", fill: accent)[#title.] #body
]

// ---------------------------------------------------------------------------
// TITLE BANNER
// ---------------------------------------------------------------------------
#block(
  width: 100%,
  fill: rgb("#0f2942"),
  inset: (x: 18pt, y: 14pt),
  radius: 4pt,
)[
  #text(size: 8.6pt, weight: "semibold", tracking: 0.8pt, fill: rgb("#93c5fd"))[SIMVERSE ARCHITECTURE & BIOPHYSICAL SPECIFICATION]
  #v(3pt)
  #text(size: 17pt, weight: "bold", fill: white)[First-Principles Regulatory Grammar and Domain Models]
  #v(4pt)
  #text(size: 9.5pt, fill: rgb("#e2e8f0"))[
    Detailed reference on simulated post-transcriptional biology, mathematical formulations, simplifying assumptions, and user configuration (#text(font: "DejaVu Sans Mono", size: 8.6pt, fill: rgb("#bfdbfe"))[config/regulatory/\<run\>.yaml]) in *SimVerse*.
  ]
]

#v(0.35em)

= Architectural Boundary & Biological Scope

`SimVerse` factors simulation into two decoupled layers: *(1) Stage 1 (`latent_biology`)* in `workflow/simverse/grammar.py` and `workflow/simverse/domains/`, which maps reference RNA sequence and structure onto latent kinetic rates and single-nucleotide molecular occupancies, and *(2) Stages 2--3 (`counts_and_tracks` and `raw_fastq`)* in `workflow/simverse/engine/`, which sample chemical conversions, UV crosslinks, deaminase edits, ribosome footprints, barcodes/UMIs, PCR clones, and Phred-calibrated sequencing reads from those latent states.

By design, `SimVerse` v1 simulates *single-condition steady-state post-transcriptional regulation* rather than transcriptional control. Mature isoform abundances ($M_(g,j)$) and nascent pre-mRNA abundances ($P_g$) are anchored directly to empirical RNA-seq quantifications (e.g., Salmon `quant.sf`) and are _never_ modified by downstream simulated parameters. Instead, sequence-to-biology models govern mRNA decay ($k_"deg"$), equilibrium RBP occupancy ($theta_f (x)$), and translation initiation/elongation ($k_"init", rho(c)$).

#figure(
  table(
    columns: (0.95fr, 1.35fr, 1.85fr, 1.85fr),
    inset: 5.5pt,
    align: (left, left, left, left),
    stroke: 0.5pt + rgb("#cbd5e1"),
    fill: (_, y) => if y == 0 { rgb("#e2e8f0") } else if calc.odd(y) { rgb("#f8fafc") } else { white },
    [*`domain`*], [*Modalities*], [*Simulated Biology*], [*Primary `ground_truth/` Outputs*],
    [`stability`], [`nrseq`, \ `rnaseq`], [EJC-occluded $"m"^6"A"$ (`DRACH`), codon optimality, NMD, $3'$UTR motifs & hairpins, $3'$ positional decay, cooperativity, $k_"deg", k_"syn", k_"proc", f_"new"$], [`simulated_stabilities.csv` \ `transcript_components.csv.gz` \ `kinetics.tsv.gz` \ `motif_sites.csv.gz`],
    [`rbp_binding`], [`eclip`, \ `mutational_profiling`], [1D lattice equilibrium occupancy $theta_f (x)$, steric footprint exclusion, homotypic/heterotypic cooperativity, compartment & CDS eviction], [`transcript_rbp_summary.tsv.gz` \ `binding_sites.tsv.gz` \ `true_crosslink_density.*.bw` \ `editing_sites.tsv.gz`],
    [`translation`], [`riboseq`], [Kozak context, $5'$UTR cap hairpins, uORF/oORF leaky scanning & re-initiation, codon speeds, `PP`/basic stalls, analytic/TASEP $rho(c)$], [`translation_summary.tsv.gz` \ `uorfs.tsv.gz` \ `codon_occupancy.npz`],
    [`none`], [`rnaseq`, \ `nrseq`], [Neutral pass-through latent rates for pure empirical abundance benchmarking], [`abundances.tsv.gz` \ `kinetics.tsv.gz`],
  ),
  caption: [Overview of regulatory domains, downstream modalities, and exact ground-truth artifacts.],
)

= Shared Sequence, Landmark, and Secondary-Structure Layer

All regulatory domains consume a shared `TranscriptomeBundle` (`transcriptome.py`), `StructureProvider` (`structure.py`), and motif/codon scanner library (`grammar.py`).

== Spliced Isoform & Unspliced Pre-mRNA Representation
- *Mature Spliced Isoforms (`is_premrna = false`)*: Constructed from GTF `exon`, `CDS`, and `stop_codon` records in $5' arrow.r 3'$ RNA sense orientation (reverse-complemented for `-` strand genes) using zero-based, half-open intervals. For coding transcripts, spliced CDS contiguity and phase (`phase == (-used) mod 3`) are verified; `cds_in_frame` strips `initial_phase` bases at the $5'$ boundary and excludes terminal `UAA`/`UAG`/`UGA` stop codons (whether annotated via `stop_codon` or embedded at the $3'$ end of `CDS`). Spliced exon--exon junction offsets are stored in `junctions_tx`. Every base receives a region code: `0 = utr5`, `1 = cds`, `2 = utr3`, `3 = intron`, or `4 = noncoding_exon`.
- *Unspliced Gene Pre-mRNAs (`<gene_id>.I`, `is_premrna = true`)*: Built for every multi-exon gene across $[min "exon"_"start", max "exon"_"end")$. Union exonic bases are marked `4` (`noncoding_exon`) and strictly intronic intervals are marked `3` (`intron`). Vectorized binary search (`tx_array_to_genomic`) maps any transcript coordinate exactly onto genomic coordinates.

== Motif Family Deduplication & Sense-Codon Representations
- *Lookahead & Hierarchical Family Scanning (`scan_motifs_in_sequence`)*: Motifs are matched on uppercase RNA (`T -> U`) via regex lookahead `(?=({pattern}))` so overlapping distinct families are retained. Motifs sharing a `family` string (e.g., `ARE`: `ARE_nonamer` priority $3 >$ `ARE_heptamer` priority $2 >$ `ARE_pentamer` priority $1$) are sorted by `(-priority, -length, start)` and any lower-priority match strictly contained within an accepted higher-priority span $[a, b]$ is suppressed. Each `AUUUA` core therefore receives its longest matching ARE class once, while distinct overlapping cores (e.g., `AUUUAUUUA`) both register.
- *Sense-Codon Logits & Human Codon Optimality (`compute_codon_features`)*: Across the $61$ sense codons $cal(C)$, smoothed frequencies $p_c = (n_c + alpha) / (N_"sense" + 61 alpha)$ (`codon_pseudocount` $alpha = 0.5$) define logit predictors $ln(p_c / (1 - p_c))$ alongside mean codon optimality $overline(o)_i = (1 / N_"sense") sum_(c in cal(C)) n_(i,c) o_c$, where `HUMAN_CODON_OPTIMALITY` assigns $o_c = +0.75$ to 20 GC3/high-tAI optimal human codons (`CUG, AUC, GAC, GAG, UUC, GGC`, etc.), $-0.75$ to 20 AU3/rare codons (`UUA, AUA, CUA, GUA, UCA`, etc.), and $+0.05$ to the 21 neutral codons.

== RNA Secondary Structure Modes (`regulatory.structure`)
Because intracellular helicases and translating ribosomes melt most weak long-range structures in vivo, `structure.mode` defaults to `none` and provides two local structural engines when structural gating or epistasis is desired:

1. *`none` (Default)*: Unpaired probability $u(x) equiv 1.0$; all structural multipliers equal $1.0$.
2. *`stem_loop_scanner` (Zero-dependency Numba scanner)*:
   - _Local unpaired heuristic_ (`compute_local_unpaired_prob`): Scans a $45"-nt"$ window for contiguous antiparallel stems of length $>= s_"min"$ (`stem_min_bp`, default $4$) with pair weights $w_"GC" = 1.2$, $w_"AU" = 0.85$, $w_"GU" = 0.45$. Detected stems add $0.35 S_"stem"$ to paired bases' load $L(x)$, yielding $u(x) = max(exp(-L(x)), 0.05)$.
   - _Exact hairpin covariation gate_ (`has_flanking_stem_loop`): For motifs with `structure_gate: stem_loop` (e.g., Roquin `CDE_hairpin`), inspects $0$--$2" nt"$ symmetric spacers around the matched loop $[a, b)$ for $>= s_"min"$ contiguous Watson--Crick or `G-U` wobble base pairs, returning $1.0$ if present and $0.0$ otherwise. Single-strand stem mutations abolish recognition; compensatory opposite-strand mutations rescue it.
3. *`rnaplfold` (`ViennaRNA` McCaskill partition function cache)*: Invokes `RNAplfold -W W -L L -u k` (defaults `W=120, L=80, k=6`, `fold_introns=false` in `reference.caches`) to cache local unpaired probabilities $u_1 (x)$ and $u_k (x)$ in a compressed `float16` `.npz` file. If `accessibility_cache` does not exist yet, Snakemake automatically adds `build_rnaplfold_cache` (`workflow/envs/viennarna.yaml`) to the DAG.

For any motif spanning $[a, b)$ with mean unpaired probability $overline(u) = (b - a)^(-1) sum_(x=a)^(b-1) u_1 (x)$ and exponent $gamma =$ `structure_gamma` (default $1.0$), the structural multiplier $g_"struct"$ is:
$ g_"struct" (a, b) = cases(
  1.0 & "if gate = none or structure.mode = none",
  bb(I)("flanking stem" >= s_"min") & "if gate = stem_loop",
  max(overline(u), 10^(-3))^gamma & "if gate = unpaired",
  max(1 - overline(u), 10^(-3))^gamma & "if gate = paired"
) $

= Domain 1: mRNA Stability & Steady-State Kinetics (`domain: stability`)

Implemented in `workflow/simverse/domains/stability.py`, Domain 1 models sequence-driven mRNA degradation (`nrseq` and `rnaseq`), where higher standardized `log_kdeg` indicates faster turnover.

== Baseline Architecture (`baseline.mode`)
Coding mature isoforms receive one of three baseline models $B_i$:
- *`mechanistic_m6a_codon` (Default)*: Evaluates three mechanistic coding/splicing pathways directly from sequence and exon geometry:
  1. _Codon optimality stabilization_: $C_i^"codon" = -w_"codon" overline(o)_i$ (`codon_optimality_weight` $w_"codon" = 0.35$).
  2. _EJC-occluded $"m"^6"A"$ decay_: Scans mature RNA downstream of `cds_start` (CDS + $3'$UTR) for `drach_pattern` (`[AGU][AG]AC[ACU]`). Matches whose central adenosine $x_A = "start" + 2$ lies within $d_"EJC"$ (`ejc_exclusion_nt` $= 100" nt"$) of any exon--exon junction are sterically occluded by the Exon Junction Complex; unoccluded matches ($N_(i,"DRACH")^"active"$) add $C_i^"m6A" = N_(i,"DRACH")^"active" beta_"DRACH"$ (`drach_per_site_effect` $= 0.12$).
  3. _Nonsense-Mediated Decay (NMD)_: Triggered when the stop codon (`utr3_start`) sits $> d_"NMD"$ (`nmd_ejc_downstream_nt` $= 55" nt"$) upstream of the $3'$-most splice junction ($j_(max) - "utr3_start" > d_"NMD"$), adding $C_i^"NMD" = beta_"NMD"$ (`nmd_log_kdeg_boost` $= 1.10$; else $0$).
  With intercept $beta_0 = -"mean"_i (C_i^"codon" + C_i^"m6A")$, the baseline is $B_i = beta_0 + C_i^"codon" + C_i^"m6A" + C_i^"NMD"$.
- *`fitted_ols`*: Exact port of `simulate_stabilities.py`, fitting 5-fold cross-validated `StandardScaler + LinearRegression` OLS to `reference.measured_kdeg_table` (`transcript_id, log_kdeg`) on the $61$ sense-codon logits plus $ln((N_"CDS,junc" + alpha_J) / (L_"CDS" / 1000))$ (`junction_pseudocount` $alpha_J = 1.0$).
- *`none`*: Sets $B_i = 0$ for pure $3'$UTR motif simulations.

== $3'$UTR Cis-Regulatory Grammar, Length Correction, & Exact Reconstruction
1. *Positional Site Effects*: Each $3'$UTR motif hit $s$ at distance $d_s = L_"UTR3" - "end"_s$ from the $3'$ end receives positional weight $w_"pos" (d_s) = f + (1 - f) exp(-d_s / L_"decay")$ (`floor` $f = 0.10$, `decay_length_nt` $L_"decay" = 500" nt"$; or $1.0$ when `position_rule.enabled: false`) and contributes $e_s = beta_(m(s)) M_"global" g_"struct" (s) w_"pos" (d_s)$.
2. *Pairwise Cooperativity*: Each rule `(motif_a, motif_b, max_separation_nt, bonus)` adds $b_(a b) = beta_"pair" M_"global" sqrt(w_"pos" (d_a) w_"pos" (d_b))$ for every non-overlapping pair $(a, b)$ with $|"start"_b - "start"_a| < W_"pair"$.
3. *Asymptotic Saturation*: Raw UTR sum $U_i^"raw" = sum_s e_s + sum_((a,b)) b_(a b)$ is optionally capped via `saturation_cap` $C > 0$: $U_i^"sat" = C(1 - exp(-U_i^"raw" / C))$ (or $U_i^"raw"$ when `saturation_cap: null`).
4. *Frozen Cubic B-Spline Length Normalization*: When `length_normalization.mode` is `utr` or `target`, OLS is fitted before noise on $[L_"UTR3", "BSpline"_3 (ln(1 + L_"UTR3"); K "quantile knots")]$ against $U^"sat"$ (`utr`) or $B + U^"sat"$ (`target`), centered on `centering_population` (`all` or `measured`), and subtracted ($U_i^"adj" = U_i^"sat" - L_i^"corr"$). Noiseless residuals are thus orthogonal to raw $3'$UTR length while preserving local per-site increments at fixed length.
5. *Standardized Target*: With seeded $epsilon_i ~ cal(N)(0, 1)$ and `noise.latent_sd` $sigma$, every simulated target in `simulated_stabilities.csv` is exactly reconstructible from `transcript_components.csv.gz`:
   $ Y_i = (B_i + U_i^"sat" - L_i^"corr" - mu_"center" + sigma epsilon_i - mu_Z) / sigma_Z $

== Physical Kinetics & Steady-State Pre-mRNA Reconciliation
Standardized $Y_i$ (with non-coding transcripts set to $Y_i = 0$) maps onto physical degradation rate constants $k_("deg",i)$ ($"hr"^(-1)$):
$ k_("deg",i) = "clip"((ln 2 / t_(1/2,"med")) exp(Y_i sigma_"nat"), k_(min), k_(max)) $
(defaults: `median_half_life_hr` $= 3.5" hr"$, `log_kdeg_sd_natural` $= 0.60$, $[k_(min), k_(max)] = [0.02, 4.00]" hr"^(-1)$). Under steady-state precursor--product kinetics $emptyset arrow.r^(k_"syn") P_g arrow.r^(k_"proc") M_(g,j) arrow.r^(k_"deg") emptyset$ with empirical $(M_(g,j), P_g)$ fixed, synthesis and gene-level splicing/processing rates are uniquely determined:
$ k_("syn",g,j) = M_(g,j) k_("deg",g,j), #h(2em) k_("proc",g) = (sum_(j in g) M_(g,j) k_("deg",g,j)) / P_g $
For an NR-seq metabolic pulse of duration $t_L$, `modules.kinetics.kinetic_model` computes fraction-new ($f_"new"$):
- *`simple` (Default)*: $f_("new",g,j)^"mat" (t_L) = 1 - exp(-k_("deg",g,j) t_L)$ and $f_("new",g)^"pre" (t_L) = 1.0$.
- *`two_step_ode`*: With $k_p = max(k_("proc",g), k_(p,min))$ (`min_kproc` $= 0.25" hr"^(-1)$), $f_("new",g)^"pre" (t_L) = 1 - exp(-k_p t_L)$ and Bateman precursor--product kinetics $f_("new",g,j)^"mat" (t_L) = 1 - (k_p e^(-k_d t_L) - k_d e^(-k_p t_L)) / (k_p - k_d)$.

#callout("Assumptions & Edge Cases in Domain 1")[
  (1) Motif effects act additively on $log k_"deg"$ prior to optional saturation; (2) in `mechanistic_m6a_codon`, all unoccluded `DRACH` sites carry equal expected effect rather than modeling trans-factor METTL3 saturation; (3) because $k_"deg"$ is simulated independently of empirical $M_g / P_g$, `simple` is the recommended default so genes with high empirical intronic TPM $P_g$ and slow simulated $k_"deg"$ do not acquire artificial multi-hour splicing lags unless two-compartment ODE inference (`two_step_ode`) is specifically under evaluation.
]

= Domain 2: Equilibrium RBP Binding, Crosslinking, & Editing (`domain: rbp_binding`)

Implemented in `workflow/simverse/domains/rbp.py` and `numba_kernels.py`, Domain 2 computes single-nucleotide equilibrium RBP occupancy $theta_f (x) in [0, 1]$ shared by `eclip` and `mutational_profiling`.

== Statistical Weight Landscape $z_f (x)$
For each configured factor $f$ on transcript or pre-mRNA $i$ of length $L$:
1. *Compartment & Region Weights*: If `compartment: cytoplasmic` and $i$ is a `.I` pre-mRNA, $z_f (x) equiv 0$. Otherwise, base $x$ receives region weight $w_"reg" (x)$ from `region_weights` (`utr5`, `cds`, `utr3`, `intron`), with `cds` multiplied by $(1 - c_"evict")$ (`cds_ribosome_eviction`, default $0.65$) to model ribosome passage stripping RBPs from coding regions.
2. *Splice-Junction Landmarks*: `landmark_rules.junction_multiplier` scales $w_"reg" (x)$ within $plus.minus$`junction_window_nt` of every exon--exon junction (e.g., perijunctional intronic enrichment for RBFOX2).
3. *Thermodynamic Sequence & Structure Affinity*: Initialized to non-specific background binding $z_f (x) = [P_f] b_0 w_"reg" (x)$ (`concentration` $[P_f]$, `background_affinity` $b_0 = 4 times 10^(-4)$), each motif match $h$ starting at $x_h$ with dimensionless free-energy change $Delta Delta G_h$ (`ddg` $< 0$, in $k_B T$ units) adds statistical weight:
   $ z_f (x_h) arrow.l z_f (x_h) + [P_f] w_"reg" (x_h) exp(-Delta Delta G_h) g_"struct" (h) $

== Exact 1D Lattice Statistical Mechanics (`solve_1d_rbp_occupancy`)
Given steric footprint width $w =$ `footprint_nt`, homotypic cooperativity window $W_"coop" =$ `cooperativity.window_nt`, and Boltzmann boost $omega = exp(-Delta Delta G_"coop")$, `SimVerse` solves the exact 1D grand-canonical partition function in log-space in $O(L W_"coop")$ operations. Let $F_k$ be the prefix partition function on $[0, k)$ ($F_0 = 1$) and $B_i$ be the statistical weight on $[0, i+w)$ of configurations placing a footprint at $i = k - w$:
$ B_i = z_f (i) F_i + (omega - 1) z_f (i) sum_(j = max(0, i - W_"coop"))^(i - w) B_j, #h(2em) F_k = F_(k-1) + B_(k-w) $
Because $B_j$ fixes a footprint ending at $j + w$ and leaves $[j+w, i)$ _unbound_, summing $(omega - 1) z_f (i) B_j$ weights nearest-neighbor cooperative pairs exactly without double-counting multi-protein chains. The backward suffix partition function $R_k$ ($R_L = 1$) and post-footprint sensitivity $A_k$ satisfy:
$ A_k = R_(k+w) + (omega - 1) sum_(m = k + w)^(min(L - w, k + W_"coop")) z_f (m) A_m, #h(2em) R_k = R_(k+1) + z_f (k) A_k $
Exact marginal footprint-start probability is $p_"start" (i) = B_i A_i / F_L$, and nucleotide occupancy is the sliding sum $theta_f (x) = sum_(i = max(0, x - w + 1))^(min(x, L - w)) p_"start" (i) in [0, 1]$.

*Multi-Factor Competition & Heterotypic Cooperativity*: When $>= 2$ factors are configured (`rbp_dual_complex.yaml`), a coupled second pass scales each factor's weights by steric occlusion from other factors $product_(g != f) "clip"(1 - 0.85 theta_g (x), 0.05, 1.0)$ and heterotypic neighborhood co-recruitment $1 + (e^(-Delta Delta G_(f g)) - 1) "clip"((theta_g ast bold(1)_([-W_(f g), W_(f g)]))(x), 0, 1)$, then re-solves the exact 1D transfer matrix.

== Downstream Bridges to UV Crosslinking & Deaminase Mutational Profiling
- *CLIP Crosslinking (`modules.clip_physics`)*: Specific crosslink weight at nucleotide $x$ is $lambda_i^"IP" (x) = theta_(f_1, i)(x) kappa_"UV" ("base"_x)$ (`uv_bias` defaults to 254 nm uridine preference `U:1.0, G:0.25, C:0.15, A:0.10`; PAR-CLIP uses `U:1.0, others:0.02–0.04`), while background is $lambda_i^"bg" (x) = 0.2 kappa_"UV" ("base"_x) + 0.05$. Bound motifs lacking nearby uridines naturally yield attenuated or shifted crosslink peaks relative to $theta(x)$.
- *Deaminase Editing (`modules.deaminase_physics`)*: Each editor (`ADAR` $arrow.r$ `AG` on sense `A`; `APOBEC1` $arrow.r$ `CT` on sense `C`) convolves $theta_f$ via FFT with an asymmetric two-sided Gaussian linker reach kernel $K_"edit" (Delta)$ (`footprint_exclusion_nt` $plus.minus 4" nt"$ masked under the RBP footprint; configurable `upstream_peak_nt`, `downstream_peak_nt`, `sigma_nt`, `max_distance_nt`), multiplied by local $5'$ and $3'$ dinucleotide + structure context weight $gamma_"enz" (y)$:
  $ p_"treat" (y) = 1 - exp(-(eta_"bg" + eta_(max) (theta_f ast K_"edit")(y)) gamma_"enz" (y)), #h(1.5em) p_"ctrl" (y) = 1 - exp(-eta_"bg" gamma_"enz" (y)) $
  Bound sites lacking editable `A`/`C` bases in favorable contexts within linker reach naturally create false-negative editing blind spots.

#callout("Assumptions in Domain 2")[
  (1) Free $[P_f]$ is buffered across transcripts; (2) single-factor occupancy is exact in 1D statistical mechanics, whereas multi-factor competition/synergy uses a fast two-pass mean-field coupling rather than an exponential joint state space; (3) `cds_ribosome_eviction` is a transcript-uniform scalar rather than coupled to Domain 3's per-transcript ribosome flux.
]

= Domain 3: Translation Initiation, uORFs, & TASEP (`domain: translation`)

Implemented in `workflow/simverse/domains/translation.py` and `numba_kernels.py`, Domain 3 models cap-dependent initiation, uORF/oORF regulation, and codon-level ribosome traffic across coding isoforms (`riboseq`).

== 43S Loading, Cap Hairpin Barrier, Kozak Context, & uORF/oORF Scanning
1. *Cap-Proximal Secondary Structure*: Over the $5'$-most $W_"cap" = min("cap_structure_window_nt", "cds_start")$ bases (default $50" nt"$), 43S loading scales by $F_"cap" = max(overline(u)_([0, W_"cap")), 0.05)^(w_"cap")$ (`cap_hairpin_repressive_weight` $w_"cap" = 0.50$; $1.0$ if `structure.mode: none`).
2. *Kozak Context Score $S_"Kozak" (p)$*: Around a candidate start triplet at $p$, adds $+0.45$ (`kozak_minus3_purine_bonus`) if base $p - 3 in {"A", "G"}$ else $-0.25$; $+0.25$ (`kozak_plus4_guanine_bonus`) if base $p + 3 = "G"$; and $+0.10$ (`kozak_c_rich_leader_bonus`) if $[p-6, p)$ has $>= 50%$ `C`.
3. *Sequential Leaky Scanning & 40S Re-Initiation (`uorf_scanning`)*: Scanning flux $F_"scan"$ starts at $1.0$ and steps $p = 0 dots "cds_start" - 3$:
   - At each `AUG` or enabled near-cognate (`CUG, GUG`), capture probability is $p_"cap" (p) = "clip"(p_("AUG",0) e^(0.55 S_"Kozak" (p)) alpha_"nc"^(bb(I)("codon" != "AUG")), 0.01, 0.92)$ (`aug_base_capture_prob` $= 0.55$, `near_cognate_capture_scale` $= 0.18$). Captured flux $F_u = F_"scan" p_"cap" (p)$ translates the uORF while $F_"scan" arrow.l F_"scan" (1 - p_"cap" (p))$ continues scanning.
   - Tracing triplets from $p$ to the first in-frame stop $p_"stop"$:
     - _Terminated uORF_ ($p_"stop" <= "cds_start"$, length $L_u = p_"stop" - p$, spacer $d_"sp" = "cds_start" - p_"stop"$): elongating ribosomes bypass intervening start sites inside $[p, p_"stop")$ and return re-initiating 40S subunits at $p_"stop"$ with fraction $p_"reinit" = p_("reinit",max) exp(-L_u / L_(u,"decay")) (1 - exp(-max(d_"sp", 1) / L_"spacer"))$ (`reinitiation_max_prob` $= 0.40$, $L_(u,"decay") = 90" nt"$, $L_"spacer" = 50" nt"$).
     - _Overlapping out-of-frame oORF_ ($p_"stop" > "cds_start"$, $("cds_start" - p) mod 3 != 0$): translates past the main `AUG` out of frame, permanently siphoning $F_u$ from main-CDS initiation while depositing authentic out-of-frame footprints.
   - Effective main-CDS initiation rate (with log-normal noise $eta_i ~ cal(N)(0, sigma_"init"^2)$, `kinit_log_sd` $= 0.12$):
     $ k_("init",i) = "clip"(k_("init",0) F_"cap" F_"scan" ("cds_start") e^(S_"Kozak" ("cds_start")), 10^(-4), k_("init",max)) e^(eta_i) $

== Codon Elongation, Peptide Stalls, & Queuing / TASEP Solvers
Each sense codon $c in {0, dots, N-1}$ starts at $k_"elong" (c) = overline(k)_"elong" exp(sigma_"opt" o_("codon"(c)))$ (`mean_kelong` $= 5.5" s"^(-1)$, `codon_optimality_spread` $= 0.35$), modified by:
- *Poly-proline stall*: $times 0.22$ (`poly_proline_stall_factor`) when codons $c-1$ and $c$ are both proline (`CCU/CCC/CCA/CCG`).
- *Exit-tunnel poly-basic stall*: $times 0.45$ (`poly_basic_stall_factor`) when $>= 3$ codons in $[c-8, c-2]$ encode basic `K`/`R` residues.
- *Start & stop kinetics*: Codon $0$ scaled by `start_codon_dwell_factor` ($0.30$); stop codon $N$ appended with release rate `stop_termination_rate` ($k_"term" = 0.85" s"^(-1)$).

Steady-state codon P-site occupancy $rho_i (c)$, protein synthesis flux $J_i$, and collision rate with footprint $W_r =$ `ribosome_footprint_codons` ($10$ codons) are solved via `elongation.solver`:
- *`analytic_queue` (Default)*: Bounds steady-state current $J$ by entry steric occlusion over $[0, W_r)$ and bottleneck service capacity, sets $rho(c) = "clip"(J / k_"elong" (c), 0, 0.95)$, and propagates trailing disome pileup to $c - W_r$ upstream of stalls ($rho(c) > 0.25$).
- *`stochastic_tasep`*: Exact continuous-time Gillespie Monte Carlo TASEP with hard-rod steric exclusion of $W_r = 10$ codons (entry at $0$ iff $[0, W_r)$ are empty; hop $c arrow.r c+1$ iff $c + W_r$ is empty), warmed up for `tasep_warmup_steps` ($3000$) and time-averaged over `tasep_sample_steps` ($3000$).

#callout("Assumptions in Domain 3")[
  (1) `analytic_queue` captures leading trailing-ribosome pileup ($c - W_r$) rather than multi-ribosome traffic cascades; select `stochastic_tasep` when deep multi-ribosome queues are needed; (2) uORF footprints assume uniform elongation $overline(k)_"elong"$; (3) ribosome collisions are logged in `translation_summary.tsv.gz` and do not feed back into mRNA $k_"deg"$ unless linked via `custom_hook`.
]

= User Configuration & Custom Extensibility Reference

== File Ownership Summary
`python config/bin/simflow.py init-run` materializes a complete, self-contained regulatory file at `config/regulatory/<run>.yaml` (with no hidden runtime inheritance from `_catalog/`):
- *`config/regulatory/<run>.yaml`*: Owns `domain`, `structure`, `baseline`, `motifs`/`factors`, positional/cooperativity rules, `initiation`/`elongation` rules, and `custom_hook`.
- *`config/references/<genome>.yaml`*: Owns `fasta`, `gtf`, `abundance_source`, optional `measured_kdeg_table` (used when `baseline.mode: fitted_ols`), and `caches.accessibility_cache` + `rnaplfold_*` window settings.
- *`config/runs/<run>.yaml`*: Owns `seed`, `simulation_tier` (`latent_biology` | `counts_and_tracks` | `raw_fastq`), and _assay measurement physics_ (`modules.kinetics`, `modules.clip_physics`, `modules.deaminase_physics`, `modules.riboseq_physics`).

== Complete `config/regulatory/<run>.yaml` Templates

=== Domain 1 (`stability`)
```yaml
schema_version: 2
domain: stability
structure: {mode: none, stem_min_bp: 4, loop_min_nt: 3, loop_max_nt: 8}
baseline:
  mode: mechanistic_m6a_codon     # mechanistic_m6a_codon | fitted_ols | none
  codon_pseudocount: 0.5
  junction_pseudocount: 1.0
  mechanistic_params:
    drach_pattern: "[AGU][AG]AC[ACU]"
    ejc_exclusion_nt: 100
    drach_per_site_effect: 0.12
    codon_optimality_weight: 0.35
    nmd_ejc_downstream_nt: 55
    nmd_log_kdeg_boost: 1.10
motifs:
  global_multiplier: 1.0
  definitions:
    PRE:         {pattern: "UGUA[AUC]AUA", effect: 0.20, region: utr3, structure_gate: none}
    ARE_nonamer: {pattern: "UUAUUUAUU",    effect: 0.25, region: utr3, family: ARE, priority: 3}
    ARE_pentamer:{pattern: "AUUUA",        effect: 0.05, region: utr3, family: ARE, priority: 1}
    CDE_hairpin: {pattern: "UUC[CU][AG][CU]GAA", effect: 0.00, region: utr3, structure_gate: stem_loop}
position_rule: {enabled: true, landmark: utr3_3prime, floor: 0.10, decay_length_nt: 500.0}
cooperativity:
  - {motif_a: PRE, motif_b: PRE, max_separation_nt: 200, bonus: 0.06}
saturation_cap: null              # float > 0 for asymptotic cap, or null for exact sum
length_normalization: {mode: utr, knots: 6, centering_population: all}
noise: {latent_sd: 0.15, output_scale: center}
physical_rate_mapping: {median_half_life_hr: 3.5, log_kdeg_sd_natural: 0.60, min_kdeg: 0.02, max_kdeg: 4.00}
custom_hook: ""
```

=== Domain 2 (`rbp_binding` — 1 or multiple competing/cooperative RBPs)
```yaml
schema_version: 2
domain: rbp_binding
structure: {mode: none, stem_min_bp: 4}
factors:
  RBP_A:
    target_name: PUM2
    compartment: cytoplasmic      # cytoplasmic | nuclear | both
    footprint_nt: 8
    concentration: 1.0
    background_affinity: 0.0004
    cds_ribosome_eviction: 0.65
    region_weights: {utr5: 0.35, cds: 0.35, utr3: 1.00, intron: 0.05}
    motifs:
      - {name: canonical_PRE, pattern: "UGUA[AUC]AUA", ddg: -6.5, structure_gate: none, structure_gamma: 1.0}
    landmark_rules: {junction_window_nt: 80, junction_multiplier: 1.0}
    cooperativity:  {window_nt: 60, interaction_ddg: -1.4}
heterotypic_interactions: []      # e.g. [{factor_a: RBP_A, factor_b: RBP_B, window_nt: 80, interaction_ddg: -1.5}]
custom_hook: ""
```

=== Domain 3 (`translation`)
```yaml
schema_version: 2
domain: translation
structure: {mode: stem_loop_scanner, stem_min_bp: 5}
initiation:
  base_kinit: 0.08
  max_kinit: 0.35
  kozak_minus3_purine_bonus: 0.45
  kozak_plus4_guanine_bonus: 0.25
  kozak_c_rich_leader_bonus: 0.10
  cap_structure_window_nt: 50
  cap_hairpin_repressive_weight: 0.50
  uorf_scanning:
    enabled: true
    include_near_cognate: true
    near_cognate_codons: [CUG, GUG]
    near_cognate_capture_scale: 0.18
    aug_base_capture_prob: 0.55
    reinitiation_max_prob: 0.40
    reinitiation_uorf_decay_nt: 90.0
    reinitiation_spacer_scale_nt: 50.0
elongation:
  solver: analytic_queue          # analytic_queue | stochastic_tasep
  ribosome_footprint_codons: 10
  mean_kelong: 5.5
  codon_optimality_spread: 0.35
  poly_proline_stall_factor: 0.22
  poly_basic_stall_factor: 0.45
  start_codon_dwell_factor: 0.30
  stop_termination_rate: 0.85
  tasep_warmup_steps: 3000
  tasep_sample_steps: 3000
noise: {kinit_log_sd: 0.12}
custom_hook: ""
```

== Python Escape Hatch (`custom_hook`)
Setting `custom_hook: "path/to/module.py:function_name"` in any regulatory file dynamically imports the target function, records the file's SHA-256 hash into provenance metadata, and passes the evaluated latent state through the user callable:

#figure(
  table(
    columns: (0.85fr, 2.15fr, 2.0fr),
    inset: 5.5pt,
    align: (left, left, left),
    stroke: 0.5pt + rgb("#cbd5e1"),
    fill: (_, y) => if y == 0 { rgb("#e2e8f0") } else if calc.odd(y) { rgb("#f8fafc") } else { white },
    [*`domain`*], [*Hook Call Signature*], [*Return Value*],
    [`stability`], [`fn(bundle, features_df, comp_df, rng)`], [`1D array/Series` overriding `comp_df["simulated_log_kdeg"]`],
    [`rbp_binding`], [`fn(transcript_record, tx_occ_dict, rng)`], [`dict[factor_name, np.ndarray]` of $theta_f (x) in [0, 1]$],
    [`translation`], [`fn(transcript_record, codon_occ_array, rng)`], [`np.ndarray` of per-codon P-site occupancies $rho(c)$],
  ),
  caption: [`custom_hook` Python signatures for arbitrary user-defined regulatory extensions.],
)

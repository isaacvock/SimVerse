TX_CACHE_NEEDS_BUILD = not Path(TX_CACHE).exists()
SALMON_ACTIVE = needs_salmon_quant(config)
SALMON_FASTA = f"{RESULTS_DIR}/cache/salmon_transcriptome.fa"
SALMON_QUANT_SF = f"{RESULTS_DIR}/cache/salmon_empirical/quant.sf"

if TX_CACHE_NEEDS_BUILD or SALMON_ACTIVE:

    rule build_transcriptome_cache:
        input:
            fasta=config["reference"]["fasta"],
            gtf=config["reference"]["gtf"],
        output:
            cache=TX_CACHE,
            salmon_fa=SALMON_FASTA if SALMON_ACTIVE else [],
        threads: rule_res("build_transcriptome", "threads", 2)
        resources:
            mem_mb=rule_res("build_transcriptome", "mem_mb", 64000),
            runtime_min=rule_res("build_transcriptome", "runtime_min", 240),
        log:
            f"{RESULTS_DIR}/logs/build_transcriptome_cache.log",
        conda:
            workflow_file("envs/simverse.yaml")
        params:
            cli=lambda wildcards: stage_simverse_cli(),
            cfg=ACTIVE_CONFIGFILE,
            sfa_arg=(f"--salmon-fasta {shlex.quote(SALMON_FASTA)}" if SALMON_ACTIVE else ""),
        shell:
            """
            set -euo pipefail
            mkdir -p $(dirname {output.cache:q}) $(dirname {log:q})
            python {params.cli:q} build-transcriptome \
                --configfile {params.cfg:q} {params.sfa_arg} > {log:q} 2>&1
            """


if SALMON_ACTIVE:
    SALMON_IDX = salmon_index_dir(config, RESULTS_DIR)
    AB_SRC = config["reference"]["abundance_source"]
    EMP_R1 = AB_SRC["fastq_1"]
    EMP_R2 = AB_SRC.get("fastq_2") or ""

    rule salmon_index_empirical:
        input:
            fasta=SALMON_FASTA,
        output:
            idx=directory(SALMON_IDX),
        threads: rule_res("salmon", "threads", 20)
        resources:
            mem_mb=rule_res("salmon", "mem_mb", 64000),
            runtime_min=rule_res("salmon", "runtime_min", 240),
        log:
            f"{RESULTS_DIR}/logs/salmon_index_empirical.log",
        conda:
            workflow_file("envs/salmon.yaml")
        params:
            kmer=int(
                (((config.get("profiles") or {}).get("salmon") or {})
                 .get("params", {})
                 .get("index", {})
                 .get("kmer_len", 31))
            ),
        shell:
            """
            set -euo pipefail
            mkdir -p $(dirname {output.idx:q}) $(dirname {log:q})
            salmon index -t {input.fasta:q} -i {output.idx:q} -k {params.kmer} -p {threads} > {log:q} 2>&1
            """

    rule salmon_quant_empirical:
        input:
            idx=SALMON_IDX,
            r1=EMP_R1,
            r2=([EMP_R2] if EMP_R2 else []),
        output:
            quant=SALMON_QUANT_SF,
        threads: rule_res("salmon", "threads", 20)
        resources:
            mem_mb=rule_res("salmon", "mem_mb", 64000),
            runtime_min=rule_res("salmon", "runtime_min", 240),
        log:
            f"{RESULTS_DIR}/logs/salmon_quant_empirical.log",
        conda:
            workflow_file("envs/salmon.yaml")
        params:
            outdir=f"{RESULTS_DIR}/cache/salmon_empirical",
            reads_arg=(
                f"-1 {shlex.quote(EMP_R1)} -2 {shlex.quote(EMP_R2)}"
                if EMP_R2
                else f"-r {shlex.quote(EMP_R1)}"
            ),
        shell:
            """
            set -euo pipefail
            mkdir -p {params.outdir:q} $(dirname {log:q})
            salmon quant -i {input.idx:q} -l A {params.reads_arg} \
                --validateMappings -p {threads} -o {params.outdir:q} > {log:q} 2>&1
            """


if rnaplfold_requires_build(config, RESULTS_DIR):

    rule build_rnaplfold_cache:
        input:
            tx_cache=TX_CACHE,
        output:
            npz=ACC_CACHE,
        threads: rule_res("build_rnaplfold", "threads", 8)
        resources:
            mem_mb=rule_res("build_rnaplfold", "mem_mb", 64000),
            runtime_min=rule_res("build_rnaplfold", "runtime_min", 240),
        log:
            f"{RESULTS_DIR}/logs/build_rnaplfold_cache.log",
        conda:
            workflow_file("envs/viennarna.yaml")
        params:
            cli=lambda wildcards: stage_simverse_cli(),
            cfg=ACTIVE_CONFIGFILE,
        shell:
            """
            set -euo pipefail
            mkdir -p $(dirname {output.npz:q}) $(dirname {log:q})
            python {params.cli:q} build-rnaplfold \
                --configfile {params.cfg:q} --threads {threads} > {log:q} 2>&1
            """

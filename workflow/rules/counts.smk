rule run_counts_and_tracks:
    input:
        tx_cache=TX_CACHE,
        state=LATENT_CACHE,
    output:
        tx_counts=f"{RESULTS_DIR}/counts/transcript_counts.tsv.gz",
        gene_counts=f"{RESULTS_DIR}/counts/gene_counts.tsv.gz",
    threads: rule_res("counts_and_tracks", "threads", 2)
    resources:
        mem_mb=rule_res("counts_and_tracks", "mem_mb", 64000),
        runtime_min=rule_res("counts_and_tracks", "runtime_min", 240),
    log:
        f"{RESULTS_DIR}/logs/run_counts_and_tracks.log",
    conda:
        workflow_file("envs/simverse.yaml")
    params:
        cli=lambda wildcards: stage_simverse_cli(),
        cfg=ACTIVE_CONFIGFILE,
    shell:
        """
        set -euo pipefail
        mkdir -p $(dirname {output.tx_counts:q}) $(dirname {log:q})
        python {params.cli:q} run-counts --configfile {params.cfg:q} > {log:q} 2>&1
        """

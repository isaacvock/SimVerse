rule run_counts_and_tracks:
    input:
        tx_cache=TX_CACHE,
        state=LATENT_CACHE,
    output:
        tx_counts=f"{RESULTS_DIR}/counts/transcript_counts.tsv.gz",
        gene_counts=f"{RESULTS_DIR}/counts/gene_counts.tsv.gz",
    threads: rule_res("counts_and_tracks", "threads", 2)
    resources:
        mem_mb=rule_res("counts_and_tracks", "mem_mb", 8192),
        runtime=rule_res("counts_and_tracks", "runtime_min", 30),
    log:
        f"{RESULTS_DIR}/logs/run_counts_and_tracks.log",
    conda:
        "../envs/simverse.yaml"
    params:
        cli=SIMVERSE_CLI,
        cfg=ACTIVE_CONFIGFILE,
    shell:
        """
        python {params.cli:q} run-counts --configfile {params.cfg:q} > {log:q} 2>&1
        """

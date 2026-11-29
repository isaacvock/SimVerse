LATENT_INPUTS = [TX_CACHE]
if needs_rnaplfold(config):
    LATENT_INPUTS.append(ACC_CACHE)
if needs_salmon_quant(config):
    LATENT_INPUTS.append(f"{RESULTS_DIR}/cache/salmon_empirical/quant.sf")


rule run_latent_biology:
    input:
        LATENT_INPUTS,
    output:
        state=LATENT_CACHE,
        meta=METADATA_JSON,
        abund=f"{RESULTS_DIR}/ground_truth/abundances.tsv.gz",
    threads: rule_res("latent_biology", "threads", 2)
    resources:
        mem_mb=rule_res("latent_biology", "mem_mb", 8192),
        runtime=rule_res("latent_biology", "runtime_min", 30),
    log:
        f"{RESULTS_DIR}/logs/run_latent_biology.log",
    conda:
        "../envs/simverse.yaml"
    params:
        cli=SIMVERSE_CLI,
        cfg=ACTIVE_CONFIGFILE,
    shell:
        """
        python {params.cli:q} run-latent --configfile {params.cfg:q} > {log:q} 2>&1
        """

PAIRED_RUN = is_paired_run(config)
POOLS = pool_groups(config, SAMPLES)
SOLO_UNITS = unpooled_units(config, SAMPLES)

if POOLS:
    if PAIRED_RUN:

        rule simulate_pooled_fastq_pe:
            input:
                tx_cache=TX_CACHE,
                state=LATENT_CACHE,
            output:
                r1=f"{RESULTS_DIR}/fastq/pools/{{pool}}_R1.fastq.gz",
                r2=f"{RESULTS_DIR}/fastq/pools/{{pool}}_R2.fastq.gz",
            wildcard_constraints:
                pool="|".join(sorted(POOLS.keys())),
            threads: rule_res("simulate_fastq", "threads", 8)
            resources:
                mem_mb=rule_res("simulate_fastq", "mem_mb", 64000),
                runtime_min=rule_res("simulate_fastq", "runtime_min", 240),
            log:
                f"{RESULTS_DIR}/logs/simulate_fastq_pool_{{pool}}.log",
            conda:
                workflow_file("envs/simverse.yaml")
            params:
                cli=lambda wildcards: stage_simverse_cli(),
                cfg=ACTIVE_CONFIGFILE,
            shell:
                """
                set -euo pipefail
                mkdir -p $(dirname {output.r1:q}) $(dirname {log:q})
                python {params.cli:q} simulate-fastq \
                    --configfile {params.cfg:q} --target-pool {wildcards.pool:q} > {log:q} 2>&1
                """

    else:

        rule simulate_pooled_fastq_se:
            input:
                tx_cache=TX_CACHE,
                state=LATENT_CACHE,
            output:
                r1=f"{RESULTS_DIR}/fastq/pools/{{pool}}.fastq.gz",
            wildcard_constraints:
                pool="|".join(sorted(POOLS.keys())),
            threads: rule_res("simulate_fastq", "threads", 8)
            resources:
                mem_mb=rule_res("simulate_fastq", "mem_mb", 64000),
                runtime_min=rule_res("simulate_fastq", "runtime_min", 240),
            log:
                f"{RESULTS_DIR}/logs/simulate_fastq_pool_{{pool}}.log",
            conda:
                workflow_file("envs/simverse.yaml")
            params:
                cli=lambda wildcards: stage_simverse_cli(),
                cfg=ACTIVE_CONFIGFILE,
            shell:
                """
                set -euo pipefail
                mkdir -p $(dirname {output.r1:q}) $(dirname {log:q})
                python {params.cli:q} simulate-fastq \
                    --configfile {params.cfg:q} --target-pool {wildcards.pool:q} > {log:q} 2>&1
                """


if SOLO_UNITS:
    if PAIRED_RUN:

        rule simulate_unit_fastq_pe:
            input:
                tx_cache=TX_CACHE,
                state=LATENT_CACHE,
            output:
                r1=f"{RESULTS_DIR}/fastq/samples/{{unit}}_R1.fastq.gz",
                r2=f"{RESULTS_DIR}/fastq/samples/{{unit}}_R2.fastq.gz",
            wildcard_constraints:
                unit="|".join(sorted(SOLO_UNITS)),
            threads: rule_res("simulate_fastq", "threads", 8)
            resources:
                mem_mb=rule_res("simulate_fastq", "mem_mb", 64000),
                runtime_min=rule_res("simulate_fastq", "runtime_min", 240),
            log:
                f"{RESULTS_DIR}/logs/simulate_fastq_unit_{{unit}}.log",
            conda:
                workflow_file("envs/simverse.yaml")
            params:
                cli=lambda wildcards: stage_simverse_cli(),
                cfg=ACTIVE_CONFIGFILE,
            shell:
                """
                set -euo pipefail
                mkdir -p $(dirname {output.r1:q}) $(dirname {log:q})
                python {params.cli:q} simulate-fastq \
                    --configfile {params.cfg:q} --target-unit {wildcards.unit:q} > {log:q} 2>&1
                """

    else:

        rule simulate_unit_fastq_se:
            input:
                tx_cache=TX_CACHE,
                state=LATENT_CACHE,
            output:
                r1=f"{RESULTS_DIR}/fastq/samples/{{unit}}.fastq.gz",
            wildcard_constraints:
                unit="|".join(sorted(SOLO_UNITS)),
            threads: rule_res("simulate_fastq", "threads", 8)
            resources:
                mem_mb=rule_res("simulate_fastq", "mem_mb", 64000),
                runtime_min=rule_res("simulate_fastq", "runtime_min", 240),
            log:
                f"{RESULTS_DIR}/logs/simulate_fastq_unit_{{unit}}.log",
            conda:
                workflow_file("envs/simverse.yaml")
            params:
                cli=lambda wildcards: stage_simverse_cli(),
                cfg=ACTIVE_CONFIGFILE,
            shell:
                """
                set -euo pipefail
                mkdir -p $(dirname {output.r1:q}) $(dirname {log:q})
                python {params.cli:q} simulate-fastq \
                    --configfile {params.cfg:q} --target-unit {wildcards.unit:q} > {log:q} 2>&1
                """


rule export_snakeverse_handoff:
    input:
        fastqs=all_fastq_targets(config, SAMPLES, RESULTS_DIR),
    output:
        done=f"{RESULTS_DIR}/snakeverse/.handoff.done",
    threads: rule_res("export_handoff", "threads", 2)
    resources:
        mem_mb=rule_res("export_handoff", "mem_mb", 8000),
        runtime_min=rule_res("export_handoff", "runtime_min", 240),
    log:
        f"{RESULTS_DIR}/logs/export_snakeverse_handoff.log",
    conda:
        workflow_file("envs/simverse.yaml")
    params:
        cli=lambda wildcards: stage_simverse_cli(),
        cfg=ACTIVE_CONFIGFILE,
    shell:
        """
        set -euo pipefail
        mkdir -p $(dirname {output.done:q}) $(dirname {log:q})
        python {params.cli:q} export-handoff --configfile {params.cfg:q} > {log:q} 2>&1
        """

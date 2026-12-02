LATENT_INPUTS = [TX_CACHE]
_reg_cfg_path = resolve_ref_path(config, str(config.get("regulatory") or ""))
if _reg_cfg_path and _reg_cfg_path.exists():
    LATENT_INPUTS.append(str(_reg_cfg_path))
_samples_cfg_path = resolve_ref_path(config, str(config.get("samples") or ""))
if _samples_cfg_path and _samples_cfg_path.exists():
    LATENT_INPUTS.append(str(_samples_cfg_path))
if needs_rnaplfold(config):
    LATENT_INPUTS.append(ACC_CACHE)
if needs_salmon_quant(config):
    LATENT_INPUTS.append(f"{RESULTS_DIR}/cache/salmon_empirical/quant.sf")
else:
    _ab_src = (config.get("reference") or {}).get("abundance_source") or {}
    if str(_ab_src.get("mode", "table")).lower() == "table" and _ab_src.get("quant_file"):
        LATENT_INPUTS.append(str(_ab_src["quant_file"]))

_meas_kdeg = str((config.get("reference") or {}).get("measured_kdeg_table") or "").strip()
if _meas_kdeg and (
    str(((config.get("regulatory_config") or {}).get("baseline") or {}).get("mode", "")) == "fitted_ols"
):
    LATENT_INPUTS.append(_meas_kdeg)


rule run_latent_biology:
    input:
        LATENT_INPUTS,
    output:
        state=LATENT_CACHE,
        meta=METADATA_JSON,
        abund=f"{RESULTS_DIR}/ground_truth/abundances.tsv.gz",
    threads: rule_res("latent_biology", "threads", 8)
    resources:
        mem_mb=rule_res("latent_biology", "mem_mb", 64000),
        runtime_min=rule_res("latent_biology", "runtime_min", 240),
    log:
        f"{RESULTS_DIR}/logs/run_latent_biology.log",
    conda:
        workflow_file("envs/simverse.yaml")
    params:
        cli=lambda wildcards: stage_simverse_cli(),
        cfg=ACTIVE_CONFIGFILE,
    shell:
        """
        set -euo pipefail
        mkdir -p $(dirname {output.state:q}) $(dirname {output.abund:q}) $(dirname {log:q})
        python {params.cli:q} run-latent --configfile {params.cfg:q} > {log:q} 2>&1
        """

from __future__ import annotations

from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading

import pytest
import yaml

SIMVERSE_ROOT = Path(__file__).resolve().parents[1]
SNAKEVERSE_ROOT = SIMVERSE_ROOT.parent / "SnakeVerse"


def _copy_simverse_skeleton(dst: Path) -> Path:
    """Create an isolated working directory linking workflow/ and copying config/_catalog + bin."""
    (dst / "config").mkdir(parents=True, exist_ok=True)
    shutil.copytree(SIMVERSE_ROOT / "config" / "_catalog", dst / "config" / "_catalog")
    shutil.copytree(SIMVERSE_ROOT / "config" / "bin", dst / "config" / "bin")
    shutil.copy2(SIMVERSE_ROOT / "config" / "config.yaml", dst / "config" / "config.yaml")
    # Copy lightweight workflow/lib for standalone simflow.py validate
    (dst / "workflow").mkdir(parents=True, exist_ok=True)
    shutil.copytree(SIMVERSE_ROOT / "workflow" / "lib", dst / "workflow" / "lib")
    return dst


def _run_simflow(workdir: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(workdir / "config" / "bin" / "simflow.py"), *args],
        cwd=workdir,
        text=True,
        capture_output=True,
        check=False,
    )


ALL_RECIPES = [
    ("nrseq", "slam_seq"),
    ("nrseq", "tilac_dual_label"),
    ("eclip", "encode_eclip"),
    ("eclip", "karimzadeh_ecclip_2026"),
    ("eclip", "parclip_4su"),
    ("mutational_profiling", "hypertribe"),
    ("mutational_profiling", "stamp"),
    ("mutational_profiling", "dual_deaminase"),
    ("riboseq", "riboseq_matched_rnaseq"),
    ("rnaseq", "bulk_rnaseq"),
]


def test_simflow_list_init_explain_and_validate_all_recipes(
    tmp_path: Path, mini_reference_dir: Path
) -> None:
    ws = _copy_simverse_skeleton(tmp_path / "proj")

    res_mod = _run_simflow(ws, "list", "modalities")
    assert res_mod.returncode == 0
    for mod in ("nrseq", "eclip", "mutational_profiling", "riboseq", "rnaseq"):
        assert mod in res_mod.stdout

    for modality, recipe in ALL_RECIPES:
        rname = f"run_{modality}_{recipe}"
        init_res = _run_simflow(
            ws,
            "init-run",
            "--modality",
            modality,
            "--recipe",
            recipe,
            "--genome",
            "mini",
            "--run-name",
            rname,
        )
        assert init_res.returncode == 0, init_res.stderr

        # Wire mini reference paths once
        ref_file = ws / "config" / "references" / "mini.yaml"
        ref_doc = yaml.safe_load(ref_file.read_text(encoding="utf-8"))
        ref_doc["reference"]["fasta"] = (mini_reference_dir / "genome.fa").as_posix()
        ref_doc["reference"]["gtf"] = (mini_reference_dir / "genes.gtf").as_posix()
        ref_doc["reference"]["abundance_source"]["quant_file"] = (
            mini_reference_dir / "quant.sf"
        ).as_posix()
        ref_doc["reference"]["measured_kdeg_table"] = (
            mini_reference_dir / "measured_kdegs.csv"
        ).as_posix()
        ref_file.write_text(yaml.safe_dump(ref_doc, sort_keys=False), encoding="utf-8")

        exp_res = _run_simflow(ws, "explain")
        assert exp_res.returncode == 0, exp_res.stderr
        assert rname in exp_res.stdout

        val_res = _run_simflow(ws, "validate")
        assert val_res.returncode == 0, f"{rname} failed validation:\n{val_res.stderr}\n{val_res.stdout}"


def test_validation_rejects_multi_condition_and_bad_eclip_links(
    tmp_path: Path, mini_reference_dir: Path
) -> None:
    ws = _copy_simverse_skeleton(tmp_path / "neg_proj")
    _run_simflow(
        ws,
        "init-run",
        "--modality",
        "eclip",
        "--recipe",
        "encode_eclip",
        "--genome",
        "mini",
        "--run-name",
        "bad_eclip",
    )
    ref_file = ws / "config" / "references" / "mini.yaml"
    ref_doc = yaml.safe_load(ref_file.read_text(encoding="utf-8"))
    ref_doc["reference"]["fasta"] = (mini_reference_dir / "genome.fa").as_posix()
    ref_doc["reference"]["gtf"] = (mini_reference_dir / "genes.gtf").as_posix()
    ref_doc["reference"]["abundance_source"]["quant_file"] = (
        mini_reference_dir / "quant.sf"
    ).as_posix()
    ref_file.write_text(yaml.safe_dump(ref_doc, sort_keys=False), encoding="utf-8")

    # Inject a second biological condition + self-referential input_sample_id
    samples_tsv = ws / "config" / "samples" / "bad_eclip.tsv"
    txt = samples_tsv.read_text(encoding="utf-8").replace(
        "PUM2_SMI_1", "PUM2_IP_1", 1
    ).replace("K562\t2", "HEK293\t2", 1)
    samples_tsv.write_text(txt, encoding="utf-8")

    val_res = _run_simflow(ws, "validate")
    assert val_res.returncode != 0
    assert "single biological condition" in val_res.stderr
    assert "invalid input_sample_id" in val_res.stderr


@pytest.mark.skipif(not SNAKEVERSE_ROOT.exists(), reason="Sibling SnakeVerse repo not present")
def test_snakeverse_validator_accepts_exported_handoff_sheets(
    tmp_path: Path, mini_reference_dir: Path
) -> None:
    """Verify SimVerse's exported snakeverse/samples.tsv passes SnakeVerse's own validation.py!"""
    from config import resolve_config
    from samples import load_samples
    from snakeverse_bridge import export_downstream_manifests

    ws = _copy_simverse_skeleton(tmp_path / "bridge_proj")

    # Dynamically load SnakeVerse's own validator in an isolated module namespace
    sv_lib = SNAKEVERSE_ROOT / "workflow" / "lib"

    def load_sv_mod(mod_name: str, filename: str):
        spec = importlib.util.spec_from_file_location(mod_name, sv_lib / filename)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        return mod

    # Temporarily prepend SnakeVerse lib to import its interdependent modules cleanly
    sys.path.insert(0, str(sv_lib))
    try:
        sv_samples_mod = load_sv_mod("samples", "samples.py")
        load_sv_mod("refs", "refs.py")
        load_sv_mod("params", "params.py")
        load_sv_mod("clip", "clip.py")
        load_sv_mod("mutprof", "mutprof.py")
        load_sv_mod("tracks", "tracks.py")
        sv_val_mod = load_sv_mod("validation", "validation.py")
    finally:
        sys.path.remove(str(sv_lib))
        # Restore SimVerse's own lib modules in sys.modules
        for k in ("samples", "refs", "validation"):
            sys.modules.pop(k, None)

    recipe_pairs = [
        ("eclip", "encode_eclip", "eclip", "eclip_encode.yaml"),
        ("eclip", "karimzadeh_ecclip_2026", "eclip", "ecclip_karimzadeh_2026.yaml"),
        ("mutational_profiling", "hypertribe", "mutational_profiling", "mutprof_hypertribe.yaml"),
        ("mutational_profiling", "stamp", "mutational_profiling", "mutprof_stamp.yaml"),
        ("mutational_profiling", "dual_deaminase", "mutational_profiling", "mutprof_dual_deaminase.yaml"),
        ("rnaseq", "bulk_rnaseq", "rnaseq", "rnaseq_star_featurecounts.yaml"),
        ("nrseq", "slam_seq", "generic", "generic_fastq_to_bam.yaml"),
    ]

    # Load all SnakeVerse catalog tools so SnakeVerse tool-presence check passes
    sv_tools = {}
    for tp in (SNAKEVERSE_ROOT / "config" / "_catalog" / "tools").glob("*.yaml"):
        tdoc = yaml.safe_load(tp.read_text(encoding="utf-8"))
        sv_tools[str(tdoc.get("tool") or tp.stem)] = tdoc

    for sim_mod, sim_rec, sv_assay, sv_recipe_file in recipe_pairs:
        rname = f"sv_{sim_rec}"
        _run_simflow(
            ws,
            "init-run",
            "--modality",
            sim_mod,
            "--recipe",
            sim_rec,
            "--genome",
            "mini",
            "--run-name",
            rname,
            "--overwrite",
        )
        ref_file = ws / "config" / "references" / "mini.yaml"
        ref_doc = yaml.safe_load(ref_file.read_text(encoding="utf-8"))
        ref_doc["reference"]["fasta"] = (mini_reference_dir / "genome.fa").as_posix()
        ref_doc["reference"]["gtf"] = (mini_reference_dir / "genes.gtf").as_posix()
        ref_doc["reference"]["abundance_source"]["quant_file"] = (
            mini_reference_dir / "quant.sf"
        ).as_posix()
        ref_file.write_text(yaml.safe_dump(ref_doc, sort_keys=False), encoding="utf-8")

        cfg = resolve_config(ws / "config" / "config.yaml")
        sim_rows = load_samples(cfg["samples"], cfg["modality"], ws)
        res_dir = ws / cfg["results_dir"]
        written = export_downstream_manifests(cfg, sim_rows, res_dir)
        sv_tsv = Path(written["snakeverse_samples"])
        assert sv_tsv.exists()

        # Build resolved SnakeVerse config from its shipped catalog recipe and validate!
        sv_cfg = yaml.safe_load(
            (SNAKEVERSE_ROOT / "config" / "_catalog" / "recipes" / sv_recipe_file).read_text(
                encoding="utf-8"
            )
        )
        sv_cfg["samples"] = sv_tsv.as_posix()
        sv_cfg["reference"] = {
            "name": "mini",
            "fasta": (mini_reference_dir / "genome.fa").as_posix(),
            "gtf": (mini_reference_dir / "genes.gtf").as_posix(),
            "indexes": {"star": "", "bowtie2": "", "bwa_mem2": ""},
        }
        sv_cfg["tools"] = sv_tools
        sv_cfg["_ngsflow"] = {"project_root": ws.as_posix()}
        # SnakeVerse's mutprof & rnaseq recipes ship with trimming.adapters.mode: auto (valid for fastp)
        sv_rows = sv_samples_mod.load_samples(sv_tsv, sv_assay, ws)
        sv_errors, _ = sv_val_mod.validate_resolved_config(sv_cfg, sv_rows)
        assert sv_errors == [], f"SnakeVerse rejected {sim_rec} handoff: {sv_errors}"


def test_snakemake_dryrun_dag_across_tiers_and_rnaplfold(
    tmp_path: Path, mini_reference_dir: Path
) -> None:
    """Verify workflow/Snakefile builds clean DAGs across tiers and conditional rules."""
    smk_bin = shutil.which("snakemake") or "/home/isaac/miniforge3/envs/snakemake/bin/snakemake"
    if not Path(smk_bin).exists():
        pytest.skip("snakemake binary not available in test environment")

    ws = tmp_path / "smk_proj"
    shutil.copytree(SIMVERSE_ROOT / "config", ws / "config")
    shutil.copytree(SIMVERSE_ROOT / "workflow", ws / "workflow")

    _run_simflow(
        ws,
        "init-run",
        "--modality",
        "eclip",
        "--recipe",
        "encode_eclip",
        "--genome",
        "mini",
        "--run-name",
        "smk_eclip",
        "--overwrite",
    )
    ref_file = ws / "config" / "references" / "mini.yaml"
    ref_doc = yaml.safe_load(ref_file.read_text(encoding="utf-8"))
    ref_doc["reference"]["fasta"] = (mini_reference_dir / "genome.fa").as_posix()
    ref_doc["reference"]["gtf"] = (mini_reference_dir / "genes.gtf").as_posix()
    ref_doc["reference"]["abundance_source"]["quant_file"] = (
        mini_reference_dir / "quant.sf"
    ).as_posix()
    ref_file.write_text(yaml.safe_dump(ref_doc, sort_keys=False), encoding="utf-8")

    # 1. Default structure: none -> build_rnaplfold_cache must NOT appear in DAG
    dry1 = subprocess.run(
        [smk_bin, "--configfile", "config/config.yaml", "--cores", "2", "--dry-run"],
        cwd=ws,
        text=True,
        capture_output=True,
        check=False,
    )
    assert dry1.returncode == 0, f"Snakemake dry-run failed:\n{dry1.stderr}\n{dry1.stdout}"
    assert "simulate_pooled_fastq_pe" in dry1.stdout
    assert "simulate_unit_fastq_pe" in dry1.stdout
    assert "build_rnaplfold_cache" not in dry1.stdout

    # 2. Enable structure.mode: rnaplfold -> build_rnaplfold_cache MUST appear automatically in DAG!
    reg_file = ws / "config" / "regulatory" / "smk_eclip.yaml"
    reg_doc = yaml.safe_load(reg_file.read_text(encoding="utf-8"))
    reg_doc["structure"]["mode"] = "rnaplfold"
    reg_file.write_text(yaml.safe_dump(reg_doc, sort_keys=False), encoding="utf-8")

    dry2 = subprocess.run(
        [smk_bin, "--configfile", "config/config.yaml", "--cores", "2", "--dry-run"],
        cwd=ws,
        text=True,
        capture_output=True,
        check=False,
    )
    assert dry2.returncode == 0, f"Snakemake rnaplfold dry-run failed:\n{dry2.stderr}\n{dry2.stdout}"
    assert "build_rnaplfold_cache" in dry2.stdout


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


def test_snakedeploy_thin_deployment_and_remote_source_cache(
    tmp_path: Path, mini_reference_dir: Path
) -> None:
    """Verify thin Snakedeploy deployments (no local workflow/lib, envs, or simverse) work via remote source-cache."""
    thin = tmp_path / "snakedeploy_proj"
    (thin / "config").mkdir(parents=True, exist_ok=True)
    shutil.copytree(SIMVERSE_ROOT / "config" / "_catalog", thin / "config" / "_catalog")
    shutil.copytree(SIMVERSE_ROOT / "config" / "bin", thin / "config" / "bin")
    shutil.copy2(SIMVERSE_ROOT / "config" / "config.yaml", thin / "config" / "config.yaml")
    assert not (thin / "workflow" / "lib").exists()

    init_res = _run_simflow(
        thin,
        "init-run",
        "--modality",
        "nrseq",
        "--recipe",
        "slam_seq",
        "--genome",
        "mini",
        "--run-name",
        "sd_slam",
    )
    assert init_res.returncode == 0, init_res.stderr

    ref_file = thin / "config" / "references" / "mini.yaml"
    ref_doc = yaml.safe_load(ref_file.read_text(encoding="utf-8"))
    ref_doc["reference"]["fasta"] = (mini_reference_dir / "genome.fa").as_posix()
    ref_doc["reference"]["gtf"] = (mini_reference_dir / "genes.gtf").as_posix()
    ref_doc["reference"]["abundance_source"]["quant_file"] = (
        mini_reference_dir / "quant.sf"
    ).as_posix()
    ref_doc["reference"]["measured_kdeg_table"] = (
        mini_reference_dir / "measured_kdegs.csv"
    ).as_posix()
    ref_file.write_text(yaml.safe_dump(ref_doc, sort_keys=False), encoding="utf-8")

    # Standalone simflow explain + validate without workflow/lib/
    exp_res = _run_simflow(thin, "explain")
    assert exp_res.returncode == 0, exp_res.stderr
    assert "sd_slam" in exp_res.stdout

    val_res = _run_simflow(thin, "validate")
    assert val_res.returncode == 0, f"{val_res.stderr}\n{val_res.stdout}"

    # Direct v2 run_config resolution (--configfile config/runs/sd_slam.yaml) via cli.py
    cli_res = subprocess.run(
        [
            sys.executable,
            str(SIMVERSE_ROOT / "workflow" / "simverse" / "cli.py"),
            "build-transcriptome",
            "--configfile",
            "config/runs/sd_slam.yaml",
        ],
        cwd=thin,
        text=True,
        capture_output=True,
        check=False,
    )
    assert cli_res.returncode == 0, f"Direct run_config CLI call failed:\n{cli_res.stderr}"

    smk_bin = shutil.which("snakemake") or "/home/isaac/miniforge3/envs/snakemake/bin/snakemake"
    if not Path(smk_bin).exists():
        pytest.skip("snakemake binary not available in test environment")

    # Serve SIMVERSE_ROOT over HTTP so Snakemake exercises its lazy RemoteSourceFile runtime-cache
    # identically to github("isaacvock/SimVerse", path="workflow/Snakefile", branch="main").
    handler = partial(_QuietHandler, directory=str(SIMVERSE_ROOT))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        (thin / "workflow").mkdir(parents=True, exist_ok=True)
        (thin / "workflow" / "Snakefile").write_text(
            'configfile: "config/config.yaml"\n\n'
            "module simverse:\n"
            f'    snakefile: "http://127.0.0.1:{port}/workflow/Snakefile"\n'
            "    config: config\n\n"
            "use rule * from simverse as *\n",
            encoding="utf-8",
        )

        dry_sd = subprocess.run(
            [smk_bin, "--configfile", "config/config.yaml", "--cores", "2", "--dry-run"],
            cwd=thin,
            text=True,
            capture_output=True,
            check=False,
        )
        assert dry_sd.returncode == 0, (
            f"Snakedeploy remote module dry-run failed:\n{dry_sd.stderr}\n{dry_sd.stdout}"
        )
        assert "simulate_unit_fastq_pe" in dry_sd.stdout

        # Also execute Tier 1 end-to-end from Snakemake's remote runtime-cache!
        run_file = thin / "config" / "runs" / "sd_slam.yaml"
        run_doc = yaml.safe_load(run_file.read_text(encoding="utf-8"))
        run_doc["simulation_tier"] = "latent_biology"
        run_file.write_text(yaml.safe_dump(run_doc, sort_keys=False), encoding="utf-8")

        env = os.environ.copy()
        py_bin_dir = str(Path(sys.executable).parent)
        env["PATH"] = f"{py_bin_dir}{os.pathsep}{env.get('PATH', '')}"

        exec_sd = subprocess.run(
            [smk_bin, "--configfile", "config/config.yaml", "--cores", "2"],
            cwd=thin,
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )
        assert exec_sd.returncode == 0, (
            f"Snakedeploy remote module execution failed:\n{exec_sd.stderr}\n{exec_sd.stdout}"
        )
        assert (thin / "results" / "sd_slam" / "run_metadata.json").exists()
        assert (thin / "results" / "sd_slam" / "ground_truth" / "abundances.tsv.gz").exists()
    finally:
        server.shutdown()
        server.server_close()


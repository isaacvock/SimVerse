#!/usr/bin/env python3
"""Command-line execution entrypoint invoked by SimVerse Snakemake rules (or standalone)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import pickle
import platform
import sys
from typing import Any

import pandas as pd

# Ensure workflow/lib and workflow/ are importable regardless of cwd
_WORKFLOW_DIR = Path(__file__).resolve().parents[1]
for _p in (_WORKFLOW_DIR / "lib", _WORKFLOW_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from config import get_results_dir, resolve_config, write_resolved_config  # noqa: E402
from refs import (  # noqa: E402
    accessibility_cache_path,
    needs_rnaplfold,
    needs_salmon_quant,
    resolve_ref_path,
    transcriptome_cache_path,
)
from samples import load_samples  # noqa: E402
from snakeverse_bridge import export_downstream_manifests  # noqa: E402
from validation import validate_resolved_config  # noqa: E402

from simverse.abundance import build_abundance_table  # noqa: E402
from simverse.counterfactuals import compute_stability_counterfactuals  # noqa: E402
from simverse.domains.rbp import simulate_rbp_occupancy_and_tracks  # noqa: E402
from simverse.domains.stability import simulate_stability_and_kinetics  # noqa: E402
from simverse.domains.translation import simulate_translation_and_ribosomes  # noqa: E402
from simverse.engine.fastq_simulator import simulate_fastqs  # noqa: E402
from simverse.engine.tier2_counts import simulate_tier2_counts_and_tracks  # noqa: E402
from simverse.io_utils import file_identity, write_table  # noqa: E402
from simverse.structure import StructureProvider, build_rnaplfold_cache  # noqa: E402
from simverse.transcriptome import (  # noqa: E402
    TranscriptomeBundle,
    build_transcriptome_bundle,
    load_transcriptome_bundle,
    save_transcriptome_bundle,
)


def _load_validated(configfile: str) -> tuple[dict[str, Any], list[dict[str, str]], Path]:
    cfg = resolve_config(configfile)
    root = Path(cfg["_simflow"]["project_root"])
    samples = load_samples(cfg["samples"], cfg["modality"], root)
    errors, _ = validate_resolved_config(cfg, samples)
    if errors:
        raise ValueError("SimVerse config validation failed:\n  - " + "\n  - ".join(errors))
    res_dir = root / get_results_dir(cfg)
    return cfg, samples, res_dir


def _ensure_transcriptome(cfg: dict[str, Any], res_dir: Path) -> TranscriptomeBundle:
    cache_str = transcriptome_cache_path(cfg, res_dir.as_posix())
    cache_p = resolve_ref_path(cfg, cache_str)
    if cache_p is not None and cache_p.exists():
        return load_transcriptome_bundle(cache_p)

    ref = cfg["reference"]
    fasta_p = resolve_ref_path(cfg, str(ref["fasta"]))
    gtf_p = resolve_ref_path(cfg, str(ref["gtf"]))
    if fasta_p is None or gtf_p is None:
        raise ValueError("reference.fasta and reference.gtf must be configured")
    ab_mod = (cfg.get("modules") or {}).get("abundance") or {}
    bundle = build_transcriptome_bundle(
        fasta_path=fasta_p,
        gtf_path=gtf_p,
        main_chromosomes_only=bool(ref.get("main_chromosomes_only", True)),
        include_premrna=bool(ab_mod.get("simulate_premrna", True)),
        variants_cfg=ref.get("variants") or {},
        seed=int(cfg.get("seed", 42)),
        project_root=Path(cfg["_simflow"]["project_root"]),
    )
    if cache_p is not None:
        save_transcriptome_bundle(bundle, cache_p)
    return bundle


def _software_versions() -> dict[str, str]:
    pkgs = ("numpy", "scipy", "pandas", "scikit-learn", "numba", "pysam", "isal", "PyYAML", "matplotlib")
    out = {"python": platform.python_version()}
    for pkg in pkgs:
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = "not_installed"
    return out


def cmd_build_transcriptome(args: argparse.Namespace) -> None:
    cfg, _, res_dir = _load_validated(args.configfile)
    cache_p = resolve_ref_path(cfg, transcriptome_cache_path(cfg, res_dir.as_posix()))
    ref = cfg["reference"]
    ab_mod = (cfg.get("modules") or {}).get("abundance") or {}
    bundle = build_transcriptome_bundle(
        fasta_path=resolve_ref_path(cfg, str(ref["fasta"])),
        gtf_path=resolve_ref_path(cfg, str(ref["gtf"])),
        main_chromosomes_only=bool(ref.get("main_chromosomes_only", True)),
        include_premrna=bool(ab_mod.get("simulate_premrna", True)),
        variants_cfg=ref.get("variants") or {},
        seed=int(cfg.get("seed", 42)),
        project_root=Path(cfg["_simflow"]["project_root"]),
    )
    assert cache_p is not None
    save_transcriptome_bundle(bundle, cache_p)
    if args.salmon_fasta:
        s_out = Path(args.salmon_fasta)
        s_out.parent.mkdir(parents=True, exist_ok=True)
        with s_out.open("w", encoding="utf-8") as handle:
            for tid, rec in sorted(bundle.transcripts.items()):
                handle.write(f">{tid}\n{rec.dna_sequence}\n")


def cmd_build_rnaplfold(args: argparse.Namespace) -> None:
    cfg, _, res_dir = _load_validated(args.configfile)
    bundle = _ensure_transcriptome(cfg, res_dir)
    caches = (cfg.get("reference") or {}).get("caches") or {}
    out_npz = resolve_ref_path(cfg, accessibility_cache_path(cfg, res_dir.as_posix()))
    assert out_npz is not None
    build_rnaplfold_cache(
        bundle=bundle,
        output_npz=out_npz,
        window=int(caches.get("rnaplfold_window", 120)),
        span=int(caches.get("rnaplfold_span", 80)),
        kmer=int(caches.get("rnaplfold_kmer", 6)),
        fold_introns=bool(caches.get("fold_introns", False)),
        threads=args.threads,
    )


def cmd_run_latent(args: argparse.Namespace) -> None:
    cfg, samples, res_dir = _load_validated(args.configfile)
    res_dir.mkdir(parents=True, exist_ok=True)
    write_resolved_config(cfg, res_dir)

    bundle = _ensure_transcriptome(cfg, res_dir)
    override_q = args.quant_file if args.quant_file else (
        str(res_dir / "cache" / "salmon_empirical" / "quant.sf")
        if needs_salmon_quant(cfg)
        else None
    )
    abundance_df = build_abundance_table(
        bundle, cfg, seed=int(cfg.get("seed", 42)), override_quant_path=override_q
    )
    gt_dir = res_dir / "ground_truth"
    gt_dir.mkdir(parents=True, exist_ok=True)
    write_table(abundance_df, gt_dir / "abundances.tsv.gz")
    if bundle.excluded:
        write_table(pd.DataFrame(bundle.excluded), gt_dir / "excluded_transcripts.csv")

    acc_npz = (
        resolve_ref_path(cfg, accessibility_cache_path(cfg, res_dir.as_posix()))
        if needs_rnaplfold(cfg)
        else None
    )
    reg = cfg.get("regulatory_config") or {}
    struct_prov = StructureProvider(reg.get("structure"), accessibility_npz=acc_npz)

    domain = str(reg.get("domain", "none"))
    modality = str(cfg.get("modality"))
    latent_state: dict[str, Any] = {}

    if domain == "stability" or modality in {"nrseq", "rnaseq"}:
        st_res = simulate_stability_and_kinetics(
            bundle, abundance_df, cfg, samples, struct_prov, res_dir
        )
        latent_state["kinetics_df"] = st_res["kinetics_df"]

    if domain == "rbp_binding":
        rbp_res = simulate_rbp_occupancy_and_tracks(
            bundle, abundance_df, cfg, struct_prov, res_dir
        )
        latent_state.update(
            {
                "clip_profiles_by_tx": rbp_res["clip_profiles_by_tx"],
                "edit_profiles_by_tx": rbp_res["edit_profiles_by_tx"],
            }
        )

    if domain == "translation":
        tr_res = simulate_translation_and_ribosomes(
            bundle, abundance_df, cfg, struct_prov, res_dir
        )
        latent_state["psite_weights_by_tx"] = tr_res["psite_weights_by_tx"]

    # Persist compact latent state for Tier 2 & Tier 3 rules
    state_path = res_dir / "cache" / "latent_state.pkl.gz"
    state_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(state_path, "wb", compresslevel=3) as handle:
        pickle.dump(
            {"abundance_df": abundance_df, "latent_state": latent_state},
            handle,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    # Provenance manifest & README
    ref = cfg["reference"]
    meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "modality": modality,
        "simulation_tier": cfg.get("simulation_tier"),
        "seed": cfg.get("seed"),
        "simflow": cfg.get("_simflow"),
        "inputs": {
            "fasta": file_identity(resolve_ref_path(cfg, str(ref["fasta"])) or "", full_hash=False),
            "gtf": file_identity(resolve_ref_path(cfg, str(ref["gtf"])) or ""),
            "spliced_sequences_sha256": bundle.spliced_sequences_sha256,
        },
        "counts": {
            "mature_transcripts": len(bundle.mature_ids()),
            "coding_transcripts": len(bundle.coding_mature_ids()),
            "premrna_genes": len(bundle.premrna_ids()),
            "planted_variants": len(bundle.variants),
        },
        "software": _software_versions(),
    }
    (res_dir / "run_metadata.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    (res_dir / "README.md").write_text(
        f"# SimVerse Run `{cfg['project']['run_name']}`\n\n"
        f"- **Modality:** `{modality}`\n"
        f"- **Regulatory domain:** `{domain}`\n"
        f"- **Tier:** `{cfg['simulation_tier']}`\n"
        f"- **Ground truth directory:** `ground_truth/`\n"
        f"- **Mature transcripts:** {len(bundle.mature_ids()):,} "
        f"({len(bundle.coding_mature_ids()):,} coding, {len(bundle.premrna_ids()):,} pre-mRNA)\n",
        encoding="utf-8",
    )


def _load_latent_cache(res_dir: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    state_path = res_dir / "cache" / "latent_state.pkl.gz"
    if not state_path.exists():
        raise FileNotFoundError(
            f"Latent state cache missing ({state_path}); run `run-latent` first."
        )
    with gzip.open(state_path, "rb") as handle:
        payload = pickle.load(handle)
    return payload["abundance_df"], payload["latent_state"]


def cmd_run_counts(args: argparse.Namespace) -> None:
    cfg, samples, res_dir = _load_validated(args.configfile)
    bundle = _ensure_transcriptome(cfg, res_dir)
    abundance_df, latent_state = _load_latent_cache(res_dir)
    simulate_tier2_counts_and_tracks(
        bundle, abundance_df, latent_state, cfg, samples, res_dir
    )


def cmd_simulate_fastq(args: argparse.Namespace) -> None:
    cfg, samples, res_dir = _load_validated(args.configfile)
    bundle = _ensure_transcriptome(cfg, res_dir)
    abundance_df, latent_state = _load_latent_cache(res_dir)
    stats = simulate_fastqs(
        bundle=bundle,
        abundance_df=abundance_df,
        latent_state=latent_state,
        config=cfg,
        samples=samples,
        out_dir=res_dir,
        target_unit=args.target_unit,
        target_pool=args.target_pool,
    )
    stats_dir = res_dir / "fastq" / "stats"
    stats_dir.mkdir(parents=True, exist_ok=True)
    tag = args.target_unit or args.target_pool or "all"
    write_table(pd.DataFrame(stats), stats_dir / f"{tag}.fastq_stats.tsv", sep="\t")


def cmd_export_handoff(args: argparse.Namespace) -> None:
    cfg, samples, res_dir = _load_validated(args.configfile)
    sv_cfg = (cfg.get("modules") or {}).get("snakeverse_export") or {}
    if bool(sv_cfg.get("enabled", True)):
        export_downstream_manifests(cfg, samples, res_dir)
    done_flag = res_dir / "snakeverse" / ".handoff.done"
    done_flag.parent.mkdir(parents=True, exist_ok=True)
    done_flag.write_text("ok\n", encoding="utf-8")


def cmd_run_counterfactuals(args: argparse.Namespace) -> None:
    cfg, _, res_dir = _load_validated(args.configfile)
    reg = cfg.setdefault("regulatory_config", {})
    if str(reg.get("domain", "none")) != "stability":
        raise ValueError(
            "run-counterfactuals requires regulatory domain 'stability', "
            f"got '{reg.get('domain')}'"
        )

    gt_dir = res_dir / "ground_truth"
    comp_path = gt_dir / "transcript_components.csv.gz"
    if not comp_path.exists():
        # Force counterfactuals enabled and execute full latent run
        cf_block = reg.setdefault("counterfactuals", {})
        cf_block["enabled"] = True
        if args.n_shuffles is not None:
            cf_block.setdefault("utr3_shuffle", {})["n_shuffles"] = int(args.n_shuffles)
        if args.n_scrambles is not None:
            cf_block.setdefault("motif_ablation", {})["n_scrambles"] = int(args.n_scrambles)
        cmd_run_latent(
            argparse.Namespace(configfile=args.configfile, quant_file=args.quant_file)
        )
        return

    bundle = _ensure_transcriptome(cfg, res_dir)
    acc_npz = (
        resolve_ref_path(cfg, accessibility_cache_path(cfg, res_dir.as_posix()))
        if needs_rnaplfold(cfg)
        else None
    )
    struct_prov = StructureProvider(reg.get("structure"), accessibility_npz=acc_npz)

    comp_df = pd.read_csv(comp_path)
    sites_path = gt_dir / "motif_sites.csv.gz"
    pairs_path = gt_dir / "cooperativity_pairs.csv.gz"
    site_df = pd.read_csv(sites_path) if sites_path.exists() else None
    pair_df = pd.read_csv(pairs_path) if pairs_path.exists() else None

    cf_block = reg.setdefault("counterfactuals", {})
    cf_block["enabled"] = True
    cf_res = compute_stability_counterfactuals(
        bundle=bundle,
        config=cfg,
        comp_df=comp_df,
        site_df=site_df,
        pair_df=pair_df,
        structure_provider=struct_prov,
        out_dir=res_dir,
        override_n_shuffles=args.n_shuffles,
        override_n_scrambles=args.n_scrambles,
    )

    meta_path = gt_dir / "stability_model_metadata.json"
    if meta_path.exists():
        meta_doc = json.loads(meta_path.read_text(encoding="utf-8"))
        meta_doc["counterfactuals"] = {
            "enabled": True,
            "effect_definition": cf_res["effect_definition"],
            "numba_accelerated": cf_res["numba_accelerated"],
            "motif_ablation": cf_res["motif_ablation"],
            "utr3_shuffle": cf_res["utr3_shuffle"],
        }
        meta_path.write_text(json.dumps(meta_doc, indent=2) + "\n", encoding="utf-8")


def run_pipeline_inprocess(configfile: str | Path) -> Path:
    """Convenience Python runner executing Tier 1 -> Tier 2 -> Tier 3 according to simulation_tier."""
    ns = argparse.Namespace(
        configfile=str(configfile),
        quant_file=None,
        salmon_fasta=None,
        threads=2,
        target_unit=None,
        target_pool=None,
    )
    cfg, _, res_dir = _load_validated(str(configfile))
    tier = str(cfg.get("simulation_tier", "raw_fastq"))
    if needs_rnaplfold(cfg):
        acc = resolve_ref_path(cfg, accessibility_cache_path(cfg, res_dir.as_posix()))
        if acc is None or not acc.exists():
            cmd_build_rnaplfold(ns)
    cmd_run_latent(ns)
    if tier in {"counts_and_tracks", "raw_fastq"}:
        cmd_run_counts(ns)
    if tier == "raw_fastq":
        cmd_simulate_fastq(ns)
        cmd_export_handoff(ns)
    return res_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SimVerse execution engine CLI.")
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_tx = sub.add_parser("build-transcriptome")
    p_tx.add_argument("--configfile", default="config/config.yaml")
    p_tx.add_argument("--salmon-fasta", default="")
    p_tx.set_defaults(func=cmd_build_transcriptome)

    p_pl = sub.add_parser("build-rnaplfold")
    p_pl.add_argument("--configfile", default="config/config.yaml")
    p_pl.add_argument("--threads", type=int, default=4)
    p_pl.set_defaults(func=cmd_build_rnaplfold)

    p_lat = sub.add_parser("run-latent")
    p_lat.add_argument("--configfile", default="config/config.yaml")
    p_lat.add_argument("--quant-file", default="")
    p_lat.set_defaults(func=cmd_run_latent)

    p_cnt = sub.add_parser("run-counts")
    p_cnt.add_argument("--configfile", default="config/config.yaml")
    p_cnt.set_defaults(func=cmd_run_counts)

    p_fq = sub.add_parser("simulate-fastq")
    p_fq.add_argument("--configfile", default="config/config.yaml")
    p_fq.add_argument("--target-unit", default=None)
    p_fq.add_argument("--target-pool", default=None)
    p_fq.set_defaults(func=cmd_simulate_fastq)

    p_ho = sub.add_parser("export-handoff")
    p_ho.add_argument("--configfile", default="config/config.yaml")
    p_ho.set_defaults(func=cmd_export_handoff)

    p_cf = sub.add_parser("run-counterfactuals")
    p_cf.add_argument("--configfile", default="config/config.yaml")
    p_cf.add_argument("--quant-file", default="")
    p_cf.add_argument("--n-shuffles", type=int, default=None)
    p_cf.add_argument("--n-scrambles", type=int, default=None)
    p_cf.set_defaults(func=cmd_run_counterfactuals)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

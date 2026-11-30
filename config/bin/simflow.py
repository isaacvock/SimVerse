#!/usr/bin/env python3
"""Local configuration helper for SimVerse (modeled directly on SnakeVerse's ngsflow.py).

This script materializes, explains, and validates editable configuration files from
config/_catalog/. It never executes or submits Snakemake runs.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import io
from pathlib import Path
import re
import sys
from typing import Any

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None


def require_yaml() -> None:
    if yaml is None:
        raise SystemExit(
            "PyYAML is required. Install it in the active environment (e.g. conda install pyyaml)."
        )


def script_paths() -> tuple[Path, Path, Path]:
    config_root = Path(__file__).resolve().parents[1]
    return config_root.parent, config_root, config_root / "_catalog"


def _ensure_lib_on_path() -> Path:
    project_root, _, _ = script_paths()
    lib_dir = project_root / "workflow" / "lib"
    if str(lib_dir) not in sys.path:
        sys.path.insert(0, str(lib_dir))
    return project_root


def load_yaml(path: str | Path) -> dict[str, Any]:
    require_yaml()
    yaml_path = Path(path)
    if not yaml_path.exists():
        raise FileNotFoundError(f"YAML file does not exist: {yaml_path}")
    with yaml_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML file must contain a mapping at top level: {yaml_path}")
    return data


def display_path(path: Path, project_root: Path) -> str:
    try:
        return path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def catalog_manifest() -> dict[str, Any]:
    return load_yaml(script_paths()[2] / "manifest.yaml")


def modality_entry(modality: str) -> dict[str, Any]:
    modalities = catalog_manifest().get("modalities", {})
    if modality not in modalities:
        raise ValueError(
            f"Unknown modality '{modality}'. Run: python config/bin/simflow.py list modalities"
        )
    return modalities[modality]


def recipe_entry(modality: str, recipe: str) -> dict[str, Any]:
    recipes = modality_entry(modality).get("recipes", {})
    if recipe not in recipes:
        raise ValueError(
            f"Unknown recipe '{recipe}' for modality '{modality}'. Run: "
            f"python config/bin/simflow.py list recipes --modality {modality}"
        )
    return recipes[recipe]


def render_template(text: str, replacements: dict[str, str]) -> str:
    for key, value in replacements.items():
        text = text.replace("{{" + key + "}}", value)
    return text


def materialize(
    source: Path,
    destination: Path,
    replacements: dict[str, str],
    overwrite: bool,
    skip_existing: bool,
) -> str:
    existed = destination.exists()
    if existed and not overwrite:
        if skip_existing:
            return f"skip   {destination}"
        raise FileExistsError(
            f"Refusing to overwrite existing file: {destination}. "
            "Use --skip-existing to keep it or --overwrite to replace it."
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        render_template(source.read_text(encoding="utf-8"), replacements),
        encoding="utf-8",
    )
    return f"{'update' if existed else 'create'} {destination}"


def write_active_pointer(config_root: Path, run_name: str) -> Path:
    pointer = config_root / "config.yaml"
    pointer.write_text(
        "# Active SimVerse run pointer.\n"
        "# Switch runs with: python config/bin/simflow.py activate-run <run-name>\n"
        f"run_config: config/runs/{run_name}.yaml\n",
        encoding="utf-8",
    )
    return pointer


def command_list(args: argparse.Namespace) -> None:
    if args.kind == "modalities":
        for name, data in catalog_manifest().get("modalities", {}).items():
            print(f"{name}\t{data.get('description', '')}")
        return
    if args.kind == "profiles":
        _, _, catalog_root = script_paths()
        for p in sorted((catalog_root / "profiles").glob("*.yaml")):
            print(p.stem)
        return
    if not args.modality:
        raise ValueError("--modality is required when listing recipes")
    for name, data in modality_entry(args.modality).get("recipes", {}).items():
        print(f"{name}\t{data.get('description', '')}")


def command_init_run(args: argparse.Namespace) -> None:
    project_root, config_root, catalog_root = script_paths()
    modality = modality_entry(args.modality)
    recipe = recipe_entry(args.modality, args.recipe)
    replacements = {
        "RUN_NAME": args.run_name,
        "GENOME": args.genome,
        "MODALITY": args.modality,
        "RECIPE": args.recipe,
    }
    ref_source = catalog_root / "references" / f"{args.genome}.yaml"
    if not ref_source.exists():
        # Fall back to hg38 template rendered with the requested genome slug
        ref_source = catalog_root / "references" / "hg38.yaml"

    jobs: list[tuple[Path, Path, bool]] = [
        (
            catalog_root / recipe["run_template"],
            config_root / "runs" / f"{args.run_name}.yaml",
            False,
        ),
        (
            catalog_root / recipe["sample_template"],
            config_root / "samples" / f"{args.run_name}.tsv",
            False,
        ),
        (
            catalog_root / recipe["regulatory_template"],
            config_root / "regulatory" / f"{args.run_name}.yaml",
            False,
        ),
        (
            ref_source,
            config_root / "references" / f"{args.genome}.yaml",
            True,
        ),
    ]
    jobs.extend(
        (
            catalog_root / "profiles" / f"{prof}.yaml",
            config_root / "profiles" / f"{prof}.yaml",
            True,
        )
        for prof in modality.get("profiles", [])
    )
    missing_sources = [source for source, _, _ in jobs if not source.exists()]
    if missing_sources:
        raise FileNotFoundError(
            "Catalog files are missing: " + ", ".join(map(str, missing_sources))
        )
    conflicts = [
        destination
        for _, destination, shared in jobs
        if destination.exists() and not shared
    ]
    if conflicts and not (args.overwrite or args.skip_existing):
        raise FileExistsError(
            "Initialization would overwrite existing files:\n  "
            + "\n  ".join(display_path(path, project_root) for path in conflicts)
            + "\nUse --skip-existing to preserve them or --overwrite to replace them."
        )
    for source, destination, shared in jobs:
        print(
            materialize(
                source,
                destination,
                replacements,
                args.overwrite,
                args.skip_existing or shared,
            )
        )
    pointer = write_active_pointer(config_root, args.run_name)
    print(f"activate {display_path(pointer, project_root)}")
    print("\nEdit these files in order:")
    print(
        f"  1. config/references/{args.genome}.yaml - set FASTA, GTF, and empirical abundance source"
    )
    print(
        f"  2. config/samples/{args.run_name}.tsv - set simulated sample IDs, controls, and n_reads"
    )
    print(
        f"  3. config/regulatory/{args.run_name}.yaml - configure sequence-to-biology motifs/grammar"
    )
    print(
        f"  4. config/runs/{args.run_name}.yaml - review simulation_tier, assay physics, and layout"
    )
    print(
        "  5. Files in config/profiles/ - adjust fragmentation, PCR/UMI, or Phred models only when needed"
    )
    print("\nThen run:")
    print("  python config/bin/simflow.py explain")
    print("  python config/bin/simflow.py validate")
    print("  snakemake --configfile config/config.yaml --use-conda --cores 8")


def command_add_profile(args: argparse.Namespace) -> None:
    project_root, config_root, catalog_root = script_paths()
    source = catalog_root / "profiles" / f"{args.profile}.yaml"
    if not source.exists():
        available = ", ".join(
            path.stem for path in sorted((catalog_root / "profiles").glob("*.yaml"))
        )
        raise ValueError(
            f"Unknown catalog profile '{args.profile}'. Available: {available}"
        )
    destination = config_root / "profiles" / source.name
    print(materialize(source, destination, {}, args.overwrite, args.skip_existing))
    print(
        f"Review {display_path(destination, project_root)} before running the workflow."
    )


def command_activate_run(args: argparse.Namespace) -> None:
    project_root, config_root, _ = script_paths()
    run_path = config_root / "runs" / f"{args.run_name}.yaml"
    if not run_path.exists():
        raise FileNotFoundError(
            f"Run config does not exist: {display_path(run_path, project_root)}"
        )
    pointer = write_active_pointer(config_root, args.run_name)
    print(
        f"Activated {display_path(run_path, project_root)} via {display_path(pointer, project_root)}"
    )


def _has_local_lib() -> bool:
    project_root, _, _ = script_paths()
    return (project_root / "workflow" / "lib" / "config.py").exists()


def _project_path(path: str | Path, project_root: Path) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return (project_root / candidate).resolve()


def _resolve_standalone(configfile: str) -> dict[str, Any]:
    """Resolve SimVerse config in thin Snakedeploy deployments where workflow/lib is absent."""
    project_root, config_root_default, _ = script_paths()
    cfg_path = _project_path(configfile, project_root)
    loaded = load_yaml(cfg_path)

    run_val = loaded.get("run_config")
    if run_val:
        run_path = _project_path(str(run_val), project_root)
        run_cfg = load_yaml(run_path)
        config_root = cfg_path.parent
    elif loaded.get("schema_version") == 2 and loaded.get("modality"):
        run_path = cfg_path
        run_cfg = dict(loaded)
        config_root = (
            run_path.parent.parent
            if run_path.parent.name == "runs"
            else config_root_default
        )
    else:
        raise ValueError(
            f"{display_path(cfg_path, project_root)} must define a non-empty run_config "
            "(initialize one with: python config/bin/simflow.py init-run ...)"
        )

    if run_cfg.get("schema_version") != 2:
        raise ValueError(
            f"Run config must use schema_version: 2: {display_path(run_path, project_root)}"
        )

    ref_val = run_cfg.get("reference")
    if not isinstance(ref_val, str) or not ref_val:
        raise ValueError("Run config must define reference as a YAML file path")
    ref_path = _project_path(ref_val, project_root)
    ref_doc = load_yaml(ref_path)
    reference = ref_doc.get("reference")
    if not isinstance(reference, dict):
        raise ValueError(
            f"Reference file must contain a top-level 'reference' mapping: {ref_path}"
        )

    reg_val = run_cfg.get("regulatory")
    if not isinstance(reg_val, str) or not reg_val:
        raise ValueError("Run config must define regulatory as a YAML file path")
    reg_path = _project_path(reg_val, project_root)
    regulatory = load_yaml(reg_path)
    if regulatory.get("schema_version") != 2:
        raise ValueError(
            f"Regulatory config must use schema_version: 2: {display_path(reg_path, project_root)}"
        )

    profiles: dict[str, dict[str, Any]] = {}
    profile_files: dict[str, str] = {}
    profiles_dir = config_root / "profiles"
    if profiles_dir.exists():
        for ppath in sorted(profiles_dir.glob("*.yaml")):
            pdata = load_yaml(ppath)
            pname = str(pdata.get("profile") or ppath.stem)
            if pname in profiles:
                raise ValueError(f"Duplicate technical profile for '{pname}'")
            profiles[pname] = pdata
            profile_files[pname] = display_path(ppath, project_root)

    resolved = dict(run_cfg)
    resolved["reference"] = reference
    resolved["regulatory_config"] = regulatory
    resolved["profiles"] = profiles
    resolved["_simflow"] = {
        "project_root": project_root.as_posix(),
        "config_root": display_path(config_root, project_root),
        "configfile": display_path(cfg_path, project_root),
        "run_config": display_path(run_path, project_root),
        "reference_file": display_path(ref_path, project_root),
        "regulatory_file": display_path(reg_path, project_root),
        "profile_files": profile_files,
    }
    return resolved


def _required_profiles_standalone(config: dict[str, Any]) -> list[str]:
    tier = str(config.get("simulation_tier", "raw_fastq"))
    profiles: list[str] = []
    ab_src = ((config.get("reference") or {}).get("abundance_source") or {})
    if str(ab_src.get("mode", "table")).lower() == "fastq":
        profiles.append("salmon")
    if tier != "raw_fastq":
        return sorted(set(profiles))
    modules = config.get("modules") or {}
    lib = modules.get("library_prep") or {}
    if isinstance(lib, dict) and lib.get("enabled", False):
        profiles.append(str(lib.get("profile_fragmentation") or "fragmentation"))
        pcr = lib.get("pcr_amplification") or {}
        if isinstance(pcr, dict) and pcr.get("enabled", False):
            profiles.append(str(pcr.get("profile") or "pcr_umi"))
    seq = modules.get("sequencing") or {}
    if isinstance(seq, dict) and seq.get("enabled", False):
        profiles.append(str(seq.get("profile") or "illumina_novaseq"))
    return sorted({p for p in profiles if p})


_REQUIRED_COLS: dict[str, list[str]] = {
    "nrseq": [
        "sample_id",
        "unit_id",
        "condition",
        "replicate",
        "library_type",
        "label_time_hr",
        "active_labels",
        "n_reads",
    ],
    "eclip": [
        "sample_id",
        "unit_id",
        "condition",
        "replicate",
        "library_type",
        "target",
        "n_reads",
    ],
    "mutational_profiling": [
        "sample_id",
        "unit_id",
        "condition",
        "replicate",
        "library_type",
        "target",
        "n_reads",
    ],
    "riboseq": [
        "sample_id",
        "unit_id",
        "condition",
        "replicate",
        "library_type",
        "n_reads",
    ],
    "rnaseq": [
        "sample_id",
        "unit_id",
        "condition",
        "replicate",
        "n_reads",
    ],
}


def _load_samples_standalone(
    path: str, modality: str, project_root: Path
) -> list[dict[str, str]]:
    if modality not in _REQUIRED_COLS:
        raise ValueError(f"Unsupported modality: {modality}")
    sample_path = _project_path(path, project_root)
    if not sample_path.exists():
        raise FileNotFoundError(f"Samples file does not exist: {sample_path}")
    with sample_path.open("r", encoding="utf-8", newline="") as handle:
        text = "".join(line for line in handle if not line.lstrip().startswith("#"))
        reader = csv.DictReader(io.StringIO(text), delimiter="\t")
        fieldnames = reader.fieldnames or []
        missing = [c for c in _REQUIRED_COLS[modality] if c not in fieldnames]
        if missing:
            raise ValueError(
                f"Samples file {sample_path} is missing required columns for {modality}: "
                + ", ".join(missing)
            )
        rows = [
            {k: (v or "").strip() for k, v in row.items()}
            for row in reader
            if any((v or "").strip() for v in row.values())
        ]
    if not rows:
        raise ValueError(f"Samples file {sample_path} contains zero sample rows")
    seen: set[str] = set()
    for row in rows:
        row.setdefault("pool_id", "")
        row.setdefault("inline_barcodes", "")
        row.setdefault("input_sample_id", "")
        row.setdefault("library_type", "standard")
        row.setdefault("target", "")
        row.setdefault("label_time_hr", "0.0")
        row.setdefault("active_labels", "")
        if modality == "mutational_profiling" and row["library_type"].lower() == "negative control":
            row["library_type"] = "negative_control"
        ukey = f"{row['sample_id']}__{row['unit_id']}"
        if ukey in seen:
            raise ValueError(f"Duplicate sample/unit combination in samples file: {ukey}")
        seen.add(ukey)
    return rows


def _validate_standalone(
    config: dict[str, Any], samples: list[dict[str, str]]
) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    project_root = Path(config["_simflow"]["project_root"])

    modality = str(config.get("modality") or "")
    expected_domains = {
        "nrseq": {"stability", "none"},
        "eclip": {"rbp_binding"},
        "mutational_profiling": {"rbp_binding"},
        "riboseq": {"translation"},
        "rnaseq": {"none", "stability"},
    }
    if modality not in expected_domains:
        errors.append(f"Unsupported modality '{modality}'")
        return errors, warnings

    tier = str(config.get("simulation_tier") or "")
    if tier not in {"latent_biology", "counts_and_tracks", "raw_fastq"}:
        errors.append(f"Unsupported simulation_tier '{tier}'")

    reg = config.get("regulatory_config") or {}
    domain = str(reg.get("domain") or "")
    if domain not in expected_domains[modality]:
        errors.append(
            f"Modality '{modality}' requires regulatory domain in "
            f"{sorted(expected_domains[modality])}, got '{domain}'"
        )

    conditions = {r.get("condition", "") for r in samples if r.get("condition", "")}
    if len(conditions) > 1:
        errors.append(
            f"SimVerse v1 simulates a single biological condition per run; "
            f"samples.tsv specifies multiple conditions: {sorted(conditions)}"
        )

    for r in samples:
        ukey = f"{r['sample_id']}__{r['unit_id']}"
        try:
            if int(r.get("n_reads", "0")) <= 0:
                raise ValueError
        except (TypeError, ValueError):
            errors.append(f"Sample unit {ukey} n_reads must be a positive integer")

    active_profiles = config.get("profiles") or {}
    missing_profiles = [
        p for p in _required_profiles_standalone(config) if p not in active_profiles
    ]
    if missing_profiles:
        errors.append(
            "Missing technical profile(s): "
            + ", ".join(missing_profiles)
            + ". Add each with: python config/bin/simflow.py add-profile <name>"
        )

    ref = config.get("reference") or {}
    for rk, label in (("fasta", "FASTA"), ("gtf", "GTF")):
        if not ref.get(rk):
            errors.append(f"reference.{rk} is required")
        elif not _project_path(str(ref[rk]), project_root).exists():
            warnings.append(f"Reference {label} path does not exist yet: {ref[rk]}")

    ab_src = ref.get("abundance_source") or {}
    ab_mode = str(ab_src.get("mode", "table")).lower()
    if ab_mode not in {"table", "fastq", "uniform_test"}:
        errors.append("reference.abundance_source.mode must be table, fastq, or uniform_test")
    elif ab_mode == "table":
        if not ab_src.get("quant_file"):
            errors.append("reference.abundance_source.quant_file is required when mode is 'table'")
        elif not _project_path(str(ab_src["quant_file"]), project_root).exists():
            warnings.append(f"Empirical abundance table does not exist yet: {ab_src['quant_file']}")
    elif ab_mode == "fastq" and not ab_src.get("fastq_1"):
        errors.append("reference.abundance_source.fastq_1 is required when mode is 'fastq'")

    if modality == "eclip":
        by_sample: dict[str, list[dict[str, str]]] = defaultdict(list)
        for r in samples:
            by_sample[r["sample_id"]].append(r)
        known = set(by_sample.keys())
        for s_id, s_rows in by_sample.items():
            ltypes = {r.get("library_type", "") for r in s_rows}
            ltype = next(iter(ltypes)) if len(ltypes) == 1 else ""
            if ltype not in {"ip", "sm_input", "tag_control"}:
                errors.append(f"eCLIP sample {s_id} library_type must be ip, sm_input, or tag_control")
            for ctrl in {r.get("input_sample_id", "") for r in s_rows if r.get("input_sample_id", "")}:
                if ltype != "ip":
                    errors.append(f"Only IP samples may set input_sample_id: {s_id}")
                elif ctrl == s_id or ctrl not in known:
                    errors.append(f"IP sample {s_id} has invalid input_sample_id '{ctrl}'")
                elif {r["library_type"] for r in by_sample[ctrl]} != {"sm_input"}:
                    errors.append(f"IP sample {s_id} input_sample_id '{ctrl}' must be an sm_input")
        for r in samples:
            raw_bc = r.get("inline_barcodes", "")
            if raw_bc:
                for item in raw_bc.split(","):
                    parts = item.strip().split("=", 1)
                    if len(parts) != 2 or not re.fullmatch(r"[ACGTN]+", parts[1].strip().upper()):
                        errors.append(f"Sample unit {r['sample_id']}__{r['unit_id']}: invalid inline_barcodes")

    return errors, warnings


def _resolve_with_lib(configfile: str) -> dict[str, Any]:
    if not _has_local_lib():
        return _resolve_standalone(configfile)
    _ensure_lib_on_path()
    from config import ConfigError, resolve_config

    try:
        return resolve_config(configfile)
    except ConfigError as exc:
        raise ValueError(str(exc)) from exc


def print_default_explanation(config: dict[str, Any]) -> None:
    if _has_local_lib():
        _ensure_lib_on_path()
        from validation import required_profiles

        used = required_profiles(config)
    else:
        used = _required_profiles_standalone(config)

    meta = config["_simflow"]
    project = config.get("project") or {}
    reg = config.get("regulatory_config") or {}
    print(
        f"Run: {project.get('run_name', '<unnamed>')} "
        f"(modality={config.get('modality', '<unset>')}, tier={config.get('simulation_tier', '<unset>')})"
    )
    recipe = (config.get("created_from") or {}).get("recipe")
    if recipe:
        print(
            f"Created from recipe: {recipe} (provenance only; no runtime inheritance)"
        )
    print("\nFiles that control this run:")
    print(f"  run         {meta['run_config']}")
    print(f"  samples     {config.get('samples')}")
    print(f"  regulatory  {meta['regulatory_file']} [domain={reg.get('domain', '<unset>')}]")
    print(f"  reference   {meta['reference_file']}")
    print("\nEnabled modules:")
    for name, settings in (config.get("modules") or {}).items():
        state = (
            "ON " if isinstance(settings, dict) and settings.get("enabled") else "off"
        )
        print(f"  {state:3} {name}")
    pfiles = meta.get("profile_files") or {}
    print("\nTechnical profiles used by this run:")
    if used:
        for name in used:
            print(f"  {name:20} {pfiles.get(name, '<missing profile>')}")
    else:
        print("  <none required at current simulation_tier>")
    inactive = sorted(set(pfiles).difference(used))
    if inactive:
        print("\nProfiles available but inactive:")
        print("  " + ", ".join(inactive))
    print(
        "\nMore detail: simflow.py explain regulatory | structure | library | reference | snakeverse | profile <name>"
    )


def command_explain(args: argparse.Namespace) -> None:
    config = _resolve_with_lib(args.configfile)
    topic = args.topic or []
    if not topic:
        print_default_explanation(config)
        return
    reg = config.get("regulatory_config") or {}
    meta = config["_simflow"]
    if topic[0] == "regulatory":
        print(f"Regulatory file: {meta['regulatory_file']}")
        print(f"  domain: {reg.get('domain')}")
        print(f"  structure: {reg.get('structure')}")
        if reg.get("domain") == "stability":
            print(f"  baseline: {reg.get('baseline')}")
            print(f"  length_normalization: {reg.get('length_normalization')}")
            print(f"  physical_rate_mapping: {reg.get('physical_rate_mapping')}")
        elif reg.get("domain") == "rbp_binding":
            print(f"  factors: {list((reg.get('factors') or {}).keys())}")
        elif reg.get("domain") == "translation":
            print(f"  initiation: {reg.get('initiation')}")
            print(f"  elongation: {reg.get('elongation')}")
    elif topic[0] == "structure":
        print("RNA secondary structure settings (configured in regulatory file + reference caches):")
        print(f"  regulatory.structure: {reg.get('structure')}")
        print(f"  reference.caches: {(config.get('reference') or {}).get('caches')}")
    elif topic[0] == "library":
        print("Library construction & sequencing layout (owned by run file modules.library_prep):")
        print(f"  { (config.get('modules') or {}).get('library_prep') }")
    elif topic[0] == "reference":
        print(f"Reference file: {meta['reference_file']}")
        for k, v in (config.get("reference") or {}).items():
            print(f"  {k}: {v if v not in (None, '') else '<blank>'}")
    elif topic[0] == "snakeverse":
        sv = (config.get("modules") or {}).get("snakeverse_export")
        print(f"SnakeVerse handoff settings: {sv}")
        print(f"Outputs written to: {config.get('results_dir')}/snakeverse/samples.tsv")
    elif topic[0] == "profile" and len(topic) == 2:
        pname = topic[1]
        if pname not in (config.get("profiles") or {}):
            raise ValueError(
                f"Profile '{pname}' is not available. Add it with: simflow.py add-profile {pname}"
            )
        plabel = meta["profile_files"][pname]
        ppath = Path(meta["project_root"]) / plabel
        print(f"Profile file: {plabel}\n")
        print(ppath.read_text(encoding="utf-8").rstrip())
    else:
        raise ValueError(
            "Explain topics: regulatory, structure, library, reference, snakeverse, or profile <name>"
        )


def command_validate(args: argparse.Namespace) -> None:
    config = _resolve_with_lib(args.configfile)
    if _has_local_lib():
        _ensure_lib_on_path()
        from samples import load_samples
        from validation import validate_resolved_config

        samples = load_samples(
            str(config.get("samples") or ""),
            str(config.get("modality") or ""),
            config.get("_simflow", {}).get("project_root"),
        )
        errors, warnings = validate_resolved_config(config, samples)
    else:
        project_root = Path(config["_simflow"]["project_root"])
        samples = _load_samples_standalone(
            str(config.get("samples") or ""),
            str(config.get("modality") or ""),
            project_root,
        )
        errors, warnings = _validate_standalone(config, samples)
    for warning in warnings:
        print(f"WARNING: {warning}")
    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
    print(f"Valid SimVerse configuration: {config['_simflow']['run_config']}")
    if warnings:
        print(f"Validation passed with {len(warnings)} warning(s).")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Materialize, explain, and validate SimVerse configuration."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    list_parser = subparsers.add_parser(
        "list", help="List catalog modalities, recipes, or technical profiles."
    )
    list_parser.add_argument("kind", choices=["modalities", "recipes", "profiles"])
    list_parser.add_argument("--modality", help="Modality name when listing recipes.")
    list_parser.set_defaults(func=command_list)

    init_parser = subparsers.add_parser(
        "init-run", help="Create one complete editable simulation run."
    )
    init_parser.add_argument("--modality", required=True)
    init_parser.add_argument("--recipe", required=True)
    init_parser.add_argument("--genome", required=True)
    init_parser.add_argument("--run-name", required=True)
    init_mode = init_parser.add_mutually_exclusive_group()
    init_mode.add_argument("--overwrite", action="store_true")
    init_mode.add_argument("--skip-existing", action="store_true")
    init_parser.set_defaults(func=command_init_run)

    prof_parser = subparsers.add_parser(
        "add-profile", help="Copy one technical profile from the catalog."
    )
    prof_parser.add_argument("profile")
    prof_mode = prof_parser.add_mutually_exclusive_group()
    prof_mode.add_argument("--overwrite", action="store_true")
    prof_mode.add_argument("--skip-existing", action="store_true")
    prof_parser.set_defaults(func=command_add_profile)

    act_parser = subparsers.add_parser(
        "activate-run", help="Point config/config.yaml at an existing run."
    )
    act_parser.add_argument("run_name")
    act_parser.set_defaults(func=command_activate_run)

    exp_parser = subparsers.add_parser(
        "explain", help="Explain the active run or one configuration topic."
    )
    exp_parser.add_argument("topic", nargs="*")
    exp_parser.add_argument("--configfile", default="config/config.yaml")
    exp_parser.set_defaults(func=command_explain)

    val_parser = subparsers.add_parser("validate", help="Validate the active run.")
    val_parser.add_argument("--configfile", default="config/config.yaml")
    val_parser.set_defaults(func=command_validate)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        args.func(args)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

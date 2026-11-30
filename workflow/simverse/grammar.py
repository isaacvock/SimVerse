from __future__ import annotations

from collections import Counter
import importlib.util
from itertools import product
import math
import re
from pathlib import Path
from typing import Any, Callable

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import SplineTransformer, StandardScaler

from simverse.io_utils import file_identity
from simverse.structure import StructureProvider
from simverse.transcriptome import encode_rna

STOP_CODONS = {"UAA", "UAG", "UGA"}
SENSE_CODONS = tuple(
    "".join(c) for c in product("ACGU", repeat=3) if "".join(c) not in STOP_CODONS
)
CODON_FEATURES = [f"logit_codon_{c}" for c in SENSE_CODONS]

# Empirical-direction human codon optimality scores in [-1, +1]
# (GC3 / optimal human tRNA codons positive -> faster elongation & higher stability;
#  AU3 / rare wobble codons negative -> slower elongation & CCR4-NOT destabilization).
_OPTIMAL_HIGH = {
    "CUG", "AUC", "GAC", "GAG", "UUC", "GGC", "GCC", "ACC", "CCC", "UCC",
    "AAG", "CAG", "AAC", "UAC", "CAC", "GUG", "ACG", "GCG", "CCG", "UCG",
}
_NONOPTIMAL_LOW = {
    "UUA", "AUA", "CUA", "GUA", "UCA", "ACA", "CCA", "GCA", "UUU", "AAU",
    "UAU", "CAU", "GAU", "UGU", "CGU", "AGU", "GGU", "CCU", "ACU", "GCU",
}
HUMAN_CODON_OPTIMALITY: dict[str, float] = {
    c: (0.75 if c in _OPTIMAL_HIGH else (-0.75 if c in _NONOPTIMAL_LOW else 0.05))
    for c in SENSE_CODONS
}


def compute_codon_features(cds_in_frame: str, pseudocount: float = 0.5) -> tuple[dict[str, Any], dict[str, int]]:
    """Compute 61 sense-codon logits, counts, and mean codon optimality score."""
    rna = cds_in_frame.upper().replace("T", "U")
    counts = Counter(rna[i : i + 3] for i in range(0, len(rna) - 2, 3))
    sense_count = sum(counts[c] for c in SENSE_CODONS)
    if sense_count == 0:
        p = np.full(len(SENSE_CODONS), 1.0 / len(SENSE_CODONS), dtype=np.float64)
        opt_score = 0.0
    else:
        arr = np.array([counts[c] for c in SENSE_CODONS], dtype=np.float64)
        p = (arr + pseudocount) / (sense_count + len(SENSE_CODONS) * pseudocount)
        opt_score = float(
            sum(counts[c] * HUMAN_CODON_OPTIMALITY[c] for c in SENSE_CODONS) / sense_count
        )
    logits = np.log(p) - np.log1p(-p)
    features: dict[str, Any] = dict(zip(CODON_FEATURES, logits))
    features["mean_codon_optimality"] = opt_score
    features.update({f"count_codon_{c}": counts[c] for c in SENSE_CODONS})
    quality = {
        "sense_codon_count": sense_count,
        "stop_triplet_count": sum(counts[c] for c in STOP_CODONS),
        "ambiguous_codon_count": sum(
            n for c, n in counts.items() if set(c) - set("ACGU")
        ),
    }
    return features, quality


def scan_motifs_in_sequence(
    tid: str,
    rna_seq: str,
    motif_defs: dict[str, dict[str, Any]],
    structure_provider: StructureProvider | None = None,
    seq_offset_in_tx: int = 0,
    full_tx_encoded: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Scan an RNA sequence region for exact/regex/PWM motifs with optional family priority & structure gating.

    Preserves simulate_stabilities.py's hierarchical core rule: motifs sharing a `family` (such as ARE)
    deduplicate overlapping matches by keeping the highest `priority` match covering each core start.
    """
    seq = rna_seq.upper().replace("T", "U")
    if not seq:
        return []
    full_arr = full_tx_encoded if full_tx_encoded is not None else encode_rna(seq)

    raw_hits_by_family: dict[str, list[dict[str, Any]]] = {}
    independent_hits: list[dict[str, Any]] = []

    for name, mcfg in motif_defs.items():
        pattern = str(mcfg.get("pattern") or "").upper().replace("T", "U")
        if not pattern:
            continue
        matcher = re.compile(f"(?=({pattern}))")
        family = mcfg.get("family")
        priority = int(mcfg.get("priority", 1))
        gate = str(mcfg.get("structure_gate") or "none")
        gamma = float(mcfg.get("structure_gamma", 1.0))

        for hit in matcher.finditer(seq):
            start = hit.start()
            matched_str = hit.group(1)
            end = start + len(matched_str)
            tx_start = seq_offset_in_tx + start
            tx_end = seq_offset_in_tx + end

            struct_mult = 1.0
            if structure_provider is not None and gate != "none":
                struct_mult = structure_provider.site_structure_multiplier(
                    tid, full_arr, tx_start, tx_end, gate=gate, gamma=gamma
                )
                if struct_mult <= 0.0:
                    continue

            entry = {
                "motif": name,
                "start": start,
                "end": end,
                "tx_start": tx_start,
                "tx_end": tx_end,
                "sequence": matched_str,
                "priority": priority,
                "structure_multiplier": struct_mult,
                "distance_to_region_3end": len(seq) - end,
            }
            if family:
                raw_hits_by_family.setdefault(str(family), []).append(entry)
            else:
                independent_hits.append(entry)

    # Resolve hierarchical family overlaps (e.g., ARE nonamer > heptamer > pentamer around shared AUUUA core)
    resolved_family_hits: list[dict[str, Any]] = []
    for family, hits in raw_hits_by_family.items():
        # Sort highest priority (and longest span) first
        hits_sorted = sorted(
            hits,
            key=lambda h: (-h["priority"], -(h["end"] - h["start"]), h["start"]),
        )
        kept: list[dict[str, Any]] = []
        for candidate in hits_sorted:
            # For ARE-style core hierarchy: suppress lower-priority hits that are strictly contained inside a higher-priority hit
            contained = any(
                k["priority"] > candidate["priority"]
                and k["start"] <= candidate["start"]
                and candidate["end"] <= k["end"]
                for k in kept
            )
            if not contained:
                kept.append(candidate)
        resolved_family_hits.extend(kept)

    all_sites = independent_hits + resolved_family_hits
    return sorted(all_sites, key=lambda s: (s["start"], s["end"], s["motif"]))


def position_weight(distance: np.ndarray | float, floor: float, decay_length: float) -> np.ndarray | float:
    return floor + (1.0 - floor) * np.exp(-np.asarray(distance) / decay_length)


def saturate(values: np.ndarray, cap: float | None) -> np.ndarray:
    if cap is None or cap <= 0:
        return values.copy()
    c = float(cap)
    return np.sign(values) * (-c * np.expm1(-np.abs(values) / c))


def frozen_spline_length_correction(
    lengths: np.ndarray,
    values: np.ndarray,
    center_mask: np.ndarray,
    mode: str,
    n_knots: int = 6,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Remove smooth length dependence via raw length + cubic B-splines of log1p(length)."""
    metadata: dict[str, Any] = {
        "mode": mode,
        "requested_knots": int(n_knots),
    }
    if mode == "none" or len(lengths) < 4 or np.ptp(lengths) == 0:
        return np.zeros(len(lengths), dtype=np.float64), {
            **metadata,
            "applied": False,
        }
    if not np.any(center_mask):
        center_mask = np.ones(len(lengths), dtype=bool)

    log_len = np.log1p(lengths.astype(np.float64))
    knots = np.unique(np.quantile(log_len, np.linspace(0.0, 1.0, max(2, int(n_knots)))))[:, None]
    if len(knots) < 2:
        return np.zeros(len(lengths), dtype=np.float64), {**metadata, "applied": False}

    degree = min(3, len(knots))
    spline = SplineTransformer(
        degree=degree, knots=knots, include_bias=False, extrapolation="linear"
    )
    basis = np.column_stack([lengths.astype(np.float64), spline.fit_transform(log_len[:, None])])
    scaler = StandardScaler()
    standardized = scaler.fit_transform(basis)
    model = LinearRegression().fit(standardized, values)
    pred = model.predict(standardized)
    center = float(pred[center_mask].mean())
    metadata.update(
        {
            "applied": True,
            "degree": degree,
            "log_length_knots": knots[:, 0].tolist(),
            "intercept": float(model.intercept_),
            "center_offset": center,
            "coefficients": model.coef_.tolist(),
        }
    )
    return (pred - center).astype(np.float64), metadata


def min_distance_to_junctions(tx_pos: int, junctions_tx: list[int]) -> int:
    if not junctions_tx:
        return 1_000_000_000
    return min(abs(tx_pos - j) for j in junctions_tx)


def load_custom_hook(
    hook_spec: str | None, project_root: str | Path
) -> tuple[Callable[..., Any] | None, dict[str, Any] | None]:
    """Load an optional Python custom hook ('path/to/file.py:func_name') with SHA-256 provenance."""
    if not hook_spec or not str(hook_spec).strip():
        return None, None
    if ":" not in hook_spec:
        raise ValueError(
            f"Invalid custom_hook '{hook_spec}'; expected 'path/to/module.py:function_name'"
        )
    mod_part, func_name = hook_spec.rsplit(":", 1)
    mod_path = Path(mod_part)
    if not mod_path.is_absolute():
        mod_path = (Path(project_root) / mod_path).resolve()
    if not mod_path.is_file():
        raise FileNotFoundError(f"Custom hook script not found: {mod_path}")

    spec = importlib.util.spec_from_file_location("simverse_custom_hook", mod_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load custom hook from {mod_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fn = getattr(module, func_name, None)
    if not callable(fn):
        raise AttributeError(f"Function '{func_name}' not found or not callable in {mod_path}")
    return fn, {"hook_spec": hook_spec, **file_identity(mod_path, full_hash=True)}

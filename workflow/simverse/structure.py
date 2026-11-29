from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any

import numpy as np

try:
    from numba import njit
except ImportError:  # pragma: no cover
    def njit(*args, **kwargs):  # type: ignore[misc]
        if args and callable(args[0]) and len(args) == 1 and not kwargs:
            return args[0]
        return lambda fn: fn

from simverse.transcriptome import TranscriptomeBundle, encode_rna


@njit(cache=True)
def _pair_weight(b1: np.uint8, b2: np.uint8) -> float:
    """Return base-pair thermodynamic weight: G-C=1.2, A-U=0.85, G-U=0.45, else 0."""
    if (b1 == 1 and b2 == 2) or (b1 == 2 and b2 == 1):
        return 1.2
    if (b1 == 0 and b2 == 3) or (b1 == 3 and b2 == 0):
        return 0.85
    if (b1 == 2 and b2 == 3) or (b1 == 3 and b2 == 2):
        return 0.45
    return 0.0


@njit(cache=True)
def compute_local_unpaired_prob(
    seq_arr: np.ndarray,
    window: int = 45,
    min_stem: int = 4,
) -> np.ndarray:
    """Fast Numba sliding-window unpaired accessibility estimator in (0.05, 1.0].

    Identifies contiguous antiparallel complementary stems >= min_stem within `window` nt
    and attenuates unpaired probability across paired stem bases.
    """
    n = len(seq_arr)
    pairing_load = np.zeros(n, dtype=np.float32)
    if n < 2 * min_stem + 3:
        return np.ones(n, dtype=np.float32)

    for i in range(n - 2 * min_stem - 2):
        j_max = min(n - 1, i + window)
        # Scan candidate 3' partner j
        for j in range(i + 2 * min_stem + 2, j_max + 1):
            stem_len = 0
            score = 0.0
            while (i + stem_len) < (j - stem_len - 2):
                w = _pair_weight(seq_arr[i + stem_len], seq_arr[j - stem_len])
                if w <= 0.0:
                    break
                score += w
                stem_len += 1
            if stem_len >= min_stem:
                for k in range(stem_len):
                    pairing_load[i + k] += score * 0.35
                    pairing_load[j - k] += score * 0.35
    unpaired = np.exp(-pairing_load)
    for idx in range(n):
        if unpaired[idx] < 0.05:
            unpaired[idx] = 0.05
    return unpaired


@njit(cache=True)
def has_flanking_stem_loop(
    seq_arr: np.ndarray,
    loop_start: int,
    loop_end: int,
    min_stem_bp: int = 4,
    allow_bulge: bool = False,
) -> float:
    """Check whether interval [loop_start, loop_end) sits inside a base-paired hairpin stem.

    Returns stem stability score (>0 when >= min_stem_bp complementary base pairs flank the loop,
    0.0 otherwise). Single-strand stem mutations break pairing; compensatory mutations restore it!
    """
    n = len(seq_arr)
    if loop_start < min_stem_bp or loop_end + min_stem_bp > n:
        return 0.0

    # Allow 0..2 nt symmetric spacer between matched loop motif and closing base pair
    best_score = 0.0
    for pad in range(0, 3):
        left = loop_start - 1 - pad
        right = loop_end + pad
        if left - (min_stem_bp - 1) < 0 or right + (min_stem_bp - 1) >= n:
            continue
        bp = 0
        score = 0.0
        mismatches = 0
        max_scan = min(left + 1, n - right, 10)
        for step in range(max_scan):
            w = _pair_weight(seq_arr[left - step], seq_arr[right + step])
            if w > 0.0:
                bp += 1
                score += w
            elif allow_bulge and mismatches == 0:
                mismatches += 1
            else:
                break
        if bp >= min_stem_bp and score > best_score:
            best_score = score
    return best_score


def _fold_one_transcript_rnaplfold(
    args: tuple[str, str, int, int, int],
) -> tuple[str, np.ndarray, np.ndarray]:
    tid, rna_seq, window, span, kmer = args
    n = len(rna_seq)
    if n == 0:
        empty = np.ones(0, dtype=np.float16)
        return tid, empty, empty
    eff_w = min(window, max(n, 10))
    eff_l = min(span, eff_w)
    eff_u = min(kmer, n)

    with tempfile.TemporaryDirectory(prefix="simverse_plfold_") as tmpdir:
        tmp_p = Path(tmpdir)
        fa_text = f">seq\n{rna_seq}\n"
        proc = subprocess.run(
            ["RNAplfold", "-W", str(eff_w), "-L", str(eff_l), "-u", str(max(eff_u, 1))],
            input=fa_text,
            text=True,
            cwd=tmp_p,
            capture_output=True,
            check=False,
        )
        lunp_file = tmp_p / "seq_lunp"
        if proc.returncode != 0 or not lunp_file.exists():
            raise RuntimeError(
                f"RNAplfold failed for {tid} (rc={proc.returncode}): {proc.stderr.strip()}"
            )
        u1 = np.ones(n, dtype=np.float32)
        uk = np.ones(n, dtype=np.float32)
        with lunp_file.open("r", encoding="utf-8") as handle:
            for line in handle:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                parts = s.split("\t")
                idx_1 = int(parts[0]) - 1
                if 0 <= idx_1 < n:
                    val_1 = float(parts[1]) if parts[1] != "NA" else 1.0
                    val_k = (
                        float(parts[eff_u])
                        if len(parts) > eff_u and parts[eff_u] != "NA"
                        else val_1
                    )
                    u1[idx_1] = np.clip(val_1, 1e-4, 1.0)
                    uk[idx_1] = np.clip(val_k, 1e-4, 1.0)
        return tid, u1.astype(np.float16), uk.astype(np.float16)


def build_rnaplfold_cache(
    bundle: TranscriptomeBundle,
    output_npz: str | Path,
    window: int = 120,
    span: int = 80,
    kmer: int = 6,
    fold_introns: bool = False,
    threads: int = 4,
) -> Path:
    """Compute and cache ViennaRNA RNAplfold unpaired probabilities (.npz).

    If the RNAplfold binary is unavailable (e.g., in lightweight test environments without
    ViennaRNA installed), raise a clear actionable error unless allow_fallback is used.
    """
    if shutil.which("RNAplfold") is None:
        raise RuntimeError(
            "RNAplfold executable not found on PATH. Run Snakemake with --use-conda "
            "(workflow/envs/viennarna.yaml) or set regulatory.structure.mode to "
            "'none' or 'stem_loop_scanner'."
        )
    jobs = [
        (tid, rec.rna_sequence, window, span, kmer)
        for tid, rec in sorted(bundle.transcripts.items())
        if fold_introns or (not rec.is_premrna)
    ]
    arrays: dict[str, np.ndarray] = {
        "__meta__": np.array([window, span, kmer, int(fold_introns)], dtype=np.int32)
    }
    with ThreadPoolExecutor(max_workers=max(1, threads)) as pool:
        for tid, u1, uk in pool.map(_fold_one_transcript_rnaplfold, jobs):
            arrays[f"u1::{tid}"] = u1
            arrays[f"uk::{tid}"] = uk

    out = Path(output_npz)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)
    return out


class StructureProvider:
    """Unified interface supplying local unpaired probabilities & hairpin gating."""

    def __init__(
        self,
        structure_cfg: dict[str, Any] | None = None,
        accessibility_npz: str | Path | None = None,
    ) -> None:
        cfg = structure_cfg or {}
        self.mode = str(cfg.get("mode", "none")).lower()
        self.stem_min_bp = int(cfg.get("stem_min_bp", 4))
        self.loop_min_nt = int(cfg.get("loop_min_nt", 3))
        self.loop_max_nt = int(cfg.get("loop_max_nt", 8))
        self._npz: Any = None
        self._mem_cache: dict[str, np.ndarray] = {}
        if self.mode == "rnaplfold" and accessibility_npz:
            p = Path(accessibility_npz)
            if not p.exists():
                raise FileNotFoundError(
                    f"Requested rnaplfold accessibility cache does not exist: {p}"
                )
            self._npz = np.load(p, allow_pickle=False)

    def unpaired_profile(self, tid: str, seq_arr: np.ndarray, kmer: bool = False) -> np.ndarray:
        n = len(seq_arr)
        if self.mode == "none" or n == 0:
            return np.ones(n, dtype=np.float32)
        if self.mode == "rnaplfold" and self._npz is not None:
            key = f"{'uk' if kmer else 'u1'}::{tid}"
            if key in self._npz:
                return self._npz[key].astype(np.float32)
        cache_key = f"{tid}::{int(kmer)}"
        if cache_key not in self._mem_cache:
            self._mem_cache[cache_key] = compute_local_unpaired_prob(
                seq_arr, window=45, min_stem=self.stem_min_bp
            )
        return self._mem_cache[cache_key]

    def site_structure_multiplier(
        self,
        tid: str,
        seq_arr: np.ndarray,
        start: int,
        end: int,
        gate: str = "none",
        gamma: float = 1.0,
    ) -> float:
        """Return structural gating factor in [0, inf) for a candidate motif/site [start, end)."""
        gate_mode = (gate or "none").lower()
        if gate_mode == "none" or self.mode == "none":
            return 1.0
        if gate_mode == "stem_loop":
            stem_score = has_flanking_stem_loop(
                seq_arr, start, end, min_stem_bp=self.stem_min_bp, allow_bulge=False
            )
            return 1.0 if stem_score > 0.0 else 0.0
        prof = self.unpaired_profile(tid, seq_arr, kmer=False)
        mean_u = float(np.mean(prof[max(0, start) : min(len(prof), end)])) if end > start else 1.0
        if gate_mode == "unpaired":
            return float(max(mean_u, 1e-3) ** gamma)
        if gate_mode == "paired":
            return float(max(1.0 - mean_u, 1e-3) ** gamma)
        return 1.0

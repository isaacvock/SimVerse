from __future__ import annotations

import gzip
import hashlib
from pathlib import Path
from typing import IO, Any

import numpy as np
import pandas as pd

try:
    from isal import igzip as fast_gzip
except ImportError:  # pragma: no cover
    fast_gzip = gzip

try:
    import pyBigWig
except ImportError:  # pragma: no cover
    pyBigWig = None


def open_gzip_write(path: str | Path, compresslevel: int = 2) -> IO[bytes]:
    """Open a fast binary gzip output stream using python-isal when available."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    return fast_gzip.open(out, mode="wb", compresslevel=compresslevel)


def open_gzip_text_write(path: str | Path, compresslevel: int = 2) -> IO[str]:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    return fast_gzip.open(out, mode="wt", encoding="utf-8", newline="\n", compresslevel=compresslevel)


def write_table(table: pd.DataFrame, path: str | Path, sep: str | None = None) -> None:
    """Write deterministic CSV/TSV (optionally .gz with mtime=0)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    name = out.name
    if sep is None:
        sep = "\t" if (name.endswith(".tsv") or name.endswith(".tsv.gz")) else ","
    compression = {"method": "gzip", "mtime": 0} if name.endswith(".gz") else None
    table.to_csv(
        out,
        sep=sep,
        index=False,
        float_format="%.12g",
        compression=compression,
    )


def file_identity(path: str | Path, full_hash: bool = True) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {"path": str(p), "exists": False}
    stat = p.stat()
    result: dict[str, Any] = {
        "path": str(p.resolve()),
        "exists": True,
        "bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }
    if full_hash and p.is_file():
        digest = hashlib.sha256()
        with p.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        result["sha256"] = digest.hexdigest()
    return result


def write_stranded_signal_tracks(
    prefix_path: str | Path,
    chrom_sizes: dict[str, int],
    signal_by_strand: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]],
    emit_bedgraph: bool = False,
) -> dict[str, str]:
    """Write stranded 1-bp signal tracks (.plus.bw / .minus.bw, with .bedGraph.gz fallback).

    signal_by_strand maps '+'/'-' -> chrom -> (sorted_0based_positions_int64, values_float64).
    """
    written: dict[str, str] = {}
    base = str(prefix_path)
    for strand, label in (("+", "plus"), ("-", "minus")):
        chrom_map = signal_by_strand.get(strand, {})
        bw_path = Path(f"{base}.{label}.bw")
        bg_path = Path(f"{base}.{label}.bedGraph.gz")
        bw_path.parent.mkdir(parents=True, exist_ok=True)

        if pyBigWig is not None and chrom_sizes:
            bw = pyBigWig.open(str(bw_path), "w")
            header = [(c, int(chrom_sizes[c])) for c in chrom_sizes]
            bw.addHeader(header)
            for chrom, _ in header:
                if chrom not in chrom_map:
                    continue
                pos, vals = chrom_map[chrom]
                if len(pos) == 0:
                    continue
                order = np.argsort(pos, kind="stable")
                pos_s = pos[order].astype(np.int64)
                vals_s = vals[order].astype(np.float64)
                bw.addEntries(
                    [chrom] * len(pos_s),
                    pos_s.tolist(),
                    ends=(pos_s + 1).tolist(),
                    values=vals_s.tolist(),
                )
            bw.close()
            written[f"bw_{label}"] = bw_path.as_posix()

        if emit_bedgraph or pyBigWig is None:
            with open_gzip_text_write(bg_path) as handle:
                for chrom in chrom_sizes:
                    if chrom not in chrom_map:
                        continue
                    pos, vals = chrom_map[chrom]
                    if len(pos) == 0:
                        continue
                    order = np.argsort(pos, kind="stable")
                    for p, v in zip(pos[order], vals[order]):
                        handle.write(f"{chrom}\t{int(p)}\t{int(p) + 1}\t{float(v):.6g}\n")
            written[f"bedgraph_{label}"] = bg_path.as_posix()

    return written

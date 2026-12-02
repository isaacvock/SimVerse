from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd

try:
    from numba import njit, prange
    _HAS_NUMBA = True
except ImportError:  # pragma: no cover
    _HAS_NUMBA = False
    prange = range  # type: ignore[assignment]

    def njit(*args, **kwargs):  # type: ignore[misc]
        if args and callable(args[0]) and len(args) == 1 and not kwargs:
            return args[0]
        return lambda fn: fn

from simverse.grammar import (
    min_distance_to_junctions,
    position_weight,
    saturate,
    scan_motifs_in_sequence,
)
from simverse.io_utils import write_table
from simverse.structure import (
    StructureProvider,
    compute_local_unpaired_prob,
    has_flanking_stem_loop,
)
from simverse.transcriptome import TranscriptomeBundle, encode_rna

_BASE_BIT = {"A": 1, "C": 2, "G": 4, "U": 8, "T": 8}
_UNSUPPORTED_META = set("()*+?{}\\.^$")


def _try_compile_pattern_branches(pattern: str) -> list[list[int]] | None:
    """Compile IUPAC/character-class/alternation RNA pattern into bitmask branches.

    Returns None if the pattern uses variable-width or complex regex constructs,
    in which case evaluation falls back transparently to Python regex scanning.
    """
    pat = pattern.upper().replace("T", "U").strip()
    if not pat or any(ch in _UNSUPPORTED_META for ch in pat):
        return None

    branches: list[list[int]] = []
    for raw_branch in pat.split("|"):
        if not raw_branch:
            return None
        masks: list[int] = []
        i = 0
        n = len(raw_branch)
        while i < n:
            ch = raw_branch[i]
            if ch == "[":
                close = raw_branch.find("]", i + 1)
                if close <= i + 1:
                    return None
                inner = raw_branch[i + 1 : close]
                if "^" in inner or "-" in inner:
                    return None
                m = 0
                for bch in inner:
                    bit = _BASE_BIT.get(bch)
                    if bit is None:
                        return None
                    m |= bit
                masks.append(m)
                i = close + 1
            else:
                bit = _BASE_BIT.get(ch)
                if bit is None:
                    return None
                masks.append(bit)
                i += 1
        if not masks or len(masks) > 64:
            return None
        branches.append(masks)
    return branches


@njit(cache=True)
def _splitmix64(x: np.uint64) -> np.uint64:
    z = x + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


@njit(cache=True)
def _saturate_scalar(val: float, cap: float) -> float:
    if cap <= 0.0:
        return val
    if val >= 0.0:
        return -cap * math.expm1(-val / cap)
    return cap * math.expm1(val / cap)


@njit(cache=True)
def _eval_utr3_and_m6a_numba(
    work_tx: np.ndarray,
    cds_start: int,
    utr3_start: int,
    junctions_arr: np.ndarray,
    # Motif tables
    n_motifs: int,
    motif_effects: np.ndarray,
    motif_family_ids: np.ndarray,
    motif_priorities: np.ndarray,
    motif_gate_codes: np.ndarray,
    motif_gammas: np.ndarray,
    branch_starts: np.ndarray,
    branch_lens: np.ndarray,
    branch_masks: np.ndarray,
    # Structure settings
    struct_mode_code: int,  # 0=none, 1=stem_loop_scanner
    stem_min_bp: int,
    need_unpaired_prof: bool,
    # Position rule
    pos_enabled: bool,
    pos_stop_landmark: bool,
    pos_floor: float,
    pos_decay: float,
    # Cooperativity rules
    coop_ma: np.ndarray,
    coop_mb: np.ndarray,
    coop_max_sep: np.ndarray,
    coop_bonus: np.ndarray,
    # DRACH / m6A settings
    eval_m6a: bool,
    drach_starts: int,
    drach_lens: np.ndarray,
    drach_masks: np.ndarray,
    ejc_excl: int,
    sc_enabled: bool,
    sc_decay: float,
    sc_max_mult: float,
) -> tuple[float, float]:
    """Return (unsat_utr_effect, utr3_boundary_weighted_drach) for `work_tx`."""
    tx_len = len(work_tx)
    utr_len = tx_len - utr3_start

    # 1. Evaluate 3'UTR motif grammar
    unsat_utr = 0.0
    if utr_len > 0 and n_motifs > 0:
        unpaired_prof = (
            compute_local_unpaired_prob(work_tx, 45, stem_min_bp)
            if (struct_mode_code != 0 and need_unpaired_prof)
            else np.empty(0, dtype=np.float32)
        )

        # Upper bound on raw hits: at most 1 match per (position, motif)
        max_raw = utr_len * n_motifs
        h_m = np.empty(max_raw, dtype=np.int32)
        h_s = np.empty(max_raw, dtype=np.int32)
        h_e = np.empty(max_raw, dtype=np.int32)
        h_fam = np.empty(max_raw, dtype=np.int32)
        h_prio = np.empty(max_raw, dtype=np.int32)
        h_mult = np.empty(max_raw, dtype=np.float64)
        n_raw = 0

        for pos in range(utr_len):
            tx_pos = utr3_start + pos
            b0 = work_tx[tx_pos]
            if b0 >= 4:
                continue
            bit0 = 1 << b0
            for m in range(n_motifs):
                b_lo = branch_starts[m]
                b_hi = branch_starts[m + 1]
                matched_len = 0
                for b_idx in range(b_lo, b_hi):
                    if (branch_masks[b_idx, 0] & bit0) == 0:
                        continue
                    blen = branch_lens[b_idx]
                    if pos + blen > utr_len:
                        continue
                    ok = True
                    for k in range(1, blen):
                        bk = work_tx[tx_pos + k]
                        if bk >= 4 or (branch_masks[b_idx, k] & (1 << bk)) == 0:
                            ok = False
                            break
                    if ok:
                        matched_len = blen
                        break

                if matched_len == 0:
                    continue

                tx_end = tx_pos + matched_len
                s_mult = 1.0
                gcode = motif_gate_codes[m]
                if struct_mode_code != 0 and gcode != 0:
                    if gcode == 1:  # stem_loop
                        sc = has_flanking_stem_loop(work_tx, tx_pos, tx_end, stem_min_bp, False)
                        if sc <= 0.0:
                            continue
                        s_mult = 1.0
                    else:
                        acc = 0.0
                        for u_i in range(tx_pos, tx_end):
                            acc += float(unpaired_prof[u_i])
                        mean_u = acc / float(matched_len)
                        if gcode == 2:  # unpaired
                            base_u = mean_u if mean_u > 1e-3 else 1e-3
                            s_mult = base_u ** motif_gammas[m]
                        elif gcode == 3:  # paired
                            p_val = (1.0 - mean_u) if (1.0 - mean_u) > 1e-3 else 1e-3
                            s_mult = p_val ** motif_gammas[m]

                h_m[n_raw] = m
                h_s[n_raw] = pos
                h_e[n_raw] = pos + matched_len
                h_fam[n_raw] = motif_family_ids[m]
                h_prio[n_raw] = motif_priorities[m]
                h_mult[n_raw] = s_mult
                n_raw += 1

        if n_raw > 0:
            keep = np.ones(n_raw, dtype=np.uint8)
            # Insertion-sort indices of family hits by (-prio, -(end - start), start)
            fam_indices = np.empty(n_raw, dtype=np.int32)
            n_fam = 0
            for i in range(n_raw):
                if h_fam[i] >= 0:
                    fam_indices[n_fam] = i
                    n_fam += 1

            for a in range(1, n_fam):
                key_idx = fam_indices[a]
                kp = h_prio[key_idx]
                kl = h_e[key_idx] - h_s[key_idx]
                ks = h_s[key_idx]
                b = a - 1
                while b >= 0:
                    bi = fam_indices[b]
                    bp = h_prio[bi]
                    bl = h_e[bi] - h_s[bi]
                    bs = h_s[bi]
                    if (bp < kp) or (bp == kp and bl < kl) or (bp == kp and bl == kl and bs > ks):
                        fam_indices[b + 1] = bi
                        b -= 1
                    else:
                        break
                fam_indices[b + 1] = key_idx

            for a in range(n_fam):
                cand = fam_indices[a]
                cfam = h_fam[cand]
                cprio = h_prio[cand]
                cs = h_s[cand]
                ce = h_e[cand]
                for prev in range(a):
                    ki = fam_indices[prev]
                    if keep[ki] == 1 and h_fam[ki] == cfam and h_prio[ki] > cprio:
                        if h_s[ki] <= cs and ce <= h_e[ki]:
                            keep[cand] = 0
                            break

            # Collect kept sites sorted by (start, end, motif)
            kept_idx = np.empty(n_raw, dtype=np.int32)
            n_kept = 0
            for i in range(n_raw):
                if keep[i] == 1:
                    kept_idx[n_kept] = i
                    n_kept += 1

            for a in range(1, n_kept):
                ki = kept_idx[a]
                ks = h_s[ki]
                ke = h_e[ki]
                km = h_m[ki]
                b = a - 1
                while b >= 0:
                    bi = kept_idx[b]
                    if (
                        (h_s[bi] > ks)
                        or (h_s[bi] == ks and h_e[bi] > ke)
                        or (h_s[bi] == ks and h_e[bi] == ke and h_m[bi] > km)
                    ):
                        kept_idx[b + 1] = bi
                        b -= 1
                    else:
                        break
                kept_idx[b + 1] = ki

            k_pw = np.empty(n_kept, dtype=np.float64)
            site_sum = 0.0
            for idx_k in range(n_kept):
                orig_i = kept_idx[idx_k]
                m = h_m[orig_i]
                if pos_enabled:
                    dist = float(h_s[orig_i]) if pos_stop_landmark else float(utr_len - h_e[orig_i])
                    pw = pos_floor + (1.0 - pos_floor) * math.exp(-dist / pos_decay)
                else:
                    pw = 1.0
                k_pw[idx_k] = pw
                site_sum += motif_effects[m] * h_mult[orig_i] * pw

            pair_sum = 0.0
            n_rules = len(coop_ma)
            for r in range(n_rules):
                ma = coop_ma[r]
                mb = coop_mb[r]
                if ma < 0 or mb < 0:
                    continue
                msep = coop_max_sep[r]
                bon = coop_bonus[r]
                if ma == mb:
                    for ia in range(n_kept):
                        oi_a = kept_idx[ia]
                        if h_m[oi_a] != ma:
                            continue
                        sa = h_s[oi_a]
                        ea = h_e[oi_a]
                        pwa = k_pw[ia]
                        for ib in range(ia + 1, n_kept):
                            oi_b = kept_idx[ib]
                            if h_m[oi_b] != ma:
                                continue
                            sb = h_s[oi_b]
                            sep = sb - sa
                            if sep >= msep:
                                break
                            if sb < ea:
                                continue
                            pair_sum += bon * math.sqrt(pwa * k_pw[ib])
                else:
                    for ia in range(n_kept):
                        oi_a = kept_idx[ia]
                        if h_m[oi_a] != ma:
                            continue
                        sa = h_s[oi_a]
                        ea = h_e[oi_a]
                        pwa = k_pw[ia]
                        for ib in range(n_kept):
                            oi_b = kept_idx[ib]
                            if h_m[oi_b] != mb:
                                continue
                            sb = h_s[oi_b]
                            eb = h_e[oi_b]
                            if eb <= sa or ea <= sb:
                                sep = abs(sb - sa)
                                if sep < msep:
                                    pair_sum += bon * math.sqrt(pwa * k_pw[ib])

            unsat_utr = site_sum + pair_sum

    # 2. Evaluate boundary + 3'UTR DRACH m6A sites (positions h >= max(0, utr3_start - (drach_max_len - 1)))
    w_utr_drach = 0.0
    if eval_m6a and drach_starts > 0:
        max_dlen = 0
        for d_i in range(drach_starts):
            if drach_lens[d_i] > max_dlen:
                max_dlen = drach_lens[d_i]
        scan_lo = utr3_start - (max_dlen - 1)
        if scan_lo < 0:
            scan_lo = 0
        n_junc = len(junctions_arr)

        for tx_p in range(scan_lo, tx_len):
            b0 = work_tx[tx_p]
            if b0 >= 4:
                continue
            bit0 = 1 << b0
            matched_drach = False
            for d_i in range(drach_starts):
                if (drach_masks[d_i, 0] & bit0) == 0:
                    continue
                dlen = drach_lens[d_i]
                if tx_p + dlen > tx_len:
                    continue
                # Only count hits that overlap [utr3_start, tx_len) here; purely CDS hits (tx_p + dlen <= utr3_start) are in cds_w_fixed
                if tx_p + dlen <= utr3_start:
                    continue
                ok = True
                for k in range(1, dlen):
                    bk = work_tx[tx_p + k]
                    if bk >= 4 or (drach_masks[d_i, k] & (1 << bk)) == 0:
                        ok = False
                        break
                if ok:
                    matched_drach = True
                    break

            if not matched_drach:
                continue

            a_pos = tx_p + 2
            if a_pos < cds_start:
                continue

            # Check EJC splice-junction exclusion
            occluded = False
            for j_i in range(n_junc):
                if abs(a_pos - junctions_arr[j_i]) < ejc_excl:
                    occluded = True
                    break
            if occluded:
                continue

            if sc_enabled:
                d_stop = float(abs(a_pos - utr3_start))
                w_utr_drach += 1.0 + (sc_max_mult - 1.0) * math.exp(-d_stop / sc_decay)
            else:
                w_utr_drach += 1.0

    return unsat_utr, w_utr_drach


@njit(cache=True)
def _m6a_contrib_from_weighted_sites(
    w_total: float,
    eff_len_kb: float,
    eval_m6a: bool,
    sat_enabled: bool,
    sat_mode_code: int,  # 0=count_blend, 1=density_cap
    half_sat: float,
    blend_w: float,
    dens_mean: float,
    dens_sd: float,
    sat_cnt_mean: float,
    sat_cnt_sd: float,
    std_comps: bool,
    m6a_sig_mean: float,
    m6a_sig_sd: float,
    m6a_sd_w: float,
    legacy_drach_scale: float,
) -> float:
    if not eval_m6a:
        return 0.0
    dens = w_total / eff_len_kb
    if not sat_enabled:
        sig = dens
    elif sat_mode_code == 1:
        sig = -half_sat * math.expm1(-dens / half_sat)
    else:
        z_d = (dens - dens_mean) / dens_sd if dens_sd > 1e-12 else 0.0
        sc = -math.expm1(-w_total / half_sat)
        z_c = (sc - sat_cnt_mean) / sat_cnt_sd if sat_cnt_sd > 1e-12 else 0.0
        sig = (1.0 - blend_w) * z_d + blend_w * z_c

    if std_comps:
        return m6a_sd_w * ((sig - m6a_sig_mean) / m6a_sig_sd) if m6a_sig_sd > 1e-12 else 0.0
    return legacy_drach_scale * sig


@njit(parallel=True, cache=True)
def _batch_utr3_shuffles_numba(
    # Packed reference transcripts
    tx_flat: np.ndarray,
    tx_offsets: np.ndarray,
    cds_starts: np.ndarray,
    utr3_starts: np.ndarray,
    junc_flat: np.ndarray,
    junc_offsets: np.ndarray,
    cds_w_fixed: np.ndarray,
    eff_len_kb_arr: np.ndarray,
    ref_m6a_contrib: np.ndarray,
    ref_sat_utr: np.ndarray,
    ref_noiseless_y: np.ndarray,
    # Motif & DRACH tables
    n_motifs: int,
    motif_effects: np.ndarray,
    motif_family_ids: np.ndarray,
    motif_priorities: np.ndarray,
    motif_gate_codes: np.ndarray,
    motif_gammas: np.ndarray,
    branch_starts: np.ndarray,
    branch_lens: np.ndarray,
    branch_masks: np.ndarray,
    struct_mode_code: int,
    stem_min_bp: int,
    need_unpaired_prof: bool,
    pos_enabled: bool,
    pos_stop_landmark: bool,
    pos_floor: float,
    pos_decay: float,
    coop_ma: np.ndarray,
    coop_mb: np.ndarray,
    coop_max_sep: np.ndarray,
    coop_bonus: np.ndarray,
    sat_cap_val: float,
    # Frozen m6A & output scaling constants
    eval_m6a: bool,
    drach_starts: int,
    drach_lens: np.ndarray,
    drach_masks: np.ndarray,
    ejc_excl: int,
    sc_enabled: bool,
    sc_decay: float,
    sc_max_mult: float,
    sat_enabled: bool,
    sat_mode_code: int,
    half_sat: float,
    blend_w: float,
    dens_mean: float,
    dens_sd: float,
    sat_cnt_mean: float,
    sat_cnt_sd: float,
    std_comps: bool,
    m6a_sig_mean: float,
    m6a_sig_sd: float,
    m6a_sd_w: float,
    legacy_drach_scale: float,
    zscore_sd: float,
    base_kdeg: float,
    nat_sd: float,
    min_kdeg: float,
    max_kdeg: float,
    # Monte Carlo parameters
    n_shuffles: int,
    base_seed: np.uint64,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    n_tx = len(cds_starts)
    shuf_mean_y = np.zeros(n_tx, dtype=np.float64)
    delta_mean = np.zeros(n_tx, dtype=np.float64)
    delta_sd = np.zeros(n_tx, dtype=np.float64)
    delta_min = np.zeros(n_tx, dtype=np.float64)
    delta_q05 = np.zeros(n_tx, dtype=np.float64)
    delta_q95 = np.zeros(n_tx, dtype=np.float64)
    delta_max = np.zeros(n_tx, dtype=np.float64)
    delta_utr_mean = np.zeros(n_tx, dtype=np.float64)
    delta_m6a_mean = np.zeros(n_tx, dtype=np.float64)
    delta_lnk_mean = np.zeros(n_tx, dtype=np.float64)

    ln_min_k = math.log(min_kdeg)
    ln_max_k = math.log(max_kdeg)

    for idx in prange(n_tx):
        t_lo = tx_offsets[idx]
        t_hi = tx_offsets[idx + 1]
        tx_len = t_hi - t_lo
        u_start = utr3_starts[idx]
        u_len = tx_len - u_start
        y_ref = ref_noiseless_y[idx]

        if u_len <= 1 or n_shuffles <= 0:
            shuf_mean_y[idx] = y_ref
            continue

        orig_tx = tx_flat[t_lo:t_hi]
        work_tx = orig_tx.copy()
        j_arr = junc_flat[junc_offsets[idx] : junc_offsets[idx + 1]]

        ref_lnk = math.log(base_kdeg) + y_ref * nat_sd
        if ref_lnk < ln_min_k:
            ref_lnk = ln_min_k
        elif ref_lnk > ln_max_k:
            ref_lnk = ln_max_k

        deltas = np.empty(n_shuffles, dtype=np.float64)
        sum_utr_d = 0.0
        sum_m6a_d = 0.0
        sum_lnk_d = 0.0
        state = _splitmix64(base_seed ^ (np.uint64(idx + 1) * np.uint64(0x9E3779B97F4A7C15)))

        for s_i in range(n_shuffles):
            for k in range(u_len):
                work_tx[u_start + k] = orig_tx[u_start + k]
            # Fisher-Yates mononucleotide permutation of 3'UTR
            for k in range(u_len - 1, 0, -1):
                state = _splitmix64(state)
                j = int(state % np.uint64(k + 1))
                tmp = work_tx[u_start + k]
                work_tx[u_start + k] = work_tx[u_start + j]
                work_tx[u_start + j] = tmp

            unsat_u, w_utr_d = _eval_utr3_and_m6a_numba(
                work_tx,
                cds_starts[idx],
                u_start,
                j_arr,
                n_motifs,
                motif_effects,
                motif_family_ids,
                motif_priorities,
                motif_gate_codes,
                motif_gammas,
                branch_starts,
                branch_lens,
                branch_masks,
                struct_mode_code,
                stem_min_bp,
                need_unpaired_prof,
                pos_enabled,
                pos_stop_landmark,
                pos_floor,
                pos_decay,
                coop_ma,
                coop_mb,
                coop_max_sep,
                coop_bonus,
                eval_m6a,
                drach_starts,
                drach_lens,
                drach_masks,
                ejc_excl,
                sc_enabled,
                sc_decay,
                sc_max_mult,
            )
            sat_u = _saturate_scalar(unsat_u, sat_cap_val)
            d_utr = (sat_u - ref_sat_utr[idx]) / zscore_sd

            if eval_m6a:
                m6a_mut = _m6a_contrib_from_weighted_sites(
                    cds_w_fixed[idx] + w_utr_d,
                    eff_len_kb_arr[idx],
                    eval_m6a,
                    sat_enabled,
                    sat_mode_code,
                    half_sat,
                    blend_w,
                    dens_mean,
                    dens_sd,
                    sat_cnt_mean,
                    sat_cnt_sd,
                    std_comps,
                    m6a_sig_mean,
                    m6a_sig_sd,
                    m6a_sd_w,
                    legacy_drach_scale,
                )
                d_m6a = (m6a_mut - ref_m6a_contrib[idx]) / zscore_sd
            else:
                d_m6a = 0.0

            d_tot = d_utr + d_m6a
            deltas[s_i] = d_tot
            sum_utr_d += d_utr
            sum_m6a_d += d_m6a

            mut_lnk = math.log(base_kdeg) + (y_ref + d_tot) * nat_sd
            if mut_lnk < ln_min_k:
                mut_lnk = ln_min_k
            elif mut_lnk > ln_max_k:
                mut_lnk = ln_max_k
            sum_lnk_d += mut_lnk - ref_lnk

        # Summary statistics across shuffles
        deltas_sorted = np.sort(deltas)
        m_val = float(np.mean(deltas))
        shuf_mean_y[idx] = y_ref + m_val
        delta_mean[idx] = m_val
        delta_sd[idx] = float(np.std(deltas))
        delta_min[idx] = float(deltas_sorted[0])
        delta_max[idx] = float(deltas_sorted[n_shuffles - 1])
        q05_pos = 0.05 * float(n_shuffles - 1)
        q95_pos = 0.95 * float(n_shuffles - 1)
        lo05 = int(math.floor(q05_pos))
        hi05 = min(lo05 + 1, n_shuffles - 1)
        f05 = q05_pos - float(lo05)
        delta_q05[idx] = float(deltas_sorted[lo05] * (1.0 - f05) + deltas_sorted[hi05] * f05)
        lo95 = int(math.floor(q95_pos))
        hi95 = min(lo95 + 1, n_shuffles - 1)
        f95 = q95_pos - float(lo95)
        delta_q95[idx] = float(deltas_sorted[lo95] * (1.0 - f95) + deltas_sorted[hi95] * f95)

        inv_n = 1.0 / float(n_shuffles)
        delta_utr_mean[idx] = sum_utr_d * inv_n
        delta_m6a_mean[idx] = sum_m6a_d * inv_n
        delta_lnk_mean[idx] = sum_lnk_d * inv_n

    return (
        shuf_mean_y,
        delta_mean,
        delta_sd,
        delta_min,
        delta_q05,
        delta_q95,
        delta_max,
        delta_utr_mean,
        delta_m6a_mean,
        delta_lnk_mean,
    )


@njit(parallel=True, cache=True)
def _batch_motif_scrambles_numba(
    site_tx_idx: np.ndarray,
    site_tx_start: np.ndarray,
    site_tx_end: np.ndarray,
    # Packed reference transcripts
    tx_flat: np.ndarray,
    tx_offsets: np.ndarray,
    cds_starts: np.ndarray,
    utr3_starts: np.ndarray,
    junc_flat: np.ndarray,
    junc_offsets: np.ndarray,
    cds_w_fixed: np.ndarray,
    eff_len_kb_arr: np.ndarray,
    ref_m6a_contrib: np.ndarray,
    ref_sat_utr: np.ndarray,
    ref_noiseless_y: np.ndarray,
    # Motif & DRACH tables
    n_motifs: int,
    motif_effects: np.ndarray,
    motif_family_ids: np.ndarray,
    motif_priorities: np.ndarray,
    motif_gate_codes: np.ndarray,
    motif_gammas: np.ndarray,
    branch_starts: np.ndarray,
    branch_lens: np.ndarray,
    branch_masks: np.ndarray,
    struct_mode_code: int,
    stem_min_bp: int,
    need_unpaired_prof: bool,
    pos_enabled: bool,
    pos_stop_landmark: bool,
    pos_floor: float,
    pos_decay: float,
    coop_ma: np.ndarray,
    coop_mb: np.ndarray,
    coop_max_sep: np.ndarray,
    coop_bonus: np.ndarray,
    sat_cap_val: float,
    # Frozen m6A & output scaling constants
    eval_m6a: bool,
    drach_starts: int,
    drach_lens: np.ndarray,
    drach_masks: np.ndarray,
    ejc_excl: int,
    sc_enabled: bool,
    sc_decay: float,
    sc_max_mult: float,
    sat_enabled: bool,
    sat_mode_code: int,
    half_sat: float,
    blend_w: float,
    dens_mean: float,
    dens_sd: float,
    sat_cnt_mean: float,
    sat_cnt_sd: float,
    std_comps: bool,
    m6a_sig_mean: float,
    m6a_sig_sd: float,
    m6a_sd_w: float,
    legacy_drach_scale: float,
    zscore_sd: float,
    base_kdeg: float,
    nat_sd: float,
    min_kdeg: float,
    max_kdeg: float,
    n_scrambles: int,
    base_seed: np.uint64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_sites = len(site_tx_idx)
    scram_mean_y = np.zeros(n_sites, dtype=np.float64)
    scram_delta_mean = np.zeros(n_sites, dtype=np.float64)
    scram_delta_sd = np.zeros(n_sites, dtype=np.float64)
    scram_delta_lnk = np.zeros(n_sites, dtype=np.float64)

    ln_min_k = math.log(min_kdeg)
    ln_max_k = math.log(max_kdeg)

    for s_row in prange(n_sites):
        idx = site_tx_idx[s_row]
        y_ref = ref_noiseless_y[idx]
        if n_scrambles <= 0:
            scram_mean_y[s_row] = y_ref
            continue

        t_lo = tx_offsets[idx]
        t_hi = tx_offsets[idx + 1]
        orig_tx = tx_flat[t_lo:t_hi]
        work_tx = orig_tx.copy()
        j_arr = junc_flat[junc_offsets[idx] : junc_offsets[idx + 1]]
        u_start = utr3_starts[idx]
        m_lo = site_tx_start[s_row]
        m_hi = site_tx_end[s_row]

        ref_lnk = math.log(base_kdeg) + y_ref * nat_sd
        if ref_lnk < ln_min_k:
            ref_lnk = ln_min_k
        elif ref_lnk > ln_max_k:
            ref_lnk = ln_max_k

        deltas = np.empty(n_scrambles, dtype=np.float64)
        sum_lnk_d = 0.0
        state = _splitmix64(base_seed ^ (np.uint64(s_row + 1) * np.uint64(0x94D049BB133111EB)))

        for k_scr in range(n_scrambles):
            # Mutate every base in [m_lo, m_hi) to one of the 3 different canonical bases (random_different)
            for p in range(m_lo, m_hi):
                ob = orig_tx[p]
                state = _splitmix64(state)
                if ob < 4:
                    work_tx[p] = np.uint8((int(ob) + 1 + int(state % np.uint64(3))) & 3)
                else:
                    work_tx[p] = np.uint8(int(state & np.uint64(3)))

            unsat_u, w_utr_d = _eval_utr3_and_m6a_numba(
                work_tx,
                cds_starts[idx],
                u_start,
                j_arr,
                n_motifs,
                motif_effects,
                motif_family_ids,
                motif_priorities,
                motif_gate_codes,
                motif_gammas,
                branch_starts,
                branch_lens,
                branch_masks,
                struct_mode_code,
                stem_min_bp,
                need_unpaired_prof,
                pos_enabled,
                pos_stop_landmark,
                pos_floor,
                pos_decay,
                coop_ma,
                coop_mb,
                coop_max_sep,
                coop_bonus,
                eval_m6a,
                drach_starts,
                drach_lens,
                drach_masks,
                ejc_excl,
                sc_enabled,
                sc_decay,
                sc_max_mult,
            )
            # Restore mutated span in work_tx
            for p in range(m_lo, m_hi):
                work_tx[p] = orig_tx[p]

            sat_u = _saturate_scalar(unsat_u, sat_cap_val)
            d_utr = (sat_u - ref_sat_utr[idx]) / zscore_sd
            if eval_m6a:
                m6a_mut = _m6a_contrib_from_weighted_sites(
                    cds_w_fixed[idx] + w_utr_d,
                    eff_len_kb_arr[idx],
                    eval_m6a,
                    sat_enabled,
                    sat_mode_code,
                    half_sat,
                    blend_w,
                    dens_mean,
                    dens_sd,
                    sat_cnt_mean,
                    sat_cnt_sd,
                    std_comps,
                    m6a_sig_mean,
                    m6a_sig_sd,
                    m6a_sd_w,
                    legacy_drach_scale,
                )
                d_m6a = (m6a_mut - ref_m6a_contrib[idx]) / zscore_sd
            else:
                d_m6a = 0.0

            d_tot = d_utr + d_m6a
            deltas[k_scr] = d_tot

            mut_lnk = math.log(base_kdeg) + (y_ref + d_tot) * nat_sd
            if mut_lnk < ln_min_k:
                mut_lnk = ln_min_k
            elif mut_lnk > ln_max_k:
                mut_lnk = ln_max_k
            sum_lnk_d += mut_lnk - ref_lnk

        m_val = float(np.mean(deltas))
        scram_mean_y[s_row] = y_ref + m_val
        scram_delta_mean[s_row] = m_val
        scram_delta_sd[s_row] = float(np.std(deltas))
        scram_delta_lnk[s_row] = sum_lnk_d / float(n_scrambles)

    return scram_mean_y, scram_delta_mean, scram_delta_sd, scram_delta_lnk


def _python_eval_utr3_and_m6a(
    tid: str,
    rna_seq: str,
    cds_start: int,
    utr3_start: int,
    junctions_tx: list[int],
    utr3_defs: dict[str, dict[str, Any]],
    multiplier: float,
    structure_provider: StructureProvider,
    pos_enabled: bool,
    pos_landmark: str,
    pos_floor: float,
    pos_decay: float,
    coop_rules: list[dict[str, Any]],
    eval_m6a: bool,
    drach_re: re.Pattern[str] | None,
    ejc_excl: int,
    sc_enabled: bool,
    sc_decay: float,
    sc_max_mult: float,
) -> tuple[float, float]:
    """Fallback Python evaluator for variable-width regexes or ViennaRNA rnaplfold."""
    tx_enc = encode_rna(rna_seq)
    utr3_seq = rna_seq[utr3_start:]
    sites = scan_motifs_in_sequence(
        tid=tid,
        rna_seq=utr3_seq,
        motif_defs=utr3_defs,
        structure_provider=structure_provider,
        seq_offset_in_tx=utr3_start,
        full_tx_encoded=tx_enc,
    )
    site_sum = 0.0
    for s in sites:
        mname = s["motif"]
        dist = s["start"] if pos_landmark == "stop_codon" else s["distance_to_region_3end"]
        pw = float(position_weight(dist, pos_floor, pos_decay)) if pos_enabled else 1.0
        s["position_weight"] = pw
        site_sum += float(utr3_defs[mname].get("effect", 0.0)) * multiplier * s["structure_multiplier"] * pw

    pair_sum = 0.0
    for rule in coop_rules:
        ma = str(rule.get("motif_a", ""))
        mb = str(rule.get("motif_b", ""))
        max_sep = int(rule.get("max_separation_nt", 200))
        bon = float(rule.get("bonus", 0.0)) * multiplier
        sa_list = [s for s in sites if s["motif"] == ma]
        sb_list = [s for s in sites if s["motif"] == mb]
        if ma == mb:
            for i_a, sa in enumerate(sa_list):
                for sb in sa_list[i_a + 1 :]:
                    sep = sb["start"] - sa["start"]
                    if sep >= max_sep:
                        break
                    if sb["start"] < sa["end"]:
                        continue
                    pair_sum += bon * math.sqrt(sa["position_weight"] * sb["position_weight"])
        else:
            for sa in sa_list:
                for sb in sb_list:
                    if sb["end"] <= sa["start"] or sa["end"] <= sb["start"]:
                        if abs(sb["start"] - sa["start"]) < max_sep:
                            pair_sum += bon * math.sqrt(sa["position_weight"] * sb["position_weight"])

    w_utr_drach = 0.0
    if eval_m6a and drach_re is not None:
        for hit in drach_re.finditer(rna_seq, max(0, utr3_start - 16)):
            m_str = hit.group(1)
            if hit.start() + len(m_str) <= utr3_start:
                continue
            a_pos = hit.start() + 2
            if a_pos < cds_start:
                continue
            if min_distance_to_junctions(a_pos, junctions_tx) < ejc_excl:
                continue
            if sc_enabled:
                w_utr_drach += 1.0 + (sc_max_mult - 1.0) * math.exp(-abs(a_pos - utr3_start) / sc_decay)
            else:
                w_utr_drach += 1.0

    return site_sum + pair_sum, w_utr_drach


def compute_stability_counterfactuals(
    bundle: TranscriptomeBundle,
    config: dict[str, Any],
    comp_df: pd.DataFrame,
    site_df: pd.DataFrame | None,
    pair_df: pd.DataFrame | None,
    structure_provider: StructureProvider,
    out_dir: Path,
    override_n_shuffles: int | None = None,
    override_n_scrambles: int | None = None,
) -> dict[str, Any]:
    """Compute exact `mutant - reference` motif ablation & 3'UTR shuffle expectations.

    Writes:
      - ground_truth/motif_sites.csv.gz (augmented with analytic_ko_* and scramble_delta_*)
      - ground_truth/utr3_shuffle_effects.csv.gz
    """
    reg = config.get("regulatory_config") or {}
    cf_cfg = reg.get("counterfactuals") or {}
    seed = int(config.get("seed", 42)) + int(cf_cfg.get("seed_offset", 1000))

    ab_cfg = cf_cfg.get("motif_ablation") or {}
    do_motif = bool(ab_cfg.get("enabled", True))
    n_scrambles = (
        int(override_n_scrambles)
        if override_n_scrambles is not None
        else int(ab_cfg.get("n_scrambles", 20))
    )

    sh_cfg = cf_cfg.get("utr3_shuffle") or {}
    do_shuffle = bool(sh_cfg.get("enabled", True))
    n_shuffles = (
        int(override_n_shuffles)
        if override_n_shuffles is not None
        else int(sh_cfg.get("n_shuffles", 100))
    )

    gt_dir = out_dir / "ground_truth"
    gt_dir.mkdir(parents=True, exist_ok=True)

    tids = comp_df["transcript_id"].tolist()
    n_tx = len(tids)
    if n_tx == 0:
        return {"motif_ablation_computed": False, "utr3_shuffle_computed": False}

    tid_to_idx = {tid: i for i, tid in enumerate(tids)}

    # Frozen population scaling constants from comp_df
    zscore_mean = float(comp_df["zscore_mean"].iloc[0]) if "zscore_mean" in comp_df else 0.0
    zscore_sd = float(comp_df["zscore_sd"].iloc[0]) if "zscore_sd" in comp_df else 1.0
    if zscore_sd <= 0.0:
        zscore_sd = 1.0
    utr_center = float(comp_df["utr_center"].iloc[0]) if "utr_center" in comp_df else 0.0

    sat_cap = reg.get("saturation_cap")
    sat_cap_val = float(sat_cap) if (sat_cap is not None and float(sat_cap) > 0.0) else -1.0

    phys_cfg = reg.get("physical_rate_mapping") or {}
    med_hl = float(phys_cfg.get("median_half_life_hr", 3.5))
    nat_sd = float(phys_cfg.get("log_kdeg_sd_natural", 0.55))
    min_kdeg = float(phys_cfg.get("min_kdeg", 0.015))
    max_kdeg = float(phys_cfg.get("max_kdeg", 4.00))
    base_kdeg = math.log(2.0) / med_hl
    ln_min_k = math.log(min_kdeg)
    ln_max_k = math.log(max_kdeg)

    ref_baseline = comp_df["baseline"].to_numpy(dtype=np.float64)
    ref_unsat_utr = (
        comp_df["unsat_utr_effect"].to_numpy(dtype=np.float64)
        if "unsat_utr_effect" in comp_df
        else comp_df["raw_utr_effect"].to_numpy(dtype=np.float64)
    )
    ref_sat_utr = (
        comp_df["utr_effect"].to_numpy(dtype=np.float64)
        if "utr_effect" in comp_df
        else saturate(ref_unsat_utr, sat_cap_val if sat_cap_val > 0 else None)
    )
    ref_lcorr = (
        comp_df["length_correction"].to_numpy(dtype=np.float64)
        if "length_correction" in comp_df
        else np.zeros(n_tx, dtype=np.float64)
    )
    ref_m6a_contrib = (
        comp_df["m6a_or_junction_contribution"].to_numpy(dtype=np.float64)
        if "m6a_or_junction_contribution" in comp_df
        else np.zeros(n_tx, dtype=np.float64)
    )
    ref_noiseless_y = (
        ref_baseline + ref_sat_utr - ref_lcorr - utr_center - zscore_mean
    ) / zscore_sd

    # Extract mechanistic m6A frozen population statistics if baseline.mode == 'mechanistic_m6a_codon'
    base_cfg = reg.get("baseline") or {}
    bmode = str(base_cfg.get("mode", "mechanistic_m6a_codon"))
    mech_cfg = base_cfg.get("mechanistic_params") or {}
    eval_m6a = bmode == "mechanistic_m6a_codon"

    drach_pat = str(mech_cfg.get("drach_pattern", "[AGU][AG]AC[ACU]")).upper().replace("T", "U")
    ejc_excl = int(mech_cfg.get("ejc_exclusion_nt", 100))
    pseudo_kb = max(float(mech_cfg.get("density_pseudolength_kb", 0.50)), 1e-3)
    std_comps = bool(mech_cfg.get("standardize_components", True))
    m6a_sd_w = float(mech_cfg.get("m6a_sd_weight", 0.52))
    legacy_drach_scale = float(mech_cfg.get("drach_per_site_effect", 0.04))

    sc_cfg = mech_cfg.get("stop_codon_preference") or {}
    sc_enabled = bool(sc_cfg.get("enabled", False)) if isinstance(sc_cfg, dict) else False
    sc_decay = float(sc_cfg.get("decay_length_nt", 400.0)) if isinstance(sc_cfg, dict) else 400.0
    sc_max_mult = float(sc_cfg.get("max_multiplier", 2.5)) if isinstance(sc_cfg, dict) else 2.5

    sat_cfg = mech_cfg.get("m6a_saturation") or {}
    sat_enabled = bool(sat_cfg.get("enabled", False)) if isinstance(sat_cfg, dict) else False
    sat_mode = str(sat_cfg.get("mode", "count_blend")).lower() if isinstance(sat_cfg, dict) else "count_blend"
    sat_mode_code = 1 if sat_mode == "density_cap" else 0
    half_sat = float(sat_cfg.get("half_sat", 25.0)) if isinstance(sat_cfg, dict) else 25.0
    blend_w = float(sat_cfg.get("blend_weight", 0.30)) if isinstance(sat_cfg, dict) else 0.30

    eff_len_kb_arr = np.empty(n_tx, dtype=np.float64)
    for i, tid in enumerate(tids):
        rec = bundle.transcripts[tid]
        eff_len_kb_arr[i] = ((rec.cds_length + rec.utr3_length) / 1000.0) + pseudo_kb

    dens_mean = dens_sd = sat_cnt_mean = sat_cnt_sd = m6a_sig_mean = m6a_sig_sd = 0.0
    cds_w_fixed = np.zeros(n_tx, dtype=np.float64)

    drach_re = re.compile(f"(?=({drach_pat}))") if eval_m6a else None
    if eval_m6a:
        w_tot_ref = (
            comp_df["weighted_active_drach"].to_numpy(dtype=np.float64)
            if "weighted_active_drach" in comp_df
            else np.zeros(n_tx, dtype=np.float64)
        )
        dens_ref = w_tot_ref / eff_len_kb_arr
        dens_mean = float(dens_ref.mean())
        dens_sd = float(dens_ref.std(ddof=0))
        sat_cnt_ref = -np.expm1(-w_tot_ref / half_sat)
        sat_cnt_mean = float(sat_cnt_ref.mean())
        sat_cnt_sd = float(sat_cnt_ref.std(ddof=0))

        if not sat_enabled:
            m6a_sig_ref = dens_ref
        elif sat_mode_code == 1:
            m6a_sig_ref = -half_sat * np.expm1(-dens_ref / half_sat)
        else:
            zd = (dens_ref - dens_mean) / dens_sd if dens_sd > 1e-12 else np.zeros_like(dens_ref)
            zc = (sat_cnt_ref - sat_cnt_mean) / sat_cnt_sd if sat_cnt_sd > 1e-12 else np.zeros_like(sat_cnt_ref)
            m6a_sig_ref = (1.0 - blend_w) * zd + blend_w * zc

        m6a_sig_mean = float(m6a_sig_ref.mean())
        m6a_sig_sd = float(m6a_sig_ref.std(ddof=0))

        # Precompute fixed CDS-only DRACH weights (hits completely upstream of utr3_start)
        assert drach_re is not None
        for i, tid in enumerate(tids):
            rec = bundle.transcripts[tid]
            w_c = 0.0
            for hit in drach_re.finditer(rec.rna_sequence, 0, rec.utr3_start):
                m_str = hit.group(1)
                if hit.start() + len(m_str) > rec.utr3_start:
                    continue
                a_pos = hit.start() + 2
                if rec.is_coding and a_pos < rec.cds_start:
                    continue
                if min_distance_to_junctions(a_pos, rec.junctions_tx) < ejc_excl:
                    continue
                if sc_enabled:
                    w_c += 1.0 + (sc_max_mult - 1.0) * math.exp(-abs(a_pos - rec.utr3_start) / sc_decay)
                else:
                    w_c += 1.0
            cds_w_fixed[i] = w_c

    # Compile 3'UTR motif definitions and DRACH pattern for Numba kernel if eligible
    motifs_block = reg.get("motifs") or {}
    multiplier = float(motifs_block.get("global_multiplier", 1.0))
    motif_defs = motifs_block.get("definitions") or {}
    utr3_defs = {
        k: v for k, v in motif_defs.items() if str(v.get("region", "utr3")) == "utr3"
    }
    pos_cfg = reg.get("position_rule") or {}
    pos_enabled = bool(pos_cfg.get("enabled", True))
    pos_landmark = str(pos_cfg.get("landmark", "utr3_3prime"))
    pos_stop_landmark = pos_landmark == "stop_codon"
    pos_floor = float(pos_cfg.get("floor", 0.10))
    pos_decay = float(pos_cfg.get("decay_length_nt", 500.0))
    coop_rules: list[dict[str, Any]] = reg.get("cooperativity") or []

    can_use_numba = _HAS_NUMBA and (structure_provider.mode != "rnaplfold")
    motif_names = list(utr3_defs.keys())
    motif_name_to_id = {m: idx for idx, m in enumerate(motif_names)}
    family_map: dict[str, int] = {}

    m_effects: list[float] = []
    m_fams: list[int] = []
    m_prios: list[int] = []
    m_gates: list[int] = []
    m_gammas: list[float] = []
    b_starts: list[int] = [0]
    all_branches: list[list[int]] = []
    need_unpaired = False

    gate_lookup = {"none": 0, "stem_loop": 1, "unpaired": 2, "paired": 3}
    for mname in motif_names:
        mcfg = utr3_defs[mname]
        pat = str(mcfg.get("pattern") or "")
        if not pat:
            b_starts.append(len(all_branches))
            m_effects.append(0.0)
            m_fams.append(-1)
            m_prios.append(1)
            m_gates.append(0)
            m_gammas.append(1.0)
            continue
        compiled = _try_compile_pattern_branches(pat)
        if compiled is None:
            can_use_numba = False
            break
        all_branches.extend(compiled)
        b_starts.append(len(all_branches))
        m_effects.append(float(mcfg.get("effect", 0.0)) * multiplier)
        fam = mcfg.get("family")
        if fam:
            f_str = str(fam)
            if f_str not in family_map:
                family_map[f_str] = len(family_map)
            m_fams.append(family_map[f_str])
        else:
            m_fams.append(-1)
        m_prios.append(int(mcfg.get("priority", 1)))
        g_str = str(mcfg.get("structure_gate") or "none").lower()
        g_code = gate_lookup.get(g_str, 0)
        if g_code in (2, 3):
            need_unpaired = True
        m_gates.append(g_code)
        m_gammas.append(float(mcfg.get("structure_gamma", 1.0)))

    drach_branches: list[list[int]] = []
    if eval_m6a and can_use_numba:
        d_comp = _try_compile_pattern_branches(drach_pat)
        if d_comp is None:
            can_use_numba = False
        else:
            drach_branches = d_comp

    # Pack sequences & junctions once when Numba path is active
    if can_use_numba:
        max_blen = max([len(b) for b in all_branches] + [1])
        branch_masks = np.zeros((max(len(all_branches), 1), max_blen), dtype=np.uint8)
        branch_lens = np.zeros(max(len(all_branches), 1), dtype=np.int32)
        for bi, br in enumerate(all_branches):
            branch_lens[bi] = len(br)
            branch_masks[bi, : len(br)] = br

        max_dlen = max([len(b) for b in drach_branches] + [1])
        drach_masks = np.zeros((max(len(drach_branches), 1), max_dlen), dtype=np.uint8)
        drach_lens = np.zeros(max(len(drach_branches), 1), dtype=np.int32)
        for di, br in enumerate(drach_branches):
            drach_lens[di] = len(br)
            drach_masks[di, : len(br)] = br

        c_ma = np.array([motif_name_to_id.get(str(r.get("motif_a", "")), -1) for r in coop_rules], dtype=np.int32)
        c_mb = np.array([motif_name_to_id.get(str(r.get("motif_b", "")), -1) for r in coop_rules], dtype=np.int32)
        c_sep = np.array([int(r.get("max_separation_nt", 200)) for r in coop_rules], dtype=np.int32)
        c_bon = np.array([float(r.get("bonus", 0.0)) * multiplier for r in coop_rules], dtype=np.float64)

        enc_seqs = [encode_rna(bundle.transcripts[t].rna_sequence) for t in tids]
        tx_offsets = np.zeros(n_tx + 1, dtype=np.int64)
        for i, arr in enumerate(enc_seqs):
            tx_offsets[i + 1] = tx_offsets[i] + len(arr)
        tx_flat = np.concatenate(enc_seqs) if enc_seqs else np.empty(0, dtype=np.uint8)

        cds_starts = np.array([bundle.transcripts[t].cds_start for t in tids], dtype=np.int32)
        utr3_starts = np.array([bundle.transcripts[t].utr3_start for t in tids], dtype=np.int32)

        junc_lists = [np.array(bundle.transcripts[t].junctions_tx, dtype=np.int32) for t in tids]
        junc_offsets = np.zeros(n_tx + 1, dtype=np.int64)
        for i, ja in enumerate(junc_lists):
            junc_offsets[i + 1] = junc_offsets[i] + len(ja)
        junc_flat = np.concatenate(junc_lists) if any(len(j) > 0 for j in junc_lists) else np.empty(0, dtype=np.int32)

        struct_mode_code = 0 if structure_provider.mode == "none" else 1
        stem_min_bp = int(structure_provider.stem_min_bp)

        motif_effects_arr = np.array(m_effects, dtype=np.float64)
        motif_fams_arr = np.array(m_fams, dtype=np.int32)
        motif_prios_arr = np.array(m_prios, dtype=np.int32)
        motif_gates_arr = np.array(m_gates, dtype=np.int32)
        motif_gammas_arr = np.array(m_gammas, dtype=np.float64)
        b_starts_arr = np.array(b_starts, dtype=np.int32)

    # ------------------------------------------------------------------
    # PART 1: Per-motif counterfactual ablation scores (mutant - ref)
    # ------------------------------------------------------------------
    augmented_sites: pd.DataFrame | None = site_df.copy() if site_df is not None else None
    if do_motif and augmented_sites is not None and not augmented_sites.empty:
        n_sites = len(augmented_sites)
        # Map cooperativity pair bonuses lost when knocking out a specific (tid, motif, start)
        pair_loss_by_site: dict[tuple[str, str, int], float] = {}
        if pair_df is not None and not pair_df.empty:
            for _, prow in pair_df.iterrows():
                p_tid = str(prow["transcript_id"])
                p_ma = str(prow["motif_a"])
                p_mb = str(prow["motif_b"])
                s1 = int(prow["first_start"])
                s2 = int(prow["second_start"])
                bval = float(prow["pair_bonus"])
                k1 = (p_tid, p_ma, s1)
                pair_loss_by_site[k1] = pair_loss_by_site.get(k1, 0.0) + bval
                k2 = (p_tid, p_mb, s2)
                if k2 != k1:
                    pair_loss_by_site[k2] = pair_loss_by_site.get(k2, 0.0) + bval
                    if p_ma != p_mb:
                        # When motif_a != motif_b, first_start is min(sa, sb); credit the matching motif at s1/s2
                        k1_alt = (p_tid, p_mb, s1)
                        k2_alt = (p_tid, p_ma, s2)
                        pair_loss_by_site[k1_alt] = pair_loss_by_site.get(k1_alt, 0.0) + bval
                        pair_loss_by_site[k2_alt] = pair_loss_by_site.get(k2_alt, 0.0) + bval

        site_tx_idx = np.array([tid_to_idx[str(t)] for t in augmented_sites["transcript_id"]], dtype=np.int32)
        site_ref_y = ref_noiseless_y[site_tx_idx]
        site_app_eff = augmented_sites["applied_effect"].to_numpy(dtype=np.float64)
        site_pair_loss = np.array(
            [
                pair_loss_by_site.get((str(t), str(m), int(s)), 0.0)
                for t, m, s in zip(
                    augmented_sites["transcript_id"],
                    augmented_sites["motif"],
                    augmented_sites["start"],
                )
            ],
            dtype=np.float64,
        )
        ko_unsat = ref_unsat_utr[site_tx_idx] - site_app_eff - site_pair_loss
        ko_sat = saturate(ko_unsat, sat_cap_val if sat_cap_val > 0 else None)
        ko_delta_y = (ko_sat - ref_sat_utr[site_tx_idx]) / zscore_sd
        ko_y = site_ref_y + ko_delta_y

        ref_lnk_sites = np.clip(math.log(base_kdeg) + site_ref_y * nat_sd, ln_min_k, ln_max_k)
        ko_lnk_sites = np.clip(math.log(base_kdeg) + ko_y * nat_sd, ln_min_k, ln_max_k)
        ko_delta_lnk = ko_lnk_sites - ref_lnk_sites

        augmented_sites["ref_noiseless_log_kdeg"] = site_ref_y
        augmented_sites["analytic_ko_log_kdeg"] = ko_y
        augmented_sites["analytic_ko_delta_log_kdeg"] = ko_delta_y
        augmented_sites["analytic_ko_delta_ln_kdeg_hr"] = ko_delta_lnk

        if n_scrambles > 0:
            site_tx_s = augmented_sites["tx_start"].to_numpy(dtype=np.int32)
            site_tx_e = augmented_sites["tx_end"].to_numpy(dtype=np.int32)
            if can_use_numba:
                sc_mean_y, sc_d_mean, sc_d_sd, sc_d_lnk = _batch_motif_scrambles_numba(
                    site_tx_idx,
                    site_tx_s,
                    site_tx_e,
                    tx_flat,
                    tx_offsets,
                    cds_starts,
                    utr3_starts,
                    junc_flat,
                    junc_offsets,
                    cds_w_fixed,
                    eff_len_kb_arr,
                    ref_m6a_contrib,
                    ref_sat_utr,
                    ref_noiseless_y,
                    len(motif_names),
                    motif_effects_arr,
                    motif_fams_arr,
                    motif_prios_arr,
                    motif_gates_arr,
                    motif_gammas_arr,
                    b_starts_arr,
                    branch_lens,
                    branch_masks,
                    struct_mode_code,
                    stem_min_bp,
                    need_unpaired,
                    pos_enabled,
                    pos_stop_landmark,
                    pos_floor,
                    pos_decay,
                    c_ma,
                    c_mb,
                    c_sep,
                    c_bon,
                    sat_cap_val,
                    eval_m6a,
                    len(drach_branches),
                    drach_lens,
                    drach_masks,
                    ejc_excl,
                    sc_enabled,
                    sc_decay,
                    sc_max_mult,
                    sat_enabled,
                    sat_mode_code,
                    half_sat,
                    blend_w,
                    dens_mean,
                    dens_sd,
                    sat_cnt_mean,
                    sat_cnt_sd,
                    std_comps,
                    m6a_sig_mean,
                    m6a_sig_sd,
                    m6a_sd_w,
                    legacy_drach_scale,
                    zscore_sd,
                    base_kdeg,
                    nat_sd,
                    min_kdeg,
                    max_kdeg,
                    n_scrambles,
                    np.uint64(seed + 17),
                )
            else:
                rng_py = np.random.default_rng(seed + 17)
                sc_mean_y = np.zeros(n_sites, dtype=np.float64)
                sc_d_mean = np.zeros(n_sites, dtype=np.float64)
                sc_d_sd = np.zeros(n_sites, dtype=np.float64)
                sc_d_lnk = np.zeros(n_sites, dtype=np.float64)
                alts_map = {"A": ("C", "G", "U"), "C": ("G", "U", "A"), "G": ("U", "A", "C"), "U": ("A", "C", "G")}
                for s_row in range(n_sites):
                    idx = int(site_tx_idx[s_row])
                    tid = tids[idx]
                    rec = bundle.transcripts[tid]
                    m_lo, m_hi = int(site_tx_s[s_row]), int(site_tx_e[s_row])
                    d_arr = np.empty(n_scrambles, dtype=np.float64)
                    for k_s in range(n_scrambles):
                        repl = "".join(
                            alts_map.get(ch, ("A", "C", "G"))[int(rng_py.integers(0, 3))]
                            for ch in rec.rna_sequence[m_lo:m_hi]
                        )
                        mut_rna = rec.rna_sequence[:m_lo] + repl + rec.rna_sequence[m_hi:]
                        unsat_u, w_u = _python_eval_utr3_and_m6a(
                            tid, mut_rna, rec.cds_start, rec.utr3_start, rec.junctions_tx,
                            utr3_defs, multiplier, structure_provider, pos_enabled, pos_landmark,
                            pos_floor, pos_decay, coop_rules, eval_m6a, drach_re, ejc_excl,
                            sc_enabled, sc_decay, sc_max_mult,
                        )
                        sat_u = float(saturate(np.array([unsat_u]), sat_cap_val if sat_cap_val > 0 else None)[0])
                        d_utr = (sat_u - ref_sat_utr[idx]) / zscore_sd
                        d_m6a = (
                            (
                                _m6a_contrib_from_weighted_sites(
                                    cds_w_fixed[idx] + w_u, eff_len_kb_arr[idx], eval_m6a,
                                    sat_enabled, sat_mode_code, half_sat, blend_w,
                                    dens_mean, dens_sd, sat_cnt_mean, sat_cnt_sd,
                                    std_comps, m6a_sig_mean, m6a_sig_sd, m6a_sd_w, legacy_drach_scale,
                                )
                                - ref_m6a_contrib[idx]
                            )
                            / zscore_sd
                            if eval_m6a
                            else 0.0
                        )
                        d_arr[k_s] = d_utr + d_m6a
                    sc_d_mean[s_row] = float(np.mean(d_arr))
                    sc_d_sd[s_row] = float(np.std(d_arr))
                    sc_mean_y[s_row] = site_ref_y[s_row] + sc_d_mean[s_row]
                    mut_lnks = np.clip(math.log(base_kdeg) + (site_ref_y[s_row] + d_arr) * nat_sd, ln_min_k, ln_max_k)
                    sc_d_lnk[s_row] = float(np.mean(mut_lnks - ref_lnk_sites[s_row]))

            augmented_sites["scramble_mean_log_kdeg"] = sc_mean_y
            augmented_sites["scramble_delta_log_kdeg_mean"] = sc_d_mean
            augmented_sites["scramble_delta_log_kdeg_sd"] = sc_d_sd
            augmented_sites["scramble_delta_ln_kdeg_hr_mean"] = sc_d_lnk

        write_table(augmented_sites, gt_dir / "motif_sites.csv.gz")

    # ------------------------------------------------------------------
    # PART 2: Per-transcript 3'UTR shuffle expectations (shuffled - ref)
    # ------------------------------------------------------------------
    shuffle_df: pd.DataFrame | None = None
    if do_shuffle:
        utr3_lens = np.array([bundle.transcripts[t].utr3_length for t in tids], dtype=np.int32)
        if can_use_numba:
            (
                shuf_mean_y,
                d_mean,
                d_sd,
                d_min,
                d_q05,
                d_q95,
                d_max,
                d_utr_m,
                d_m6a_m,
                d_lnk_m,
            ) = _batch_utr3_shuffles_numba(
                tx_flat,
                tx_offsets,
                cds_starts,
                utr3_starts,
                junc_flat,
                junc_offsets,
                cds_w_fixed,
                eff_len_kb_arr,
                ref_m6a_contrib,
                ref_sat_utr,
                ref_noiseless_y,
                len(motif_names),
                motif_effects_arr,
                motif_fams_arr,
                motif_prios_arr,
                motif_gates_arr,
                motif_gammas_arr,
                b_starts_arr,
                branch_lens,
                branch_masks,
                struct_mode_code,
                stem_min_bp,
                need_unpaired,
                pos_enabled,
                pos_stop_landmark,
                pos_floor,
                pos_decay,
                c_ma,
                c_mb,
                c_sep,
                c_bon,
                sat_cap_val,
                eval_m6a,
                len(drach_branches),
                drach_lens,
                drach_masks,
                ejc_excl,
                sc_enabled,
                sc_decay,
                sc_max_mult,
                sat_enabled,
                sat_mode_code,
                half_sat,
                blend_w,
                dens_mean,
                dens_sd,
                sat_cnt_mean,
                sat_cnt_sd,
                std_comps,
                m6a_sig_mean,
                m6a_sig_sd,
                m6a_sd_w,
                legacy_drach_scale,
                zscore_sd,
                base_kdeg,
                nat_sd,
                min_kdeg,
                max_kdeg,
                n_shuffles,
                np.uint64(seed + 99),
            )
        else:
            rng_py = np.random.default_rng(seed + 99)
            shuf_mean_y = ref_noiseless_y.copy()
            d_mean = np.zeros(n_tx, dtype=np.float64)
            d_sd = np.zeros(n_tx, dtype=np.float64)
            d_min = np.zeros(n_tx, dtype=np.float64)
            d_q05 = np.zeros(n_tx, dtype=np.float64)
            d_q95 = np.zeros(n_tx, dtype=np.float64)
            d_max = np.zeros(n_tx, dtype=np.float64)
            d_utr_m = np.zeros(n_tx, dtype=np.float64)
            d_m6a_m = np.zeros(n_tx, dtype=np.float64)
            d_lnk_m = np.zeros(n_tx, dtype=np.float64)

            for idx, tid in enumerate(tids):
                rec = bundle.transcripts[tid]
                if rec.utr3_length <= 1 or n_shuffles <= 0:
                    continue
                prefix = rec.rna_sequence[: rec.utr3_start]
                utr_chars = np.array(list(rec.utr3))
                deltas = np.empty(n_shuffles, dtype=np.float64)
                u_d_arr = np.empty(n_shuffles, dtype=np.float64)
                m_d_arr = np.empty(n_shuffles, dtype=np.float64)
                ref_lnk = min(max(math.log(base_kdeg) + ref_noiseless_y[idx] * nat_sd, ln_min_k), ln_max_k)
                for s_i in range(n_shuffles):
                    shuf_str = "".join(rng_py.permutation(utr_chars))
                    unsat_u, w_u = _python_eval_utr3_and_m6a(
                        tid, prefix + shuf_str, rec.cds_start, rec.utr3_start, rec.junctions_tx,
                        utr3_defs, multiplier, structure_provider, pos_enabled, pos_landmark,
                        pos_floor, pos_decay, coop_rules, eval_m6a, drach_re, ejc_excl,
                        sc_enabled, sc_decay, sc_max_mult,
                    )
                    sat_u = float(saturate(np.array([unsat_u]), sat_cap_val if sat_cap_val > 0 else None)[0])
                    u_d_arr[s_i] = (sat_u - ref_sat_utr[idx]) / zscore_sd
                    m_d_arr[s_i] = (
                        (
                            _m6a_contrib_from_weighted_sites(
                                cds_w_fixed[idx] + w_u, eff_len_kb_arr[idx], eval_m6a,
                                sat_enabled, sat_mode_code, half_sat, blend_w,
                                dens_mean, dens_sd, sat_cnt_mean, sat_cnt_sd,
                                std_comps, m6a_sig_mean, m6a_sig_sd, m6a_sd_w, legacy_drach_scale,
                            )
                            - ref_m6a_contrib[idx]
                        )
                        / zscore_sd
                        if eval_m6a
                        else 0.0
                    )
                    deltas[s_i] = u_d_arr[s_i] + m_d_arr[s_i]
                d_mean[idx] = float(np.mean(deltas))
                d_sd[idx] = float(np.std(deltas))
                d_min[idx], d_q05[idx], d_q95[idx], d_max[idx] = np.quantile(
                    deltas, [0.0, 0.05, 0.95, 1.0]
                )
                shuf_mean_y[idx] = ref_noiseless_y[idx] + d_mean[idx]
                d_utr_m[idx] = float(np.mean(u_d_arr))
                d_m6a_m[idx] = float(np.mean(m_d_arr))
                mut_lnks = np.clip(math.log(base_kdeg) + (ref_noiseless_y[idx] + deltas) * nat_sd, ln_min_k, ln_max_k)
                d_lnk_m[idx] = float(np.mean(mut_lnks - ref_lnk))

        shuffle_df = pd.DataFrame(
            {
                "transcript_id": tids,
                "utr3_length": utr3_lens,
                "n_shuffles": np.where(utr3_lens > 1, n_shuffles, 0),
                "ref_noiseless_log_kdeg": ref_noiseless_y,
                "shuffled_mean_log_kdeg": shuf_mean_y,
                "delta_log_kdeg_mean": d_mean,
                "delta_log_kdeg_sd": d_sd,
                "delta_log_kdeg_min": d_min,
                "delta_log_kdeg_q05": d_q05,
                "delta_log_kdeg_q95": d_q95,
                "delta_log_kdeg_max": d_max,
                "delta_utr_motif_mean": d_utr_m,
                "delta_utr3_m6a_mean": d_m6a_m,
                "delta_ln_kdeg_hr_mean": d_lnk_m,
            }
        )
        write_table(shuffle_df, gt_dir / "utr3_shuffle_effects.csv.gz")

    return {
        "effect_definition": "mutant - reference",
        "numba_accelerated": can_use_numba,
        "motif_ablation": {
            "enabled": do_motif,
            "n_scrambles": n_scrambles,
            "sites_evaluated": int(len(augmented_sites)) if (do_motif and augmented_sites is not None) else 0,
        },
        "utr3_shuffle": {
            "enabled": do_shuffle,
            "n_shuffles": n_shuffles,
            "transcripts_evaluated": int(n_tx) if do_shuffle else 0,
        },
        "motif_sites_df": augmented_sites,
        "utr3_shuffle_df": shuffle_df,
    }

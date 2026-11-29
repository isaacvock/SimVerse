from __future__ import annotations

import math
import numpy as np

try:
    from numba import njit
except ImportError:  # pragma: no cover
    def njit(*args, **kwargs):  # type: ignore[misc]
        if args and callable(args[0]) and len(args) == 1 and not kwargs:
            return args[0]
        return lambda fn: fn


@njit(cache=True)
def _logaddexp(a: float, b: float) -> float:
    if a == -np.inf:
        return b
    if b == -np.inf:
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


@njit(cache=True)
def solve_1d_rbp_occupancy(
    site_weights: np.ndarray,
    footprint: int,
    coop_window: int,
    coop_boltzmann: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact 1D lattice forward-backward statistical mechanics for RBP binding.

    Parameters
    ----------
    site_weights : float64[L]
        Non-negative Boltzmann binding weight z[i] for a footprint starting at i
        (covering [i, i + footprint)). Positions > L - footprint are ignored.
    footprint : int
        Steric exclusion length w >= 1.
    coop_window : int
        Max start-to-start distance (<= coop_window and >= footprint) receiving
        cooperative boost `coop_boltzmann` = exp(-ddG_coop).
    coop_boltzmann : float
        Multiplicative weight when previous bound RBP ended within coop_window.

    Returns
    -------
    start_prob : float64[L]
        Marginal probability that an RBP footprint starts at position i.
    covered_prob : float64[L]
        Marginal probability theta(x) in [0, 1] that nucleotide x is covered by a bound RBP.
    """
    n = len(site_weights)
    start_prob = np.zeros(n, dtype=np.float64)
    covered_prob = np.zeros(n, dtype=np.float64)
    if n < footprint or footprint < 1:
        return start_prob, covered_prob

    valid_starts = n - footprint + 1
    log_z = np.full(valid_starts, -np.inf, dtype=np.float64)
    for i in range(valid_starts):
        if site_weights[i] > 0.0:
            log_z[i] = math.log(site_weights[i])

    has_coop = (coop_window > footprint) and (abs(coop_boltzmann - 1.0) > 1e-9)
    log_coop_extra = math.log(max(coop_boltzmann - 1.0, 1e-30)) if (has_coop and coop_boltzmann > 1.0) else -np.inf

    # State definition at start index i:
    #   F_unb[k]: log partition function of prefix [0..k) (k in 0..n)
    #   B_start[i]: log weight of configurations on [0..i+w) that place a molecule starting at i
    F_pre = np.full(n + 1, -np.inf, dtype=np.float64)
    B_start = np.full(valid_starts, -np.inf, dtype=np.float64)
    F_pre[0] = 0.0

    for k in range(1, n + 1):
        # Unbound at k-1
        val = F_pre[k - 1]
        # Or a molecule ends at k (started at i = k - footprint)
        i = k - footprint
        if i >= 0 and log_z[i] > -np.inf:
            # Base term: any valid configuration on [0..i) followed by binding at i
            b_val = F_pre[i] + log_z[i]
            if has_coop and coop_boltzmann > 1.0:
                # Extra cooperative weight (coop_boltzmann - 1) if a previous molecule started at j
                # with i - coop_window <= j <= i - footprint
                j_lo = max(0, i - coop_window)
                j_hi = i - footprint
                if j_hi >= j_lo:
                    coop_sum = -np.inf
                    for j in range(j_lo, j_hi + 1):
                        if B_start[j] > -np.inf:
                            coop_sum = _logaddexp(coop_sum, B_start[j])
                    if coop_sum > -np.inf:
                        b_val = _logaddexp(b_val, coop_sum + log_z[i] + log_coop_extra)
            B_start[i] = b_val
            val = _logaddexp(val, b_val)
        F_pre[k] = val

    log_Z_total = F_pre[n]
    if log_Z_total == -np.inf:
        return start_prob, covered_prob

    # Backward pass:
    #   R_suf[k]: log partition function of suffix [k..n) given NO cooperative bonus across k
    #   A_req[i]: backward sensitivity d(log Z)/d(B_start[i])
    R_suf = np.full(n + 1, -np.inf, dtype=np.float64)
    A_after = np.full(valid_starts, -np.inf, dtype=np.float64)
    R_suf[n] = 0.0

    for k in range(n - 1, -1, -1):
        val = R_suf[k + 1]
        if k < valid_starts and log_z[k] > -np.inf:
            # Molecule starting at k ends at k + footprint
            end_k = k + footprint
            after_val = R_suf[end_k]
            if has_coop and coop_boltzmann > 1.0:
                # Future molecule at m in [k + footprint .. min(valid_starts-1, k + coop_window)]
                m_hi = min(valid_starts - 1, k + coop_window)
                for m in range(end_k, m_hi + 1):
                    if log_z[m] > -np.inf and A_after[m] > -np.inf:
                        after_val = _logaddexp(
                            after_val, log_z[m] + log_coop_extra + A_after[m]
                        )
            A_after[k] = after_val
            val = _logaddexp(val, log_z[k] + after_val)
        R_suf[k] = val

    for i in range(valid_starts):
        if B_start[i] > -np.inf and A_after[i] > -np.inf:
            p = math.exp(B_start[i] + A_after[i] - log_Z_total)
            if p > 1.0:
                p = 1.0
            start_prob[i] = p

    # Sliding sum of start_prob[i] over [x - footprint + 1 .. x] gives exact covered_prob[x]
    running = 0.0
    for x in range(n):
        if x < valid_starts:
            running += start_prob[x]
        leave = x - footprint
        if 0 <= leave < valid_starts:
            running -= start_prob[leave]
        if running < 0.0:
            running = 0.0
        elif running > 1.0:
            running = 1.0
        covered_prob[x] = running

    return start_prob, covered_prob


@njit(cache=True)
def run_stochastic_tasep(
    k_init: float,
    k_elong: np.ndarray,
    k_term: float,
    footprint_codons: int,
    warmup_steps: int,
    sample_steps: int,
    seed: int,
) -> tuple[np.ndarray, float, float]:
    """Exact Gillespie continuous-time stochastic TASEP on a single CDS.

    Returns (codon_occupancy[N], protein_flux_per_sec, collision_rate_per_sec).
    """
    n_codons = len(k_elong)
    occ_time = np.zeros(n_codons, dtype=np.float64)
    if n_codons == 0 or k_init <= 0.0:
        return occ_time, 0.0, 0.0

    np.random.seed(seed)
    occupied = np.zeros(n_codons, dtype=np.uint8)
    # Track active ribosome A/P-site codon positions in sorted order (5' -> 3')
    ribos = np.full(n_codons, -1, dtype=np.int32)
    n_ribos = 0

    total_time = 0.0
    terminated_count = 0
    collision_events = 0
    rates = np.empty(n_codons + 1, dtype=np.float64)

    total_iters = warmup_steps + sample_steps
    for step in range(total_iters):
        # Entry allowed iff first `footprint_codons` codons are free
        can_enter = True
        limit0 = min(n_codons, footprint_codons)
        for c in range(limit0):
            if occupied[c]:
                can_enter = False
                break
        r_sum = k_init if can_enter else 0.0
        rates[0] = r_sum

        for r_idx in range(n_ribos):
            pos = ribos[r_idx]
            if pos == n_codons - 1:
                r = k_term
            else:
                # Can advance to pos + 1 iff pos + footprint_codons is free
                block_pos = pos + footprint_codons
                if block_pos < n_codons and occupied[block_pos]:
                    r = 0.0
                    if step >= warmup_steps:
                        collision_events += 1
                else:
                    r = k_elong[pos]
            rates[r_idx + 1] = r
            r_sum += r

        if r_sum <= 1e-12:
            break

        u_dt = np.random.random()
        if u_dt < 1e-15:
            u_dt = 1e-15
        dt = -math.log(u_dt) / r_sum

        if step >= warmup_steps:
            total_time += dt
            for r_idx in range(n_ribos):
                occ_time[ribos[r_idx]] += dt

        # Pick event
        target = np.random.random() * r_sum
        cum = rates[0]
        if target < cum:
            # Initiation at codon 0 (insert at front of sorted ribos array)
            for j in range(n_ribos, 0, -1):
                ribos[j] = ribos[j - 1]
            ribos[0] = 0
            occupied[0] = 1
            n_ribos += 1
        else:
            chosen = n_ribos - 1
            for r_idx in range(n_ribos):
                cum += rates[r_idx + 1]
                if target <= cum:
                    chosen = r_idx
                    break
            pos = ribos[chosen]
            occupied[pos] = 0
            if pos == n_codons - 1:
                # Termination
                for j in range(chosen, n_ribos - 1):
                    ribos[j] = ribos[j + 1]
                ribos[n_ribos - 1] = -1
                n_ribos -= 1
                if step >= warmup_steps:
                    terminated_count += 1
            else:
                ribos[chosen] = pos + 1
                occupied[pos + 1] = 1

    if total_time > 0.0:
        occ_prob = occ_time / total_time
        flux = terminated_count / total_time
        coll_rate = collision_events / total_time
    else:
        occ_prob = occ_time
        flux = 0.0
        coll_rate = 0.0
    return occ_prob, flux, coll_rate


@njit(cache=True)
def apply_molecule_substitutions_ascii(
    seq_bytes: np.ndarray,
    from_ascii: np.uint8,
    to_ascii: np.uint8,
    prob: float,
) -> int:
    """Mutate matching ASCII bases in-place on a single cDNA molecule; returns mutation count."""
    if prob <= 0.0:
        return 0
    count = 0
    for i in range(len(seq_bytes)):
        if seq_bytes[i] == from_ascii:
            if np.random.random() < prob:
                seq_bytes[i] = to_ascii
                count += 1
    return count


@njit(cache=True)
def apply_site_specific_edits_ascii(
    seq_bytes: np.ndarray,
    frag_start: int,
    site_probs: np.ndarray,
    from_ascii: np.uint8,
    to_ascii: np.uint8,
) -> int:
    """Apply position-specific editing probabilities p_edit[tx_pos] to a molecule slice."""
    count = 0
    n = len(seq_bytes)
    tx_len = len(site_probs)
    for i in range(n):
        tx_pos = frag_start + i
        if tx_pos < tx_len and seq_bytes[i] == from_ascii:
            p = site_probs[tx_pos]
            if p > 0.0 and np.random.random() < p:
                seq_bytes[i] = to_ascii
                count += 1
    return count


@njit(cache=True)
def generate_phred_and_sequencing_errors(
    read_bytes: np.ndarray,
    qual_bytes: np.ndarray,
    mean_phred: float,
    decay_slope: float,
    error_scale: float,
    constant_mode: bool,
    constant_phred: int,
) -> None:
    """Populate ASCII Phred+33 scores and inject Phred-calibrated base-call substitutions."""
    n = len(read_bytes)
    # NovaSeq-like 4 quality bins: 12, 25, 32, 37
    bins = np.array([12, 25, 32, 37], dtype=np.int32)
    bases = np.array([65, 67, 71, 84], dtype=np.uint8)  # A, C, G, T

    state = 3  # start in high-Q state
    for i in range(n):
        if constant_mode:
            q = constant_phred
        else:
            # Slight Markov persistence + cycle decay toward 3' end
            target_q = mean_phred - decay_slope * i
            u = np.random.random()
            if state == 3:
                if u < 0.015 + 0.0006 * i:
                    state = 2
            elif state == 2:
                if u < 0.20:
                    state = 3
                elif u < 0.28 + 0.0008 * i:
                    state = 1
            elif state == 1:
                if u < 0.25:
                    state = 2
                elif u < 0.35:
                    state = 0
            else:
                if u < 0.30:
                    state = 1
            q = bins[state]
            if target_q < 30.0 and q > 32:
                q = 32
        qual_bytes[i] = np.uint8(q + 33)

        if error_scale > 0.0 and read_bytes[i] != 78:  # skip 'N'
            p_err = error_scale * (10.0 ** (-0.1 * q))
            if np.random.random() < p_err:
                orig = read_bytes[i]
                # Pick one of the 3 alternate bases
                r = int(np.random.random() * 3.0)
                if r >= 3:
                    r = 2
                idx = 0
                for b_idx in range(4):
                    if bases[b_idx] != orig:
                        if idx == r:
                            read_bytes[i] = bases[b_idx]
                            break
                        idx += 1

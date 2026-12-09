from typing import NamedTuple

import numpy as np
from scipy.io import loadmat

from LZCCODE.compare_downlink import SNR_GRID_DB, SYMBOL_COUNTS


class SemanticLookup(NamedTuple):
    sinr_db: np.ndarray
    max_similarity: np.ndarray
    selected_symbols: np.ndarray
    selected_similarity: np.ndarray
    score: np.ndarray


def load_semantic_table(path):
    table = loadmat(path)["sem_table"]
    expected_shape = (SYMBOL_COUNTS.size, SNR_GRID_DB.size)
    if table.shape != expected_shape or not np.all((0 <= table) & (table <= 1)):
        raise ValueError(f"Expected a semantic similarity table of shape {expected_shape} with values in [0, 1]")
    return table


def downlink_sinr(scenario, power_fractions, *, normalized_ap_power=None):
    """Compute statistical SINR for one or more AP-by-user power matrices."""
    beta = np.asarray(scenario["BETAA"], dtype=float)
    gamma = np.asarray(scenario["Gammaa"], dtype=float)
    pilots = np.asarray(scenario["Phii_cf"])
    power_fractions = np.asarray(power_fractions)
    if power_fractions.shape[-2:] != beta.shape or np.iscomplexobj(power_fractions):
        raise ValueError(f"Expected real power matrices with trailing shape {beta.shape}")
    power_fractions = power_fractions.astype(float, copy=False)
    if not np.all(np.isfinite(power_fractions) & (power_fractions >= 0)):
        raise ValueError("Power fractions must be nonnegative and finite")
    ap_load = power_fractions.sum(axis=-1)
    if np.any(ap_load > 1 + 1e-7):
        raise ValueError("Power fractions must sum to at most 1 at each AP")
    rho = float(np.asarray(scenario["Pd"] if normalized_ap_power is None else normalized_ap_power).item())
    if not np.isfinite(rho) or rho <= 0:
        raise ValueError("Normalized AP power must be positive and finite")

    weighted = np.sqrt(power_fractions * gamma)
    desired = np.square(weighted.sum(axis=-2))
    pilot_overlap = np.square(np.abs(pilots.conj().T @ pilots))
    coherent = np.square((weighted / beta).swapaxes(-2, -1) @ beta) * pilot_overlap
    diagonal = np.arange(beta.shape[-1])
    coherent[..., diagonal, diagonal] = 0
    residual = ap_load @ beta + coherent.sum(axis=-2)
    return rho * desired / (1 + rho * residual)


def lookup_semantic(sinrs, table, min_similarity=0.9):
    """Interpolate in dB; out-of-table nonzero links remain unknown."""
    if not 0 <= min_similarity <= 1:
        raise ValueError("Similarity threshold must be in [0, 1]")
    sinrs = np.asarray(sinrs, dtype=float)
    with np.errstate(divide="ignore"):
        sinr_db = 10 * np.log10(sinrs)
    covered = (sinr_db >= SNR_GRID_DB[0]) & (sinr_db <= SNR_GRID_DB[-1])
    position = np.where(covered, sinr_db - SNR_GRID_DB[0], 0.0)
    left = np.minimum(position.astype(int), SNR_GRID_DB.size - 2)
    offset = (position - left)[..., None]
    low = table.T[left]
    high = table.T[left + 1]
    similarity = low + offset * (high - low)
    eligible = covered[..., None] & (similarity >= min_similarity)
    choice = np.argmax(np.where(eligible, similarity / SYMBOL_COUNTS, -np.inf), axis=-1)
    passes = eligible.any(axis=-1)
    symbols = SYMBOL_COUNTS[choice]
    chosen_similarity = np.take_along_axis(similarity, choice[..., None], axis=-1)[..., 0]
    score = np.where(covered | (sinrs == 0), 0.0, np.nan)
    return SemanticLookup(
        sinr_db,
        np.where(covered, similarity.max(axis=-1), np.nan),
        np.where(passes, symbols, 0),
        np.where(passes, chosen_similarity, np.nan),
        np.where(passes, chosen_similarity / symbols, score),
    )


def assess_allocation(scenario, power_fractions, table, *, min_similarity=0.9, normalized_ap_power=None):
    """Evaluate power and choose the best qualifying symbol count for each user."""
    sinrs = downlink_sinr(scenario, power_fractions, normalized_ap_power=normalized_ap_power)
    if sinrs.ndim != 1:
        raise ValueError("Use downlink_sinr and lookup_semantic for batches of allocations")
    lookup = lookup_semantic(sinrs, table, min_similarity)
    users = []
    for index, (sinr, db, maximum, symbols, similarity, score) in enumerate(zip(sinrs, *lookup), start=1):
        known = np.isfinite(score)
        users.append({
            "user": index,
            "sinr_db": float(db) if np.isfinite(db) else None,
            "bit_se": float(np.log2(1 + sinr)),
            "max_similarity": float(maximum) if np.isfinite(maximum) else None,
            "selected_symbols_per_word": int(symbols) if symbols else None,
            "selected_similarity": float(similarity) if symbols else None,
            "similarity_pass": bool(symbols) if known else None,
            "semantic_normalized_se": float(score) if known else None,
        })
    return users

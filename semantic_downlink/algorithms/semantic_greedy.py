import numpy as np

from semantic_downlink.algorithms.baselines import gain_proportional_power
from semantic_downlink.simulation.downlink_model import downlink_sinr, lookup_semantic


TRANSFER_STEPS = (0.10, 0.03)
ROUNDS_PER_STEP = 6


def ranking(lookup, min_similarity):
    return np.stack((
        (lookup.selected_symbols > 0).sum(axis=-1),
        np.round(np.nansum(lookup.score, axis=-1), 12),
        -np.round(np.maximum(min_similarity - np.nan_to_num(lookup.max_similarity, nan=0.0), 0).sum(axis=-1), 12),
    ), axis=-1)


def semantic_greedy_power(scenario, table, *, min_similarity=0.9, normalized_ap_power=None):
    """Move power within one AP at a time, prioritizing the number of users served."""
    allocation = gain_proportional_power(scenario)
    ap_count, user_count = allocation.shape
    aps, donors, recipients = np.indices((ap_count, user_count, user_count)).reshape(3, -1)
    distinct_users = donors != recipients

    def assess(allocations):
        sinrs = downlink_sinr(scenario, allocations, normalized_ap_power=normalized_ap_power)
        return lookup_semantic(sinrs, table, min_similarity)

    current = assess(allocation)
    current_rank = tuple(ranking(current, min_similarity))
    for step in TRANSFER_STEPS:
        for _ in range(ROUNDS_PER_STEP):
            allowed = distinct_users & (allocation[aps, donors] > 1e-12)
            if not allowed.any():
                break
            ap, donor, recipient = aps[allowed], donors[allowed], recipients[allowed]
            transfer = np.minimum(step, allocation[ap, donor])
            choices = np.repeat(allocation[None, ...], len(transfer), axis=0)
            candidate_indices = np.arange(len(transfer))
            choices[candidate_indices, ap, donor] -= transfer
            choices[candidate_indices, ap, recipient] += transfer
            candidates = assess(choices)
            keep_coverage = (np.isfinite(candidates.score) | ~np.isfinite(current.score)).all(axis=-1)
            if not keep_coverage.any():
                break
            ranks = ranking(candidates, min_similarity)
            valid = np.flatnonzero(keep_coverage)
            best = valid[np.lexsort(ranks[valid, ::-1].T)[-1]]
            best_rank = tuple(ranks[best])
            if best_rank <= current_rank:
                break
            allocation = choices[best]
            current = type(current)(*(values[best] for values in candidates))
            current_rank = best_rank
    return allocation

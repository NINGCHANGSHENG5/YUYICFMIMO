import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat


BASE_DIR = Path(__file__).resolve().parent
TABLE_SOURCE = "https://github.com/YL12345/semantic-resource-allocation-S-SE-/blob/main/sem_table.mat"
SNR_GRID_DB = np.arange(-10, 21)
SYMBOL_COUNTS = np.arange(1, 21)


def equal_power_sinr(scenario):
    """Use the same statistical downlink model as environment.py, without the RL stack."""
    ap_count = int(scenario["M"].item())
    user_count = int(scenario["K"].item())
    rho = float(scenario["Pd"].item())
    beta, gamma, pilots = (scenario[key] for key in ("BETAA", "Gammaa", "Phii_cf"))
    power = np.full((ap_count, user_count), 1 / user_count)
    weighted_estimate = np.sqrt(power * gamma)
    signal = np.square(weighted_estimate.sum(axis=0))
    pilot_overlap = np.square(np.abs(pilots.conj().T @ pilots))
    coherent_interference = np.square((weighted_estimate / beta).T @ beta) * pilot_overlap
    np.fill_diagonal(coherent_interference, 0)
    residual_power = power.sum(axis=1) @ beta + coherent_interference.sum(axis=0)
    return rho * signal / (1 + rho * residual_power)


def evaluate_semantic(table, sinr_db, min_similarity):
    if sinr_db is None or not SNR_GRID_DB[0] <= sinr_db <= SNR_GRID_DB[-1]:
        return {
            "max_similarity": None,
            "selected_symbols_per_word": None,
            "selected_similarity": None,
            "similarity_pass": None,
            "semantic_normalized_se": None,
        }

    similarities = np.array([np.interp(sinr_db, SNR_GRID_DB, row) for row in table])
    eligible = similarities >= min_similarity
    best_index = int(np.argmax(np.where(eligible, similarities / SYMBOL_COUNTS, -np.inf))) if eligible.any() else None
    selected_count = int(SYMBOL_COUNTS[best_index]) if best_index is not None else None
    selected_similarity = float(similarities[best_index]) if best_index is not None else None
    return {
        "max_similarity": float(similarities.max()),
        "selected_symbols_per_word": selected_count,
        "selected_similarity": selected_similarity,
        "similarity_pass": best_index is not None,
        "semantic_normalized_se": selected_similarity / selected_count if best_index is not None else 0.0,
    }


def compare(scenario_path, table_path, bits_per_word=40.0, min_similarity=0.90):
    if not np.isfinite(bits_per_word) or bits_per_word <= 0:
        raise ValueError("bits_per_word must be positive and finite")
    if not 0 <= min_similarity <= 1:
        raise ValueError("min_similarity must be between 0 and 1")

    scenario = loadmat(scenario_path)
    table = loadmat(table_path)["sem_table"]
    if table.shape != (SYMBOL_COUNTS.size, SNR_GRID_DB.size) or not np.all((table >= 0) & (table <= 1)):
        raise ValueError("sem_table must be a 20 x 31 array of similarities between 0 and 1")

    users = []
    for user_index, sinr in enumerate(equal_power_sinr(scenario), start=1):
        sinr_db = float(10 * np.log10(sinr)) if sinr > 0 else None
        bit_efficiency = float(np.log2(1 + sinr))
        users.append({
            "user": user_index,
            "sinr_db": sinr_db,
            "traditional_bit_se": bit_efficiency,
            "traditional_normalized_se": bit_efficiency / bits_per_word,
            **evaluate_semantic(table, sinr_db, min_similarity),
        })

    semantic_scores = [row["semantic_normalized_se"] for row in users]
    covered = sum(score is not None for score in semantic_scores)
    return {
        "scenario": scenario_path.name,
        "ap_count": int(scenario["M"].item()),
        "user_count": len(users),
        "table_source": TABLE_SOURCE,
        "assumptions": {
            "ap_power_allocation": "equal per user in both schemes",
            "traditional_bits_per_word": bits_per_word,
            "semantic_similarity_threshold": min_similarity,
            "semantic_link_model": "AWGN lookup with statistical downlink SINR, linear in dB, no extrapolation",
            "pilot_and_duplex_overhead_included": False,
            "se_floor_applied": False,
        },
        "users": users,
        "summary": {
            "table_covered_users": covered,
            "semantic_passing_users": sum(row["similarity_pass"] is True for row in users),
            "traditional_sum_normalized_se": sum(row["traditional_normalized_se"] for row in users),
            "semantic_sum_normalized_se": sum(semantic_scores) if covered == len(users) else None,
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Compare traditional and semantic cell-free downlink baselines.")
    parser.add_argument("--scenario", type=Path, default=BASE_DIR / "dataset" / "data1.mat")
    parser.add_argument("--table", type=Path, default=BASE_DIR / "dataset" / "sem_table.mat")
    parser.add_argument("--bits-per-word", type=float, default=40.0)
    parser.add_argument("--min-similarity", type=float, default=0.90)
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    result = compare(options.scenario, options.table, options.bits_per_word, options.min_similarity)
    report = json.dumps(result, indent=2, allow_nan=False)
    if options.output:
        options.output.parent.mkdir(parents=True, exist_ok=True)
        options.output.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()

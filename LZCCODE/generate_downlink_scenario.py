from pathlib import Path

import numpy as np
from scipy.io import savemat


def build_scenario(seed=42):
    """Generate a 15-AP, 5-user trial using Ngo et al.'s three-slope model."""
    random = np.random.default_rng(seed)
    ap_count, user_count = 15, 5
    area_side_km = 1.0
    ap_positions = random.uniform(-area_side_km / 2, area_side_km / 2, (ap_count, 2))
    user_positions = random.uniform(-area_side_km / 2, area_side_km / 2, (user_count, 2))
    separation = np.abs(ap_positions[:, None, :] - user_positions[None, :, :])
    distance = np.linalg.norm(np.minimum(separation, area_side_km - separation), axis=2)

    frequency_mhz = 1900.0
    ap_height_m, user_height_m = 15.0, 1.65
    log_frequency = np.log10(frequency_mhz)
    height_correction = (1.1 * log_frequency - 0.7) * user_height_m - (1.56 * log_frequency - 0.8)
    path_loss_offset = 46.3 + 33.9 * log_frequency - 13.82 * np.log10(ap_height_m) - height_correction
    near_km, far_km = 0.01, 0.05
    nearby_gain_db = -path_loss_offset - 15 * np.log10(far_km) - 20 * np.log10(np.maximum(distance, near_km))
    shadowing_db = random.normal(0.0, 8.0, size=distance.shape)
    distant_gain_db = -path_loss_offset - 35 * np.log10(np.maximum(distance, far_km)) + shadowing_db
    beta = 10 ** (np.where(distance <= far_km, nearby_gain_db, distant_gain_db) / 10)

    bandwidth_hz = 20e6
    ap_power_w = 0.2
    noise_power_w = 10 ** ((-203.975 + 10 * np.log10(bandwidth_hz) + 9.0) / 10)
    normalized_power = ap_power_w / noise_power_w
    pilots = np.eye(user_count)
    pilot_length = pilots.shape[0]
    pilot_overlap = np.abs(pilots.T @ pilots) ** 2
    pilot_scale = pilot_length * normalized_power
    gamma = pilot_scale * beta**2 / (1 + pilot_scale * (beta @ pilot_overlap))

    return {
        "M": ap_count,
        "K": user_count,
        "BETAA": beta,
        "Gammaa": gamma,
        "Phii_cf": pilots,
        "Pd": normalized_power,
        "seed": seed,
        "area_side_km": area_side_km,
        "ap_positions_km": ap_positions,
        "user_positions_km": user_positions,
        "bandwidth_hz": bandwidth_hz,
        "ap_power_w": ap_power_w,
        "noise_power_w": noise_power_w,
    }


if __name__ == "__main__":
    output = Path(__file__).resolve().parent / "dataset" / "data1.mat"
    output.parent.mkdir(exist_ok=True)
    with output.open("xb") as mat_file:
        savemat(mat_file, build_scenario())
    print(output)

import numpy as np


def uniform_power(scenario):
    ap_count, user_count = np.shape(scenario["BETAA"])
    return np.full((ap_count, user_count), 1 / user_count)


def gain_proportional_power(scenario):
    beta = np.asarray(scenario["BETAA"], dtype=float)
    return beta / beta.sum(axis=1, keepdims=True)

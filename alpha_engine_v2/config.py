
CONFIG = {
    "decay_halflife": [2, 3, 5],
    "windows": [5, 10, 20],
    "max_factors_per_alpha": 3,
    "max_candidates": 5000,
    "corr_threshold": 0.6,
    "selection": {
        "min_ic": 0.005,
        "min_ir": 0.2,
        "min_pos_rate": 0.52,
        "min_regime_ic": -0.01
    },
    "parallel": {
        "n_jobs": -1,
        "verbose": 1
    }
}

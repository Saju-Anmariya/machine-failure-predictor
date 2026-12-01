"""Small synthetic stand-in for the AI4I 2020 dataset, used ONLY by the tests.

It follows the generation rules published with the real dataset (same
columns, same failure-mode logic) so the tests can run offline and fast,
e.g. in GitHub Actions. Never use it to report model results - real
results come from training on data/ai4i2020.csv.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def make_dataset(n: int = 3000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    types = rng.choice(["L", "M", "H"], size=n, p=[0.5, 0.3, 0.2])

    air = 300 + 2 * _normalised_walk(rng, n)
    process = air + 10 + _normalised_walk(rng, n)
    rpm = np.clip(rng.normal(1540, 180, n), 1170, 2900).round()
    torque = np.clip(40 - 0.045 * (rpm - 1540) + rng.normal(0, 5.5, n), 3.5, 77).round(1)

    wear_step = {"L": 2, "M": 3, "H": 5}
    wear = np.zeros(n)
    twf = np.zeros(n, dtype=int)
    current, limit = 0.0, rng.uniform(200, 240)
    for i, t in enumerate(types):
        current += wear_step[t]
        if current >= limit:
            twf[i] = int(rng.random() < 0.45)
            wear[i] = current
            current, limit = 0.0, rng.uniform(200, 240)
        else:
            wear[i] = current

    power = torque * rpm * 2 * math.pi / 60
    strain_limit = np.array([{"L": 11000, "M": 12000, "H": 13000}[t] for t in types])
    hdf = ((process - air) < 8.6) & (rpm < 1380)
    pwf = (power < 3500) | (power > 9000)
    osf = wear * torque > strain_limit
    rnf = rng.random(n) < 0.001
    failure = twf.astype(bool) | hdf | pwf | osf | rnf

    return pd.DataFrame(
        {
            "UDI": np.arange(1, n + 1),
            "Product ID": [f"{t}{50000 + i}" for i, t in enumerate(types)],
            "Type": types,
            "Air temperature [K]": air.round(1),
            "Process temperature [K]": process.round(1),
            "Rotational speed [rpm]": rpm.astype(int),
            "Torque [Nm]": torque,
            "Tool wear [min]": wear.astype(int),
            "Machine failure": failure.astype(int),
            "TWF": twf,
            "HDF": hdf.astype(int),
            "PWF": pwf.astype(int),
            "OSF": osf.astype(int),
            "RNF": rnf.astype(int),
        }
    )


def _normalised_walk(rng: np.random.Generator, n: int) -> np.ndarray:
    walk = np.cumsum(rng.normal(0, 1, n))
    return (walk - walk.mean()) / walk.std()

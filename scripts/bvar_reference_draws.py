"""Reference posterior draws of BayesianVAR for the backward-compatibility test.

Run against the code of a given release (here the 0.3.3 tag) to freeze its beta and Sigma
draws in tests/data/bvar_reference_draws.npz; tests/test_bvar_nonstationary.py then checks
that the current code, with every new option at its default, reproduces them bit for bit.

    git worktree add /tmp/macropy-0.3.3 0.3.3
    PYTHONPATH=/tmp/macropy-0.3.3/src python scripts/bvar_reference_draws.py tests/data/bvar_reference_draws.npz

The configurations cover the three prior types, Lenza-Primiceri COVID scaling, block
exogeneity, the SOC/DIO dummies, a scalar Minnesota mean below one and the steady-state
sampler (both rejection loops of sample_posterior).
"""

import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import MacroPy
from MacroPy import BayesianVAR

ROOT = Path(__file__).resolve().parents[1]


def reference_data() -> pd.DataFrame:
    """Quarterly Peruvian data with one series in levels (100 log of a GDP index)."""
    d = pd.read_csv(ROOT / "datasets" / "Peru_Data.csv", index_col=0, parse_dates=True)
    level = 100.0 * np.log(np.cumprod(1.0 + d["g_pbi"].to_numpy() / 400.0))
    return pd.DataFrame({"lgdp": level, "g_usgdp": d["g_usgdp"].to_numpy(),
                         "g_ipx": d["g_ipx"].to_numpy(), "exp3m": d["exp3m"].to_numpy()},
                        index=d.index)


def configurations():
    b_exo = np.zeros((4, 4), dtype=int)
    b_exo[1, [0, 2, 3]] = 1
    covid = dict(covid_window=("2020-03", "2021-12"), covid_mode="lenza-primiceri")
    return {
        "nw_covid": dict(prior_type=2, lags=2, seed=7, **covid),
        "mn_bexo": dict(prior_type=1, lags=2, seed=11, b_exo=b_exo),
        "nd_soc_dio": dict(prior_type=3, lags=2, seed=13, prior_params={"soc": 1.0, "dio": 1.0}),
        "nw_mn05_soc": dict(prior_type=2, lags=1, seed=19,
                            prior_params={"mn_mean": 0.5, "soc": 2.0, "lambda1": 0.1}),
        "nw_steady_state": dict(prior_type=2, lags=2, seed=17,
                                prior_params={"ss_mean": {"g_usgdp": 2.0}, "ss_sd": 0.5}, **covid),
    }


def draws(name: str, kwargs: dict, y: pd.DataFrame) -> dict:
    model = BayesianVAR(y, post_draws=80, burnin=0.5, progress=False, **kwargs)
    model.sample_posterior()
    return {f"{name}__beta": np.asarray(model.beta_draws),
            f"{name}__Sigma": np.asarray(model.Sigma_draws)}


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "tests" / "data" / "bvar_reference_draws.npz"
    y = reference_data()
    arrays = {}
    for name, kwargs in configurations().items():
        arrays.update(draws(name, kwargs, y))
    arrays["meta"] = np.array([MacroPy.__version__, platform.system(), platform.machine(),
                               np.__version__])
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)
    print(f"MacroPy {MacroPy.__version__} from {MacroPy.__file__}: wrote {len(arrays) - 1} arrays to {out}")

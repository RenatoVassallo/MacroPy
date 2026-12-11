"""BayesianVAR options of 0.3.4: non-stationary draws, per-variable Minnesota mean and
per-variable sum-of-coefficients prior, plus the bit-level backward-compatibility check."""
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from MacroPy import BayesianVAR, minnesota_mean, nw_conjugate_moments

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import bvar_reference_draws as ref  # noqa: E402


# helpers
def _rw_and_ar(T=220, drift=0.5, seed=0):
    """A random walk with drift (in levels) and a stationary AR(1)."""
    rng = np.random.default_rng(seed)
    level = np.cumsum(drift + rng.normal(0, 1.0, T))
    ar = np.zeros(T)
    for t in range(1, T):
        ar[t] = 0.5 * ar[t - 1] + rng.normal()
    index = pd.date_range("1970-01-01", periods=T, freq="QS")
    return pd.DataFrame({"level": level, "gap": ar}, index=index)


def _mean_path_increments(model, fhor=12):
    out = model.forecast(fhor=fhor)
    path = np.median(out["mean_forecasts"][:, :, 0], axis=0)
    return np.diff(np.r_[model.y[-1, 0], path])


# backward compatibility (0.3.3)
@pytest.mark.parametrize("name", list(ref.configurations()))
def test_default_draws_match_release_033_bit_for_bit(name):
    """With every new option at its default, beta and Sigma draws equal those of
    MacroPy 0.3.3 exactly (reference frozen by scripts/bvar_reference_draws.py)."""
    stored = np.load(ROOT / "tests" / "data" / "bvar_reference_draws.npz")
    version, system, machine, np_version = stored["meta"]
    if (system, machine) != (platform.system(), platform.machine()):
        pytest.skip(f"bit-level reference generated on {system}-{machine}")
    draws = ref.draws(name, ref.configurations()[name], ref.reference_data())
    for key, value in draws.items():
        np.testing.assert_array_equal(value, stored[key])


def test_default_records_acceptance_without_changing_draws():
    y = ref.reference_data()
    model = BayesianVAR(y, lags=2, prior_type=2, post_draws=80, burnin=0.5, seed=7,
                        progress=False)
    model.sample_posterior()
    assert model.root_bound == 1.0
    assert 0 < model.acceptance_rate <= 1
    assert model.acceptance_rate == pytest.approx(model.stable_share)
    assert model.max_root_draws.shape == (40,)
    assert np.all(model.max_root_draws < 1)


# requirement 1: roots
def test_random_walk_with_drift_keeps_its_unit_root_and_growth():
    df = _rw_and_ar()
    kwargs = dict(lags=2, prior_type=2, prior_params={"mn_mean": [1.0, 0.0]},
                  post_draws=800, burnin=0.5, seed=3, progress=False)
    free = BayesianVAR(df, stationary=False, **kwargs)
    free.sample_posterior()
    assert free.acceptance_rate == 1.0
    assert abs(np.median(free.max_root_draws) - 1.0) < 0.02
    assert free.stable_share < 0.9                  # many draws sit at or beyond one
    inc = _mean_path_increments(free)
    assert inc[-4:].mean() > 0.8 * 0.5              # the drift does not fade
    assert inc[-4:].mean() / inc[:4].mean() > 0.85

    bounded = BayesianVAR(df, **kwargs)              # the 0.3.3 behaviour
    bounded.sample_posterior()
    assert np.all(bounded.max_root_draws < 1)
    assert np.median(bounded.max_root_draws) < np.median(free.max_root_draws)
    assert _mean_path_increments(bounded)[-4:].mean() < inc[-4:].mean()


def test_max_root_truncates_and_retries_are_bounded():
    rng = np.random.default_rng(5)
    y = np.zeros((160, 2))
    y[0] = 1.0
    for t in range(1, 160):
        y[t] = 1.04 * y[t - 1] + rng.normal(0, 0.5, 2)
    df = pd.DataFrame(y, columns=["a", "b"],
                      index=pd.date_range("1980-01-01", periods=160, freq="QS"))
    with pytest.raises(RuntimeError, match="No coefficient draw"):
        BayesianVAR(df, lags=1, prior_type=2, post_draws=20, seed=1, progress=False,
                    max_draw_attempts=3).sample_posterior()
    loose = BayesianVAR(df, lags=1, prior_type=2, post_draws=60, seed=1, progress=False,
                        max_root=1.1)
    loose.sample_posterior()
    assert np.all(loose.max_root_draws < 1.1)
    assert loose.stable_share < 0.5
    with pytest.raises(ValueError):
        BayesianVAR(df, max_root=0.0)
    with pytest.raises(ValueError):
        BayesianVAR(df, max_draw_attempts=0)


def test_non_stationary_draws_with_covid_scaling_and_block_exogeneity():
    df = _rw_and_ar(T=120)
    b_exo = np.array([[0, 1], [0, 0]])
    model = BayesianVAR(df, lags=2, prior_type=2, prior_params={"mn_mean": [1.0, 0.0]},
                        b_exo=b_exo, covid_window=("1995Q1", "1996Q2"),
                        covid_mode="lenza-primiceri", stationary=False, post_draws=200,
                        burnin=0.5, seed=2, progress=False)
    model.sample_posterior()
    draws = np.asarray(model.beta_draws)
    assert np.abs(draws[:, 1]).max() < 1e-3           # equation 0, lag 1 of variable 1
    assert np.isfinite(model.compute_irfs()).all()
    fevd = model.compute_fevd()["fevd"]
    assert np.isfinite(fevd).all()
    np.testing.assert_allclose(fevd.sum(axis=1), 100.0)
    assert np.isfinite(model.forecast(fhor=8)["forecast_draws"]).all()
    cond, shocks = model.conditional_forecast({"gap": [0.0] * 4}, fhor=8)
    assert np.isfinite(cond).all() and np.isfinite(shocks).all()
    np.testing.assert_allclose(cond[:, :4, 1], 0.0, atol=1e-8)


# requirement 2: mn_mean vector
def test_vector_minnesota_mean_pulls_each_variable_to_its_own_value():
    df = _rw_and_ar()
    common = dict(lags=1, prior_type=1, post_draws=600, burnin=0.5, seed=4,
                  progress=False, stationary=False)
    params = {"lambda1": 0.01}
    vec = BayesianVAR(df, prior_params={**params, "mn_mean": [1.0, 0.0]}, **common)
    vec.sample_posterior()
    k = vec.ncoeff_eq
    own = np.asarray(vec.beta_draws)[:, [0, k + 1]].mean(axis=0)
    assert own[0] == pytest.approx(1.0, abs=0.02)
    assert own[1] == pytest.approx(0.0, abs=0.02)

    named = BayesianVAR(df, prior_params={**params, "mn_mean": {"gap": 0.0}}, **common)
    named.sample_posterior()
    np.testing.assert_array_equal(np.asarray(named.beta_draws), np.asarray(vec.beta_draws))


def test_vector_mean_reaches_the_conjugate_prior_and_selection():
    df = _rw_and_ar()
    np.testing.assert_array_equal(minnesota_mean({"gap": 0.3}, 2, ["level", "gap"]), [1.0, 0.3])
    with pytest.raises(ValueError):
        minnesota_mean([1, 0, 0], 2)
    model = BayesianVAR(df, lags=2, prior_type=2, prior_params={"mn_mean": [1.0, 0.0]},
                        stationary=False, progress=False)
    mom = nw_conjugate_moments(model.yy, model.XX, 2, 2, model.prior_params)
    assert mom["B0"][0, 0] == 1.0 and mom["B0"][1, 1] == 0.0
    scalar = BayesianVAR(df, lags=2, prior_type=2, stationary=False, progress=False)
    assert model.log_marginal_likelihood() > scalar.log_marginal_likelihood()
    out = model.select_hyperparameters(select=("lambda1",), verbose=False)
    assert np.isfinite(out["log_ml"])
    np.testing.assert_array_equal(model.prior_params["mn_mean"], [1.0, 0.0])


# requirement 3: per-variable SOC
def test_per_variable_soc_keeps_only_the_listed_rows():
    df = _rw_and_ar()
    model = BayesianVAR(df, lags=2, prior_type=2, stationary=False, progress=False,
                        prior_params={"mn_mean": [1.0, 0.0], "soc": [1.0, None]})
    Yd, Xd = model._soc_dio_dummies()
    assert Yd.shape == (1, 2) and Yd[0, 1] == 0.0 and Yd[0, 0] == pytest.approx(model.ybar0[0])
    assert np.flatnonzero(Xd[0]).tolist() == [0, 2]   # variable 0 at lags 1 and 2
    named = BayesianVAR(df, lags=2, prior_type=2, stationary=False, progress=False,
                        prior_params={"mn_mean": [1.0, 0.0], "soc": {"level": 1.0}})
    np.testing.assert_array_equal(named._soc_dio_dummies()[1], Xd)
    with pytest.raises(ValueError, match="per variable"):
        model.select_hyperparameters(select=("soc",), verbose=False)


def test_scalar_and_constant_vector_soc_give_identical_draws():
    df = _rw_and_ar(T=120)
    runs = []
    for soc in (2.0, [2.0, 2.0]):
        m = BayesianVAR(df, lags=2, prior_type=3, prior_params={"soc": soc, "dio": 1.0},
                        post_draws=60, seed=8, progress=False, stationary=False)
        m.sample_posterior()
        runs.append(np.asarray(m.beta_draws))
    np.testing.assert_array_equal(*runs)


def test_dio_is_scalar_only_and_scalar_soc_warns_on_stationary_means():
    df = _rw_and_ar()
    with pytest.raises(ValueError, match="co-persistence"):
        BayesianVAR(df, lags=1, prior_params={"dio": [1.0, None]}, progress=False)
    with pytest.warns(UserWarning, match="unit root"):
        BayesianVAR(df, lags=1, prior_params={"mn_mean": [1.0, 0.0], "soc": 1.0},
                    progress=False)

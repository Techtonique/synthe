"""Tests for MixedPCARVFLSimulator and mixed_adequacy_report."""
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_iris

from synthe import MixedPCARVFLSimulator, mixed_adequacy_report

N_TRIALS = 5


@pytest.fixture
def mixed_df():
    r = np.random.RandomState(0)
    return pd.DataFrame({
        "a": pd.Categorical(r.choice(["x", "y", "z"], 300),
                            categories=["z", "y", "x"]),
        "b": r.rand(300) > 0.3,
        "c": r.poisson(3, 300),
        "d": r.lognormal(0, 1, 300),
        "e": pd.Series(r.choice(["p", "q", None], 300), dtype=object),
    })


@pytest.fixture
def rule_df():
    r = np.random.RandomState(0)
    df = pd.DataFrame({"u": r.choice(list("abcd"), 400),
                       "v": r.choice([1, 2, 3], 400)})
    df["w"] = np.where(df.u.isin(["a", "b"]), "lo", "hi")
    return df


def test_numpy_numeric_only():
    X, _ = load_iris(return_X_y=True)
    sim = MixedPCARVFLSimulator(random_state=0).fit(
        X, n_trials=N_TRIALS, verbose=False)
    out = sim.sample(50)
    assert out.shape == (50, 4)
    assert not out.isna().any().any()


def test_dtypes_levels_and_nan_roundtrip(mixed_df):
    sim = MixedPCARVFLSimulator(random_state=0).fit(
        mixed_df, n_trials=N_TRIALS, verbose=False)
    out = sim.sample(500)
    assert list(out.columns) == list(mixed_df.columns)
    assert isinstance(out.a.dtype, pd.CategoricalDtype)
    assert list(out.a.cat.categories) == ["z", "y", "x"]
    assert out.b.dtype == bool
    assert out.c.dtype == mixed_df.c.dtype
    assert out.c.between(mixed_df.c.min(), mixed_df.c.max()).all()
    assert sim.log_cols_ == ["d"] and (out.d > 0).all()
    assert set(out.e.dropna()) <= {"p", "q"}
    assert out.e.isna().any()


@pytest.mark.parametrize("mode", ["residual", "proba"])
def test_categorical_only_valid_levels(rule_df, mode):
    sim = MixedPCARVFLSimulator(categorical_cols=["u", "v", "w"],
                                cat_sampling=mode, random_state=0)
    out = sim.fit(rule_df, n_trials=N_TRIALS, verbose=False).sample(400)
    for c in rule_df:
        assert set(out[c]) <= set(rule_df[c])


def test_no_latent_noise_keeps_deterministic_rule(rule_df):
    sim = MixedPCARVFLSimulator(categorical_cols=["u", "v", "w"],
                                latent_noise=0.0, random_state=0)
    out = sim.fit(rule_df, n_trials=N_TRIALS, verbose=False).sample(1000)
    assert ((out.u.isin(["a", "b"])) == (out.w == "lo")).mean() > 0.99


def test_return_array_shape(mixed_df):
    sim = MixedPCARVFLSimulator(random_state=0).fit(
        mixed_df, n_trials=N_TRIALS, verbose=False)
    assert sim.sample(20, return_array=True).shape == (20, sim.n_encoded_)


def test_reproducible(mixed_df):
    a = MixedPCARVFLSimulator(random_state=3).fit(
        mixed_df, n_trials=N_TRIALS, verbose=False).sample(100)
    b = MixedPCARVFLSimulator(random_state=3).fit(
        mixed_df, n_trials=N_TRIALS, verbose=False).sample(100)
    pd.testing.assert_frame_equal(a, b)


def test_errors():
    with pytest.raises(ValueError, match="missing values"):
        MixedPCARVFLSimulator().fit(
            pd.DataFrame({"x": [1.0, np.nan, 2.0] * 10}), n_trials=1)
    with pytest.raises(ValueError):
        MixedPCARVFLSimulator(cat_sampling="nope")
    with pytest.raises(ValueError):
        MixedPCARVFLSimulator(latent_noise=-1)
    with pytest.raises(RuntimeError):
        MixedPCARVFLSimulator().sample(5)


def test_mixed_adequacy_report(mixed_df):
    fit, hold = mixed_df.iloc[150:], mixed_df.iloc[:150]
    syn = MixedPCARVFLSimulator(random_state=1).fit(
        fit, n_trials=N_TRIALS, verbose=False).sample(150)
    rep = mixed_adequacy_report(hold, syn, train=fit, verbose=False)
    for k in ["MMD_joint", "Energy_joint", "TVD_mean", "cramers_v_mae",
              "eta_mae", "exact_copy_syn", "DCR_ratio"]:
        assert np.isfinite(rep[k]), k
    assert 0 <= rep["TVD_mean"] <= 1
    assert all(v["unseen_levels"] == 0 for v in rep["categorical"].values())

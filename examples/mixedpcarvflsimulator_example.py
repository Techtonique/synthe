"""
Benchmark: MixedPCARVFLSimulator on simulated mixed-type motor-insurance data.

Compares, against a held-out real sample:
  real (fit half)       noise floor: what a perfect generator would score
  mixed / residual      new simulator, cat_sampling='residual'
  mixed / proba         new simulator, cat_sampling='proba'
  naive label-encoding  original PCARVFLSimulator on integer-coded categoricals,
                        codes rounded + clipped back to levels afterwards
  independent columns   each column resampled on its own (keeps marginals,
                        destroys every dependency)
plus TSTR: Poisson gradient boosting for claim counts trained on each sample,
scored by Poisson deviance on the real holdout.
"""
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_poisson_deviance

warnings.filterwarnings("ignore")
from synthe import (  # noqa: E402
    MixedPCARVFLSimulator,
    PCARVFLSimulator,
    mixed_adequacy_report,
)

CATS = ["region", "vehicle_type", "fuel", "occupation"]


def make_data(n, seed):
    r = np.random.RandomState(seed)
    region = r.choice(["Urban", "Suburb", "Rural", "Coast", "Mountain"], n,
                      p=[.35, .25, .2, .12, .08])
    p_vt = {"Urban": [.5, .2, .2, .1], "Suburb": [.3, .4, .2, .1],
            "Rural": [.1, .3, .2, .4], "Coast": [.3, .3, .3, .1],
            "Mountain": [.05, .25, .1, .6]}
    vt_lv = ["City", "Sedan", "Sport", "SUV"]
    vehicle_type = np.array([vt_lv[r.choice(4, p=p_vt[g])] for g in region])
    p_dsl = {"City": .15, "Sedan": .45, "Sport": .2, "SUV": .75}
    fuel = np.where(r.rand(n) < np.vectorize(p_dsl.get)(vehicle_type),
                    "Diesel", "Regular")
    pw_base = {"City": 5, "Sedan": 7, "Sport": 11, "SUV": 9}
    vehicle_power = np.clip(np.vectorize(pw_base.get)(vehicle_type)
                            + r.poisson(1.5, n) - 1, 4, 15).astype(int)
    driver_age = np.clip(r.gamma(9, 5, n) + 18, 18, 90)
    bonus_malus = np.clip(np.round(50 + 120 * np.exp(-(driver_age - 18) / 8)
                                   + r.gamma(1.5, 8, n)), 50, 230).astype(int)
    dens_mu = {"Urban": 8, "Suburb": 6.5, "Rural": 4, "Coast": 6, "Mountain": 3.5}
    density = np.exp(np.vectorize(dens_mu.get)(region) + r.randn(n) * .7)
    occupation = r.choice(["Employed", "Self-employed", "Retired", "Student"],
                          n, p=[.55, .15, .2, .1]).astype(object)
    occupation[driver_age > 65] = np.where(r.rand((driver_age > 65).sum()) < .8,
                                           "Retired", "Employed")
    occupation[r.rand(n) < .05] = np.nan            # missing as its own level
    lam = 0.08 * np.exp(0.012 * (bonus_malus - 50) + 0.1 * np.log(density)
                        + 0.25 * (vehicle_type == "Sport"))
    claim_nb = r.poisson(lam).astype(int)
    return pd.DataFrame(dict(
        region=region, vehicle_type=vehicle_type, fuel=fuel,
        occupation=occupation, driver_age=driver_age,
        vehicle_power=vehicle_power, bonus_malus=bonus_malus,
        density=density, claim_nb=claim_nb,
    ))


def naive_label_encoded(df_fit, n, seed, n_trials):
    codes = {c: sorted(df_fit[c].astype(object).fillna("__nan__").unique(),
                       key=str) for c in CATS}
    X = df_fit.copy()
    for c in CATS:
        X[c] = X[c].astype(object).fillna("__nan__").map(
            {v: i for i, v in enumerate(codes[c])})
    sim = PCARVFLSimulator(random_state=seed)
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        sim.fit(X.to_numpy(float), n_trials=n_trials)
    S = pd.DataFrame(sim.sample(n), columns=X.columns)
    frac_non_int = float(np.mean([
        (np.abs(S[c] - np.round(S[c])) > 1e-6).mean() for c in CATS]))
    for c in CATS:
        k = len(codes[c])
        S[c] = [codes[c][i] for i in np.clip(np.round(S[c]), 0, k - 1).astype(int)]
        S[c] = S[c].replace("__nan__", np.nan)
    for c in ["vehicle_power", "bonus_malus", "claim_nb"]:
        S[c] = np.round(S[c]).astype(int)
    return S, frac_non_int


def independent(df_fit, n, seed):
    r = np.random.RandomState(seed)
    return pd.DataFrame({c: df_fit[c].to_numpy()[r.randint(0, len(df_fit), n)]
                         for c in df_fit.columns})


def tstr(train, test):
    def prep(d):
        X = d.drop(columns="claim_nb").copy()
        for c in CATS:
            X[c] = pd.Categorical(X[c].astype(object).fillna("__nan__"),
                                  categories=sorted(
                                      test[c].astype(object).fillna("__nan__")
                                      .unique(), key=str))
        return X
    m = HistGradientBoostingRegressor(loss="poisson", max_iter=200,
                                      learning_rate=.05,
                                      categorical_features="from_dtype",
                                      random_state=0)
    m.fit(prep(train), train["claim_nb"])
    return mean_poisson_deviance(test["claim_nb"],
                                 np.maximum(m.predict(prep(test)), 1e-6))


def run(seed, n=4000, n_trials=30):
    df = make_data(n, seed)
    fit, hold = df.iloc[: n // 2].reset_index(drop=True), \
        df.iloc[n // 2:].reset_index(drop=True)
    m = len(hold)
    out = {}

    def score(name, syn, extra=None):
        rep = mixed_adequacy_report(hold, syn, categorical_cols=CATS,
                                    train=fit, verbose=False,
                                    random_state=seed)
        row = dict(Energy=rep["Energy_joint"],
                   KS=rep["numeric"]["KS_stat"],
                   std_ratio=rep["numeric"]["std_ratio"],
                   corr_frob=rep["numeric"]["corr_frob"],
                   TVD=rep["TVD_mean"], chi2_rej=rep["chi2_reject"],
                   CramerV_mae=rep["cramers_v_mae"], eta_mae=rep["eta_mae"],
                   TSTR_dev=tstr(syn, hold),
                   copy_rate=rep["exact_copy_syn"],
                   DCR_ratio=rep["DCR_ratio"],
                   neg_density=float((syn["density"] < 0).mean()))
        row.update(extra or {})
        out[name] = row

    score("real (fit half)", fit)
    variants = [("residual", 0.0), ("proba", 0.0), ("residual", 0.3),
                ("residual", 0.6), ("proba", 0.6), ("residual", 1.0)]
    for mode, ln in variants:
        t = time.time()
        sim = MixedPCARVFLSimulator(cat_sampling=mode, latent_noise=ln,
                                    random_state=seed)
        first = seed == 0 and (mode, ln) == ("residual", 0.6)
        sim.fit(fit, n_trials=n_trials, verbose=first)
        syn = sim.sample(m)
        assert list(syn.columns) == list(fit.columns)
        assert all(set(syn[c].dropna()) <= set(fit[c].dropna()) for c in CATS)
        score(f"mixed {mode} noise={ln}", syn, {"fit_s": time.time() - t})
        if first:
            print(syn.head(8).to_string())
            print(syn.dtypes.to_string())
            print("occupation NaN share real/syn:",
                  round(fit.occupation.isna().mean(), 3),
                  round(syn.occupation.isna().mean(), 3))
    syn, fni = naive_label_encoded(fit, m, seed, n_trials)
    score("naive label-encoding", syn, {"frac_non_int_codes": fni})
    score("independent columns", independent(fit, m, seed))
    return out


if __name__ == "__main__":
    results = [run(s) for s in range(3)]
    keys = list(results[0])
    mean = pd.DataFrame({k: pd.DataFrame([r[k] for r in results]).mean()
                         for k in keys}).T
    sd = pd.DataFrame({k: pd.DataFrame([r[k] for r in results]).std()
                       for k in keys}).T
    pd.set_option("display.width", 200)
    print("\nMean over 3 seeds (vs real holdout):")
    cols = ["Energy", "KS", "TVD", "chi2_rej", "corr_frob", "CramerV_mae",
            "eta_mae", "TSTR_dev", "copy_rate", "DCR_ratio", "neg_density",
            "fit_s"]
    print(mean[cols].round(4).to_string())
    print("\nStd over 3 seeds:")
    print(sd[cols].round(4).to_string())

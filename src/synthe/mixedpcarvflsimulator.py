"""
mixedpcarvflsimulator.py
========================
Extension of ``synthe.PCARVFLSimulator`` to *mixed* tabular data:
continuous, integer and categorical (object / category / bool / string)
columns in a pandas DataFrame.

Algorithm
---------
1. Encode     numeric columns as-is, categorical columns one-hot.
2. Scale      StandardScaler on the whole encoded matrix, then FAMD-style
              block weighting: every one-hot column of a k-level variable is
              multiplied by 1/sqrt(k), so each categorical variable carries
              about as much total variance as one continuous column (a
              20-level variable would otherwise dominate the PCA).
3. PCA        on the weighted, scaled matrix  ->  latent scores Z.
4. RVFL       Z_train -> encoded Y_train  (closed-form Ridge, as in the
              original simulator).  On a one-hot block the Ridge output is
              an estimate of P(level | z).
5. Sample     draw z from the training pool, predict, add a bootstrapped
              residual row (joint, so cross-column residual structure is
              kept), then decode:
                - continuous : inverse-transform
                - integer    : round, clip to the observed range
                - categorical: ``cat_sampling='residual'`` (default)
                                 argmax(pred + residual) within the block,
                                 consistent with the original noise model;
                               ``cat_sampling='proba'``
                                 clip pred at 0, renormalise, sample a level
                                 (``cat_temperature`` sharpens/flattens).
6. Tuning     Optuna tunes n_nodes and alpha as before, but the objective
              measures MMD / energy on *decoded* samples (valid levels,
              rounded integers) re-encoded into the weighted space, so the
              tuning targets what ``sample()`` actually returns.

Missing values in categorical columns are kept as their own level and
restored as NaN.  Missing values in numeric columns raise an error.

Also provides ``mixed_adequacy_report`` (marginals, associations and a
joint MMD for mixed data).
"""

import warnings

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from .pcarvflsimulator import (
    PCARVFLSimulator,
    adequacy_report,
    energy_distance,
    mmd_biased,
)

_NAN_LEVEL = "__nan__"


# ─────────────────────────────────────────────────────────────────────────────
# Simulator
# ─────────────────────────────────────────────────────────────────────────────


class MixedPCARVFLSimulator(PCARVFLSimulator):
    """
    PCARVFLSimulator for mixed continuous / categorical DataFrames.

    Parameters
    ----------
    n_pca_components       : int or 'auto' (default)
    pca_variance_threshold : float in (0, 1], used when 'auto'. Default 0.95.
    categorical_cols       : list of column names, or None (default) to
                             auto-detect object / category / bool / string.
    cat_sampling           : 'residual' (default) or 'proba'. See module doc.
    cat_temperature        : float > 0, only for 'proba'. 1 = as estimated,
                             < 1 sharper, > 1 flatter.  Default 1.
    famd_weighting         : bool. 1/sqrt(k) block weights. Default True.
    round_integers         : bool. Round + clip integer-dtype columns to the
                             observed range. Default True.
    clip_continuous        : bool. Clip float columns to the observed range.
                             Default False (keeps the original behaviour).
    log_transform          : 'auto' (default), list of columns, or None.
                             Model log(x) instead of x.  'auto' picks float
                             columns with min > 0 and skewness > 1, which
                             stops negative values in heavy-tailed positive
                             columns (amounts, densities, exposures).
    latent_noise           : float >= 0.  Default 0.6.  0 = original behaviour:
                             latent codes resampled exactly from training.
                             > 0 jitters each drawn code by
                             latent_noise * std(Z) * N(0, 1), a smoothed
                             bootstrap in latent space.  Without it most
                             synthetic rows near-copy a training row (see
                             ``novelty`` in mixed_adequacy_report); 0.3-0.6
                             is a reasonable range to try.
    activation, direct_link, random_state : as in PCARVFLSimulator.

    Examples
    --------
    >>> sim = MixedPCARVFLSimulator(random_state=0).fit(df, n_trials=30)
    >>> df_syn = sim.sample(1000)                    # same columns & dtypes
    >>> mixed_adequacy_report(df, df_syn)
    """

    def __init__(
        self,
        n_pca_components="auto",
        pca_variance_threshold=0.95,
        categorical_cols=None,
        cat_sampling="residual",
        cat_temperature=1.0,
        famd_weighting=True,
        round_integers=True,
        clip_continuous=False,
        log_transform="auto",
        latent_noise=0.6,
        activation="tanh",
        direct_link=True,
        random_state=42,
    ):
        super().__init__(
            n_pca_components=n_pca_components,
            pca_variance_threshold=pca_variance_threshold,
            scale=True,
            activation=activation,
            direct_link=direct_link,
            random_state=random_state,
        )
        if cat_sampling not in ("residual", "proba"):
            raise ValueError("cat_sampling must be 'residual' or 'proba'.")
        if cat_temperature <= 0:
            raise ValueError("cat_temperature must be > 0.")
        self.categorical_cols = categorical_cols
        self.cat_sampling = cat_sampling
        self.cat_temperature = cat_temperature
        self.famd_weighting = famd_weighting
        self.round_integers = round_integers
        self.clip_continuous = clip_continuous
        self.log_transform = log_transform
        if latent_noise < 0:
            raise ValueError("latent_noise must be >= 0.")
        self.latent_noise = latent_noise

    # ── schema ────────────────────────────────────────────────────────────────

    def _setup_schema(self, df):
        self.columns_ = list(df.columns)
        self.dtypes_ = df.dtypes.copy()

        if self.categorical_cols is None:
            cat = df.select_dtypes(
                include=["object", "category", "bool", "string"]
            ).columns.tolist()
        else:
            missing = set(self.categorical_cols) - set(df.columns)
            if missing:
                raise ValueError(f"Unknown categorical columns: {missing}")
            cat = list(self.categorical_cols)
        self.cat_cols_ = [c for c in self.columns_ if c in cat]
        self.num_cols_ = [c for c in self.columns_ if c not in cat]

        for c in self.num_cols_:
            if not pd.api.types.is_numeric_dtype(df[c]):
                raise TypeError(
                    f"Column {c!r} is not numeric; list it in categorical_cols."
                )
            if df[c].isna().any():
                raise ValueError(
                    f"Numeric column {c!r} has missing values; impute first."
                )

        self.int_cols_ = [
            c
            for c in self.num_cols_
            if pd.api.types.is_integer_dtype(df[c])
            or pd.api.types.is_bool_dtype(df[c])
        ]
        num = df[self.num_cols_].to_numpy(float)
        self.num_min_ = num.min(0) if len(self.num_cols_) else np.array([])
        self.num_max_ = num.max(0) if len(self.num_cols_) else np.array([])

        if self.log_transform == "auto":
            self.log_cols_ = [
                c for c in self.num_cols_
                if c not in self.int_cols_ and df[c].min() > 0
                and df[c].skew() > 1
            ]
        elif self.log_transform:
            self.log_cols_ = [c for c in self.log_transform
                              if c in self.num_cols_]
            if any(df[c].min() <= 0 for c in self.log_cols_):
                raise ValueError("log_transform columns must be > 0.")
        else:
            self.log_cols_ = []
        self.log_idx_ = [self.num_cols_.index(c) for c in self.log_cols_]

        self.levels_, self.cat_slices_ = {}, {}
        start = len(self.num_cols_)
        for c in self.cat_cols_:
            s = df[c]
            if isinstance(s.dtype, pd.CategoricalDtype):
                lv = list(s.cat.categories)
            else:
                lv = sorted(s.dropna().unique().tolist(), key=str)
            if s.isna().any():
                lv = lv + [_NAN_LEVEL]
            if len(lv) == 0:
                raise ValueError(f"Categorical column {c!r} is empty.")
            self.levels_[c] = lv
            self.cat_slices_[c] = slice(start, start + len(lv))
            start += len(lv)
        self.n_encoded_ = start

    def _encode(self, df):
        """DataFrame -> raw encoded matrix (numeric values | one-hot)."""
        X = np.zeros((len(df), self.n_encoded_))
        if self.num_cols_:
            X[:, : len(self.num_cols_)] = df[self.num_cols_].to_numpy(float)
            if self.log_idx_:
                X[:, self.log_idx_] = np.log(X[:, self.log_idx_])
        for c in self.cat_cols_:
            s = df[c].astype(object).where(df[c].notna(), _NAN_LEVEL)
            lut = {v: i for i, v in enumerate(self.levels_[c])}
            codes = s.map(lut)
            if codes.isna().any():
                bad = s[codes.isna()].unique()[:5]
                raise ValueError(f"Unseen levels in {c!r}: {bad}")
            sl = self.cat_slices_[c]
            X[np.arange(len(df)), sl.start + codes.to_numpy(int)] = 1.0
        return X

    def _relog(self, X_dec):
        """Decoded (original-scale) matrix -> encoded matrix (log applied)."""
        if not self.log_idx_:
            return X_dec
        X = X_dec.copy()
        X[:, self.log_idx_] = np.log(np.maximum(X[:, self.log_idx_], 1e-300))
        return X

    def _to_space(self, X_raw):
        """Raw encoded -> scaled, block-weighted space used by PCA/RVFL."""
        return self.scaler_.transform(X_raw) * self.weights_

    def _from_space(self, Ys):
        return self.scaler_.inverse_transform(Ys / self.weights_)

    def _jitter(self, Z):
        if self.latent_noise <= 0:
            return Z
        return Z + self.latent_noise * self.z_std_ * self.rng.randn(*Z.shape)

    # ── decoding ──────────────────────────────────────────────────────────────

    def _decode_raw(self, preds_s, eps_s, rng):
        """
        Turn predictions + residuals (weighted space) into a *valid* raw
        encoded matrix: exact one-hot blocks, rounded/clipped integers.
        """
        full = self._from_space(preds_s + eps_s)
        out = full.copy()
        nn = len(self.num_cols_)

        if nn:
            num = out[:, :nn]
            if self.log_idx_:
                num[:, self.log_idx_] = np.exp(
                    np.clip(num[:, self.log_idx_], -700, 700))
            for j, c in enumerate(self.num_cols_):
                if c in self.int_cols_ and self.round_integers:
                    num[:, j] = np.clip(
                        np.round(num[:, j]), self.num_min_[j], self.num_max_[j]
                    )
                elif self.clip_continuous:
                    num[:, j] = np.clip(
                        num[:, j], self.num_min_[j], self.num_max_[j]
                    )

        if self.cat_cols_:
            pred_raw = (
                self._from_space(preds_s)
                if self.cat_sampling == "proba"
                else None
            )
            n = len(out)
            for c in self.cat_cols_:
                sl = self.cat_slices_[c]
                k = sl.stop - sl.start
                if self.cat_sampling == "residual":
                    idx = np.argmax(full[:, sl], axis=1)
                else:
                    P = np.clip(pred_raw[:, sl], 0.0, None)
                    if self.cat_temperature != 1.0:
                        P = P ** (1.0 / self.cat_temperature)
                    tot = P.sum(1, keepdims=True)
                    P = np.where(tot > 1e-12, P / np.maximum(tot, 1e-12),
                                 self.cat_marginals_[c][None, :])
                    u = rng.rand(n, 1)
                    idx = (P.cumsum(1) < u).sum(1).clip(0, k - 1)
                block = np.zeros((n, k))
                block[np.arange(n), idx] = 1.0
                out[:, sl] = block
        return out

    def _raw_to_df(self, X):
        data = {}
        for j, c in enumerate(self.num_cols_):
            v = X[:, j]
            if c in self.int_cols_ and self.round_integers:
                if pd.api.types.is_bool_dtype(self.dtypes_[c]):
                    v = v.astype(bool)
                else:
                    v = v.astype(self.dtypes_[c])
            data[c] = v
        for c in self.cat_cols_:
            sl = self.cat_slices_[c]
            lv = np.array(self.levels_[c], dtype=object)
            vals = lv[np.argmax(X[:, sl], axis=1)]
            vals = np.where(vals == _NAN_LEVEL, np.nan, vals)
            dt = self.dtypes_[c]
            if isinstance(dt, pd.CategoricalDtype):
                data[c] = pd.Categorical(vals, dtype=dt)
            elif pd.api.types.is_bool_dtype(dt):
                data[c] = vals.astype(bool)
            else:
                data[c] = pd.Series(vals, dtype=object).astype(dt)
        return pd.DataFrame(data)[self.columns_]

    # ── fit ───────────────────────────────────────────────────────────────────

    def fit(self, df, n_train=None, metric="energy", n_trials=50,
            verbose=True):
        """
        Fit on a pandas DataFrame (a 2-D numpy array is accepted and treated
        as all-numeric).

        metric : 'energy' (default) or 'mmd'.  Energy is the default here
                 because the median-bandwidth MMD is ~0 on one-hot encoded
                 data and gives Optuna almost no signal.
        """
        if not isinstance(df, pd.DataFrame):
            arr = np.asarray(df)
            df = pd.DataFrame(arr.reshape(len(arr), -1))
        df = df.reset_index(drop=True)
        self._setup_schema(df)

        X_raw = self._encode(df)
        n = len(X_raw)
        self.scaler_ = StandardScaler().fit(X_raw)

        w = np.ones(self.n_encoded_)
        self.cat_marginals_ = {}
        for c in self.cat_cols_:
            sl = self.cat_slices_[c]
            k = sl.stop - sl.start
            if self.famd_weighting:
                w[sl] = 1.0 / np.sqrt(k)
            self.cat_marginals_[c] = X_raw[:, sl].mean(0)
        self.weights_ = w
        Ys = self._to_space(X_raw)

        nc = (
            self._auto_nc(Ys)
            if self.n_pca_components == "auto"
            else int(self.n_pca_components)
        )
        nc = max(1, min(nc, Ys.shape[1], n))
        self.pca_ = PCA(n_components=nc, random_state=self.random_state).fit(Ys)
        Z_all = self.pca_.transform(Ys)
        if verbose:
            evr = self.pca_.explained_variance_ratio_.sum()
            print(
                f"  [MixedPCARVFL] {len(self.num_cols_)} numeric, "
                f"{len(self.cat_cols_)} categorical -> {self.n_encoded_} "
                f"encoded cols; {nc} components ({100 * evr:.1f}% var)"
            )

        if n_train is None:
            n_train = n // 2
        idx = self.rng.permutation(n)
        tr, te = idx[:n_train], idx[n_train:]
        Z_train, Y_train, Y_test = Z_all[tr], Ys[tr], Ys[te]
        self.Z_train_ = Z_train
        self.z_std_ = Z_train.std(0)
        n_te = len(te)

        dist = mmd_biased if metric == "mmd" else energy_distance
        cap = 1000  # O(n^2) metrics

        def objective(trial):
            nn_ = trial.suggest_int("n_nodes", 50, 1000, log=True)
            a = trial.suggest_float("alpha", 1e-5, 10.0, log=True)
            m = self._build(nn_, a)
            m.fit(Z_train, Y_train)
            res = Y_train - m.predict(Z_train)
            m_ = min(n_te, cap)
            zi = self.rng.choice(len(Z_train), m_, replace=True)
            ri = self.rng.choice(len(res), m_, replace=True)
            raw = self._decode_raw(m.predict(self._jitter(Z_train[zi])),
                                   res[ri], self.rng)
            sim = self._to_space(self._relog(raw))
            yt = Y_test[self.rng.choice(n_te, m_, replace=False)]
            return dist(yt, sim)

        self.best_params_, best_val = self._tune(objective, n_trials)

        self.model_ = self._build(**self.best_params_)
        self.model_.fit(Z_train, Y_train)
        self.residuals_ = Y_train - self.model_.predict(Z_train)
        self.is_fitted_ = True
        if verbose:
            print(
                f"  [MixedPCARVFL] nodes={self.best_params_['n_nodes']} "
                f"α={self.best_params_['alpha']:.2e} {metric}={best_val:.5f}"
            )
        return self

    # ── sample ────────────────────────────────────────────────────────────────

    def sample(self, n_samples=1, return_array=False):
        """
        Draw n_samples synthetic rows as a DataFrame with the training
        columns, order and dtypes.  return_array=True gives the raw encoded
        matrix (numeric | one-hot) instead.
        """
        if not self.is_fitted_:
            raise RuntimeError("Call fit() before sample().")
        zi = self.rng.choice(len(self.Z_train_), n_samples, replace=True)
        ri = self.rng.choice(len(self.residuals_), n_samples, replace=True)
        raw = self._decode_raw(
            self.model_.predict(self._jitter(self.Z_train_[zi])),
            self.residuals_[ri], self.rng
        )
        return raw if return_array else self._raw_to_df(raw)

    def __repr__(self):
        status = "fitted" if self.is_fitted_ else "not fitted"
        return (
            f"MixedPCARVFLSimulator(cat_sampling={self.cat_sampling!r}, "
            f"famd_weighting={self.famd_weighting}, "
            f"n_pca_components={self.n_pca_components!r}, "
            f"random_state={self.random_state}) [{status}]"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Adequacy report for mixed data
# ─────────────────────────────────────────────────────────────────────────────


def _cramers_v(a, b):
    ct = pd.crosstab(a, b)
    if min(ct.shape) < 2:
        return 0.0
    chi2 = chi2_contingency(ct, correction=False)[0]
    n = ct.to_numpy().sum()
    return float(np.sqrt(chi2 / (n * (min(ct.shape) - 1))))


def _eta(cat, x):
    """Correlation ratio: share of x's variance explained by cat (sqrt)."""
    x = np.asarray(x, float)
    tot = ((x - x.mean()) ** 2).sum()
    if tot < 1e-12:
        return 0.0
    g = pd.Series(x).groupby(np.asarray(cat, dtype=object))
    between = (g.count() * (g.mean() - x.mean()) ** 2).sum()
    return float(np.sqrt(between / tot))


def mixed_adequacy_report(
    real, syn, categorical_cols=None, train=None, alpha=0.05, cap=1000,
    random_state=0, verbose=True,
):
    """
    Compare real and synthetic mixed-type DataFrames.

    Numeric columns : synthe.adequacy_report (KS, AD, moments, correlations).
    Categorical     : per column total-variation distance (TVD) and chi-square
                      homogeneity test; levels never seen in the real data.
    Associations    : mean |Δ Cramér's V| (cat-cat), mean |Δ eta| (cat-num),
                      in addition to the Pearson Frobenius gap (num-num).
    Joint           : MMD and energy distance on the one-hot + standardised
                      encoding (real-data statistics), capped at ``cap`` rows.
    Novelty         : only if ``train`` (the data the simulator was fitted on)
                      is given, and ``real`` is a holdout not used in fitting:
                      exact_copy_syn / exact_copy_real = share of rows whose
                      discrete part (categorical + integer columns) appears
                      verbatim in ``train``;  DCR_ratio = median distance to
                      the closest training record, synthetic / holdout
                      (≈1 is what fresh data looks like, ≪1 = copying).
    """
    real = real.reset_index(drop=True)
    syn = syn.reset_index(drop=True)[real.columns]
    if categorical_cols is None:
        categorical_cols = real.select_dtypes(
            include=["object", "category", "bool", "string"]
        ).columns.tolist()
    cats = [c for c in real.columns if c in categorical_cols]
    nums = [c for c in real.columns if c not in cats]
    rep = {"n_real": len(real), "n_syn": len(syn)}

    if nums:
        num_rep = adequacy_report(
            real[nums].to_numpy(float), syn[nums].to_numpy(float),
            alpha=alpha, verbose=False, random_state=random_state,
        )
        rep["numeric"] = num_rep

    per_cat = {}
    for c in cats:
        r = real[c].astype(object).fillna(_NAN_LEVEL)
        s = syn[c].astype(object).fillna(_NAN_LEVEL)
        lv = sorted(set(r) | set(s), key=str)
        pr = r.value_counts(normalize=True).reindex(lv, fill_value=0).to_numpy()
        ps = s.value_counts(normalize=True).reindex(lv, fill_value=0).to_numpy()
        tvd = 0.5 * np.abs(pr - ps).sum()
        ct = np.vstack([
            r.value_counts().reindex(lv, fill_value=0).to_numpy(),
            s.value_counts().reindex(lv, fill_value=0).to_numpy(),
        ])
        ct = ct[:, ct.sum(0) > 0]
        p = chi2_contingency(ct)[1] if ct.shape[1] > 1 else 1.0
        per_cat[c] = dict(TVD=float(tvd), chi2_p=float(p),
                          unseen_levels=int(len(set(s) - set(r))))
    rep["categorical"] = per_cat
    if cats:
        rep["TVD_mean"] = float(np.mean([v["TVD"] for v in per_cat.values()]))
        pv = np.array([v["chi2_p"] for v in per_cat.values()])
        rep["chi2_reject"] = float((pv < alpha).mean())

    # associations
    def _fill(df, c):
        return df[c].astype(object).fillna(_NAN_LEVEL)

    cv = [
        abs(_cramers_v(_fill(real, a), _fill(real, b))
            - _cramers_v(_fill(syn, a), _fill(syn, b)))
        for i, a in enumerate(cats) for b in cats[i + 1:]
    ]
    rep["cramers_v_mae"] = float(np.mean(cv)) if cv else np.nan
    et = [
        abs(_eta(_fill(real, c), real[x]) - _eta(_fill(syn, c), syn[x]))
        for c in cats for x in nums
    ]
    rep["eta_mae"] = float(np.mean(et)) if et else np.nan

    # joint distance on a common encoding
    enc_real = pd.get_dummies(real.astype({c: object for c in cats}),
                              columns=cats, dummy_na=True, dtype=float)
    enc_syn = pd.get_dummies(syn.astype({c: object for c in cats}),
                             columns=cats, dummy_na=True, dtype=float)
    enc_syn = enc_syn.reindex(columns=enc_real.columns, fill_value=0.0)
    sc = StandardScaler().fit(enc_real.to_numpy())
    rng = np.random.RandomState(random_state)

    def _sub(A):
        return A[rng.choice(len(A), cap, replace=False)] if len(A) > cap else A

    Xr = _sub(sc.transform(enc_real.to_numpy()))
    Xs = _sub(sc.transform(enc_syn.to_numpy()))
    rep["MMD_joint"] = mmd_biased(Xr, Xs)
    rep["Energy_joint"] = energy_distance(Xr, Xs)

    if train is not None:
        from sklearn.neighbors import NearestNeighbors
        train = train.reset_index(drop=True)[real.columns]
        disc = cats + [c for c in nums
                       if pd.api.types.is_integer_dtype(real[c])]

        def _key(d):
            return d[disc].astype(object).fillna("nan").astype(str).agg(
                "|".join, axis=1)

        tk = set(_key(train))
        rep["exact_copy_syn"] = float(_key(syn).isin(tk).mean())
        rep["exact_copy_real"] = float(_key(real).isin(tk).mean())
        enc_tr = pd.get_dummies(train.astype({c: object for c in cats}),
                                columns=cats, dummy_na=True, dtype=float)
        enc_tr = enc_tr.reindex(columns=enc_real.columns, fill_value=0.0)
        nn_ = NearestNeighbors(n_neighbors=1).fit(
            sc.transform(enc_tr.to_numpy()))
        d_s = nn_.kneighbors(Xs)[0].ravel()
        d_r = nn_.kneighbors(Xr)[0].ravel()
        rep["DCR_syn"] = float(np.median(d_s))
        rep["DCR_real"] = float(np.median(d_r))
        rep["DCR_ratio"] = rep["DCR_syn"] / max(rep["DCR_real"], 1e-12)

    if verbose:
        W = 60
        print("─" * W)
        print(f"  Mixed adequacy report (n_real={len(real)}, n_syn={len(syn)},"
              f" {len(nums)} num / {len(cats)} cat)")
        print("─" * W)
        print(f"  Joint MMD (one-hot+std) ↓   {rep['MMD_joint']:.2e}")
        print(f"  Joint energy distance   ↓   {rep['Energy_joint']:.5f}")
        if nums:
            nr = rep["numeric"]
            print(f"  Numeric KS stat (mean)  ↓   {nr['KS_stat']:.4f}")
            print(f"  Numeric std ratio  (≈1)     {nr['std_ratio']:.4f}")
            print(f"  Pearson corr Frobenius  ↓   {nr['corr_frob']:.4f}")
        if cats:
            print(f"  Categorical TVD (mean)  ↓   {rep['TVD_mean']:.4f}")
            print(f"  χ² reject rate          ↓   {rep['chi2_reject']:.3f}"
                  f"  (α={alpha})")
            for c, v in per_cat.items():
                flag = "  UNSEEN LEVELS!" if v["unseen_levels"] else ""
                print(f"     {c:<18} TVD={v['TVD']:.4f}  p={v['chi2_p']:.3f}"
                      f"{flag}")
        print(f"  Cramér's V MAE (cat-cat) ↓  {rep['cramers_v_mae']:.4f}")
        print(f"  Eta MAE (cat-num)       ↓   {rep['eta_mae']:.4f}")
        if train is not None:
            print(f"  Exact copies of train   syn={rep['exact_copy_syn']:.3f}"
                  f"  real={rep['exact_copy_real']:.3f}")
            print(f"  DCR ratio syn/real (≈1)     {rep['DCR_ratio']:.3f}")
        print("─" * W)
    return rep

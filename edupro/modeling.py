"""Models, chronological validation, baselines, empirical-Bayes shrinkage and uncertainty."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import CorrelationFilter

SEED = 42


def make_models() -> dict[str, Pipeline]:
    """Baseline (linear / ridge / lasso) and advanced (RF / GBM) models. Preprocessing is inside the pipeline so
    that the correlation filter and scaler are fit on training data only."""
    def pipe(est):
        return Pipeline([("corr", CorrelationFilter(0.95)), ("scale", StandardScaler()), ("model", est)])
    return {
        "Linear Regression": pipe(LinearRegression()),
        "Ridge": pipe(RidgeCV(alphas=np.logspace(-2, 4, 25))),
        "Lasso": pipe(LassoCV(cv=5, max_iter=20000, random_state=SEED)),
        "Random Forest": pipe(RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.5,
                                                    random_state=SEED, n_jobs=-1)),
        "Gradient Boosting": pipe(GradientBoostingRegressor(n_estimators=150, learning_rate=0.03, max_depth=2,
                                                            subsample=0.8, min_samples_leaf=10, random_state=SEED)),
    }


def metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return {"MAE": float(mean_absolute_error(y, p)),
            "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "R2": float(r2_score(y, p))}


# ---------------------------------------------------------------- empirical-Bayes shrinkage
def eb_weight(hist_n: pd.Series) -> float:
    """Method-of-moments weight on a course's own history (Poisson-Gamma shrinkage).
    var(hist_n) = tau^2 + mean(hist_n)  =>  tau^2 = max(0, var - mean);  w = tau^2 / var."""
    v, mu = float(np.var(hist_n, ddof=1)), float(np.mean(hist_n))
    return 0.0 if v <= 0 else max(0.0, v - mu) / v


def eb_predict(frame: pd.DataFrame) -> np.ndarray:
    """Shrink each course's historical monthly rate toward the platform rate."""
    w = eb_weight(frame.hist_n)
    return w * frame.hist_mean.values + (1 - w) * frame.hist_mean.mean()


# ---------------------------------------------------------------- rolling-origin evaluation
def baseline_predictions(train: pd.DataFrame, test: pd.DataFrame, target: str) -> dict[str, np.ndarray]:
    """Naive benchmarks every ML model must beat."""
    if target == "y_enroll":
        return {
            "Platform mean (baseline)": np.full(len(test), train.y_enroll.mean()),
            "Course historical mean (baseline)": test.hist_mean.values,
            "Last month (baseline)": test.lag1.values,
            "EB shrinkage (recommended)": eb_predict(test),
        }
    price = test.price.values
    return {
        "Price x platform mean (baseline)": price * train.y_enroll.mean(),
        "Course historical mean revenue (baseline)": test.hist_rev_mean.values,
        "Last month revenue (baseline)": price * test.lag1.values,
        "Price x EB shrinkage (recommended)": price * eb_predict(test),
    }


def rolling_origin(panel: pd.DataFrame, feature_cols: list[str], target: str,
                   test_months=(10, 11, 12)) -> pd.DataFrame:
    """Walk-forward validation: for each test month t, train on months < t only. Returns row-level predictions."""
    out = []
    for t in test_months:
        train, test = panel[panel.month < t], panel[panel.month == t]
        res = test[["CourseID", "month", "CourseCategory", "CourseType", "price", target]].copy()
        for name, p in baseline_predictions(train, test, target).items():
            res[name] = p
        for name, mdl in make_models().items():
            m = clone(mdl).fit(train[feature_cols], train[target])
            res[name] = m.predict(test[feature_cols])
        out.append(res)
    return pd.concat(out, ignore_index=True)


def leaderboard(pred: pd.DataFrame, target: str, mask=None) -> pd.DataFrame:
    meta = {"CourseID", "month", "CourseCategory", "CourseType", "price", target}
    d = pred if mask is None else pred[mask]
    rows = []
    for c in [c for c in pred.columns if c not in meta]:
        rows.append({"Model": c, **metrics(d[target], d[c])})
    return pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True)


def bootstrap_skill(pred: pd.DataFrame, target: str, ref: str, n_boot: int = 2000, seed: int = SEED) -> pd.DataFrame:
    """Paired bootstrap (resampling courses) of MAE(model) - MAE(ref). Negative = better than reference.
    If the 95% CI contains 0 the model is not statistically better than the reference."""
    rng = np.random.default_rng(seed)
    meta = {"CourseID", "month", "CourseCategory", "CourseType", "price", target}
    models = [c for c in pred.columns if c not in meta and c != ref]
    courses = pred.CourseID.unique()
    idx = {c: np.where(pred.CourseID.values == c)[0] for c in courses}
    ae_ref = np.abs(pred[target] - pred[ref]).values
    rows = []
    for m in models:
        d = np.abs(pred[target] - pred[m]).values - ae_ref
        per_course = np.array([d[idx[c]].mean() for c in courses])
        boots = np.array([per_course[rng.integers(0, len(courses), len(courses))].mean() for _ in range(n_boot)])
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rows.append({"Model": m, "MAE_diff_vs_ref": float(per_course.mean()), "CI_low": float(lo), "CI_high": float(hi),
                     "Significantly_better": bool(hi < 0), "Significantly_worse": bool(lo > 0)})
    return pd.DataFrame(rows).sort_values("MAE_diff_vs_ref").reset_index(drop=True)


# ---------------------------------------------------------------- cold-start (course attributes only)
def cold_start_cv(X: pd.DataFrame, y: pd.Series, n_repeats: int = 20, n_splits: int = 5):
    """Repeated K-fold CV across the 60 courses. Returns (summary, per_course_abs_error).
    per_course_abs_error holds each course's out-of-fold absolute error averaged over repeats, used for a
    paired bootstrap against the mean baseline."""
    models = {"Mean (baseline)": None, **make_models()}
    rows = {k: [] for k in models}
    abs_err = {k: np.zeros(len(y)) for k in models}
    for r in range(n_repeats):
        kf = KFold(n_splits, shuffle=True, random_state=SEED + r)
        oof = {k: np.zeros(len(y)) for k in models}
        for tr, te in kf.split(X):
            for k, mdl in models.items():
                if mdl is None:
                    oof[k][te] = y.iloc[tr].mean()
                else:
                    oof[k][te] = clone(mdl).fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[te])
        for k in models:
            rows[k].append(metrics(y, oof[k]))
            abs_err[k] += np.abs(y.values - oof[k]) / n_repeats
    out = pd.DataFrame([{"Model": k, **pd.DataFrame(v).mean().to_dict()} for k, v in rows.items()])
    return out.sort_values("MAE").reset_index(drop=True), pd.DataFrame(abs_err)


def bootstrap_vs_mean(abs_err: pd.DataFrame, n_boot: int = 4000, seed: int = SEED) -> pd.DataFrame:
    """Paired bootstrap over courses of MAE(model) - MAE(mean baseline); CI containing 0 = no demonstrated skill."""
    rng = np.random.default_rng(seed)
    n = len(abs_err)
    idx = [rng.integers(0, n, n) for _ in range(n_boot)]
    rows = []
    for k in abs_err.columns:
        if k == "Mean (baseline)":
            continue
        d = (abs_err[k] - abs_err["Mean (baseline)"]).values
        b = np.array([d[i].mean() for i in idx])
        lo, hi = np.percentile(b, [2.5, 97.5])
        rows.append({"Model": k, "MAE_diff_vs_mean": float(d.mean()), "CI_low": float(lo), "CI_high": float(hi),
                     "Significantly_better": bool(hi < 0)})
    return pd.DataFrame(rows).sort_values("MAE_diff_vs_mean").reset_index(drop=True)


def heterogeneity_bound(counts: np.ndarray, grid=None, n_sims: int = 3000, seed: int = SEED) -> dict:
    """What between-course differences could the data hide?  Model: expected annual enrollments
    lambda_c ~ Normal(mu, tau^2), observed n_c ~ Poisson(lambda_c).  Moment estimator of tau^2 is var(n) - mean(n).
    We invert the test: the one-sided 95% upper bound on tau is the largest tau for which the observed estimate
    is still plausible (P[estimate <= observed] >= 0.05).  Also returns the power of the chi-square test."""
    from scipy import stats as st
    rng = np.random.default_rng(seed)
    n = np.asarray(counts, float); k = len(n); mu = n.mean()
    obs = n.var(ddof=1) - n.mean()
    grid = np.arange(0, 41, 1.0) if grid is None else grid
    upper, power_tau = None, {}
    for tau in grid:
        lam = np.clip(rng.normal(mu, tau, size=(n_sims, k)), 1, None)
        sim = rng.poisson(lam)
        est = sim.var(axis=1, ddof=1) - sim.mean(axis=1)
        p_le = float((est <= obs).mean())
        chi = ((sim - sim.mean(axis=1, keepdims=True)) ** 2 / sim.mean(axis=1, keepdims=True)).sum(axis=1)
        power_tau[float(tau)] = float((chi > st.chi2.ppf(0.95, k - 1)).mean())
        if upper is None and p_le < 0.05:
            upper = float(tau)
    tau80 = next((t for t, pw in power_tau.items() if pw >= 0.8), None)
    return {"moment_estimate_tau2": float(obs), "tau_upper95": upper, "tau_for_80pct_power": tau80,
            "mean_annual_enrollments": float(mu)}


# ---------------------------------------------------------------- uncertainty
def simulate_enrollments(lam: np.ndarray, horizon: int, n_sims: int = 5000, overdispersion: float = 1.0,
                         seed: int = SEED) -> np.ndarray:
    """Simulate total enrollments over `horizon` months for each course. Returns (n_sims, n_courses).
    overdispersion>1 uses a Negative-Binomial with var = overdispersion * mean."""
    rng = np.random.default_rng(seed)
    mean = np.asarray(lam, float) * horizon
    if overdispersion <= 1.0001:
        return rng.poisson(mean, size=(n_sims, len(mean)))
    k = mean / (overdispersion - 1)
    p = k / (k + mean)
    return rng.negative_binomial(k, p, size=(n_sims, len(mean)))

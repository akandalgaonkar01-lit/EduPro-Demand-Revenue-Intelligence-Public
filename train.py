"""End-to-end pipeline: python train.py
Reads data/EduPro_Online_Platform.xlsx and writes everything the dashboard and reports use to artifacts/."""
from __future__ import annotations
import json
import warnings
from pathlib import Path

import platform, sys
import sklearn, scipy, matplotlib, pandas, numpy, openpyxl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.inspection import permutation_importance

from edupro.data import load_tables, merged_transactions, validate
from edupro.features import (build_panel, course_level_table, panel_feature_cols, static_feature_cols,
                             prelaunch_feature_cols)
from edupro.simulate import fit_cold_start
from edupro.modeling import (SEED, bootstrap_skill, bootstrap_vs_mean, cold_start_cv, eb_weight, heterogeneity_bound,
                             leaderboard, make_models, metrics, rolling_origin, simulate_enrollments)

warnings.filterwarnings("ignore")
ROOT = Path(__file__).parent
ART = ROOT / "artifacts"
FIG = ART / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .25, "font.size": 9})
BLUE, ORANGE, GREY, GREEN = "#2563eb", "#f97316", "#94a3b8", "#16a34a"


def bh_fdr(p):
    p = np.asarray(p); n = len(p); o = np.argsort(p)
    q = np.empty(n); prev = 1.0
    for rank, i in zip(range(n, 0, -1), o[::-1]):
        prev = min(prev, p[i] * n / rank); q[i] = prev
    return q


def main():
    R: dict = {}
    t = load_tables(ROOT / "data" / "EduPro_Online_Platform.xlsx")
    R["data_quality"] = validate(t)
    tx = merged_transactions(t)
    C, T = t["Courses"], t["Teachers"]
    cats = sorted(C.CourseCategory.unique())

    # ------------------------------------------------------------------ course-level table + EDA
    CL = course_level_table(tx, C)
    scols = static_feature_cols(CL)   # full (incl. post-launch) set, kept only for the leakage-check variant
    pre_cols = prelaunch_feature_cols(CL)
    CL.to_csv(ART / "course_table.csv", index=False)
    tx.groupby("Month").agg(enrollments=("TransactionID", "count"), revenue=("Amount", "sum")) \
        .reset_index().to_csv(ART / "monthly_totals.csv", index=False)
    cat_tbl = CL.groupby("CourseCategory").agg(courses=("CourseID", "count"), paid_courses=("is_paid", "sum"),
                                              enrollments=("enrollments", "sum"), revenue=("revenue", "sum"),
                                              avg_rating=("rating", "mean")).reset_index()
    cat_tbl["revenue_per_enrollment"] = cat_tbl.revenue / cat_tbl.enrollments
    cat_tbl["revenue_share"] = cat_tbl.revenue / cat_tbl.revenue.sum()
    cat_tbl.sort_values("revenue", ascending=False).to_csv(ART / "category_table.csv", index=False)
    cm = tx.groupby(["CourseCategory", "Month"]).agg(enrollments=("TransactionID", "count"),
                                                    revenue=("Amount", "sum")).reset_index()
    cm.to_csv(ART / "category_monthly.csv", index=False)

    # -------- statistical structure of demand (the key finding that drives the modelling design)
    n = CL.enrollments.values
    chi_c = stats.chisquare(n)
    mon = tx.groupby("Month").size().values
    chi_m = stats.chisquare(mon)
    cm_counts = tx.pivot_table(index="CourseID", columns="Month", values="TransactionID", aggfunc="count", fill_value=0)
    disp = float(cm_counts.values.var(ddof=1) / cm_counts.values.mean())
    het = heterogeneity_bound(n)
    R["demand_structure"] = {
        "enroll_mean": float(n.mean()), "enroll_sd": float(n.std(ddof=1)), "enroll_min": int(n.min()),
        "enroll_max": int(n.max()), "poisson_sd_expected": float(np.sqrt(n.mean())),
        "chi2_courses_stat": float(chi_c.statistic), "chi2_courses_p": float(chi_c.pvalue),
        "chi2_months_stat": float(chi_m.statistic), "chi2_months_p": float(chi_m.pvalue),
        "course_month_dispersion": disp,
        "eb_weight_full_year": float(eb_weight(pd.Series(n))),
        "monthly_enroll_min": int(mon.min()), "monthly_enroll_max": int(mon.max()),
        "heterogeneity": het,
    }

    # -------- driver tests (course level, annual enrollments)
    drivers = ["price", "duration", "rating", "level_ord", "is_paid", "t_rating", "t_yoe", "t_match", "t_nteachers"]
    rows = []
    for d in drivers:
        rho, p = stats.spearmanr(CL[d], CL.enrollments)
        rows.append({"feature": d, "spearman_rho": rho, "p_value": p})
    DR = pd.DataFrame(rows)
    DR["q_value_BH"] = bh_fdr(DR.p_value.values)
    DR["significant_after_FDR"] = DR.q_value_BH < 0.05
    DR.to_csv(ART / "driver_tests.csv", index=False)

    groups = {}
    for col in ["CourseCategory", "CourseLevel", "CourseType"]:
        g = [x.enrollments.values for _, x in CL.groupby(col)]
        groups[col] = float(stats.kruskal(*g).pvalue)
    CL["price_band"] = pd.cut(CL.price, [-1, 0, 150, 330, 1e9], labels=["free", "low", "medium", "high"])
    groups["PriceBand"] = float(stats.kruskal(*[x.enrollments.values for _, x in CL.groupby("price_band", observed=True)]).pvalue)
    R["group_tests_kruskal_p"] = groups

    paid = CL[CL.price > 0]
    X = np.log(paid.price.values); Y = np.log(paid.enrollments.values)
    slope = np.polyfit(X, Y, 1)[0]
    rng = np.random.default_rng(SEED)
    bs = [np.polyfit(X[i], Y[i], 1)[0] for i in (rng.integers(0, len(X), len(X)) for _ in range(5000))]
    mw = stats.mannwhitneyu(paid.enrollments, CL[CL.price == 0].enrollments)
    R["price_sensitivity"] = {
        "n_paid_courses": int(len(paid)), "elasticity": float(slope),
        "elasticity_ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
        "paid_mean_enroll": float(paid.enrollments.mean()),
        "free_mean_enroll": float(CL[CL.price == 0].enrollments.mean()),
        "paid_vs_free_mwu_p": float(mw.pvalue),
    }

    # -------- teacher structure
    tc = tx.groupby("TeacherID").size().sort_values(ascending=False)
    cat_match = float(tx.ExpertiseMatch.mean())
    R["teacher_structure"] = {
        "n_teachers": int(len(T)), "top2_share_of_tx": float(tc.iloc[:2].sum() / tc.sum()),
        "top1_tx": int(tc.iloc[0]), "median_tx_per_teacher": float(tc.median()),
        "expertise_match_rate": cat_match,
        "expertise_match_chance_rate": float(1 / len(cats)),
        "teachers_per_course_min": int(tx.groupby("CourseID").TeacherID.nunique().min()),
        "teachers_per_course_max": int(tx.groupby("CourseID").TeacherID.nunique().max()),
        "corr_teacher_rating_vs_volume": float(stats.spearmanr(
            T.set_index("TeacherID").loc[tc.index].TeacherRating, tc.values)[0]),
    }
    teach = T.set_index("TeacherID").join(tc.rename("transactions")).reset_index()
    r1, p1 = stats.spearmanr(teach.TeacherRating, teach.transactions)
    r2, p2 = stats.spearmanr(teach.YearsOfExperience, teach.transactions)
    R["teacher_structure"].update({"rho_rating_vs_volume": float(r1), "p_rating_vs_volume": float(p1),
                                   "rho_experience_vs_volume": float(r2), "p_experience_vs_volume": float(p2)})
    teach.to_csv(ART / "teacher_table.csv", index=False)

    # ------------------------------------------------------------------ panel + rolling-origin backtests
    P = build_panel(tx, C, first_month=4)
    P.to_csv(ART / "panel.csv", index=False)
    fcols = panel_feature_cols(P)                              # primary: NO year-end rating features
    fcols_r = panel_feature_cols(P, include_rating=True)       # sensitivity only
    R["panel"] = {"rows": int(len(P)), "n_features": len(fcols), "n_features_with_rating": len(fcols_r),
                  "train_first_month": 4, "test_months": [10, 11, 12]}

    # (1) Enrollment demand
    pe = rolling_origin(P, fcols, "y_enroll")
    pe.to_csv(ART / "backtest_enrollment_rows.csv", index=False)
    lb_e = leaderboard(pe, "y_enroll"); lb_e.to_csv(ART / "leaderboard_enrollment.csv", index=False)
    sk_e = bootstrap_skill(pe, "y_enroll", "Platform mean (baseline)"); sk_e.to_csv(ART / "skill_enrollment.csv", index=False)

    # (2) Revenue per course
    pr = rolling_origin(P, fcols, "y_revenue")
    pr.to_csv(ART / "backtest_revenue_rows.csv", index=False)
    lb_r_all = leaderboard(pr, "y_revenue"); lb_r_all.to_csv(ART / "leaderboard_revenue_all.csv", index=False)
    lb_r_paid = leaderboard(pr, "y_revenue", mask=pr.price > 0); lb_r_paid.to_csv(ART / "leaderboard_revenue_paid.csv", index=False)
    sk_r = bootstrap_skill(pr[pr.price > 0], "y_revenue", "Price x platform mean (baseline)")
    sk_r.to_csv(ART / "skill_revenue_paid.csv", index=False)

    # (3) Category revenue = sum of course-level predictions
    meta = {"CourseID", "month", "CourseCategory", "CourseType", "price", "y_revenue"}
    rev_models = [c for c in pr.columns if c not in meta]
    catp = pr.groupby(["CourseCategory", "month"])[["y_revenue"] + rev_models].sum().reset_index()
    catp.to_csv(ART / "backtest_category_rows.csv", index=False)
    rows = []
    for mname in rev_models:
        mt = metrics(catp.y_revenue, catp[mname])
        mask = catp.y_revenue > 0
        mt["WAPE_%"] = float(100 * np.abs(catp.y_revenue - catp[mname]).sum() / catp.y_revenue.sum())
        rows.append({"Model": mname, **mt})
    lb_c = pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True)
    lb_c.to_csv(ART / "leaderboard_category.csv", index=False)

    # Best / recommended names
    best_enroll_ml = lb_e[~lb_e.Model.str.contains("baseline|recommended")].iloc[0].Model
    R["backtest"] = {
        "best_enrollment_model_overall": lb_e.iloc[0].Model,
        "best_ml_enrollment_model": best_enroll_ml,
        "ml_models_significantly_better_than_platform_mean": sk_e[sk_e.Significantly_better].Model.tolist(),
        "ml_models_significantly_worse_than_platform_mean": sk_e[sk_e.Significantly_worse].Model.tolist(),
        "revenue_models_significantly_better_than_price_x_mean": sk_r[sk_r.Significantly_better].Model.tolist(),
        "best_revenue_paid_model": lb_r_paid.iloc[0].Model,
        "best_category_model": lb_c.iloc[0].Model,
    }

    # ------------------------------------------------------------------ cold-start model (new course)
    rating_cols = ["rating"] + [c for c in CL.columns if c.startswith("rtier_")]
    sets = {"A. Pre-launch only (price, duration, level, category)": pre_cols,
            "B. A + course rating (post-launch; sensitivity only)": pre_cols + rating_cols,
            "C. Full set incl. historical instructor mix (NOT available pre-launch; leakage check)": scols}
    cs_rows, errs = [], {}
    for name, cols in sets.items():
        summ, err = cold_start_cv(CL[cols], CL.monthly_rate)
        summ.insert(0, "FeatureSet", name); cs_rows.append(summ); errs[name] = err
    cs_all = pd.concat(cs_rows, ignore_index=True); cs_all.to_csv(ART / "cold_start_cv.csv", index=False)
    prim = list(sets)[0]
    skill_cs = bootstrap_vs_mean(errs[prim]); skill_cs.to_csv(ART / "cold_start_skill.csv", index=False)
    cs = cs_all[cs_all.FeatureSet == prim].reset_index(drop=True)
    ridge_sig = bool(skill_cs[skill_cs.Model == "Ridge"].Significantly_better.iloc[0])
    deploy = "ridge" if ridge_sig else "platform_mean"
    anyml_sig = skill_cs[skill_cs.Significantly_better].Model.tolist()
    bundle = fit_cold_start(CL, deploy)
    R["cold_start"] = {"primary_feature_set": prim, "n_features_prelaunch": len(pre_cols), "n_courses": int(len(CL)),
                       "baseline_mae": float(cs[cs.Model == "Mean (baseline)"].MAE.iloc[0]),
                       "best_model": cs.iloc[0].Model, "best_r2_excl_baseline": float(cs[cs.Model != "Mean (baseline)"].R2.max()),
                       "models_significantly_better_than_mean": anyml_sig, "deployed_mode": deploy,
                       "ridge_alpha": float(bundle["model"].named_steps["model"].alpha_)}
    coef = pd.Series(bundle["model"].named_steps["model"].coef_, index=bundle["model"].named_steps["corr"].keep_)
    coef.rename("std_coef").sort_values(key=abs, ascending=False).to_csv(ART / "ridge_coefficients.csv")

    # sensitivity: adding the year-end rating snapshot (look-ahead) to the monthly models
    pe2 = rolling_origin(P, fcols_r, "y_enroll"); lb_e2 = leaderboard(pe2, "y_enroll")
    lb_e2.to_csv(ART / "leaderboard_enrollment_with_rating.csv", index=False)
    R["backtest"]["with_rating_best"] = lb_e2.iloc[0].Model
    R["backtest"]["with_rating_best_ml"] = lb_e2[~lb_e2.Model.str.contains("baseline|recommended")].iloc[0].Model
    R["backtest"]["with_rating_best_ml_mae"] = float(lb_e2[~lb_e2.Model.str.contains("baseline|recommended")].iloc[0].MAE)

    # ------------------------------------------------------------------ feature importance
    tr, te = P[P.month < 10], P[P.month >= 10]
    imp_rows = []
    for tgt, label in [("y_enroll", "Enrollment"), ("y_revenue", "Revenue")]:
        gb = clone(make_models()["Gradient Boosting"]).fit(tr[fcols], tr[tgt])
        pi = permutation_importance(gb, te[fcols], te[tgt], n_repeats=30, random_state=SEED,
                                    scoring="neg_mean_absolute_error")
        for f, m, s in zip(fcols, pi.importances_mean, pi.importances_std):
            imp_rows.append({"target": label, "feature": f, "importance_MAE_increase": m, "std": s})
    IMP = pd.DataFrame(imp_rows)
    IMP.to_csv(ART / "permutation_importance.csv", index=False)

    # ------------------------------------------------------------------ forecasts (Jan-Mar 2026 + parameters)
    lam = CL.monthly_rate.values
    w = eb_weight(CL.enrollments)
    CL["lambda_month"] = w * CL.monthly_rate + (1 - w) * CL.monthly_rate.mean()
    fc = CL[["CourseID", "CourseName", "CourseCategory", "CourseType", "CourseLevel", "price", "rating",
             "monthly_rate", "lambda_month"]].copy()
    fc["rev_per_month"] = fc.price * fc.lambda_month
    fc.to_csv(ART / "forecast_params.csv", index=False)
    sims = simulate_enrollments(fc.lambda_month.values, 3, 10000, overdispersion=max(1.0, disp))
    rev_sims = sims * fc.price.values
    fc["enroll_3m"] = sims.mean(0); fc["enroll_3m_lo"] = np.percentile(sims, 10, 0); fc["enroll_3m_hi"] = np.percentile(sims, 90, 0)
    fc["rev_3m"] = rev_sims.mean(0); fc["rev_3m_lo"] = np.percentile(rev_sims, 10, 0); fc["rev_3m_hi"] = np.percentile(rev_sims, 90, 0)
    fc.to_csv(ART / "forecast_3m.csv", index=False)
    cat_rev = pd.DataFrame(rev_sims, columns=fc.CourseID).T.join(fc.set_index("CourseID").CourseCategory).groupby("CourseCategory").sum().T
    cf = pd.DataFrame({"revenue_3m": cat_rev.mean(), "lo": cat_rev.quantile(.1), "hi": cat_rev.quantile(.9)}).reset_index()
    cf.to_csv(ART / "forecast_category_3m.csv", index=False)
    R["forecast"] = {"platform_enroll_per_month": float(fc.lambda_month.sum()),
                     "platform_revenue_per_month": float(fc.rev_per_month.sum()),
                     "platform_revenue_3m": float(rev_sims.sum(1).mean()),
                     "platform_revenue_3m_80pct": [float(np.percentile(rev_sims.sum(1), 10)), float(np.percentile(rev_sims.sum(1), 90))]}

    # monetisation what-if inputs
    free = CL[(CL.price == 0)].copy()
    free["monthly_rate"] = free.lambda_month
    R["monetisation"] = {"median_paid_price": float(paid.price.median()),
                         "free_courses": int(len(free)), "free_courses_rating_ge_4": int((free.rating >= 4).sum())}

    # ------------------------------------------------------------------ figures
    ms = pd.read_csv(ART / "monthly_totals.csv")
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].bar(ms.Month, ms.enrollments, color=BLUE); ax[0].set_title("Monthly enrollments (2025)"); ax[0].set_xlabel("Month")
    ax[1].plot(ms.Month, ms.revenue / 1000, marker="o", color=ORANGE); ax[1].set_title("Monthly revenue (₹ thousand)")
    ax[1].set_xlabel("Month"); ax[1].set_ylim(0)
    fig.tight_layout(); fig.savefig(FIG / "fig1_monthly.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.hist(n, bins=14, color=BLUE, alpha=.8, density=True, label="Observed (60 courses)")
    xs = np.arange(n.min() - 10, n.max() + 10)
    ax.plot(xs, stats.norm.pdf(xs, n.mean(), np.sqrt(n.mean())), color=ORANGE, lw=2,
            label="Expected if all courses had the same rate\n(pure sampling noise)")
    ax.set_title(f"Course enrollments vs. identical-demand benchmark (χ² p = {chi_c.pvalue:.2f})")
    ax.set_xlabel("Enrollments per course (2025)"); ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout(); fig.savefig(FIG / "fig2_demand_uniform.png"); plt.close(fig)

    ct = cat_tbl.sort_values("revenue")
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.barh(ct.CourseCategory, ct.revenue / 1000, color=BLUE); ax.set_title("2025 revenue by category (₹ thousand)")
    fig.tight_layout(); fig.savefig(FIG / "fig3_category_revenue.png"); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for typ, col in [("Free", GREY), ("Paid", ORANGE)]:
        d = CL[CL.CourseType == typ]; ax[0].scatter(d.price, d.enrollments, c=col, label=typ, s=28)
    ax[0].set_xlabel("Course price (₹)"); ax[0].set_ylabel("2025 enrollments"); ax[0].set_title("Price vs. demand"); ax[0].legend()
    ax[1].scatter(CL.rating, CL.enrollments, c=BLUE, s=28); ax[1].set_xlabel("Course rating"); ax[1].set_title(
        f"Rating vs. demand (ρ={DR.set_index('feature').loc['rating','spearman_rho']:.2f}, FDR q={DR.set_index('feature').loc['rating','q_value_BH']:.2f})")
    fig.tight_layout(); fig.savefig(FIG / "fig4_price_rating.png"); plt.close(fig)

    def bar_lb(lb, metric, title, fname, lo_is_better=True):
        d = lb.sort_values(metric, ascending=not lo_is_better if False else True)
        fig, ax = plt.subplots(figsize=(7, 3.6))
        colors = [GREEN if "recommended" in m else GREY if "baseline" in m else BLUE for m in d.Model]
        ax.barh(d.Model[::-1], d[metric][::-1], color=colors[::-1]); ax.set_title(title); ax.set_xlabel(metric)
        fig.tight_layout(); fig.savefig(FIG / fname); plt.close(fig)
    bar_lb(lb_e, "MAE", "Enrollment backtest (Oct–Dec 2025): MAE, lower is better", "fig5_enrollment_leaderboard.png")
    bar_lb(lb_r_paid, "MAE", "Paid-course revenue backtest: MAE (₹), lower is better", "fig6_revenue_leaderboard.png")

    cc = catp[catp.month >= 10].groupby("CourseCategory")[["y_revenue", "Price x EB shrinkage (recommended)"]].sum().reset_index()
    fig, ax = plt.subplots(figsize=(8, 3.5)); xx = np.arange(len(cc)); wd = .38
    ax.bar(xx - wd / 2, cc.y_revenue / 1000, wd, label="Actual (Oct–Dec)", color=BLUE)
    ax.bar(xx + wd / 2, cc["Price x EB shrinkage (recommended)"] / 1000, wd, label="Predicted", color=ORANGE)
    ax.set_xticks(xx); ax.set_xticklabels(cc.CourseCategory, rotation=40, ha="right"); ax.set_ylabel("₹ thousand")
    ax.set_title("Category revenue: backtest actual vs. predicted"); ax.legend()
    fig.tight_layout(); fig.savefig(FIG / "fig7_category_backtest.png"); plt.close(fig)

    for tgt, fname, title in [("Enrollment", "fig8_importance_enrollment.png", "Permutation importance — enrollment model"),
                              ("Revenue", "fig9_importance_revenue.png", "Permutation importance — revenue model")]:
        d = IMP[IMP.target == tgt].nlargest(10, "importance_MAE_increase").iloc[::-1]
        fig, ax = plt.subplots(figsize=(6.5, 3.4))
        ax.barh(d.feature, d.importance_MAE_increase, xerr=d["std"], color=BLUE); ax.axvline(0, color="k", lw=.8)
        ax.set_title(title + " (MAE increase when shuffled)"); fig.tight_layout(); fig.savefig(FIG / fname); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.6))
    cf2 = cf.sort_values("revenue_3m")
    ax.barh(cf2.CourseCategory, cf2.revenue_3m / 1000, xerr=[(cf2.revenue_3m - cf2.lo) / 1000, (cf2.hi - cf2.revenue_3m) / 1000],
            color=BLUE, capsize=2); ax.set_title("Forecast Jan–Mar 2026 revenue by category (₹ thousand, 80% interval)")
    fig.tight_layout(); fig.savefig(FIG / "fig10_category_forecast.png"); plt.close(fig)

    R["environment"] = {"python": platform.python_version(), "scikit-learn": sklearn.__version__, "pandas": pandas.__version__,
                        "numpy": numpy.__version__, "scipy": scipy.__version__, "matplotlib": matplotlib.__version__,
                        "openpyxl": openpyxl.__version__}
    (ART / "results.json").write_text(json.dumps(R, indent=2, default=float))
    print(json.dumps(R, indent=2, default=float))
    print("\nENROLLMENT\n", lb_e.round(3).to_string()); print("\nSKILL vs platform mean\n", sk_e.round(3).to_string())
    print("\nREVENUE(paid)\n", lb_r_paid.round(1).to_string()); print("\nREV SKILL\n", sk_r.round(1).to_string())
    print("\nCATEGORY\n", lb_c.round(1).to_string()); print("\nCOLD START\n", cs_all.round(3).to_string()); print(skill_cs.round(3).to_string()); print(R["demand_structure"]["heterogeneity"]); print(lb_e2.round(3).head(4)); print(R["panel"])
    print("\nDRIVERS\n", DR.round(3).to_string())


if __name__ == "__main__":
    main()

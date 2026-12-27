"""EduPro Course Demand & Revenue Intelligence - Streamlit dashboard.
Run:  python train.py   (once)   then   streamlit run app.py"""
from __future__ import annotations
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from edupro.modeling import simulate_enrollments
from edupro.simulate import fit_cold_start, predict_monthly_rate, scenario_revenue

ART = Path(__file__).parent / "artifacts"
st.set_page_config(page_title="EduPro Demand & Revenue Intelligence", page_icon="📈", layout="wide")


BLUE, ORANGE, GREY = "#2563eb", "#f97316", "#94a3b8"
st.markdown("""
<style>
 .block-container {padding-top: 2rem; max-width: 1250px;}
 h1 {font-weight: 700; letter-spacing: -0.5px; margin-bottom: 0.1rem;}
 div[data-testid="stMetric"] {background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; padding: 12px 16px;}
 .subtitle {color: #475569; margin-bottom: 1.2rem; font-size: 0.98rem;}
 section[data-testid="stSidebar"] {background: #f1f5f9;}
</style>
""", unsafe_allow_html=True)


def header(title, subtitle=""):
    st.title(title)
    if subtitle:
        st.markdown(f'<div class="subtitle">{subtitle}</div>', unsafe_allow_html=True)


@st.cache_data
def csv(name):
    return pd.read_csv(ART / name)


@st.cache_data
def results():
    return json.loads((ART / "results.json").read_text())


@st.cache_resource
def bundle():
    """Fit the (instant, 60-row) pre-launch model at start-up instead of unpickling a file: no scikit-learn
    version mismatch is possible."""
    return fit_cold_start(csv("course_table.csv"), results()["cold_start"]["deployed_mode"])


if not (ART / "results.json").exists():
    st.error("Artifacts not found. Run `python train.py` first.")
    st.stop()

R = results()
CUR = "₹"  # currency symbol assumed; the workbook does not state a currency
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

st.sidebar.title("📈 EduPro Intelligence")
page = st.sidebar.radio("Module", [
    "1. Overview", "2. Demand prediction", "3. Revenue forecast", "4. Category comparison",
    "5. Feature importance explorer", "6. Scenario simulator", "7. Model evaluation & data quality"])
st.sidebar.caption("Source: EduPro_Online_Platform.xlsx only (Jan 1 – Dec 30, 2025). No external or synthetic data. "
                   f"Currency shown as {CUR} (not stated in the file).")

ds, ps, cs = R["demand_structure"], R["price_sensitivity"], R["cold_start"]


het = ds["heterogeneity"]


def honesty_banner():
    st.info(
        f"**How to read these forecasts.** We found no evidence that course demand differs beyond random variation "
        f"(χ² p = {ds['chi2_courses_p']:.2f}). This does not prove demand is identical, but the data are only "
        f"compatible with between-course differences of up to about ±{het['tau_upper95']:.0f} enrollments a year "
        f"({het['tau_upper95'] / het['mean_annual_enrollments']:.0%} of the average). No ML model significantly beat a "
        f"platform-average baseline in a three-month backtest, so enrollment forecasts are shrunk toward that average. "
        f"Revenue differences between courses come almost entirely from price.")


# ======================================================================= 1
if page.startswith("1"):
    header("EduPro: Course Demand & Revenue Intelligence", "2025 performance, revenue concentration and what can (and cannot) be forecast from this dataset")
    cl, ms = csv("course_table.csv"), csv("monthly_totals.csv")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("2025 revenue", f"{CUR}{cl.revenue.sum():,.0f}")
    c2.metric("2025 enrollments", f"{int(cl.enrollments.sum()):,}")
    c3.metric("Enrollments that were paid", f"{cl[cl.price > 0].enrollments.sum() / cl.enrollments.sum():.0%}")
    c4.metric("Revenue / enrollment", f"{CUR}{cl.revenue.sum() / cl.enrollments.sum():,.0f}")
    honesty_banner()
    a, b = st.columns(2)
    ms["Month"] = ms.Month.map(lambda m: f"{m:02d} {MONTHS[m - 1]}")
    a.subheader("Monthly enrollments"); a.bar_chart(ms.set_index("Month").enrollments)
    b.subheader(f"Monthly revenue ({CUR})"); b.line_chart(ms.set_index("Month").revenue)
    st.subheader("Revenue concentration")
    cat = csv("category_table.csv")
    top3 = cat.nlargest(3, "revenue")
    st.write(f"**{', '.join(top3.CourseCategory)}** generate {top3.revenue_share.sum():.0%} of revenue. "
             f"{int((cl.price == 0).sum())} of {len(cl)} courses are free and account for "
             f"{cl[cl.price == 0].enrollments.sum() / cl.enrollments.sum():.0%} of enrollments but none of the revenue.")
    st.bar_chart(cat.set_index("CourseCategory").revenue, color=BLUE)

# ======================================================================= 2
elif page.startswith("2"):
    header("Course demand prediction", "Expected enrollments per course with prediction intervals")
    honesty_banner()
    fp = csv("forecast_params.csv")
    c1, c2, c3 = st.columns(3)
    horizon = c1.slider("Forecast horizon (months)", 1, 6, 3)
    cats = ["All"] + sorted(fp.CourseCategory.unique())
    cat = c2.selectbox("Category", cats)
    interval = c3.selectbox("Prediction interval", ["80%", "90%", "95%"])
    lo_q, hi_q = {"80%": (10, 90), "90%": (5, 95), "95%": (2.5, 97.5)}[interval]
    sims = simulate_enrollments(fp.lambda_month.values, horizon, 4000, overdispersion=max(1.0, ds["course_month_dispersion"]))
    fp["Expected enrollments"] = sims.mean(0)
    fp["Low"] = np.percentile(sims, lo_q, 0)
    fp["High"] = np.percentile(sims, hi_q, 0)
    v = fp if cat == "All" else fp[fp.CourseCategory == cat]
    st.caption("Expected enrollments = empirical-Bayes shrinkage of each course's history toward the platform average, "
               "with Poisson/negative-binomial simulation for the interval.")
    st.bar_chart(v.assign(Course=v.CourseName + " (" + v.CourseID + ")").set_index("Course")[["Expected enrollments"]], color=BLUE)
    st.dataframe(v[["CourseID", "CourseName", "CourseCategory", "CourseLevel", "CourseType", "Expected enrollments", "Low", "High"]]
                 .round(1).sort_values("Expected enrollments", ascending=False), hide_index=True)
    st.subheader("Platform total")
    tot = sims.sum(1)
    st.metric(f"Expected enrollments in next {horizon} month(s)", f"{tot.mean():,.0f}",
              f"{interval} range {np.percentile(tot, lo_q):,.0f} – {np.percentile(tot, hi_q):,.0f}", delta_color="off")
    with st.expander("Backtest: model leaderboard (Oct–Dec 2025, walk-forward)"):
        st.dataframe(csv("leaderboard_enrollment.csv").round(3), hide_index=True)

# ======================================================================= 3
elif page.startswith("3"):
    header("Revenue forecast", "Course and category revenue = price × expected enrollments")
    fp = csv("forecast_params.csv")
    c1, c2 = st.columns(2)
    horizon = c1.slider("Forecast horizon (months)", 1, 6, 3)
    level = c2.radio("Level", ["Category", "Course"], horizontal=True)
    sims = simulate_enrollments(fp.lambda_month.values, horizon, 4000, overdispersion=max(1.0, ds["course_month_dispersion"]))
    rev = sims * fp.price.values
    if level == "Category":
        df = pd.DataFrame(rev, columns=fp.CourseID).T.join(fp.set_index("CourseID").CourseCategory).groupby("CourseCategory").sum().T
        out = pd.DataFrame({"Expected revenue": df.mean(), "Low (80%)": df.quantile(.1), "High (80%)": df.quantile(.9)})
        st.bar_chart(out["Expected revenue"], color=BLUE); st.dataframe(out.round(0))
    else:
        out = fp[["CourseID", "CourseName", "CourseCategory", "price"]].copy()
        out["Expected revenue"] = rev.mean(0); out["Low (80%)"] = np.percentile(rev, 10, 0); out["High (80%)"] = np.percentile(rev, 90, 0)
        out = out[out.price > 0].sort_values("Expected revenue", ascending=False)
        st.caption("Free courses (₹0) are excluded; they generate no revenue.")
        st.bar_chart(out.assign(Course=out.CourseName + " (" + out.CourseID + ")").set_index("Course")["Expected revenue"], color=BLUE); st.dataframe(out.round(0), hide_index=True)
    tot = rev.sum(1)
    st.metric(f"Platform revenue, next {horizon} month(s)", f"{CUR}{tot.mean():,.0f}",
              f"80% range {CUR}{np.percentile(tot, 10):,.0f} – {CUR}{np.percentile(tot, 90):,.0f}", delta_color="off")
    st.warning("The forecast is flat by construction: with one year of history there is no reliable evidence of "
               f"seasonality (monthly enrollment varied {R['demand_structure']['monthly_enroll_min']}–"
               f"{R['demand_structure']['monthly_enroll_max']}), and no trend can be estimated.")
    st.subheader("Backtest accuracy (Oct–Dec 2025)")
    t1, t2 = st.tabs(["Course revenue (paid courses)", "Category revenue"])
    t1.dataframe(csv("leaderboard_revenue_paid.csv").round(2), hide_index=True)
    t2.dataframe(csv("leaderboard_category.csv").round(2), hide_index=True)
    bt = csv("backtest_category_rows.csv")
    pick = st.selectbox("Backtest chart: category", sorted(bt.CourseCategory.unique()), index=0)
    d = bt[bt.CourseCategory == pick].set_index("month")[["y_revenue", "Price x EB shrinkage (recommended)"]]
    d.columns = ["Actual", "Predicted"]; st.line_chart(d)

# ======================================================================= 4
elif page.startswith("4"):
    header("Category-level comparison", "Demand, revenue and monetisation by course category")
    cat, cm = csv("category_table.csv"), csv("category_monthly.csv")
    metric = st.selectbox("Metric", ["enrollments", "revenue", "revenue_per_enrollment", "avg_rating", "paid_courses"])
    st.bar_chart(cat.set_index("CourseCategory")[metric], color=BLUE)
    st.dataframe(cat.round(2), hide_index=True)
    sel = st.multiselect("Monthly trend", sorted(cm.CourseCategory.unique()), default=["Artificial Intelligence", "Business"])
    mm = st.radio("Measure", ["enrollments", "revenue"], horizontal=True)
    if sel:
        pv = cm[cm.CourseCategory.isin(sel)].pivot(index="Month", columns="CourseCategory", values=mm)
        st.line_chart(pv)
    st.caption(f"Kruskal-Wallis test of enrollments across categories: p = {R['group_tests_kruskal_p']['CourseCategory']:.2f} "
               "(no significant difference in demand). Revenue differences reflect how many courses are paid and at what price.")

# ======================================================================= 5
elif page.startswith("5"):
    header("Feature importance explorer", "Which attributes are associated with demand and revenue, and how strongly")
    t1, t2, t3, t4 = st.tabs(["Statistical drivers", "Model importance", "Ridge coefficients", "Price sensitivity"])
    with t1:
        dr = csv("driver_tests.csv")
        st.dataframe(dr.round(3), hide_index=True)
        st.markdown("Each feature vs. 2025 enrollments across 60 courses (Spearman). **q-value** corrects for testing 9 features at once. "
                    "Course rating has a nominal p ≈ 0.03 but does not survive correction, so treat it as a lead worth monitoring, not a proven driver.")
        st.write({k: round(v, 3) for k, v in R["group_tests_kruskal_p"].items()})
    with t2:
        tgt = st.radio("Target", ["Enrollment", "Revenue"], horizontal=True)
        imp = csv("permutation_importance.csv"); imp = imp[imp.target == tgt].nlargest(12, "importance_MAE_increase")
        st.bar_chart(imp.set_index("feature").importance_MAE_increase, color=BLUE)
        st.caption("Increase in out-of-sample MAE when the feature is shuffled (gradient boosting, trained on Apr–Sep, tested Oct–Dec; year-end rating features excluded). "
                   "Values near zero or negative mean the model gains nothing from the feature.")
    with t3:
        co = csv("ridge_coefficients.csv"); co.columns = ["feature", "standardised_coef"]
        st.bar_chart(co.head(15).set_index("feature"), color=BLUE); st.caption(f"Cold-start ridge (α = {cs['ridge_alpha']:.0f}, chosen by CV). Heavy shrinkage = little signal.")
    with t4:
        e = ps
        st.metric("Estimated price elasticity of enrollment", f"{e['elasticity']:.3f}",
                  f"95% CI {e['elasticity_ci95'][0]:.3f} to {e['elasticity_ci95'][1]:.3f}", delta_color="off")
        st.write(f"Paid courses average {e['paid_mean_enroll']:.1f} enrollments vs {e['free_mean_enroll']:.1f} for free "
                 f"(Mann-Whitney p = {e['paid_vs_free_mwu_p']:.2f}). The data show no measurable demand loss from higher prices, "
                 "but this is observational across only 22 paid courses and is **not** proof that raising prices is risk-free.")
        cl = csv("course_table.csv"); pc = cl[cl.price > 0]
        fig, ax = plt.subplots(figsize=(6, 3)); ax.scatter(pc.price, pc.enrollments); ax.set_xlabel("Price"); ax.set_ylabel("2025 enrollments")
        st.pyplot(fig)

# ======================================================================= 6
elif page.startswith("6"):
    header("Scenario simulator", "Explore price and design what-ifs for an existing or planned course")
    b = bundle(); cl = csv("course_table.csv")
    if b["deploy"] != "ridge":
        st.warning(
            f"**No-skill mode.** A model using only pre-launch attributes (price, duration, level, category) did not beat "
            f"the platform-average baseline in cross-validation (best R² = {cs['best_r2_excl_baseline']:.2f}; no model "
            f"significantly better). Expected enrollments are therefore the platform average for any combination of these "
            f"inputs. Revenue still responds to price, and the elasticity slider lets you stress-test demand loss.")
    start = st.selectbox("Start from", ["New course"] + cl.CourseName.tolist())
    if start != "New course":
        r = cl[cl.CourseName == start].iloc[0]
        d = dict(price=float(r.price), duration=float(r.duration), level=r.CourseLevel, category=r.CourseCategory)
    else:
        d = dict(price=250.0, duration=25.0, level="Beginner", category="Programming")
    cats = sorted(b["categories"]); lv = ["Beginner", "Intermediate", "Advanced"]
    i1, i2, i3 = st.columns(3)
    price = i1.slider(f"Course price ({CUR})", 0, 600, int(round(d["price"])), 10)
    duration = i1.slider("Duration (hours)", 1, 60, int(round(d["duration"])))
    level = i2.selectbox("Level", lv, index=lv.index(d["level"]))
    category = i2.selectbox("Category", cats, index=cats.index(d["category"]))
    horizon = i3.slider("Horizon (months)", 1, 12, 3)
    el = i3.slider("Assumed price elasticity", -1.5, 0.0, 0.0, 0.05,
                   help=f"Data estimate: {ps['elasticity']:.3f} (95% CI {ps['elasticity_ci95'][0]:.3f} to {ps['elasticity_ci95'][1]:.3f}). "
                        "Move left to stress-test a demand drop when price rises.")
    base_kw = dict(price=d["price"], duration=d["duration"], level=d["level"], category=d["category"])
    scen_kw = dict(price=price, duration=duration, level=level, category=category)
    rb, rs = predict_monthly_rate(b, **base_kw), predict_monthly_rate(b, **scen_kw)
    ref = d["price"] if d["price"] > 0 else float(R["monetisation"]["median_paid_price"])
    sb = scenario_revenue(rb, d["price"], ref, el, horizon); ss = scenario_revenue(rs, price, ref, el, horizon)
    k1, k2, k3 = st.columns(3)
    k1.metric("Expected enrollments", f"{ss['enrollments']:.0f}", f"{ss['enrollments'] - sb['enrollments']:+.1f} vs baseline")
    k2.metric(f"Expected revenue ({CUR})", f"{ss['revenue']:,.0f}", f"{ss['revenue'] - sb['revenue']:+,.0f} vs baseline")
    k3.metric("Price per enrollment", f"{CUR}{price:,.0f}")
    sim = np.random.default_rng(1).poisson(max(ss["enrollments"], 0), 5000) * price
    st.caption(f"80% interval from random enrollment variation alone: {CUR}{np.percentile(sim, 10):,.0f} – {CUR}{np.percentile(sim, 90):,.0f}. "
               "Uncertainty about the demand level itself is additional.")
    grid = np.arange(0, 601, 20)
    curve = pd.Series([scenario_revenue(rs, p, ref, el, horizon)["revenue"] for p in grid], index=grid, name="Expected revenue")
    st.subheader("Revenue vs. price (other inputs fixed)"); st.line_chart(curve, color=ORANGE)
    if el == 0:
        st.caption("At zero elasticity revenue rises linearly with price. That is the data's weak verdict on 22 paid courses, "
                   "not a recommendation to charge an arbitrarily high price. Use the slider to test downside risk.")
    with st.expander("Why are course rating and instructor inputs not in the simulator?"):
        ts = R["teacher_structure"]
        st.markdown(
            "- **Course rating** accrues from learners *after* launch, so it is not known when planning a new course.\n"
            "- **Instructor attributes**: the dataset links every course to 7–30 teachers through transactions, with two teachers "
            f"on {ts['top2_share_of_tx']:.0%} of them. There is no clean course-instructor assignment from which to learn an "
            "instructor effect for a specific planned hire.\n"
            f"- At teacher level, enrollment volume shows no relationship with rating (ρ = {ts['rho_rating_vs_volume']:.2f}, "
            f"p = {ts['p_rating_vs_volume']:.2f}) or experience (ρ = {ts['rho_experience_vs_volume']:.2f}, p = {ts['p_experience_vs_volume']:.2f}). "
            "Volume is dominated by a few hub teachers, so this is weak evidence, not proof of no effect.")
        tt = csv("teacher_table.csv")
        fig, ax = plt.subplots(1, 2, figsize=(8, 2.8))
        ax[0].scatter(tt.TeacherRating, tt.transactions, c=BLUE, s=22); ax[0].set_xlabel("Teacher rating"); ax[0].set_ylabel("Transactions")
        ax[1].scatter(tt.YearsOfExperience, tt.transactions, c=BLUE, s=22); ax[1].set_xlabel("Years of experience")
        for a_ in ax:
            a_.spines[["top", "right"]].set_visible(False); a_.set_yscale("log")
        fig.tight_layout(); st.pyplot(fig)
    st.subheader("Monetisation candidates (currently free courses)")
    c1, c2 = st.columns(2)
    ret = c1.slider("Share of current learners who would still enrol if paid", 0.1, 1.0, 0.5, 0.05)
    pp = c2.slider("Illustrative price", 50, 500, int(R["monetisation"]["median_paid_price"]), 10)
    fp = csv("forecast_params.csv"); fr = fp[fp.price == 0].copy()
    fr["Revenue per month if paid"] = fr.lambda_month * ret * pp
    st.dataframe(fr.sort_values(["rating"], ascending=False)[["CourseName", "CourseCategory", "CourseLevel", "rating", "lambda_month", "Revenue per month if paid"]]
                 .rename(columns={"lambda_month": "Expected enrollments / month"}).round(1), hide_index=True)
    st.caption("Retention after paywalling cannot be estimated from this dataset; the slider is an assumption to be tested with an A/B pilot.")

# ======================================================================= 7
else:
    header("Model evaluation & data quality", "Walk-forward backtests, significance tests, data checks and limitations")
    t1, t2, t3, t4 = st.tabs(["Enrollment models", "Revenue models", "Cold-start (new course)", "Data quality & limits"])
    with t1:
        st.write(f"Walk-forward validation: train on months < t, predict month t, for t = Oct, Nov, Dec. {R['panel']['rows']} course-month rows, {R['panel']['n_features']} features. "
                 "The year-end course rating is excluded (it would leak later information).")
        st.dataframe(csv("leaderboard_enrollment.csv").round(3), hide_index=True)
        st.write("Paired bootstrap of MAE difference vs. platform-mean baseline (negative = better):")
        st.dataframe(csv("skill_enrollment.csv").round(3), hide_index=True)
    with t2:
        st.write("Paid courses only (free courses are trivially ₹0):")
        st.dataframe(csv("leaderboard_revenue_paid.csv").round(2), hide_index=True)
        st.write("All 60 courses:"); st.dataframe(csv("leaderboard_revenue_all.csv").round(2), hide_index=True)
    with t3:
        st.write("Repeated 5-fold CV (20 repeats) across the 60 courses; target = enrollments per month. "
                 "**Set A is the valid pre-launch model.** Sets B and C add information that does not exist before launch "
                 "(post-launch rating; instructor mix computed from the course's own transactions) and are shown only as a sensitivity/leakage check.")
        st.dataframe(csv("cold_start_cv.csv").round(3), hide_index=True)
        st.write("Paired bootstrap vs. mean baseline for set A (CI containing 0 = no demonstrated skill):")
        st.dataframe(csv("cold_start_skill.csv").round(3), hide_index=True)
    with t4:
        st.json(R["data_quality"])
        st.markdown(
            "- **One year of data** (Jan–Dec 2025): no year-over-year seasonality or trend can be validated.\n"
            "- **Every course has ≥140 enrollments**: there are no true cold-start examples, so new-course estimates are cross-validated across existing courses only.\n"
            f"- **Teacher links are noisy**: the top 2 teachers appear on {R['teacher_structure']['top2_share_of_tx']:.0%} of transactions "
            "and every course has 7–30 different teachers, so course-level instructor features are weak proxies.\n"
            "- **Transaction = enrollment** is assumed (no duplicate user-course pairs exist, which supports this).\n"
            "- **Currency** is not stated in the workbook; ₹ is a display assumption.")

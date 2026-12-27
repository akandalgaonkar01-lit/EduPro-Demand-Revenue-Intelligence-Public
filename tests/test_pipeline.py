"""Run with: python -m pytest tests -q   (or python tests/test_pipeline.py)"""
import runpy, sys, types
from pathlib import Path
from unittest.mock import MagicMock
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from edupro.data import load_tables, merged_transactions
from edupro.features import build_panel, CorrelationFilter
from edupro.modeling import eb_weight, eb_predict, simulate_enrollments


def _tx():
    t = load_tables(ROOT / "data" / "EduPro_Online_Platform.xlsx")
    return t, merged_transactions(t)


def test_no_leakage_in_panel():
    t, tx = _tx()
    P = build_panel(tx, t["Courses"])
    c = P[(P.CourseID == "CR00001") & (P.month == 7)].iloc[0]
    past = tx[(tx.CourseID == "CR00001") & (tx.Month < 7)]
    cur = tx[(tx.CourseID == "CR00001") & (tx.Month == 7)]
    assert c.hist_n == len(past) and c.y_enroll == len(cur)
    assert abs(c.y_revenue - cur.Amount.sum()) < 1e-6


def test_panel_shape_and_revenue_identity():
    t, tx = _tx()
    P = build_panel(tx, t["Courses"])
    assert len(P) == 60 * 9
    assert np.allclose(P.y_revenue, P.price * P.y_enroll, atol=0.01)


def test_corr_filter_drops_duplicates():
    X = pd.DataFrame({"a": [1, 2, 3, 4.], "b": [2, 4, 6, 8.], "c": [1, 0, 1, 0.], "d": [5, 5, 5, 5.]})
    f = CorrelationFilter(0.95).fit(X)
    assert f.keep_ == ["a", "c"]


def test_eb_and_simulation():
    s = pd.Series([10, 10, 10, 10.])
    assert eb_weight(s) == 0.0
    sims = simulate_enrollments(np.array([5.0, 10.0]), 3, 2000)
    assert sims.shape == (2000, 2) and abs(sims[:, 1].mean() - 30) < 1


def test_primary_panel_excludes_year_end_rating():
    from edupro.features import panel_feature_cols
    t, tx = _tx()
    P = build_panel(tx, t["Courses"])
    primary, withr = panel_feature_cols(P), panel_feature_cols(P, include_rating=True)
    assert not [c for c in primary if c == "rating" or c.startswith("rtier_")]
    assert set(withr) - set(primary) == {"rating", "rtier_low", "rtier_medium", "rtier_good", "rtier_excellent"}


def test_prelaunch_features_exclude_postlaunch():
    from edupro.features import course_level_table, prelaunch_feature_cols
    t, tx = _tx()
    cols = prelaunch_feature_cols(course_level_table(tx, t["Courses"]))
    bad = [c for c in cols if c.startswith(("rating", "rtier", "t_", "exp_", "hist"))]
    assert not bad, bad


def test_simulator_no_skill_mode_is_constant():
    from edupro.features import course_level_table
    from edupro.simulate import fit_cold_start, predict_monthly_rate
    t, tx = _tx()
    b = fit_cold_start(course_level_table(tx, t["Courses"]), "platform_mean")
    r1 = predict_monthly_rate(b, price=100, duration=10, level="Beginner", category="Design")
    r2 = predict_monthly_rate(b, price=400, duration=50, level="Advanced", category="Finance")
    assert r1 == r2 == b["platform_rate"]
    b2 = fit_cold_start(course_level_table(tx, t["Courses"]), "ridge")
    assert np.isfinite(predict_monthly_rate(b2, price=100, duration=10, level="Beginner", category="Design"))


def test_heterogeneity_bound_sane():
    from edupro.modeling import heterogeneity_bound
    rng = np.random.default_rng(0)
    homo = rng.poisson(166, 60)
    het = rng.poisson(np.clip(rng.normal(166, 30, 60), 1, None))
    assert heterogeneity_bound(homo, n_sims=500)["tau_upper95"] < 20
    assert heterogeneity_bound(het, n_sims=500)["tau_upper95"] > 15


def _stub_streamlit(page):
    st = types.ModuleType("streamlit")
    def _slider(label, mn=0, mx=1, value=None, step=None, **k): return mn if value is None else value
    def _sel(label, options, index=0, **k): return list(options)[index]
    def _multi(label, options, default=None, **k): return default or []
    def _radio(label, options, **k): return list(options)[0]
    class Ctx(MagicMock):
        def __enter__(self): return self
        def __exit__(self, *a): return False
        slider = staticmethod(_slider); selectbox = staticmethod(_sel); radio = staticmethod(_radio)
        multiselect = staticmethod(_multi)
    def cols(n, *a, **k): return [Ctx() for _ in range(n if isinstance(n, int) else len(n))]
    def tabs(names): return [Ctx() for _ in names]
    st.cache_data = lambda f=None, **k: (f if f else (lambda g: g))
    st.cache_resource = st.cache_data
    st.set_page_config = lambda **k: None
    st.columns, st.tabs, st.slider, st.selectbox, st.multiselect = cols, tabs, _slider, _sel, _multi
    st.expander = lambda *a, **k: Ctx()
    st.radio = lambda label, options, **k: page if label == "Module" else list(options)[0]
    st.sidebar = MagicMock(); st.sidebar.radio = st.radio
    st.stop = lambda: (_ for _ in ()).throw(SystemExit)
    for n in ["title", "metric", "info", "warning", "error", "bar_chart", "line_chart", "dataframe", "write", "caption",
              "subheader", "markdown", "json", "pyplot"]:
        setattr(st, n, MagicMock())
    return st


def test_app_pages_run():
    pages = ["1. Overview", "2. Demand prediction", "3. Revenue forecast", "4. Category comparison",
             "5. Feature importance explorer", "6. Scenario simulator", "7. Model evaluation & data quality"]
    for p in pages:
        sys.modules["streamlit"] = _stub_streamlit(p)
        runpy.run_path(str(ROOT / "app.py"))
    sys.modules.pop("streamlit", None)


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("PASS", n)

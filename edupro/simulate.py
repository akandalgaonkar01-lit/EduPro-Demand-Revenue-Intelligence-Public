"""Scenario simulator for a (possibly new) course, using ONLY pre-launch attributes.

Pre-launch attributes: price, duration, level, category.  Course rating and instructor aggregates are excluded
because they do not exist before a course launches (see paper, section 5.3)."""
from __future__ import annotations
import pandas as pd
from sklearn.pipeline import Pipeline

from .features import course_static_features, prelaunch_feature_cols
from .modeling import make_models


def fit_cold_start(course_table: pd.DataFrame, deploy: str = "platform_mean") -> dict:
    """Fit the pre-launch model on the 60 courses (instant). `deploy` is decided in train.py from cross-validation:
    'ridge' only if it significantly beats the mean baseline, otherwise 'platform_mean' (no-skill mode)."""
    cols = prelaunch_feature_cols(course_table)
    cats = sorted(c[4:] for c in course_table.columns if c.startswith("cat_"))
    model: Pipeline = make_models()["Ridge"].fit(course_table[cols], course_table.monthly_rate)
    return {"model": model, "columns": cols, "categories": cats, "deploy": deploy,
            "platform_rate": float(course_table.monthly_rate.mean())}


def build_course_row(bundle: dict, price: float, duration: float, level: str, category: str) -> pd.DataFrame:
    c = pd.DataFrame([{"CourseID": "NEW", "CourseCategory": category, "CourseType": "Paid" if price > 0 else "Free",
                       "CourseLevel": level, "CoursePrice": float(price), "CourseDuration": float(duration),
                       "CourseRating": 3.0}])  # rating column required by the helper but NOT used (not in columns)
    X = course_static_features(c, bundle["categories"])
    return X.reindex(columns=bundle["columns"], fill_value=0.0)


def predict_monthly_rate(bundle: dict, **kw) -> float:
    """Expected monthly enrollments. In no-skill mode this is the platform average for every input."""
    if bundle["deploy"] != "ridge":
        return bundle["platform_rate"]
    return float(bundle["model"].predict(build_course_row(bundle, **kw))[0])


def scenario_revenue(rate: float, price: float, price_ref: float, elasticity: float, horizon: int = 1) -> dict:
    """Revenue = price x enrollments; enrollments adjusted by a USER-CHOSEN price elasticity relative to price_ref.
    The data-estimated elasticity is about 0 with a CI that includes 0; any other value is an assumption."""
    adj = (price / price_ref) ** elasticity if (price > 0 and price_ref > 0) else 1.0
    enroll = max(rate * adj, 0.0) * horizon
    return {"enrollments": enroll, "revenue": enroll * price}

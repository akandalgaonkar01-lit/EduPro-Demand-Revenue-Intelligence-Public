"""Feature engineering. All historical features for month m use ONLY transactions dated before month m,
so there is no look-ahead leakage."""
from __future__ import annotations
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

LEVELS = {"Beginner": 1, "Intermediate": 2, "Advanced": 3}
PRICE_BANDS = ["free", "low", "medium", "high"]
DUR_BUCKETS = ["short", "medium", "long", "very_long"]
RATING_TIERS = ["low", "medium", "good", "excellent"]
EXP_BUCKETS = ["junior", "mid", "senior", "expert"]


def price_band(p):
    return "free" if p <= 0 else "low" if p < 150 else "medium" if p < 330 else "high"


def duration_bucket(d):
    return "short" if d < 15 else "medium" if d < 30 else "long" if d < 45 else "very_long"


def rating_tier(r):
    return "low" if r < 2.5 else "medium" if r < 3.5 else "good" if r < 4.25 else "excellent"


def experience_bucket(y):
    return "junior" if y < 3 else "mid" if y < 6 else "senior" if y < 10 else "expert"


def _onehot(series: pd.Series, prefix: str, cats: list[str]) -> pd.DataFrame:
    s = pd.Series(pd.Categorical(series.values, categories=cats), index=series.index)
    return pd.get_dummies(s, prefix=prefix).astype(float)


def course_static_features(courses: pd.DataFrame, categories: list[str]) -> pd.DataFrame:
    """Course-level features (price bands, duration buckets, rating tiers, level encoding, category one-hot)."""
    c = courses.set_index("CourseID")
    X = pd.DataFrame(index=c.index)
    X["price"] = c.CoursePrice
    X["duration"] = c.CourseDuration
    X["rating"] = c.CourseRating
    X["level_ord"] = c.CourseLevel.map(LEVELS)
    X["is_paid"] = (c.CourseType == "Paid").astype(float)
    X = X.join(_onehot(c.CoursePrice.map(price_band), "pband", PRICE_BANDS))
    X = X.join(_onehot(c.CourseDuration.map(duration_bucket), "dur", DUR_BUCKETS))
    X = X.join(_onehot(c.CourseRating.map(rating_tier), "rtier", RATING_TIERS))
    X = X.join(_onehot(c.CourseCategory, "cat", categories))
    return X


def instructor_features(tx: pd.DataFrame) -> pd.DataFrame:
    """Instructor mix per course from a set of transactions (transaction-weighted)."""
    g = tx.groupby("CourseID")
    F = pd.DataFrame({
        "t_rating": g.TeacherRating.mean(),
        "t_yoe": g.YearsOfExperience.mean(),
        "t_match": g.ExpertiseMatch.mean(),          # expertise-category match score
        "t_nteachers": g.TeacherID.nunique().astype(float),
    })
    exp = F.t_yoe.map(experience_bucket)
    return F.join(_onehot(exp, "exp", EXP_BUCKETS))


def build_panel(tx: pd.DataFrame, courses: pd.DataFrame, first_month: int = 4) -> pd.DataFrame:
    """Course x month panel. Row (c, m) holds features from months < m and targets for month m."""
    cats = sorted(courses.CourseCategory.unique())
    static = course_static_features(courses, cats)
    ids = list(courses.CourseID)
    cnt = tx.pivot_table(index="CourseID", columns="Month", values="TransactionID", aggfunc="count",
                         fill_value=0).reindex(index=ids, columns=range(1, 13), fill_value=0)
    rev = tx.pivot_table(index="CourseID", columns="Month", values="Amount", aggfunc="sum",
                         fill_value=0.0).reindex(index=ids, columns=range(1, 13), fill_value=0.0)
    parts = []
    for m in range(first_month, 13):
        hist = tx[tx.Month < m]
        inst = instructor_features(hist).reindex(ids)
        inst = inst.fillna(inst.mean())
        f = pd.DataFrame(index=ids)
        f["month"] = m
        f["hist_n"] = cnt.loc[:, 1:m - 1].sum(axis=1)
        f["hist_mean"] = f.hist_n / (m - 1)                              # past enrollment count (per month)
        f["lag1"] = cnt[m - 1]
        f["lag2"] = cnt[m - 2]
        f["roll3"] = cnt.loc[:, m - 3:m - 1].mean(axis=1)
        f["hist_rev_mean"] = rev.loc[:, 1:m - 1].sum(axis=1) / (m - 1)   # past average revenue
        f["rev_per_enroll"] = rev.loc[:, 1:m - 1].sum(axis=1) / f.hist_n.clip(lower=1)
        f["y_enroll"] = cnt[m]
        f["y_revenue"] = rev[m]
        parts.append(f.join(static).join(inst))
    P = pd.concat(parts).rename_axis("CourseID").reset_index()
    P = P.merge(courses[["CourseID", "CourseCategory", "CourseName", "CourseType"]], on="CourseID")
    return P


def course_level_table(tx: pd.DataFrame, courses: pd.DataFrame) -> pd.DataFrame:
    """One row per course for the full year (EDA + cold-start model)."""
    cats = sorted(courses.CourseCategory.unique())
    static = course_static_features(courses, cats)
    agg = tx.groupby("CourseID").agg(enrollments=("TransactionID", "count"), revenue=("Amount", "sum"),
                                     unique_learners=("UserID", "nunique"))
    inst = instructor_features(tx)
    T = courses.set_index("CourseID")[["CourseName", "CourseCategory", "CourseType", "CourseLevel"]]
    out = T.join(static).join(agg).join(inst)
    out["monthly_rate"] = out.enrollments / 12
    out["rev_per_enroll"] = out.revenue / out.enrollments
    return out.reset_index()


class CorrelationFilter(BaseEstimator, TransformerMixin):
    """Drops constant columns and one of every pair with |corr| > threshold (fit on training data only)."""

    def __init__(self, threshold: float = 0.95):
        self.threshold = threshold

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.columns_in_ = list(X.columns)
        keep = [c for c in X.columns if X[c].std() > 1e-12]
        corr = X[keep].corr().abs()
        drop = set()
        for i, a in enumerate(keep):
            if a in drop:
                continue
            for b in keep[i + 1:]:
                if b not in drop and corr.loc[a, b] > self.threshold:
                    drop.add(b)
        self.keep_ = [c for c in keep if c not in drop]
        self.dropped_ = [c for c in self.columns_in_ if c not in self.keep_]
        return self

    def transform(self, X):
        return pd.DataFrame(X)[self.keep_]


HIST_COLS = ["hist_n", "hist_mean", "lag1", "lag2", "roll3", "hist_rev_mean", "rev_per_enroll"]
INSTR_COLS = ["t_rating", "t_yoe", "t_match", "t_nteachers"] + [f"exp_{b}" for b in EXP_BUCKETS]


def panel_feature_cols(P: pd.DataFrame, include_rating: bool = False) -> list[str]:
    """Features for the monthly panel models.  The course rating in the workbook is a single year-end snapshot, so
    using it to predict earlier months would leak later information: it is EXCLUDED by default and only included
    in the clearly labelled sensitivity run (include_rating=True)."""
    drop = {"CourseID", "month", "y_enroll", "y_revenue", "CourseCategory", "CourseName", "CourseType"}
    if not include_rating:
        drop |= {"rating"} | {c for c in P.columns if c.startswith("rtier_")}
    return [c for c in P.columns if c not in drop]


def static_feature_cols(df: pd.DataFrame) -> list[str]:
    """Course attributes + instructor attributes (no historical performance) - usable for a brand-new course."""
    drop = {"CourseID", "month", "y_enroll", "y_revenue", "CourseCategory", "CourseName", "CourseType", "CourseLevel",
            "enrollments", "revenue", "unique_learners", "monthly_rate", "rev_per_enroll"} | set(HIST_COLS)
    return [c for c in df.columns if c not in drop]


def prelaunch_feature_cols(df: pd.DataFrame) -> list[str]:
    """Features a planner controls BEFORE a course launches: price (and band/paid flag), duration (and bucket),
    level and category. Deliberately excludes course rating (accrues from learners after launch) and any
    instructor aggregate derived from the course's own transactions (does not exist before launch)."""
    keep = {"price", "duration", "level_ord", "is_paid"}
    return [c for c in df.columns if c in keep or c.startswith(("pband_", "dur_", "cat_"))]

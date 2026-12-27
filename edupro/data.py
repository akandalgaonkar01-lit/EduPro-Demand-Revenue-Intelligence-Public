"""Data loading, validation and the merged Courses <-> Transactions <-> Teachers table."""
from __future__ import annotations
from pathlib import Path
import pandas as pd

SHEETS = ["Users", "Teachers", "Courses", "Transactions"]
EXPECTED = {
    "Users": ["UserID", "UserName", "Age", "Gender", "Email"],
    "Teachers": ["TeacherID", "TeacherName", "Age", "Gender", "Expertise", "YearsOfExperience", "TeacherRating"],
    "Courses": ["CourseID", "CourseName", "CourseCategory", "CourseType", "CourseLevel", "CoursePrice",
                "CourseDuration", "CourseRating"],
    "Transactions": ["TransactionID", "UserID", "CourseID", "TransactionDate", "Amount", "PaymentMethod", "TeacherID"],
}


def load_tables(path) -> dict[str, pd.DataFrame]:
    path = Path(path)
    t = pd.read_excel(path, sheet_name=None)
    for s in SHEETS:
        missing = set(EXPECTED[s]) - set(t[s].columns)
        if missing:
            raise ValueError(f"Sheet {s} is missing columns: {missing}")
    t["Transactions"]["TransactionDate"] = pd.to_datetime(t["Transactions"]["TransactionDate"])
    return t


def validate(t: dict[str, pd.DataFrame]) -> dict:
    """Data-quality report. Every number here is reproducible from the workbook."""
    C, T, Tr, U = t["Courses"], t["Teachers"], t["Transactions"], t["Users"]
    m = Tr.merge(C[["CourseID", "CoursePrice"]], on="CourseID", how="left")
    paid = m[m.Amount > 0]
    return {
        "rows": {k: int(len(v)) for k, v in t.items()},
        "missing_values": int(sum(v.isna().sum().sum() for v in t.values())),
        "duplicate_transaction_ids": int(Tr.TransactionID.duplicated().sum()),
        "duplicate_user_course_pairs": int(Tr.duplicated(["UserID", "CourseID"]).sum()),
        "orphan_course_ids": int((~Tr.CourseID.isin(C.CourseID)).sum()),
        "orphan_teacher_ids": int((~Tr.TeacherID.isin(T.TeacherID)).sum()),
        "orphan_user_ids": int((~Tr.UserID.isin(U.UserID)).sum()),
        "date_min": str(Tr.TransactionDate.min().date()),
        "date_max": str(Tr.TransactionDate.max().date()),
        "zero_amount_tx": int((Tr.Amount == 0).sum()),
        "paid_tx": int((Tr.Amount > 0).sum()),
        "negative_amount_tx": int((Tr.Amount < 0).sum()),
        "paid_amount_equals_price_share": float((paid.Amount.round(2) == paid.CoursePrice.round(2)).mean()),
        "free_courses_with_revenue": int(((m.CoursePrice == 0) & (m.Amount > 0)).sum()),
        "total_revenue": float(Tr.Amount.sum()),
        "courses_without_tx": int((~C.CourseID.isin(Tr.CourseID)).sum()),
    }


def merged_transactions(t: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Transactions joined to course and teacher attributes."""
    C, T, Tr = t["Courses"], t["Teachers"], t["Transactions"].copy()
    Tr["Month"] = Tr.TransactionDate.dt.month
    tx = Tr.merge(C, on="CourseID", how="left").merge(
        T[["TeacherID", "Expertise", "YearsOfExperience", "TeacherRating"]], on="TeacherID", how="left")
    tx["ExpertiseMatch"] = (tx.CourseCategory == tx.Expertise).astype(int)
    return tx

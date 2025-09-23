from __future__ import annotations

from typing import List, Dict, Union
from datetime import datetime
from fastapi import APIRouter, Query
from sqlalchemy import func, case, or_, extract, Integer, cast

from app.db.session import SessionLocal
from app.db import models
from app.utils.http import ok_response, error_response
from app.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter(prefix="/dashboard", tags=["dashboard"])

MONTH_NAMES = [
    None,
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]


@router.get("/sugar-yield")
def sugar_yield(
    year: int = Query(default=datetime.now().year, description="Aggregation year (YYYY)"),
):
    """
    Purpose: Aggregate sugar_yield categories by month within the given year.

    Categories:
      - a: sugar_yield >= 9
      - b: 7 <= sugar_yield < 9
      - c: sugar_yield < 7

    Behavior note:
      - Output includes months 1..current_month (of *current* year), as in original code.
    """
    db = SessionLocal()
    try:
        created_at = models.Report.created_at
        sy = func.trim(func.lower(models.Report.sugar_yield))

        # A (≥ 9%)
        a_match = or_(
            sy.ilike("≥ 9%"), sy.ilike("≥9%"),
            sy.ilike(">= 9%"), sy.ilike(">=9%"),
            sy.ilike("≥ 9"), sy.ilike(">= 9"),
        )
        # B (7 – 9%)
        b_match = or_(
            sy.ilike("7 – 9%"), sy.ilike("7–9%"),
            sy.ilike("7 - 9%"), sy.ilike("7-9%"),
            sy.ilike("7 – 9"),  sy.ilike("7-9"),
        )
        # C (< 7%)
        c_match = or_(
            sy.ilike("< 7%"), sy.ilike("<7%"),
            sy.ilike("<= 7%"), sy.ilike("<=7%"),
            sy.ilike("< 7"), sy.ilike("<= 7"),
        )

        a_case = case((a_match, 1), else_=0)
        b_case = case((b_match, 1), else_=0)
        c_case = case((c_match, 1), else_=0)

        # Extract month as integer (1..12)
        month_expr = cast(extract("month", created_at), Integer)

        q = (
            db.query(
                month_expr.label("month"),
                func.sum(a_case).label("a_count"),
                func.sum(b_case).label("b_count"),
                func.sum(c_case).label("c_count"),
            )
            .filter(
                created_at.isnot(None),
                extract("year", created_at) == year,
                models.Report.sugar_yield.isnot(None),
            )
            .group_by(month_expr)
            .order_by(month_expr.asc())
        )

        rows = q.all()

        per_month: Dict[int, Dict[str, int]] = {
            int(r.month): {
                "a": int(r.a_count or 0),
                "b": int(r.b_count or 0),
                "c": int(r.c_count or 0),
            }
            for r in rows
        }

        current_month = datetime.now().month
        chart_data: List[Dict[str, int]] = []
        for m in range(1, current_month + 1):
            bucket = per_month.get(m, {"a": 0, "b": 0, "c": 0})
            chart_data.append(
                {
                    "month": MONTH_NAMES[m],
                    "a": bucket["a"],
                    "b": bucket["b"],
                    "c": bucket["c"],
                }
            )

        return ok_response(
            data=chart_data,
            message=f"Sugar yield monthly (year={year}, until month={current_month}) retrieved successfully",
        )

    except Exception as e:
        logger.error("Failed to aggregate sugar yield monthly: %s", e)
        return error_response(
            "SUGAR_YIELD_MONTHLY_ERROR",
            "Failed to aggregate sugar yield monthly",
            status_code=500,
            description=str(e),
        )
    finally:
        db.close()


@router.get("/grade-summary")
def grade_summary(
    month: int = Query(
        default=datetime.now().month,
        ge=1,
        le=12,
        description="Filter by created_at month (1-12)",
    )
):
    """
    Purpose: Aggregate grade counts (A/B/C) for a selected month across all years.
    Output shape:
      [
        {"grade": "a", "total": N},
        {"grade": "b", "total": N},
        {"grade": "c", "total": N},
      ]
    """
    db = SessionLocal()
    try:
        created_at = models.Report.created_at
        norm_grade = func.lower(func.trim(models.Report.grade))

        q = (
            db.query(
                norm_grade.label("g"),
                func.count().label("total"),
            )
            .filter(models.Report.grade.isnot(None))
            .filter(norm_grade.in_(["a", "b", "c"]))
            .filter(extract("month", created_at) == month)
            .group_by(norm_grade)
        )

        rows = q.all()

        agg: Dict[str, int] = {"a": 0, "b": 0, "c": 0}
        for g, total in rows:
            if g in agg:
                agg[g] = int(total or 0)

        chart_data: List[Dict[str, Union[str, int]]] = [
            {"grade": "a", "total": agg["a"]},
            {"grade": "b", "total": agg["b"]},
            {"grade": "c", "total": agg["c"]},
        ]

        return ok_response(
            data=chart_data,
            message=f"Grade summary (month={month}) retrieved successfully",
        )

    except Exception as e:
        logger.error("Failed to aggregate grade summary: %s", e)
        return error_response(
            "GRADE_SUMMARY_ERROR",
            "Failed to aggregate grade summary",
            status_code=500,
            description=str(e),
        )
    finally:
        db.close()

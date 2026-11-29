"""DashboardService: turns raw counts into the figures and chart series on the dashboard."""
from datetime import date, timedelta

from ml.schema import RISK_HIGH, RISK_LOW


class DashboardService:
    def __init__(self, db):
        self.db = db

    def stats(self, days=14):
        agg = self.db.aggregate()
        counts = {"diabetes": 0, "heart": 0}
        for row in agg["by_module"]:
            counts[row["module"]] = row["n"]
        risk = {RISK_LOW: 0, RISK_HIGH: 0}
        for row in agg["by_risk"]:
            risk[row["risk_category"]] = risk.get(row["risk_category"], 0) + row["n"]
        per_day = {r["day"]: r["n"] for r in agg["by_day"]}
        today = date.today()
        series = [(today - timedelta(days=i)).isoformat() for i in range(days - 1, -1, -1)]
        return {
            "total": counts["diabetes"] + counts["heart"],
            "diabetes": counts["diabetes"],
            "heart": counts["heart"],
            "risk": risk,
            "latest": agg["latest"],
            "timeline": {"labels": series, "values": [per_day.get(d, 0) for d in series]},
        }

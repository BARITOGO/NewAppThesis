"""End-of-session HTML report generator."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape


class ReportGenerator:
    """Renders an offline-friendly HTML session report."""

    def __init__(self, template_dir: str | Path = "assets/templates/"):
        self.template_dir = Path(template_dir)
        self._env = Environment(
            loader=FileSystemLoader(str(self.template_dir)),
            autoescape=select_autoescape(["html"]),
        )

    def generate(self, summary: dict, session_dir: Path, csv_path: Path, geojson_path: Path) -> Path:
        template = self._env.get_template("report_template.html")

        counts = summary.get("counts", {})
        html = template.render(
            app_name="Coconut Palm Health Monitor",
            generated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            total_trees=summary.get("total_trees", 0),
            high_count=counts.get("HIGH", 0),
            mid_count=counts.get("MID", 0),
            low_count=counts.get("LOW", 0),
            high_risk_geotags=summary.get("high_risk_geotags", []),
            csv_filename=Path(csv_path).name,
            geojson_filename=Path(geojson_path).name,
        )

        report_path = Path(session_dir) / "report.html"
        report_path.write_text(html, encoding="utf-8")
        return report_path

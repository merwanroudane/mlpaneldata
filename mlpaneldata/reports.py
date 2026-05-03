"""One-shot Markdown / HTML report builder."""
from __future__ import annotations
import os
import datetime as dt
from typing import Sequence, Optional
import matplotlib.pyplot as plt

from .tables       import regression_table, summary_table
from .tests        import full_pretest_suite, full_posttest_suite
from .plots        import (plot_residuals, plot_qq, plot_training_history,
                           plot_partial_derivatives, diagnostic_dashboard,
                           plot_persistent_filter)


_AUTHOR = "Dr Merwan Roudane"
_EMAIL  = "merwanroudane920@gmail.com"
_GH     = "https://github.com/merwanroudane/mlpaneldata"


class Report:
    """Generate a complete Markdown report of a panel-data analysis."""

    def __init__(self, title: str = "Panel-data analysis report",
                 outdir: str = "report"):
        self.title  = title
        self.outdir = outdir
        os.makedirs(outdir, exist_ok=True)
        self.parts = []

    # ------------------------------------------------------------------
    def header(self):
        self.parts.append(
            f"# {self.title}\n\n"
            f"_Author: **{_AUTHOR}** — <{_EMAIL}>_  \n"
            f"_GitHub: {_GH}_  \n"
            f"_Generated: {dt.datetime.now():%Y-%m-%d %H:%M}_\n\n"
            "Generated with the **mlpaneldata** library — hybrid ML / "
            "econometric panel-data toolbox.\n\n"
            "---\n"
        )
        return self

    def section(self, title: str, body: str = ""):
        self.parts.append(f"\n## {title}\n\n{body}\n")
        return self

    def code(self, code_str: str, lang: str = ""):
        self.parts.append(f"\n```{lang}\n{code_str}\n```\n")
        return self

    def text(self, txt: str):
        self.parts.append(f"\n{txt}\n")
        return self

    def figure(self, fig, name: str, caption: str = ""):
        path = os.path.join(self.outdir, f"{name}.png")
        fig.tight_layout()
        fig.savefig(path, bbox_inches="tight", dpi=180)
        plt.close(fig)
        rel = os.path.relpath(path, self.outdir)
        self.parts.append(f"\n![{caption}]({rel})\n\n*{caption}*\n")
        return self

    # ------------------------------------------------------------------
    def pretests(self, df, y, X, unit="unit", time="time"):
        s = full_pretest_suite(df, y, X, unit, time)
        self.section("Pre-estimation tests", s.summary())
        if hasattr(s, "vif_table"):
            self.section("Variance Inflation Factors",
                         s.vif_table.to_markdown(index=False))
        if hasattr(s, "adf_table"):
            self.section("ADF per unit (head)",
                         s.adf_table.head(20).to_markdown(index=False))
        return self

    def models(self, models: Sequence):
        self.section("Estimation results", regression_table(models))
        self.section("Fit summary",       summary_table(models))
        return self

    def posttests(self, model):
        s = full_posttest_suite(model)
        name = getattr(model, "name", model.__class__.__name__)
        self.section(f"Post-estimation tests — {name}", s.summary())
        return self

    def plots(self, model):
        name = getattr(model, "name", model.__class__.__name__)
        self.section(f"Plots — {name}")
        self.figure(diagnostic_dashboard(model), f"dashboard_{name}",
                    "Diagnostic dashboard")
        self.figure(plot_residuals(model), f"resid_{name}",
                    "Residual plots")
        self.figure(plot_qq(model), f"qq_{name}", "Q-Q plot of residuals")
        if hasattr(model, "history_") and getattr(model, "history_", None):
            self.figure(plot_training_history(model),
                        f"train_{name}", "Training loss")
        try:
            self.figure(plot_partial_derivatives(model),
                        f"pd_{name}", "Partial derivatives over time")
        except Exception:
            pass
        return self

    def persistent_filter_demo(self):
        fig = plot_persistent_filter(None)
        self.figure(fig, "pcf_demo", "Persistent Change Filter trajectories")
        return self

    # ------------------------------------------------------------------
    def render(self) -> str:
        path = os.path.join(self.outdir, "report.md")
        with open(path, "w", encoding="utf-8") as f:
            f.write("".join(self.parts))
        return path

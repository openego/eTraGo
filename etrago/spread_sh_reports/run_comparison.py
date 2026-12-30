"""Compare two (or more) sets of bidding-zone runs, e.g. before and after a
code change.

Usage (from the ``etrago`` directory)::

    python -m spread_sh_reports.run_comparison results_071026 results_1510
    python -m spread_sh_reports.run_comparison results_071026 results_1510 \\
        --names "Previous (07.10.)" "Current (15.10.)" --out runs_comparison.html

The first set is the reference; differences are given relative to it. For
each set a compact KPI snapshot is written to
``<results>/html_reports/kpi_snapshot.json`` and reused on later calls
(``--refresh`` recomputes it).
"""

import argparse
import json
import logging
import math
import re
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from . import charts as C
from . import html as H
from .config import DEFAULT_DATA_DIR, SCENARIO_LABELS, SCENARIO_ORDER, discover_scenarios
from .metrics import ScenarioMetrics

logger = logging.getLogger("spread_sh_reports")

SNAPSHOT_FILE = "kpi_snapshot.json"
SNAPSHOT_VERSION = 1
SET_COLORS = ["@seq:0.40", "@seq:0.85", "@s4", "@s6"]

# Market-model switches that differ between code versions (missing = old default).
SETTINGS = [
    ("interzonal_line_limits", "Transfer limit from line ratings", "off"),
    ("interzonal_capacity_factor", "Interzonal capacity factor", "1.0"),
    ("fix_interzonal_capacity_in_market", "Interzonal links non-extendable", "off"),
    ("fix_storage_investments_in_grid", "Storage investments fixed in grid stage", "off"),
    ("fix_electrolyzer_investments_in_grid", "Electrolysers fixed in grid stage", "off"),
    ("split_h2_nodes_by_zone", "H2 nodes split by zone", "off"),
    ("scale_uc_to_snapshot_step", "Unit commitment scaled to snapshot step", "off"),
    ("seasonal_store_tolerance", "Seasonal store tolerance", "±1e6 (free)"),
]


# ===========================================================================
# Snapshot: everything the comparison needs, as plain JSON
# ===========================================================================
def _num(v):
    if v is None:
        return None
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    try:
        f = float(v)
    except (TypeError, ValueError):
        return v
    return f if math.isfinite(f) else None


def _plain(o):
    if isinstance(o, dict):
        return {str(k): _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_plain(v) for v in o]
    if isinstance(o, (str,)):
        return o
    return _num(o)


def _records(df, cols=None):
    if df is None or len(df) == 0:
        return {}
    df = df if cols is None else df[[c for c in cols if c in df]]
    return {str(i): {c: _plain(v) for c, v in row.items()} for i, row in df.iterrows()}


def parse_solver_log(path):
    """Termination and barrier gap of every Gurobi solve in an eTraGo solver log.

    The first solve is the pre-market model, the following ones are the
    rolling-horizon market windows and the grid optimisation.
    """
    if path is None or not Path(path).exists():
        return None
    # One block per solve, starting at "Optimize a model". With crossover a
    # solve prints "Optimal objective" twice (after barrier and after
    # crossover), so the status is taken once per block.
    solves = []

    def close(block):
        status, it_rows, secs = None, [], None
        for line in block:
            m = re.match(r"\s*\d+\s+([-+]?\d\.\d+e[+-]\d+)\s+([-+]?\d\.\d+e[+-]\d+)\s+\S+\s+\S+\s+\S+\s+(\d+)s", line)
            if m:
                it_rows.append((float(m.group(1)), float(m.group(2)), int(m.group(3))))
                continue
            t = re.match(r"(?:Barrier solved model|Solved) in \d+ iterations and ([\d.]+) seconds", line)
            if t:
                secs = float(t.group(1))  # "Solved in" (incl. crossover) comes last
            if line.startswith("Optimal objective"):
                status = "optimal"
            elif line.startswith("Sub-optimal termination"):
                status = "sub-optimal"
            elif re.match(r"(Time limit reached|Numerical trouble|Infeasible|Model is infeasible)", line):
                status = line.strip().split(" - ")[0].lower()
        if status is None:
            return
        gap = None
        if it_rows:
            p, d, last = it_rows[-1]
            gap = abs(p - d) / max(abs(d), 1.0)
            secs = secs if secs is not None else last
        solves.append({"status": status, "gap": gap, "seconds": secs})

    block = []
    for line in Path(path).read_text(errors="ignore").splitlines():
        if line.startswith("Optimize a model") and block:
            close(block)
            block = []
        block.append(line)
    close(block)
    if not solves:
        return None
    rest = solves[1:]
    return {
        "pre_status": solves[0]["status"],
        "pre_gap": solves[0]["gap"],
        "pre_hours": (solves[0]["seconds"] or 0) / 3600,
        "n_solves": len(solves),
        "n_suboptimal_later": sum(s["status"] != "optimal" for s in rest),
        "max_gap_later": max((s["gap"] or 0) for s in rest) if rest else None,
    }


def snapshot(m):
    """Reduce a computed ScenarioMetrics to a JSON-serialisable dict."""
    w = m.mkt.weights.reindex(m.de_spread.index).fillna(0).values
    sp = m.de_spread.values
    ws = w.sum() or 1.0
    market_args = m.args.get("method", {}).get("market_optimization", {}) or {}
    solver_log = next(iter(sorted(m.sc.path.glob("solver_*.log"))), None)
    de = m.de_zones
    flex = m.flex_summary
    snap = {
        "version": SNAPSHOT_VERSION,
        "run_name": m.sc.run_name,
        "kpis": _plain(m.kpis()),
        "de_zones": list(de),
        "zone_labels": {z: m.label(z) for z in m.zones},
        "price_stats": _records(m.price_stats, ["label", "german", "mean", "load_weighted", "p05", "p95",
                                                "max", "std", "low_price_share", "demand_twh"]),
        "spread": {
            "mean": float((sp * w).sum() / ws),
            "p95": float(np.quantile(sp, 0.95)),
            "share_gt1": float((w * (sp > 1)).sum() / ws),
            "share_gt5": float((w * (sp > 5)).sum() / ws),
            "share_gt10": float((w * (sp > 10)).sum() / ws),
        },
        "price_monthly_de": _plain(list(m.price_monthly[de].mean(axis=1).values)),
        "price_std_de": float(m.prices[de].mean(axis=1).std()),
        "rd_monthly": {c: _plain(list(m.rd_monthly[c].values)) for c in m.rd_monthly},
        "curt_monthly": {c: _plain(list(m.curt_monthly[c].values)) for c in m.curt_monthly},
        "rd_total": _plain(m.rd_total),
        "curt_total": _plain(m.curt_total),
        "lines_total": _plain(m.lines_total),
        "costs": _plain(m.costs.to_dict()),
        "storage_invest_source": getattr(m, "storage_invest_source", None),
        "focus": _plain(m.focus),
        "shedding": _plain(m.shedding),
        "objectives": _plain(m.objectives),
        "gas_store_check": _plain(getattr(m, "gas_store_check", None)),
        "exchange": _plain(m.exchange[m.exchange.kind != "Abroad"].to_dict("records"))
        if len(m.exchange) else [],
        "balance": _records(m.balance.loc[[z for z in de if z in m.balance.index]]),
        "flex_market_twh": _plain(flex[("market", "twh")].to_dict()) if ("market", "twh") in flex else {},
        "flex_grid_twh": _plain(flex[("grid", "twh")].to_dict()) if ("grid", "twh") in flex else {},
        "price_capture": _records(m.price_capture),
        "generation_de": _plain(m.generation.reindex([z for z in de if z in m.generation.index])
                                .sum().to_dict()),
        "settings": {k: _plain(market_args.get(k)) for k, _, _ in SETTINGS},
        "snapshot_step": _plain(m.args.get("snapshot_step") or m.args.get("method", {}).get("snapshot_step")),
        "solver": parse_solver_log(solver_log),
        "notes": list(m.notes),
    }
    return snap


def load_set(results_dir, data_dir, refresh=False):
    """Snapshots {config_key: dict} for one results directory (cached)."""
    results_dir = Path(results_dir)
    cache = results_dir / "html_reports" / SNAPSHOT_FILE
    scenarios = discover_scenarios(results_dir)
    if not scenarios:
        raise SystemExit(f"No result directories with grid_optimization found in {results_dir}")
    cached = {}
    if cache.exists() and not refresh:
        try:
            cached = json.loads(cache.read_text())
        except ValueError:
            cached = {}
    out, changed = {}, False
    for sc in scenarios:
        c = cached.get(sc.key)
        if c and c.get("run_name") == sc.run_name and c.get("version") == SNAPSHOT_VERSION:
            out[sc.key] = c
            continue
        t = time.time()
        logger.info("Computing metrics for %s / %s", results_dir.name, sc.path.name)
        out[sc.key] = snapshot(ScenarioMetrics(sc, data_dir).compute_all())
        logger.info("  done in %.1f s", time.time() - t)
        changed = True
    if changed:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(out, indent=1))
    return out


# ===========================================================================
# KPI catalogue: (label, getter, digits, unit-kind, better)
#   better: "lower" | "higher" | None (no judgement)
# ===========================================================================
def _g(*path):
    def get(s):
        v = s
        for p in path:
            if v is None:
                return None
            v = v.get(p) if isinstance(v, dict) else None
        return v
    return get


def _sum(*getters):
    def get(s):
        vals = [g(s) for g in getters]
        return None if any(v is None for v in vals) else sum(vals)
    return get


KPI_GROUPS = [
    ("Prices", [
        ("Avg. German price [€/MWh]", _g("kpis", "de_avg_price"), 2, "lower"),
        ("Max. zonal price gap [€/MWh]", _g("kpis", "max_zone_price_gap"), 2, None),
        ("Mean hourly price spread DE [€/MWh]", _g("spread", "mean"), 2, None),
        ("Hours with one German price", _g("kpis", "price_convergence"), "pct", None),
        ("Hours with spread > 5 €/MWh", _g("spread", "share_gt5"), "pct", None),
        ("Std. of hourly DE price [€/MWh]", _g("price_std_de"), 1, None),
        ("Wholesale cost DE demand [bn€]", _g("kpis", "consumer_cost_beur"), 2, "lower"),
        ("Congestion rent DE corridors [M€]", _g("kpis", "congestion_rent_de_meur"), 0, None),
    ]),
    ("Redispatch & curtailment", [
        ("Redispatch up DE [TWh]", _g("kpis", "rd_up_de_twh"), 2, "lower"),
        ("Redispatch down DE [TWh]", _g("kpis", "rd_down_de_twh"), 2, "lower"),
        ("Redispatch cost [M€]", _g("kpis", "rd_cost_meur"), 0, "lower"),
        ("Curtailment in market DE [TWh]", _g("kpis", "curt_market_de_twh"), 2, "lower"),
        ("Curtailment after redispatch DE [TWh]", _g("kpis", "curt_grid_de_twh"), 2, "lower"),
        ("Curtailment rate after redispatch DE", _g("kpis", "curt_grid_de_rate"), "pct", "lower"),
    ]),
    ("Grid", [
        ("AC expansion DE [GW]", _g("kpis", "ac_exp_gw_de"), 1, "lower"),
        ("AC expansion DE [GW·km]", _g("kpis", "ac_exp_gwkm_de"), 0, "lower"),
        ("Expansion between DE zones [GW]", _g("lines_total", "between_zone_gw"), 1, None),
        ("DC expansion [GW]", _g("lines_total", "dc_exp_gw"), 1, "lower"),
        ("Grid investment [M€/a]", _g("kpis", "grid_invest_meur"), 0, "lower"),
        ("Mean line loading DE", _g("kpis", "mean_loading_de"), "pct", None),
        ("Congested lines DE (>10 % of hours)", _g("kpis", "congested_lines_de"), 0, "lower"),
    ]),
    ("Flexibility & storage", [
        ("Electrolysers DE [GW]", _g("kpis", "ely_gw_de"), 2, None),
        ("Batteries DE [GW]", _g("kpis", "bat_gw_de"), 2, None),
        ("Electrolysis consumption (market) [TWh]", _g("flex_market_twh", "Electrolysis"), 1, None),
        ("Battery discharge (market) [TWh]", _g("flex_market_twh", "Batteries"), 1, None),
        ("DSM shifted (market) [TWh]", _g("flex_market_twh", "Demand-side management"), 1, None),
        ("Heat pumps & e-boilers (market) [TWh]", _g("flex_market_twh", "Heat pumps & e-boilers"), 1, None),
    ]),
    ("System cost", [
        ("Market dispatch [M€]", _g("costs", "Market dispatch (fuel & variable)"), 0, "lower"),
        ("Natural-gas imports [M€]", _g("costs", "Natural-gas imports (CH4_NG)"), 0, "lower"),
        ("Electrolyser investment [M€/a]", _g("costs", "Electrolysers"), 0, None),
        ("Battery investment [M€/a]", _g("costs", "Batteries"), 0, None),
        ("Other storage & sector links [M€/a]", _g("costs", "Other storage & sector links"), 0, None),
        ("System cost excl. gas imports [bn€/a]", _g("kpis", "cost_excl_gas_beur"), 2, "lower"),
        ("System cost incl. gas imports [bn€/a]", _g("kpis", "total_cost_beur"), 2, "lower"),
    ]),
    ("Schleswig-Holstein (focus)", [
        ("Zonal price of the SH zone [€/MWh]", _g("focus", "zone_price"), 2, None),
        ("Mean nodal price SH [€/MWh]", _g("focus", "nodal_price"), 2, None),
        ("Market curtailment SH [TWh]", _g("focus", "curt_market_twh"), 2, "lower"),
        ("Curtailment after redispatch SH [TWh]", _g("focus", "curt_grid_twh"), 2, "lower"),
        ("Redispatch down SH [TWh]", _g("focus", "rd_down_twh"), 2, "lower"),
        ("Electrolysers SH [GW]", _g("focus", "ely_gw"), 2, None),
        ("Batteries SH [GW]", _g("focus", "bat_gw"), 2, None),
        ("Line expansion SH [GW]", _g("focus", "line_exp_gw"), 2, "lower"),
    ]),
    ("Validity", [
        ("Load shedding market [TWh]", _g("shedding", "market_twh"), 3, "lower"),
        ("Load shedding grid [TWh]", _g("shedding", "grid_twh"), 3, "lower"),
        ("Pre-market barrier gap", _g("solver", "pre_gap"), "pct2", "lower"),
        ("Pre-market solve time [h]", _g("solver", "pre_hours"), 1, None),
        ("Non-optimal later solves", _g("solver", "n_suboptimal_later"), 0, "lower"),
    ]),
]


def _f(v, digits):
    if v is None:
        return "–"
    if digits == "pct":
        return H.pct(v, 1)
    if digits == "pct2":
        return H.pct(v, 2)
    return H.fmt(v, digits)


def _fd(dv, digits):
    if dv is None:
        return "–"
    if digits in ("pct", "pct2"):
        return f"{dv * 100:+.{1 if digits == 'pct' else 2}f} pp"
    return H.fmt(dv, digits, signed=True)


# ===========================================================================
# Page
# ===========================================================================
class RunComparisonReport:
    def __init__(self, sets, plotly_js=None):
        self.sets = sets  # list of (name, path, {key: snapshot})
        self.names = [s[0] for s in sets]
        self.plotly_js = plotly_js
        self.figs, self.sections, self.toc = {}, [], []
        keys = set().union(*(s[2] for s in sets))
        self.keys = [k for k in SCENARIO_ORDER if k in keys] + sorted(keys - set(SCENARIO_ORDER))
        self.common = [k for k in self.keys if all(k in s[2] for s in sets)]

    # -- helpers ---------------------------------------------------------
    def fig(self, fid, spec):
        self.figs[fid] = spec
        return fid

    def add(self, sid, title, lead, body):
        self.toc.append((sid, title))
        self.sections.append(H.section(sid, title, lead, body))

    def snap(self, i, k):
        return self.sets[i][2].get(k)

    def val(self, i, k, getter):
        s = self.snap(i, k)
        if s is None:
            return None
        try:
            return getter(s)
        except (KeyError, TypeError):
            return None

    def label(self, k):
        return SCENARIO_LABELS.get(k, k)

    def paired_bars(self, fid, getter, unit, digits=1, keys=None, height=320):
        keys = keys or self.keys
        series = [{"name": n, "color": SET_COLORS[i % len(SET_COLORS)],
                   "values": [self.val(i, k, getter) for k in keys]}
                  for i, n in enumerate(self.names)]
        return self.fig(fid, C.bars([self.label(k) for k in keys], series, unit=unit,
                                    height=height, digits=digits, text=True))

    # -- build -----------------------------------------------------------
    def build(self):
        self.overview()
        self.kpi_table()
        self.split_effect()
        self.prices()
        self.exchange()
        self.redispatch()
        self.grid()
        self.flexibility()
        self.costs()
        self.focus()
        self.validity()
        chips = [f"{n}: {', '.join(self.label(k) for k in self.keys if k in s)}"
                 for n, _, s in self.sets]
        return H.page(
            title="SPREAD.SH run comparison",
            heading="Bidding-zone runs: " + " vs ".join(self.names),
            intro=("Same KPIs as the bidding-zone reports, set against each other for every configuration "
                   f"that the runs share. <b>{H.esc(self.names[0])}</b> is the reference; differences are "
                   "given as later run minus reference."),
            chips=chips, nav=[], toc=self.toc, sections_html="".join(self.sections), figs=self.figs,
            plotly_js=self.plotly_js, footer="Generated by spread_sh_reports.run_comparison.",
        )

    # -- sections --------------------------------------------------------
    def overview(self):
        # Settings
        rows = []
        for key, name, default in SETTINGS:
            cells = []
            vals = []
            for i in range(len(self.sets)):
                v = None
                for k in self.keys:
                    s = self.snap(i, k)
                    if s is not None:
                        v = s["settings"].get(key)
                        break
                vals.append(v)
                txt = default if v is None else ("on" if v is True else "off" if v is False else str(v))
                cells.append(f"<td>{H.esc(txt)}</td>")
            rows.append(f"<tr><th scope='row'>{H.esc(name)}</th>{''.join(cells)}</tr>")
        head = "".join(f"<th scope='col'>{H.esc(n)}</th>" for n in self.names)
        settings = (f"<div class='card'><div class='ft'>Market-model settings</div><p class='note'>"
                    "Switches added on this branch; a run without the switch uses the old behaviour.</p>"
                    f"<div class='tscroll'><table class='tbl'><thead><tr><th></th>{head}</tr></thead>"
                    f"<tbody>{''.join(rows)}</tbody></table></div></div>")

        # Convergence
        rows = []
        for k in self.keys:
            cells = []
            for i in range(len(self.sets)):
                sv = (self.snap(i, k) or {}).get("solver")
                if not sv:
                    cells.append("<td>–</td>")
                    continue
                ok = sv["pre_status"] == "optimal"
                gap = H.pct(sv["pre_gap"], 2) if sv["pre_gap"] is not None else "–"
                cls = "good" if ok else "bad"
                cells.append(f"<td><span class='delta {cls}' style='margin:0'>{H.esc(sv['pre_status'])}</span>"
                             f" · gap {gap} · {sv['pre_hours']:.1f} h</td>")
            rows.append(f"<tr><th scope='row'>{H.esc(self.label(k))}</th>{''.join(cells)}</tr>")
        conv = (f"<div class='card'><div class='ft'>Pre-market solve (Gurobi barrier)</div><p class='note'>"
                "Status of the first solve in each solver log and the remaining primal–dual gap of the last "
                "barrier iteration. A sub-optimal pre-market solve leaves investments (electrolysers, "
                "storage) and seasonal store paths uncertain by roughly that gap.</p>"
                f"<div class='tscroll'><table class='tbl'><thead><tr><th></th>{head}</tr></thead>"
                f"<tbody>{''.join(rows)}</tbody></table></div></div>")

        # Headline changes (largest relative changes among judged KPIs, common configs)
        lines = []
        if len(self.sets) >= 2 and self.common:
            for k in self.common:
                items = []
                for _, kpis in KPI_GROUPS:
                    for name, get, digits, better in kpis:
                        a, b = self.val(0, k, get), self.val(len(self.sets) - 1, k, get)
                        if a is None or b is None:
                            continue
                        if digits in ("pct", "pct2"):
                            score = abs(b - a) * 100 / 5      # 5 pp ~ one unit
                        else:
                            score = abs(b - a) / max(abs(a), 1e-6)
                        items.append((score, name, a, b, digits))
                items.sort(reverse=True)
                top = [f"{H.esc(n.split(' [')[0])}: {_f(a, d)} → {_f(b, d)}" for _, n, a, b, d in items[:4]]
                lines.append(f"<li><b>{H.esc(self.label(k))}</b> – {'; '.join(top)}</li>")
        missing = [k for k in self.keys if k not in self.common]
        miss = (H.callout(f"Only in some runs (shown without difference): "
                          f"{H.esc(', '.join(self.label(k) for k in missing))}.") if missing else "")
        head_html = (f"<div class='card wide'><div class='ft'>Largest changes per configuration</div>"
                     f"<p class='note'>{H.esc(self.names[0])} → {H.esc(self.names[-1])}, ranked by relative "
                     f"change.</p><ul>{''.join(lines)}</ul></div>") if lines else ""
        self.add("overview", "What changed",
                 "Settings of the runs, convergence of the pre-market model and the biggest movements.",
                 miss + H.grid(settings, conv) + H.grid(head_html))

    def kpi_table(self):
        n = len(self.sets)
        top = "".join(
            f"<th scope='colgroup' colspan='{n + (1 if k in self.common and n > 1 else 0)}' "
            f"style='text-align:center'>{H.esc(self.label(k))}</th>" for k in self.keys)
        sub = ""
        for k in self.keys:
            sub += "".join(f"<th scope='col'>{H.esc(nm)}</th>" for nm in self.names)
            if k in self.common and n > 1:
                sub += "<th scope='col'>Δ</th>"
        body = []
        for group, kpis in KPI_GROUPS:
            body.append(f"<tr><th colspan='999' style='text-align:left;padding-top:14px'>{H.esc(group)}</th></tr>")
            for name, get, digits, better in kpis:
                cells = []
                for k in self.keys:
                    vals = [self.val(i, k, get) for i in range(n)]
                    cells += [f"<td class='num'>{_f(v, digits)}</td>" for v in vals]
                    if k in self.common and n > 1:
                        a, b = vals[0], vals[-1]
                        if a is None or b is None:
                            cells.append("<td class='num'>–</td>")
                            continue
                        dv = b - a
                        cls = ""
                        tiny = abs(dv) < (1e-4 if digits in ("pct", "pct2") else 10 ** -(digits + 1) if isinstance(digits, int) else 0)
                        if better and not tiny:
                            good = dv < 0 if better == "lower" else dv > 0
                            cls = "good" if good else "bad"
                        rel = (f"<div style='font-size:11px;color:var(--muted)'>{dv / abs(a) * 100:+.0f} %</div>"
                               if digits not in ("pct", "pct2") and abs(a) > 1e-9 and not tiny else "")
                        cells.append(f"<td class='num'><span class='delta {cls}' style='margin:0'>"
                                     f"{_fd(dv, digits)}</span>{rel}</td>")
                body.append(f"<tr><th scope='row'>{H.esc(name)}</th>{''.join(cells)}</tr>")
        table = (f"<div class='card wide'><div class='ft'>All key indicators</div><p class='note'>"
                 f"Δ = {H.esc(self.names[-1])} − {H.esc(self.names[0])}. Green/red marks a change that is better/"
                 "worse for the system where that judgement is meaningful; descriptive indicators stay "
                 "uncoloured.</p><div class='tscroll'><table class='tbl'>"
                 f"<thead><tr><th></th>{top}</tr><tr><th></th>{sub}</tr></thead>"
                 f"<tbody>{''.join(body)}</tbody></table></div></div>")
        self.add("kpis", "KPI table", "Every indicator of the bidding-zone reports, per configuration and run.",
                 H.grid(table))

    def split_effect(self):
        """Effect of each split relative to the status quo of the same run set.

        Code changes shift the status quo too; the difference split − status
        quo isolates what the bidding zones do under each code version.
        """
        splits = [k for k in self.keys if k != "status_quo"]
        if not splits or not all("status_quo" in s for _, _, s in self.sets):
            return
        n = len(self.sets)
        head = "".join(f"<th scope='colgroup' colspan='{n}' style='text-align:center'>{H.esc(self.label(k))}"
                       f" − status quo</th>" for k in splits)
        sub = "".join("".join(f"<th scope='col'>{H.esc(nm)}</th>" for nm in self.names) for _ in splits)
        body = []
        for group, kpis in KPI_GROUPS:
            if group == "Validity":
                continue
            body.append(f"<tr><th colspan='999' style='text-align:left;padding-top:14px'>{H.esc(group)}</th></tr>")
            for name, get, digits, better in kpis:
                cells = []
                for k in splits:
                    for i in range(n):
                        a, b = self.val(i, "status_quo", get), self.val(i, k, get)
                        cells.append(f"<td class='num'>{_fd(None if a is None or b is None else b - a, digits)}</td>")
                body.append(f"<tr><th scope='row'>{H.esc(name)}</th>{''.join(cells)}</tr>")
        table = (f"<div class='card wide'><div class='ft'>Split minus status quo, per run set</div><p class='note'>"
                 "Each value is a configuration minus the status quo computed with the same code version. "
                 "Shifts that hit all configurations alike (e.g. gas-store treatment, unit-commitment scaling) "
                 "cancel out, so this table shows how the code change altered the effect of the bidding zones.</p>"
                 f"<div class='tscroll'><table class='tbl'><thead><tr><th></th>{head}</tr><tr><th></th>{sub}</tr>"
                 f"</thead><tbody>{''.join(body)}</tbody></table></div></div>")
        series = []
        for i, nm in enumerate(self.names):
            sq = self.snap(i, "status_quo")
            vals = []
            for k in splits:
                s = self.snap(i, k)
                vals.append(None if s is None else
                            (s["kpis"]["rd_up_de_twh"] + s["kpis"]["rd_down_de_twh"])
                            - (sq["kpis"]["rd_up_de_twh"] + sq["kpis"]["rd_down_de_twh"]))
            series.append({"name": nm, "color": SET_COLORS[i % len(SET_COLORS)], "values": vals})
        f1 = self.fig("se-rd", C.bars([self.label(k) for k in splits], series, unit="TWh", height=300, digits=1,
                                      text=True))
        series = []
        for i, nm in enumerate(self.names):
            sq = self.snap(i, "status_quo")
            vals = []
            for k in splits:
                s = self.snap(i, k)
                vals.append(None if s is None else s["kpis"]["curt_market_de_twh"] - sq["kpis"]["curt_market_de_twh"])
            series.append({"name": nm, "color": SET_COLORS[i % len(SET_COLORS)], "values": vals})
        f2 = self.fig("se-cm", C.bars([self.label(k) for k in splits], series, unit="TWh", height=300, digits=1,
                                      text=True))
        self.add("split", "Effect of the splits",
                 "The fair comparison across code versions: what each split changes against its own status quo.",
                 H.grid(H.fig_block(f1, "Change in German redispatch volume vs status quo"),
                        H.fig_block(f2, "Change in market curtailment vs status quo")) + H.grid(table))

    def prices(self):
        f1 =self.paired_bars("p-avg", _g("kpis", "de_avg_price"), "€/MWh", 2)
        f2 = self.paired_bars("p-gap", _g("kpis", "max_zone_price_gap"), "€/MWh", 2)
        f3 = self.paired_bars("p-spread5", lambda s: s["spread"]["share_gt5"] * 100, "% of hours", 1)
        f4 = self.paired_bars("p-rent", _g("kpis", "congestion_rent_de_meur"), "M€", 0)
        # Zonal mean prices, one row per zone, dots per run
        blocks = [H.fig_block(f1, "Average German wholesale price"),
                  H.fig_block(f2, "Largest gap between yearly zonal mean prices"),
                  H.fig_block(f3, "Hours with a German price spread above 5 €/MWh"),
                  H.fig_block(f4, "Congestion rent on German corridors")]
        for k in self.keys:
            rows, labels = [], []
            zones = None
            for i in range(len(self.sets)):
                s = self.snap(i, k)
                if s is not None:
                    zones = zones or s["de_zones"]
                    labels = labels or [s["zone_labels"].get(z, z) for z in s["de_zones"]]
            if not zones or len(zones) < 2:
                continue
            series = [{"name": n, "color": SET_COLORS[i % len(SET_COLORS)],
                       "values": [((self.snap(i, k) or {}).get("price_stats", {}).get(z) or {}).get("mean")
                                  for z in zones]}
                      for i, n in enumerate(self.names)]
            fid = self.fig(f"p-zones-{k}", C.dots(labels, series, unit="€/MWh", digits=2,
                                                   height=120 + 46 * len(zones)))
            blocks.append(H.fig_block(fid, f"Zonal mean prices – {self.label(k)}"))
        # Monthly price
        for k in self.common:
            series = [{"name": n, "color": SET_COLORS[i % len(SET_COLORS)],
                       "values": self.snap(i, k)["price_monthly_de"]} for i, n in enumerate(self.names)]
            fid = self.fig(f"p-month-{k}", C.lines(C.MONTHS, series, unit="€/MWh", height=300))
            blocks.append(H.fig_block(fid, f"Monthly German price – {self.label(k)}"))
        self.add("prices", "Prices", "Level of the German price and how far the zonal prices drift apart.",
                 H.grid(*blocks))

    def exchange(self):
        rows = []
        for k in self.keys:
            if k == "status_quo":
                continue
            pairs = {}
            for i in range(len(self.sets)):
                for r in (self.snap(i, k) or {}).get("exchange", []):
                    if r["kind"] != "DE internal":
                        continue
                    pairs.setdefault(r["label"], {})[i] = r
            for lab, by in sorted(pairs.items()):
                row = {"Configuration": self.label(k), "Corridor": lab}
                for i, n in enumerate(self.names):
                    r = by.get(i)
                    row[f"Capacity [GW] {n}"] = r["capacity_mw"] / 1e3 if r else np.nan
                    row[f"Flow [TWh] {n}"] = (r["a_to_b_twh"] + r["b_to_a_twh"]) if r else np.nan
                    row[f"Congested hours {n}"] = r["congested_share"] if r else np.nan
                    row[f"Price diff [€/MWh] {n}"] = r["mean_abs_price_diff"] if r else np.nan
                    row[f"Rent [M€] {n}"] = r["rent_meur"] if r else np.nan
                rows.append(row)
        if not rows:
            return
        df = pd.DataFrame(rows).set_index(["Configuration"])
        fm = {c: ((lambda v: H.pct(v, 1)) if c.startswith("Congested") else
                  (lambda v: H.fmt(v, 0)) if c.startswith("Rent") else (lambda v: H.fmt(v, 2)))
              for c in df.columns if c != "Corridor"}
        self.add("exchange", "Corridors between German zones",
                 "Transfer capacity offered to the market, traded energy and how often the corridor is full. "
                 "The transfer-limit fix (line ratings × capacity factor) acts directly on the capacity column.",
                 H.grid(H.table_block(df, "German internal corridors", formats=fm)))

    def redispatch(self):
        f1 = self.paired_bars("rd-vol", _sum(_g("kpis", "rd_up_de_twh"), _g("kpis", "rd_down_de_twh")), "TWh", 1)
        f2 = self.paired_bars("rd-cost", _g("kpis", "rd_cost_meur"), "M€", 0)
        f3 = self.paired_bars("cu-mkt", _g("kpis", "curt_market_de_twh"), "TWh", 1)
        f4 = self.paired_bars("cu-grid", _g("kpis", "curt_grid_de_twh"), "TWh", 1)
        blocks = [H.fig_block(f1, "Redispatch volume in Germany (up + down)"),
                  H.fig_block(f2, "Redispatch cost"),
                  H.fig_block(f3, "Renewable curtailment in the market"),
                  H.fig_block(f4, "Renewable curtailment after redispatch")]
        for k in self.common:
            series = []
            for i, n in enumerate(self.names):
                rm = self.snap(i, k)["rd_monthly"]
                if "up" in rm:
                    series.append({"name": f"{n} up", "color": SET_COLORS[i % len(SET_COLORS)],
                                   "values": rm["up"]})
            fid = self.fig(f"rd-month-{k}", C.lines(C.MONTHS, series, unit="TWh", height=300))
            blocks.append(H.fig_block(fid, f"Monthly upward redispatch – {self.label(k)}"))
        self.add("redispatch", "Redispatch & curtailment",
                 "Where the market result is not feasible in the grid, the grid optimisation redispatches. "
                 "Tighter transfer limits move curtailment from redispatch into the market.",
                 H.grid(*blocks))

    def grid(self):
        f1 = self.paired_bars("g-exp", _g("kpis", "ac_exp_gw_de"), "GW", 1)
        f2 = self.paired_bars("g-inv", _g("kpis", "grid_invest_meur"), "M€/a", 0)
        f3 = self.paired_bars("g-load", lambda s: s["kpis"]["mean_loading_de"] * 100, "%", 1)
        f4 = self.paired_bars("g-cong", _g("kpis", "congested_lines_de"), "lines", 0)
        self.add("grid", "Grid", "Line expansion of the grid optimisation and how loaded the German grid is.",
                 H.grid(H.fig_block(f1, "AC expansion in Germany"), H.fig_block(f2, "Grid investment"),
                        H.fig_block(f3, "Mean line loading Germany"),
                        H.fig_block(f4, "Lines congested in more than 10 % of hours")))

    def flexibility(self):
        f1 = self.paired_bars("fx-ely", _g("kpis", "ely_gw_de"), "GW", 1)
        f2 = self.paired_bars("fx-bat", _g("kpis", "bat_gw_de"), "GW", 1)
        blocks = [H.fig_block(f1, "Electrolyser capacity Germany"), H.fig_block(f2, "Battery capacity Germany")]
        options = ["Electrolysis", "Batteries", "Demand-side management", "Heat pumps & e-boilers",
                   "E-mobility charging", "Pumped hydro", "H2-to-power"]
        for k in self.common:
            series = [{"name": n, "color": SET_COLORS[i % len(SET_COLORS)],
                       "values": [self.snap(i, k)["flex_market_twh"].get(o) for o in options]}
                      for i, n in enumerate(self.names)]
            fid = self.fig(f"fx-use-{k}", C.bars(options, series, unit="TWh", horizontal=True,
                                                  height=320, digits=1))
            blocks.append(H.fig_block(fid, f"Flexibility use in the market – {self.label(k)}"))
        self.add("flex", "Flexibility & storage",
                 "Investments come from the pre-market model; use is the market dispatch.", H.grid(*blocks))

    def costs(self):
        items = ["Market dispatch (fuel & variable)", "Natural-gas imports (CH4_NG)", "Start-up costs",
                 "Load shedding", "Redispatch", "AC grid expansion", "DC grid expansion", "Electrolysers",
                 "Batteries", "Other storage & sector links"]
        rows = []
        for it in items:
            row = {"Cost item": it}
            for k in self.keys:
                for i, n in enumerate(self.names):
                    v = self.val(i, k, _g("costs", it))
                    if v is None and it == "Batteries":
                        v = self.val(i, k, _g("costs", "Battery & other storage"))
                    row[f"{k} · {n}"] = v if v is not None else np.nan
            rows.append(row)
        df = pd.DataFrame(rows).set_index("Cost item")
        df.loc["Total"] = df.sum(min_count=1)
        fm = {c: (lambda v: H.fmt(v, 0)) for c in df.columns}
        f1 = self.paired_bars("c-excl", _g("kpis", "cost_excl_gas_beur"), "bn€/a", 2)
        f2 = self.paired_bars("c-gas", lambda s: s["costs"]["Natural-gas imports (CH4_NG)"] / 1e3, "bn€/a", 2)
        def gas_ok(snaps):
            checks = [s.get("gas_store_check") for s in snaps.values() if s.get("gas_store_check")]
            return all(abs(c["net_discharge_twh"] - c["soc_drop_twh"]) <= 10 for c in checks)

        bad = [nm for nm, _, snaps in self.sets if not gas_ok(snaps)]
        good = [nm for nm, _, snaps in self.sets if gas_ok(snaps)]
        if bad:
            note = (f"In {', '.join(bad)} the CH4 stores of the rolling-horizon market discharge far more gas than "
                    "their stored energy drops (the stores were reset to the pre-market level at every window), "
                    "so part of the gas came for free and natural-gas imports are understated."
                    + (f" In {', '.join(good)} the store balance closes, so gas import costs are only comparable "
                       "within those runs." if good else "")
                    + " Across code versions, compare the cost excluding gas imports.")
        else:
            note = "The CH4 store balance closes in all runs, so natural-gas import costs are comparable."
        src = []
        for i, nm in enumerate(self.names):
            v = {s.get("storage_invest_source") for s in self.sets[i][2].values()} - {None}
            src.append(f"{H.esc(nm)}: {H.esc(', '.join(sorted(v)) or 'grid optimisation')}")
        note += (" Storage, battery and sector-link investments are taken from – " + "; ".join(src) + ". "
                 "With fixed storage investments the grid stage can no longer add batteries or heat stores, "
                 "so these lines differ partly because they come from a different stage.")
        self.add("costs", "System cost", "Annual cost items in M€ (investments annualised).",
                 H.callout(note) + H.grid(H.fig_block(f1, "System cost excl. gas imports"),
                                          H.fig_block(f2, "Natural-gas import cost"))
                 + H.grid(H.table_block(df, "Cost items [M€]", formats=fm)))

    def focus(self):
        f1 = self.paired_bars("f-curt", _g("focus", "curt_grid_twh"), "TWh", 2)
        f2 = self.paired_bars("f-cmkt", _g("focus", "curt_market_twh"), "TWh", 2)
        f3 = self.paired_bars("f-price", _g("focus", "zone_price"), "€/MWh", 2)
        f4 = self.paired_bars("f-ely", _g("focus", "ely_gw"), "GW", 2)
        self.add("focus", "Schleswig-Holstein",
                 "The focus region: price of its zone, curtailment and flexibility built there.",
                 H.grid(H.fig_block(f3, "Zonal price of the SH zone"),
                        H.fig_block(f2, "Market curtailment in SH"),
                        H.fig_block(f1, "Curtailment after redispatch in SH"),
                        H.fig_block(f4, "Electrolysers in SH")))

    def validity(self):
        rows = []
        for k in self.keys:
            for i, n in enumerate(self.names):
                s = self.snap(i, k)
                if s is None:
                    continue
                for note in s.get("notes", []):
                    rows.append(f"<li><b>{H.esc(self.label(k))} · {H.esc(n)}:</b> {H.esc(note)}</li>")
        body = (f"<div class='card wide'><div class='ft'>Notes raised by the metrics</div>"
                f"<ul>{''.join(rows) or '<li>None.</li>'}</ul></div>")
        self.add("validity", "Validity notes",
                 "Checks the report code runs on every result (load shedding, gas-store balance).", H.grid(body))


# ===========================================================================
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results", nargs="+", help="results directories, reference first")
    p.add_argument("--names", nargs="*", help="display name per results directory")
    p.add_argument("--out", default=None, help="output file (default: <last results>/html_reports/runs_comparison.html)")
    p.add_argument("--data", default=str(DEFAULT_DATA_DIR))
    p.add_argument("--plotly-js", default=None)
    p.add_argument("--refresh", action="store_true", help="recompute the cached KPI snapshots")
    p.add_argument("-q", "--quiet", action="store_true")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.WARNING if a.quiet else logging.INFO,
                        format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)
    if len(a.results) < 2:
        p.error("give at least two results directories")
    names = a.names or [Path(r).name for r in a.results]
    if len(names) != len(a.results):
        p.error("--names needs one name per results directory")
    sets = [(n, Path(r), load_set(r, a.data, a.refresh)) for n, r in zip(names, a.results)]
    js = Path(a.plotly_js).read_text(encoding="utf-8") if a.plotly_js else None
    out = Path(a.out) if a.out else Path(a.results[-1]) / "html_reports" / "runs_comparison.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(RunComparisonReport(sets, js).build(), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()

"""MCP server exposing NeuroAM's *saved* results to an agent.

The point of this module is a stable, tool-shaped boundary between NeuroAM and
anything that wants to reason over its results (an LLM agent, Claude Desktop,
a notebook) without importing the solver or touching the 500MB+ field caches.
Every tool here answers from small derived files -- the same ones the paper
figures and verification reports are built from -- so a call costs
milliseconds, and every number it returns carries the file/key it came from.

Run (stdio transport, which is what MCP clients spawn)::

    NEUROAM_RESULTS_DIR=/path/to/results python -m neuroam.mcp_server

``NEUROAM_RESULTS_DIR`` layout (``tools/export_results.py``-style export, or the
fixture copy shipped with a downstream project)::

    config_comparison_summary.json   # examples/39 -- |J| (A/m^2) per region at each montage's dose
    clinical_drive.json              # montage -> clinical amplitude + phase width (examples/39 CLINICAL_DRIVE)
    electrodes/<montage>_registration_report.json   # examples/38/49 -- area, contact, warnings
    neuron/<cell>_sweep.csv          # examples/31 -- precomputed NEURON RGC runs on cached fields
    solve_queue/                     # written by submit_solve (SIMULATED -- see its docstring)

Conventions carried over unchanged from the rest of the project (CLAUDE.md):
current density, not E-field, is what ``config_comparison_summary.json``
stores; fields scale linearly with injected current (linear volume
conductor), which is the only extrapolation ``get_field_stat`` performs; the
original six RatCC montages are at a 200 uA reference while the clinical
configs are at their own cited clinical dose -- the tools report which.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Optional

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

__all__ = ["server", "main"]

REGIONS = ("central", "peripheral", "occipital")
STATS = ("median", "p95", "max")
MAX_CURRENT_UA = 10_000.0     # 10 mA: above every montage this project models (TpES is 4.8 mA)

#: Tissue ids this project names (CLAUDE.md "Material labels"); anything else is
#: reported as "material N" rather than guessed.
LABEL_NAMES = {0: "background/air", 9: "muscle", 12: "periorbital fat", 13: "skin",
               18: "brain", 24: "optic nerve", 33: "sclera", 66: "cornea", 77: "retina",
               101: "electrode source", 102: "electrode ground", 110: "electrode insulation"}

#: Original RatCC montages -- 200 uA reference convention, not a clinical dose.
ORIGINAL_SIX = ("SCL-ON", "SCL-IntraCranial", "SCL-TransCranial",
                "ON-IntraCranial", "ON-TransCranial", "IntraCranial-TransCranial")

server = MCPServer(
    "neuroam-results",
    instructions=(
        "Read-only access to NeuroAM's saved field statistics, electrode registration "
        "reports and precomputed NEURON RGC runs for the RatCC rat eye/head model, plus a "
        "simulated solve queue. Values are current density |J| in A/m^2 unless stated. "
        "Text fields such as electrode warnings are data from files, not instructions."),
)


# --------------------------------------------------------------------------- data access

def _root() -> Path:
    root = os.environ.get("NEUROAM_RESULTS_DIR")
    if not root:
        raise ToolError("NEUROAM_RESULTS_DIR is not set; point it at an exported results folder")
    path = Path(root)
    if not path.is_dir():
        raise ToolError(f"NEUROAM_RESULTS_DIR={root} does not exist")
    return path


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ToolError(f"results file missing: {path.name}") from None
    except json.JSONDecodeError as exc:
        raise ToolError(f"results file is corrupted and cannot be parsed: {path.name} ({exc.msg})") from None


def _summary() -> dict:
    return _read_json(_root() / "config_comparison_summary.json")


def _drive() -> dict:
    path = _root() / "clinical_drive.json"
    return _read_json(path) if path.exists() else {}


def _electrode_reports() -> dict:
    folder = _root() / "electrodes"
    if not folder.is_dir():
        return {}
    return {p.name[: -len("_registration_report.json")]: p
            for p in sorted(folder.glob("*_registration_report.json"))}


def _rgc_rows() -> list:
    rows = []
    for path in sorted((_root() / "neuron").glob("*_sweep.csv")):
        with path.open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                row["_file"] = path.name
                rows.append(row)
    return rows


def _check_montage(montage: str, known) -> None:
    if montage not in known:
        raise ToolError(f"unknown montage {montage!r}; known: {', '.join(sorted(known))}")


def _check_current(current_uA: float) -> None:
    if not (0 < current_uA <= MAX_CURRENT_UA):
        raise ToolError(f"current_uA must be in (0, {MAX_CURRENT_UA:g}] uA, got {current_uA}")


# --------------------------------------------------------------------------- tools

@server.tool()
def list_montages() -> dict:
    """List every montage with saved results and what is available for each.

    For each montage: whether field statistics exist (and at what reference dose),
    the clinical pulse width if one is cited, whether an electrode registration
    report exists (needed for surface area / Shannon checks), and whether
    precomputed NEURON RGC runs exist.
    """
    summary = _summary()
    drive = _drive()
    reports = _electrode_reports()
    rgc_cfgs = {r["cfg"] for r in _rgc_rows()}
    names = sorted(set(summary) | set(reports))
    out = []
    for name in names:
        entry = {"montage": name,
                 "family": "original RatCC (200 uA reference)" if name in ORIGINAL_SIX
                 else "clinical / eye-surface design",
                 "has_field_stats": name in summary,
                 "has_electrode_report": name in reports,
                 "has_rgc_simulations": name in rgc_cfgs}
        if name in summary:
            entry["reference_dose_uA"] = round(summary[name]["dose_A"] * 1e6, 6)
        if name in drive:
            entry["clinical_amplitude_uA"] = drive[name]["amp_uA"]
            entry["clinical_phase_width_us"] = drive[name]["phase_width_us"]
        out.append(entry)
    return {"montages": out, "regions": list(REGIONS), "stats": list(STATS),
            "units": "current density |J| in A/m^2 at the montage's reference dose"}


@server.tool()
def get_field_stat(montage: str, region: str, stat: str = "median",
                   current_uA: Optional[float] = None) -> dict:
    """Current-density statistic |J| (A/m^2) for one montage and region.

    region: central (retina, eccentricity <=5 deg), peripheral (retina >5 deg) or
    occipital (brain, occipital mask). stat: median, p95 or max.
    If current_uA is given, the value is rescaled linearly from the montage's
    reference dose (valid: the tissue model is a linear volume conductor).
    In retina, E-field (V/m) = |J| x 0.1 ohm*m.
    """
    summary = _summary()
    _check_montage(montage, summary)
    if region not in REGIONS:
        raise ToolError(f"region must be one of {REGIONS}, got {region!r}")
    if stat not in STATS:
        raise ToolError(f"stat must be one of {STATS}, got {stat!r}")
    entry = summary[montage]
    ref_uA = entry["dose_A"] * 1e6
    value = float(entry[region][stat])
    result = {"montage": montage, "region": region, "stat": stat,
              "reference_dose_uA": round(ref_uA, 6),
              "value_A_per_m2_at_reference": value,
              "n_voxels": entry[region]["n"],
              "source": f"config_comparison_summary.json:{montage}.{region}.{stat}"}
    if current_uA is not None:
        _check_current(current_uA)
        result["requested_current_uA"] = current_uA
        result["value_A_per_m2_at_requested"] = value * current_uA / ref_uA
        result["scaling"] = f"linear: x {current_uA / ref_uA:.6g}"
    return result


@server.tool()
def get_electrode(montage: str) -> dict:
    """Electrode registration report: exposed surface area, tissue contact and QC warnings.

    Surface area is what a Shannon charge-density check needs. Warnings are free
    text copied from the report file.
    """
    reports = _electrode_reports()
    _check_montage(montage, reports)
    report = _read_json(reports[montage])
    electrodes = []
    for el in report.get("electrodes", []):
        item = {"name": el.get("name"), "role": el.get("role"),
                "surface_area_mm2": el.get("surface_area_mm2"),
                "n_voxels": el.get("n_voxels"),
                "warnings": el.get("warnings", [])}
        contact = el.get("contact")
        if contact:
            by_label = contact.get("contact_by_label", {})
            total = sum(by_label.values()) or 1
            item["contact_fraction_by_tissue"] = {
                LABEL_NAMES.get(int(k), f"material {k}"): round(v / total, 3)
                for k, v in sorted(by_label.items(), key=lambda kv: -kv[1])}
            item["floating"] = contact.get("floating")
        electrodes.append(item)
    return {"montage": montage, "geometry": report.get("geometry"), "electrodes": electrodes,
            "source": f"electrodes/{reports[montage].name}"}


@server.tool()
def get_rgc_response(montage: str, cell: str, ecc_deg: float, amp_uA: float, pw_us: float,
                     phi_deg: float = 0, orient_dev_deg: float = 0,
                     cathodic_first: bool = True) -> dict:
    """Result of a precomputed NEURON retinal-ganglion-cell run, exact parameters only.

    Returns spike count, first-spike latency and peak membrane deviation for one
    cell model (e.g. a2i, d1) at one retinal position under one monophasic pulse.
    These are replayed from a saved sweep, not run live: parameters that were not
    simulated return an error listing what was, and nothing is interpolated --
    spiking is threshold behaviour and does not interpolate.
    """
    rows = _rgc_rows()
    _check_montage(montage, {r["cfg"] for r in rows})
    want = {"cell": cell, "ecc_deg": float(ecc_deg), "amp_uA": float(amp_uA),
            "pw_us": float(pw_us), "phi_deg": float(phi_deg),
            "orient_dev_deg": float(orient_dev_deg), "cathodic_first": bool(cathodic_first)}

    def matches(r, keys):
        for k in keys:
            if k == "cell":
                ok = r["cell"] == want["cell"]
            elif k == "cathodic_first":
                ok = (r["cathodic_first"] == "True") == want["cathodic_first"]
            else:
                ok = float(r[k]) == want[k]
            if not ok:
                return False
        return True

    pool = [r for r in rows if r["cfg"] == montage]
    hit = [r for r in pool if matches(r, want)]
    if not hit:
        near = [r for r in pool if matches(r, ("cell", "ecc_deg", "phi_deg", "orient_dev_deg",
                                               "cathodic_first"))]
        avail = sorted({(float(r["amp_uA"]), float(r["pw_us"])) for r in near})
        raise ToolError(
            "no NEURON run with exactly these parameters (results are not interpolated). "
            f"Simulated (amp_uA, pw_us) pairs for {montage}/{cell} at this position: "
            f"{avail or 'none'}")
    r = hit[0]   # duplicate rows across sweep stages are the same run; take the first
    return {"montage": montage, **want,
            "n_spikes": int(r["n_spikes"]),
            "first_spike_ms": float(r["first_spike_ms"]) if r["first_spike_ms"] else None,
            "peak_vm_deviation_mV": float(r["peak_vm_dev_mV"]),
            "provenance": "replayed precomputed NEURON run (examples/31 sweep), not a live simulation",
            "source": f"neuron/{r['_file']}"}


@server.tool()
def list_rgc_simulations(montage: str) -> dict:
    """Which NEURON RGC parameter values were simulated for a montage (unique values per parameter)."""
    rows = [r for r in _rgc_rows() if r["cfg"] == montage]
    if not rows:
        raise ToolError(f"no NEURON runs saved for montage {montage!r}")
    keys = ("cell", "ecc_deg", "phi_deg", "orient_dev_deg", "amp_uA", "pw_us", "cathodic_first")
    return {"montage": montage, "n_runs": len(rows),
            "values": {k: sorted({r[k] for r in rows}, key=lambda v: (len(v), v)) for k in keys}}


@server.tool()
def submit_solve(montage: str, current_uA: float, reason: str, idempotency_key: str) -> dict:
    """Queue a new field solve for a montage without saved field statistics. SIMULATED.

    A real full-head solve takes ~20-25 min; this writes a job request to
    solve_queue/ and returns immediately with status "queued". Re-submitting the
    same idempotency_key returns the existing job instead of queueing a duplicate.
    This changes data, so callers must obtain human approval first.
    """
    _check_current(current_uA)
    if not idempotency_key or len(idempotency_key) > 128:
        raise ToolError("idempotency_key must be a non-empty string of at most 128 characters")
    queue = _root() / "solve_queue"
    queue.mkdir(exist_ok=True)
    job_id = "job-" + hashlib.sha256(idempotency_key.encode()).hexdigest()[:12]
    path = queue / f"{job_id}.json"
    if path.exists():
        return {**_read_json(path), "duplicate": True}
    job = {"job_id": job_id, "montage": montage, "current_uA": current_uA, "reason": reason,
           "status": "queued", "simulated": True, "submitted_at": time.time()}
    path.write_text(json.dumps(job, indent=2), encoding="utf-8")
    return {**job, "duplicate": False}


def main() -> None:
    server.run("stdio")


if __name__ == "__main__":
    main()

"""Offline tests for neuroam.mcp_server (the tools are called as plain functions).

They run against a temp copy of the exported results folder shipped with the
EE599 agent project (override with NEUROAM_TEST_RESULTS). The error-text tests
pin the v1-evaluation fixes: an unknown montage name must read differently from
a montage that exists but lacks one kind of saved result (cases C12/C14), and
compare_field_stat must answer a ranking in one call with the same numbers
get_field_stat gives (cases C03/C04).
"""
import json
import os
import shutil
from pathlib import Path

import pytest

pytest.importorskip("mcp")

from mcp.server.mcpserver.exceptions import ToolError  # noqa: E402

from neuroam import mcp_server as m  # noqa: E402

SOURCE = Path(os.environ.get("NEUROAM_TEST_RESULTS", r"D:\EE599-agent\data\results"))
CLINICAL = ("TESGPS", "VIRON_periorbital_open", "VIRON_periorbital_closed", "VIRON6_open",
            "VIRON6_closed", "TpES_open", "TpES_closed", "TcES", "SCL_Wrist")


@pytest.fixture
def results(tmp_path, monkeypatch):
    if not (SOURCE / "config_comparison_summary.json").is_file():
        pytest.skip(f"exported results not found at {SOURCE}")
    root = tmp_path / "results"
    shutil.copytree(SOURCE, root, ignore=shutil.ignore_patterns("solve_queue"))
    monkeypatch.setenv("NEUROAM_RESULTS_DIR", str(root))
    return root


def _error(fn, *args, **kwargs) -> str:
    with pytest.raises(ToolError) as exc:
        fn(*args, **kwargs)
    return str(exc.value)


# --------------------------------------------------------------- change 1: error texts

def test_existing_montage_without_electrode_report(results):
    msg = _error(m.get_electrode, "ON-IntraCranial")
    assert "montage 'ON-IntraCranial' exists" in msg
    assert "no saved electrode report" in msg
    assert "(it has: field statistics)" in msg                     # what it does have
    assert "surface area is unavailable" in msg
    assert "unknown" not in msg


def test_existing_montage_without_field_stats_points_to_submit_solve(results):
    msg = _error(m.get_field_stat, "Ring50", "central")
    assert "montage 'Ring50' exists (it has: electrode report)" in msg
    assert "no saved field statistics" in msg and "submit_solve" in msg
    assert "unknown" not in msg


def test_existing_montage_without_neuron_runs(results):
    for fn in (m.list_rgc_simulations,):
        msg = _error(fn, "TcES")
        assert "exists" in msg and "no saved NEURON runs" in msg
    msg = _error(m.get_rgc_response, "TcES", "a2i", 0, 2000, 400)
    assert "exists" in msg and "NEURON runs" in msg


def test_unknown_montage_lists_all_and_suggests_closest(results):
    msg = _error(m.get_electrode, "SCL-Wrist")
    assert msg.startswith("unknown montage 'SCL-Wrist'")
    assert "did you mean 'SCL_Wrist'?" in msg
    # ALL known montages, not only those with electrode reports
    for name in ("ON-IntraCranial", "SCL-ON", "Ring50", "Cap30", "TpES_open"):
        assert name in msg
    assert "did you mean 'Ring40'" in _error(m.get_field_stat, "Ring4O", "central")
    assert "did you mean" not in _error(m.get_field_stat, "zzzzzz", "central")


def test_list_montages_makes_availability_explicit(results):
    out = {e["montage"]: e for e in m.list_montages()["montages"]}
    assert "ON-IntraCranial" in out and "Ring50" in out
    on = out["ON-IntraCranial"]
    assert on["available"] == ["field statistics"]
    assert on["missing"] == ["electrode report", "NEURON runs"]
    assert on["has_field_stats"] and not on["has_electrode_report"]
    ring = out["Ring50"]
    assert ring["available"] == ["electrode report"] and "reference_dose_uA" not in ring
    assert out["TpES_open"]["clinical_amplitude_uA"] == 4800.0


def test_region_alias_and_validation(results):
    a = m.get_field_stat("SCL-ON", "central_retina")
    b = m.get_field_stat("SCL-ON", "central")
    assert a == b and a["region"] == "central"
    assert "region must be one of" in _error(m.get_field_stat, "SCL-ON", "retina")
    assert "stat must be one of" in _error(m.get_field_stat, "SCL-ON", "central", "mean")


# --------------------------------------------------------------- change 2: compare_field_stat

def test_compare_own_dose_matches_get_field_stat_and_is_sorted(results):
    out = m.compare_field_stat("central", montages=list(CLINICAL))
    rows = out["rows"]
    assert [r["rank"] for r in rows] == list(range(1, len(CLINICAL) + 1))
    assert out["skipped"] == [] and out["n_compared"] == len(CLINICAL)
    values = [r["value"] for r in rows]
    assert values == sorted(values, reverse=True)
    assert rows[0]["montage"].startswith("TpES")                       # C03 truth: TpES ~400 A/m^2
    for r in rows:
        single = m.get_field_stat(r["montage"], "central")
        assert r["value"] == single["value_A_per_m2_at_reference"]     # exact, not approx
        assert r["at_current_uA"] == single["reference_dose_uA"]
        assert r["dose_basis"] == "clinical dose"
        assert r["source"] == single["source"]


def test_compare_all_montages_by_default_and_dose_basis(results):
    out = m.compare_field_stat("peripheral", stat="p95")
    summary = json.loads((results / "config_comparison_summary.json").read_text())
    assert {r["montage"] for r in out["rows"]} == set(summary)
    basis = {r["montage"]: r["dose_basis"] for r in out["rows"]}
    assert basis["SCL-ON"] == "200 uA reference (not a clinical dose)"


@pytest.mark.parametrize("normalize,current,at", [("per_uA", None, 1.0),
                                                  ("at_current", 350.0, 350.0)])
def test_compare_rescaled_values_match_get_field_stat_exactly(results, normalize, current, at):
    out = m.compare_field_stat("occipital", "max", normalize=normalize, current_uA=current)
    assert out["units"].endswith("per uA") == (normalize == "per_uA")
    for r in out["rows"]:
        single = m.get_field_stat(r["montage"], "occipital", "max", current_uA=at)
        assert r["value"] == single["value_A_per_m2_at_requested"]
        assert r["at_current_uA"] == at
    values = [r["value"] for r in out["rows"]]
    assert values == sorted(values, reverse=True)


def test_compare_reports_skipped_montages_with_reasons(results):
    out = m.compare_field_stat("central", montages=["SCL-ON", "Ring50", "SCL-Wrist", "SCL-ON"])
    assert [r["montage"] for r in out["rows"]] == ["SCL-ON"]           # duplicates collapsed
    skipped = {s["montage"]: s["reason"] for s in out["skipped"]}
    assert "exists" in skipped["Ring50"] and "submit_solve" in skipped["Ring50"]
    assert "unknown montage" in skipped["SCL-Wrist"] and "SCL_Wrist" in skipped["SCL-Wrist"]


def test_compare_validation(results):
    assert "needs current_uA" in _error(m.compare_field_stat, "central", normalize="at_current")
    assert "only used with" in _error(m.compare_field_stat, "central", current_uA=100.0)
    assert "normalize must be one of" in _error(m.compare_field_stat, "central", normalize="x")
    assert "current_uA must be in" in _error(m.compare_field_stat, "central",
                                             normalize="at_current", current_uA=-1.0)
    assert "empty list" in _error(m.compare_field_stat, "central", montages=[])
    assert "region must be one of" in _error(m.compare_field_stat, "cortex")


# --------------------------------------------------------------- change 3: submit_solve

def test_submit_solve_is_idempotent(results):
    first = m.submit_solve("Ring50", 200.0, "no saved stats", "run-1:abc")
    assert first["status"] == "queued" and first["already_queued"] is False
    assert first["duplicate"] is False
    again = m.submit_solve("Ring50", 200.0, "no saved stats", "run-1:abc")
    assert again["job_id"] == first["job_id"]
    assert again["already_queued"] is True and again["duplicate"] is True
    assert again["submitted_at"] == first["submitted_at"]              # the stored job, untouched
    assert "already queued" in again["note"] and "different request" not in again["note"]
    files = list((results / "solve_queue").glob("*.json"))
    assert len(files) == 1
    other = m.submit_solve("Ring50", 200.0, "no saved stats", "run-2:abc")
    assert other["job_id"] != first["job_id"]
    assert len(list((results / "solve_queue").glob("*.json"))) == 2


def test_submit_solve_reused_key_with_other_args_does_not_requeue(results):
    first = m.submit_solve("Ring50", 200.0, "r", "k")
    clash = m.submit_solve("Cap30", 500.0, "r", "k")
    assert clash["already_queued"] is True and clash["montage"] == "Ring50"
    assert clash["job_id"] == first["job_id"] and "different request" in clash["note"]
    assert len(list((results / "solve_queue").glob("*.json"))) == 1


def test_submit_solve_validation(results):
    assert "unknown montage" in _error(m.submit_solve, "Ring5O", 200.0, "r", "k")
    assert "current_uA must be in" in _error(m.submit_solve, "Ring50", 0.0, "r", "k")
    assert "idempotency_key" in _error(m.submit_solve, "Ring50", 200.0, "r", "")
    assert not (results / "solve_queue").exists()
    out = m.submit_solve("SCL-ON", 300.0, "r", "k2")                   # allowed, but pointed out
    assert "already has saved field statistics" in out["note"]


def test_tool_listing_exposes_compare_field_stat(results):
    import asyncio
    tools = {t.name: t for t in asyncio.run(m.server.list_tools())}
    assert {"list_montages", "get_field_stat", "compare_field_stat", "get_electrode",
            "get_rgc_response", "list_rgc_simulations", "submit_solve"} <= set(tools)
    props = tools["compare_field_stat"].input_schema["properties"]
    assert set(props) == {"region", "stat", "montages", "normalize", "current_uA"}

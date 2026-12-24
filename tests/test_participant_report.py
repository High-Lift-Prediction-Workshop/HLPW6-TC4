"""Local report tests use only synthetic evaluator output and compact support."""

from __future__ import annotations

import re
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest

from hlpw6_aiml import report
from hlpw6_aiml.contracts import ContractError
from hlpw6_aiml.demo import create_demo
from hlpw6_aiml.evaluation import evaluate_entry
from hlpw6_aiml.jsonio import read_json, sha256_bytes, write_json
from hlpw6_aiml.participant_report import write_report
from hlpw6_aiml.profiles import encode_profiles
from hlpw6_aiml.reference.compact_profiles import load_compact_support_npz, support_sha256


class DemoProfiles:
    manifest_sha256 = "a" * 64

    def __init__(self, root: Path):
        self.root = root
        self.calls = []
        self.overrides = {}

    def case(self, case_id, *, expected_sources=None):
        self.calls.append(case_id)
        if case_id in self.overrides:
            support = self.overrides[case_id]
            return support, support_sha256(support)
        return load_compact_support_npz(self.root / "cases" / case_id / "profiles.npz")


def _evaluation(tmp_path, scope="surface_and_volume"):
    demo = tmp_path / "demo"
    create_demo(demo, scope)
    root = demo / "output"
    result = evaluate_entry(demo / "entry", demo / "support", root, demonstration=True)
    return root, DemoProfiles(demo / "support"), result["submission"]["test_case_ids"]


def _charts(document):
    return [ElementTree.fromstring(svg) for svg in re.findall(r"<svg .*?</svg>", document, re.S)]


def test_no_support_preserves_original_report(tmp_path):
    root, _, ids = _evaluation(tmp_path)
    original, output = tmp_path / "base.html", tmp_path / "report.html"
    report.write_report(root, original)
    assert write_report(root, output) == {"report": str(output)}
    assert output.read_bytes() == original.read_bytes()
    assert all(cid in output.read_text() for cid in ids)


def test_selected_case_keeps_split_score_and_escapes_fields(tmp_path):
    root, rebuilt, (first, second) = _evaluation(tmp_path)
    result = read_json(root / "result.json")
    result["submission"]["method_name"] = '<script>alert("test")</script>'
    result["split"]["label"] = "A & B"
    result["profile_support_manifest_sha256"] = rebuilt.manifest_sha256
    write_json(root / "result.json", result)
    regional = read_json(root / "regional-diagnostics.json")
    rows = regional["fields"].pop("surface_pressure")
    rows[0]["region_id"] = "<img onerror='bad'>"
    rows[0]["pooled_relative_l2_percent"] = None
    regional["fields"]["<pressure>"] = rows
    write_json(root / "regional-diagnostics.json", regional)

    output = tmp_path / "local/report.html"
    assert write_report(root, output, rebuilt, case_id=second) == {"report": str(output)}
    html = output.read_text(encoding="utf-8")
    assert rebuilt.calls == [second]
    assert "2 cases" in html and first not in html and second in html
    assert "Overall score: 100.0/100" in html
    assert "Metric IDs and weighting" in html and "Split results" in html
    assert "Regional diagnostics" in html and "zero score weight" in html
    assert "Mean normalized RMSE (%)" in html and "Squared error share (%)" in html
    assert f"<td>{rows[0]['entity_count']}</td>" in html and "<td>—</td>" in html
    assert "&lt;pressure&gt;" in html and "&lt;img onerror=&#x27;bad&#x27;&gt;" in html
    assert "&lt;script&gt;" in html and "A &amp; B" in html
    assert not any(token in html for token in ("<script", "<img", "https://", "http://", "NaN"))
    charts = _charts(html)
    assert len(charts) == 15
    assert [svg.findtext("title") for svg in charts[-5:]] == [
        f"Station {name}" for name in ("B.2", "B.3", "C.1", "C.2", "C.3")
    ]
    with pytest.raises(FileExistsError):
        write_report(root, output, rebuilt)
    assert output.read_text(encoding="utf-8") == html


def test_surface_only_and_large_split_render_only_first_case(tmp_path):
    root, rebuilt, (first, second) = _evaluation(tmp_path, "surface_only")
    small, large = tmp_path / "small.html", tmp_path / "large.html"
    write_report(root, small, rebuilt)
    metrics = read_json(root / "metrics/cases.json")
    metrics["cases"].extend(
        {"case_id": f"other-{i}", "metric_values": {"unused": i}} for i in range(1500)
    )
    write_json(root / "metrics/cases.json", metrics)
    write_report(root, large, rebuilt)
    html = large.read_text(encoding="utf-8")
    assert rebuilt.calls == [first, first]
    assert "1502 cases" in html and second not in html and "other-" not in html
    assert html == small.read_text(encoding="utf-8").replace(" · 2 cases", " · 1502 cases")
    assert "Overall score: 60.0/100" in html and "Not submitted (surface only)" in html
    assert len(_charts(html)) == 10 and "Station B.2" not in html


def test_compact_resets_disconnected_graphs_and_interior_speed_gaps(tmp_path):
    root, rebuilt, (cid, _) = _evaluation(tmp_path)
    support, _ = rebuilt.case(cid)
    # Three branches in row A: two on one graph, the third on a separate graph.
    support["cp_branch_row_code"][:3] = 0
    support["cp_branch_graph_component_code"][2] = 1
    support["cp_xyz_in"][3:6, 0] = [2, 1.5, 1]
    support["cp_xyz_in"][6:9, 0] += 3
    support["velocity_valid_mask"][[4, 5, 7, 800]] = False
    valid = support["velocity_valid_mask"]
    support["velocity_line_length_weights_in"][~valid] = 0
    speed = support["velocity_truth_speed_over_uinf"]
    speed[~valid] = np.nan
    speed[valid] = np.arange(valid.sum()) % 8 / 8.0
    rebuilt.overrides[cid] = support
    # The sub-quantum perturbation must disappear in the plotted compact prediction.
    predicted_cp = support["cp_truth"] + 0.0004
    predicted_cp[-1] += 1
    predicted_speed = speed.copy()
    predicted_speed[-1] += 1
    payload, metadata, _ = encode_profiles(
        predicted_cp, predicted_speed, support, "surface_and_volume"
    )
    index = read_json(root / "profiles/index.json")
    row = index["cases"][0]
    (root / row["path"]).write_bytes(payload)
    row.update(metadata, sha256=sha256_bytes(payload))
    write_json(root / "profiles/index.json", index)
    metrics = read_json(root / "metrics/cases.json")
    metrics["cases"][0].update(profile_metadata=metadata, profile_sha256=row["sha256"])
    write_json(root / "metrics/cases.json", metrics)

    output = tmp_path / "gaps.html"
    write_report(root, output, rebuilt)
    charts = _charts(output.read_text(encoding="utf-8"))
    cp, station = charts[0], charts[-5]
    assert cp.findtext("title") == "Row A · physical graphs: 2"
    for chart, sizes in ((cp, [3, 3, 3]), (station, [3, 792])):
        truth = chart.findall(".//polyline[@class='truth']")
        pred = chart.findall(".//polyline[@class='prediction']")
        assert [len(line.get("points").split()) for line in truth] == sizes
        assert [line.get("points") for line in truth] == [line.get("points") for line in pred]
    for chart in (charts[-6], charts[-1]):  # row J and station C.3 deliberately differ
        truth, pred = chart.findall(".//polyline")
        assert truth.get("points").split()[:-1] == pred.get("points").split()[:-1]
        assert truth.get("points").split()[-1] != pred.get("points").split()[-1]
    reverse = cp.findall(".//polyline[@class='prediction']")[1]
    xs = [float(point.split(",")[0]) for point in reverse.get("points").split()]
    assert xs[0] > xs[1] > xs[2]
    dots = station.findall(".//circle")
    assert [dot.get("class") for dot in dots] == ["truth", "prediction"]
    assert dots[0].get("cx") == dots[1].get("cx") == "67.00"  # requested row 6 of 0..800
    assert dots[0].get("cy") == dots[1].get("cy")


def test_invalid_selection_or_evidence_leaves_no_report(tmp_path):
    root, rebuilt, _ = _evaluation(tmp_path)
    output = tmp_path / "missing.html"
    with pytest.raises(ContractError, match="case_id"):
        write_report(root, output, rebuilt, case_id="not-evaluated")
    assert not rebuilt.calls and not output.exists()
    index = read_json(root / "profiles/index.json")
    row = index["cases"][0]
    row["surface_cp"]["prediction_order_sha256"] = "0" * 64
    write_json(root / "profiles/index.json", index)
    with pytest.raises(ContractError, match="identity or order"):
        write_report(root, output, rebuilt)
    (root / row["path"]).write_bytes(b"corrupt")
    with pytest.raises(ContractError, match="checksum"):
        write_report(root, output, rebuilt)
    row["path"] = "../outside.npz"
    write_json(root / "profiles/index.json", index)
    with pytest.raises(ContractError, match="unsafe"):
        write_report(root, output, rebuilt)
    assert not output.exists()

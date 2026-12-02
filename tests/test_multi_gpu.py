"""Tests for captures of multi-GPU runs: one process per GPU worker, pipeline-parallel step markers and
NCCL collectives."""

import json
import shutil
from types import SimpleNamespace

import pytest

from ledger import analyze, profile
from ledger.vllm_regions import linear_widths
from report import section, table_rows

WEIGHT = [{"name": "layers.0.weight"}]


def row(name, start, end, weights=(), partial=()):
    return {"name": name, "start": start, "end": end, "us": (end - start) / 1e3, "grid": (1, 1, 1),
            "weights": list(weights), "partial": list(partial)}


def test_busy_and_gaps_span_ends_at_the_last_kernel_to_finish():
    """A launch that starts early and outlasts the last one to start (a collective) ends the span."""
    rows = [row("wait", 0, 1000), row("a", 100, 200), row("b", 300, 400)]
    span, busy = analyze.busy_and_gaps(rows)
    assert (span, busy) == (1000, 1000)


def test_waiting_counts_only_time_with_nothing_but_collectives():
    rows = [row("ncclDevKernel_Broadcast_RING_LL", 0, 1000), row("gemm", 100, 300), row("gemm", 2000, 2500)]
    assert analyze.waiting(rows) == 800
    assert analyze.waiting([r for r in rows if r["name"] == "gemm"]) == 0


def test_split_steps_folds_markers_without_a_forward_pass():
    """Pipeline parallelism steps a worker for batches at other stages: those markers are not steps,
    and what they launched (a collective) joins the forward pass before them."""
    rows = [
        row(analyze.MARKER, 0, 1),
        row("gemm", 10, 20, WEIGHT),
        row(analyze.MARKER, 30, 31),
        row("ncclDevKernel_SendRecv", 40, 50),
        row(analyze.MARKER, 60, 61),
        row(analyze.MARKER, 70, 71),
        row("gather", 80, 90, partial=["embed.weight"]),
        row("gemm", 91, 99, WEIGHT),
    ]
    markers, steps = analyze.split_steps(rows)
    assert [m["start"] for m in markers] == [0, 70]
    assert [[r["name"] for r in step] for step in steps] == [["gemm", "ncclDevKernel_SendRecv"], ["gather", "gemm"]]


def test_split_steps_keeps_every_marker_without_a_memory_map():
    rows = [row(analyze.MARKER, 0, 1), row("k", 10, 20), row(analyze.MARKER, 30, 31), row("k", 40, 50)]
    markers, steps = analyze.split_steps(rows)
    assert len(markers) == len(steps) == 2


def test_linear_widths_fall_back_to_full_widths():
    """vLLM's ReplicatedLinear has no per-partition widths."""
    assert linear_widths(SimpleNamespace(input_size_per_partition=8, output_size_per_partition=4)) == (8, 4)
    assert linear_widths(SimpleNamespace(input_size=16, output_size=2)) == (16, 2)
    assert linear_widths(SimpleNamespace()) == (None, None)


@pytest.fixture
def two_workers(captures, tmp_path):
    """decode-q38 twice under different pids, as two GPU workers would leave it."""
    capture = tmp_path / "two-workers"
    shutil.copytree(captures / "decode-q38", capture)
    pid = analyze.processes(str(capture))[0]
    for path in list(capture.iterdir()):
        if path.stem.endswith(f"-{pid}"):
            shutil.copy(path, path.with_name(path.name.replace(f"-{pid}.", "-999999.")))
    return capture, pid


def test_loading_several_processes_as_one_is_refused(two_workers):
    capture, pid = two_workers
    assert analyze.processes(str(capture)) == sorted([pid, "999999"])
    with pytest.raises(SystemExit) as exc:
        analyze.load(str(capture))
    assert "ledger report" in str(exc.value)


def test_report_writes_one_report_per_process(two_workers, capsys):
    capture, pid = two_workers
    profile.report_main([str(capture), "--ceiling-gbps", "252"])
    capsys.readouterr()
    reports = [capture / f"pid-{p}" / "report.md" for p in (pid, "999999")]
    texts = [path.read_text() for path in reports]
    assert texts[0].replace(f"pid-{pid}", "") == texts[1].replace("pid-999999", "")
    assert dict(table_rows(section(texts[0], "Step")))["launches"]
    assert json.loads((capture / f"pid-{pid}" / "run.json").read_text())["batch"] == 1
    with pytest.raises(SystemExit):
        profile.report_main([str(capture), "--ceiling-gbps", "252", "--out", str(capture / "one.md")])

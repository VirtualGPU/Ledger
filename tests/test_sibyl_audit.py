"""Tests for ledger.sibyl_audit: Sibyl Omni/DiT recorded artifact liveness, redundancy, and Ledger export."""

import json
import struct
import sys

import pytest

from ledger import analyze, cli, sibyl_audit, steps, transfers
from report import section


def _write_sibyl_fixture(root, include_dead=True):
    """Build a synthetic Sibyl MEMORY_4 + SIBYL_OMNI_STEP_1 rank directory + msprof CSV."""
    pack = root / "rank_0"
    deps = pack / "deps"
    deps.mkdir(parents=True)

    # Addresses:
    # - slab 0 [0x10000000, +4MiB]: live weight (2MiB) + live 2-chunk coalesced zstd (1MiB + 1MiB)
    # - slab 1 [0x20000000, +2MiB]: live input (64KiB) + live output (64KiB)
    # - slab 2 [0x30000000, +4MiB]: dead weight (2MiB) + dead zstd (1MiB)
    # - slab 3 [0x40000000, +2MiB]: completely empty unreferenced HBM slab
    w_live = 0x10000000
    z_live_0 = 0x10200000
    z_live_1 = 0x10300000
    in_va = 0x20000000
    out_va = 0x20010000
    w_dead = 0x30000000
    z_dead = 0x30200000
    slab_dead = 0x40000000

    (deps / "z_live_0.zst").write_bytes(b"A" * 1024)
    (deps / "z_live_1.zst").write_bytes(b"B" * 2048)
    (deps / "z_dead.zst").write_bytes(b"C" * 4096)
    (deps / "fn_gemm.bin").write_bytes(b"MatMulV2_dit_qkv\x00")
    (deps / "fn_trans.bin").write_bytes(b"Transpose_layout\x00")
    (deps / "fn_unused.bin").write_bytes(b"UnusedKernel\x00")

    # Kernel 0 args reference w_live, z_live_0 (chunk 0 of 2-chunk residual), in_va
    # Kernel 1 args reference w_live again (repeated read) and out_va
    args0 = struct.pack("<3Q", w_live, z_live_0, in_va)
    args1 = struct.pack("<2Q", w_live, out_va)
    (deps / "step_args.pak").write_bytes(args0 + args1)

    mem_lines = [
        '"MEMORY_4" 0',
        f'"MAP" {w_live} {4 * 1024 * 1024} 0 1 0',
        f'"MAP" {in_va} {2 * 1024 * 1024} 0 2 0',
        f'"LOAD_WEIGHT" {w_live} {2 * 1024 * 1024} "v1|blocks.0.attn.qkv_proj.weight|raw" "sha_wl"',
        f'"LOAD_ZSTD" {z_live_0} {1024 * 1024} "/remote/deps/z_live_0.zst" "z0" "r0"',
        f'"LOAD_ZSTD" {z_live_1} {1024 * 1024} "/remote/deps/z_live_1.zst" "z1" "r1"',
    ]
    if include_dead:
        mem_lines += [
            f'"MAP" {w_dead} {4 * 1024 * 1024} 0 3 0',
            f'"MAP" {slab_dead} {2 * 1024 * 1024} 0 4 0',
            f'"LOAD_WEIGHT" {w_dead} {2 * 1024 * 1024} "v1|blocks.0.adaln_proj.linear.weight|raw" "sha_wd"',
            f'"LOAD_ZSTD" {z_dead} {1024 * 1024} "/remote/deps/z_dead.zst" "zd" "rd"',
        ]
    mem_lines.append('"END"')
    (pack / "omni_memory.plan").write_text("\n".join(mem_lines) + "\n")

    step_lines = [
        '"SIBYL_OMNI_STEP_1" 0 8 4 2 1',
        '"BINARY" 1 0 "/remote/deps/b1.bin" "s1" "-" "-"',
        '"FUNCTION" 10 1 "/remote/deps/fn_gemm.bin" "sf1"',
        '"FUNCTION" 11 1 "/remote/deps/fn_trans.bin" "sf2"',
        '"STREAM" 1 "acl" 0 0',
        '"COMM" 1 8 0 1 "sibyl-comm-group-v1" 0 "-" "-"',
        f'"INPUT_BIND" "x" {in_va} 65536',
        f'"OUTPUT_BIND" {out_va} 65536',
    ]
    if include_dead:
        step_lines += [
            '"BINARY" 2 0 "/remote/deps/b2.bin" "s2" "-" "-"',
            '"FUNCTION" 12 2 "/remote/deps/fn_unused.bin" "sf3"',
            '"STREAM" 2 "acl" 0 0',
            '"EVENT" 1 "acl" 0',
            '"EVENT" 2 "acl" 0',
        ]
    step_lines += [
        f'"KERNEL" 1 10 24 1 "/remote/deps/step_args.pak@0:{len(args0)}" "a0" "-" "-" "-" "-"',
        f'"KERNEL" 2 11 12 1 "/remote/deps/step_args.pak@{len(args0)}:{len(args1)}" "a1" "-" "-" "-" "-"',
        f'"ALLTOALL" 3 1 {in_va} {out_va} 1024 4 0 1',
    ]
    if include_dead:
        step_lines += [
            '"RECORD" 4 1 1',
            '"WAIT" 5 1 1',  # same-stream redundant event wait
        ]
    step_lines.append('"END"')
    (pack / "omni_step.plan").write_text("\n".join(step_lines) + "\n")

    msprof_out = root / "msprof" / "PROF_000001_test" / "mindstudio_profiler_output"
    msprof_out.mkdir(parents=True)
    op_summary = "\n".join(
        [
            "Device_id,Model ID,Task ID,Stream ID,Op Name,OP Type,OP State,Task Type,Task Start Time(us),Task Duration(us),Task Wait Time(us),Block Num,Mix Block Num",
            "0,1,1,1,MatMulV2_dit_qkv,MatMulV2,N/A,AI_CORE,1000.000\t,500.000,0,24,0",
            "0,1,2,1,Transpose_layout,Transpose,N/A,AI_VECTOR_CORE,1505.000\t,120.000,0,12,0",
            "0,1,N/A,N/A,hcom_alltoall__0,hcom_alltoall,N/A,COMMUNICATION,1630.000\t,300.000,0,N/A,N/A",
        ]
    ) + "\n"
    (msprof_out / "op_summary_20261130.csv").write_text(op_summary)
    return pack, root / "msprof"


def test_sibyl_audit_detects_dead_items_and_coalesces_zstd(tmp_path):
    """Dead weights/residuals/slabs, unused decls, and same-stream events are caught without false positives."""
    pack, msprof = _write_sibyl_fixture(tmp_path / "dirty", include_dead=True)
    cap = tmp_path / "capture"

    summary = sibyl_audit.audit_pack(str(pack), msprof_source=str(msprof), export_capture=str(cap))
    m, s, p = summary["memory"], summary["step"], summary["msprof"]
    u = s["unused_declarations"]

    # Live 2-chunk residual (z_live_0 + z_live_1) must be coalesced and kept alive by pointer to chunk 0.
    assert m["residuals_total_buffers"] == 2
    assert m["residuals_dead_buffers"] == 1
    assert m["residuals_dead_chunks"] == 1
    assert m["residuals_dead_bytes"] == 1024 * 1024
    assert m["residuals_dead_disk_bytes"] == 4096

    # Dead weight and dead slabs accurately isolated.
    assert m["weights_total"] == 2
    assert m["weights_dead"] == 1
    assert m["weights_dead_top"][0]["name"] == "blocks.0.adaln_proj.linear.weight"
    assert m["slabs_total"] == 4
    assert m["slabs_dead"] == 2  # slab 2 (dead weight/zstd only) + slab 3 (empty)

    # Repeated read, unused declarations, redundant same-stream event, and msprof timings.
    assert m["repeated_weights_count"] == 1
    assert m["repeated_weights_top"][0]["reads"] == 2
    assert u["binaries"] == 1
    assert u["handles"] == 1
    assert u["streams"] == 1
    assert u["events"] == 1  # event 2 unused; event 1 used but same-stream redundant
    assert u["comms"] == 0
    assert s["events"]["same_stream_waits"] == 1
    assert s["glue_ops"]["Transpose"] == 1
    assert s["glue_ms"]["Transpose"] == pytest.approx(0.12, abs=1e-3)
    assert p["attached"] is True
    assert p["compute_ms"] == pytest.approx(0.62, abs=1e-3)
    assert p["comm_ms"] == pytest.approx(0.30, abs=1e-3)
    assert sibyl_audit.has_redundancy(summary) is True

    # Exported capture must work seamlessly with ledger.analyze and ledger.transfers.
    report_path = tmp_path / "analyze.md"
    analyze.report(str(cap), ceiling=1600.0, steps=1, out=str(report_path), sms=24)
    text = report_path.read_text()
    assert "blocks.N.attn.qkv_proj.weight" in text
    assert section(text, "Weights read more than once per step")


def test_sibyl_audit_cli_fail_on_unused_gate(tmp_path, monkeypatch):
    """--fail-on-unused exits 1 on redundant plans and 0 on clean plans."""
    dirty_pack, _ = _write_sibyl_fixture(tmp_path / "dirty", include_dead=True)
    out_md = tmp_path / "dirty.md"
    monkeypatch.setattr(sys, "argv", ["ledger", "sibyl-audit", str(dirty_pack), "--out", str(out_md), "--fail-on-unused"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 1
    assert "blocks.0.adaln_proj.linear.weight" in out_md.read_text()

    clean_pack, _ = _write_sibyl_fixture(tmp_path / "clean", include_dead=False)
    clean_md = tmp_path / "clean.md"
    clean_json = tmp_path / "clean.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["ledger", "sibyl-audit", str(clean_pack), "--out", str(clean_md), "--json", str(clean_json), "--fail-on-unused"],
    )
    cli.main()
    data = json.loads(clean_json.read_text())
    assert sibyl_audit.has_redundancy(data) is False


def test_sibyl_audit_preserves_full_step_across_intra_step_gap(tmp_path):
    """An intra-step gap >50ms must not truncate step ops when msprof count equals kernels + collectives."""
    pack, msprof = _write_sibyl_fixture(tmp_path / "gap", include_dead=False)
    op_csv = next(msprof.rglob("op_summary_*.csv"))
    op_csv.write_text(
        "\n".join(
            [
                "Device_id,Model ID,Task ID,Stream ID,Op Name,OP Type,OP State,Task Type,Task Start Time(us),Task Duration(us),Task Wait Time(us),Block Num,Mix Block Num",
                "0,1,1,1,MatMulV2_dit_qkv,MatMulV2,N/A,AI_CORE,1000.000\t,500.000,0,24,0",
                "0,1,2,1,Transpose_layout,Transpose,N/A,AI_VECTOR_CORE,80000.000\t,120.000,0,12,0",
                "0,1,N/A,N/A,hcom_alltoall__0,hcom_alltoall,N/A,COMMUNICATION,80200.000\t,300.000,0,N/A,N/A",
            ]
        )
        + "\n"
    )
    summary = sibyl_audit.audit_pack(str(pack), msprof_source=str(msprof))
    assert summary["msprof"]["compute_ops"] == 2
    assert summary["msprof"]["comm_ops"] == 1
    assert summary["msprof"]["compute_ms"] == pytest.approx(0.62, abs=1e-3)


def test_sibyl_audit_time_breakdown_and_ledger_steps(tmp_path):
    """sibyl-audit reports operator time breakdown + serial comm, and exported capture works with ledger.steps."""
    pack, msprof = _write_sibyl_fixture(tmp_path / "tb", include_dead=False)
    cap = tmp_path / "cap"
    summary = sibyl_audit.audit_pack(
        str(pack), msprof_source=str(msprof), export_capture=str(cap), default_dtype="bfloat16", tokens=5056
    )
    tb = summary["msprof"]["time_breakdown"]
    assert tb["comm_alone_ms"] == pytest.approx(0.30, abs=1e-3)
    cats = {r["category"]: r["ms"] for r in tb["categories"]}
    assert cats["GEMM"] == pytest.approx(0.50, abs=1e-3)
    assert cats["HCCL Comm"] == pytest.approx(0.30, abs=1e-3)
    assert cats["Layout / Glue"] == pytest.approx(0.12, abs=1e-3)
    md = sibyl_audit.format_markdown(summary)
    assert "## Operator Time Breakdown" in md
    assert "serial_comm=0.30 ms" in md

    # Exported capture carries prefill tokens, element-count weight shapes, and a step marker for ledger.steps.
    run_meta = json.loads((cap / "run.json").read_text())
    assert run_meta["prefill"] == 5056
    steps_md = tmp_path / "steps.md"
    steps.report(str(cap), ceiling=1600.0, out=str(steps_md))
    assert "GPU busy" in steps_md.read_text()


def test_same_kernel_skips_different_activation_buffer_sizes(tmp_path):
    """Do not flag 'same kernel, same shape' when two modules process vastly different activation sizes."""
    cap = tmp_path / "cap_act"
    cap.mkdir()
    w0, w1, act_big, act_small = 0x10000000, 0x20000000, 0x30000000, 0x40000000
    regions = [
        {"kind": "weight", "name": "blocks.0.mlp.fc1.weight", "addr": w0, "size": 4 * 1024 * 1024, "shape": [4 * 1024 * 1024], "dtype": "int8"},
        {"kind": "weight", "name": "token_refiner.blocks.0.mlp.fc1.weight", "addr": w1, "size": 4 * 1024 * 1024, "shape": [4 * 1024 * 1024], "dtype": "int8"},
        {"kind": "cache", "name": "act_big", "addr": act_big, "size": 50 * 1024 * 1024, "shape": [50 * 1024 * 1024], "dtype": "uint8"},
        {"kind": "cache", "name": "act_small", "addr": act_small, "size": 5 * 1024 * 1024, "shape": [5 * 1024 * 1024], "dtype": "uint8"},
    ]
    (cap / "regions-0.json").write_text(json.dumps(regions))
    (cap / "nodes-0.jsonl").write_text(
        json.dumps({"id": 1, "params": [[0, 16, struct.pack("<2Q", w0, act_big).hex()]]}) + "\n"
        + json.dumps({"id": 2, "params": [[0, 16, struct.pack("<2Q", w1, act_small).hex()]]}) + "\n"
    )
    (cap / "kernels-0.jsonl").write_text(
        json.dumps({"start": 1_000_000, "end": 4_000_000, "name": "QuantBatchMatmulV3", "grid": [24, 1, 1], "stream": 1, "node": 1, "corr": 1}) + "\n"
        + json.dumps({"start": 5_000_000, "end": 5_500_000, "name": "QuantBatchMatmulV3", "grid": [24, 1, 1], "stream": 1, "node": 2, "corr": 2}) + "\n"
    )
    (cap / "run.json").write_text(json.dumps({"steps": 1, "batch": 1, "prefill": 5056, "sms": 24}))
    out_md = tmp_path / "analyze.md"
    analyze.report(str(cap), ceiling=1600.0, steps=1, out=str(out_md), peaks={"int8": 626.0}, sms=24)
    text = out_md.read_text()
    assert "None above 15%." in section(text, "Same kernel, same shape, different speed")

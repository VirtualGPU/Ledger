"""Tests for ledger.sampling: temp=0 / greedy mismatch, host-fallback DtoH, diff mismatch, and Sibyl profile audit."""

import json
import struct
import sys

import pytest

from ledger import analyze, ascend_import, cli, diff, sampling, sibyl_audit
from report import section


def _write_synthetic_capture(cap, kernels, run_meta, regions=None, memcpys=None):
    cap.mkdir(parents=True, exist_ok=True)
    regions = regions or []
    (cap / "regions-0.json").write_text(json.dumps(regions))
    nodes = []
    with (cap / "kernels-0.jsonl").open("w") as kf:
        for idx, k in enumerate(kernels, start=1):
            node_id = 0
            if "ptrs" in k:
                node_id = idx
                raw = struct.pack(f"<{len(k['ptrs'])}Q", *k["ptrs"])
                nodes.append({"id": node_id, "params": [[0, len(raw), raw.hex()]]})
            rec = {
                "start": k["start"],
                "end": k["end"],
                "name": k["name"],
                "grid": k.get("grid", [48, 1, 1]),
                "stream": k.get("stream", 1),
                "node": node_id,
                "corr": idx,
            }
            kf.write(json.dumps(rec) + "\n")
    with (cap / "nodes-0.jsonl").open("w") as nf:
        for n in nodes:
            nf.write(json.dumps(n) + "\n")
    if memcpys:
        with (cap / "memcpys-0.jsonl").open("w") as mf:
            for m in memcpys:
                mf.write(json.dumps(m) + "\n")
    (cap / "run.json").write_text(json.dumps(run_meta))


def test_classify_kernel_excludes_moe_topk_and_splits_greedy_vs_stochastic():
    assert sampling.classify_kernel("greedy_verify_bf16") == "greedy"
    assert sampling.classify_kernel("_argmax_partial") == "greedy"
    assert sampling.classify_kernel("_argmax_finish") == "greedy"
    assert sampling.classify_kernel("sample_verify_bf16") == "stochastic"
    assert sampling.classify_kernel("_gumbel_sample_kernel") == "stochastic"
    assert sampling.classify_kernel("TopKTopPSamplingFromProbs") == "stochastic"
    # MoE routing top-k must never be misclassified as sampling.
    assert sampling.classify_kernel("_ZN4vllm3moe10topkGatingILi8ELi128EEEvv") is None
    assert sampling.classify_kernel("MatMulV2_dit_qkv") is None


def test_analyze_detects_temp_gt_zero_running_only_greedy_kernel(tmp_path):
    """When run.json declares temperature=1.0 but only greedy_verify_bf16 ran, flag silent temp=0 fallback."""
    lm_addr = 0x1000_0000
    regions = [{"kind": "weight", "name": "lm_head.weight", "addr": lm_addr, "size": 16 * 1024 * 1024, "shape": [129280, 64], "dtype": "bfloat16"}]
    kernels = [
        {"start": 1_000_000, "end": 1_500_000, "name": "MatMulV2_lm_head", "ptrs": [lm_addr]},
        {"start": 1_510_000, "end": 1_530_000, "name": "greedy_verify_bf16"},
    ]
    cap = tmp_path / "ascend-greedy-mismatch"
    _write_synthetic_capture(cap, kernels, {"steps": 1, "batch": 1, "temperature": 1.0, "sms": 24}, regions=regions)

    out = tmp_path / "report.md"
    analyze.report(str(cap), ceiling=1600.0, steps=1, out=str(out), sms=24)
    text = out.read_text()

    findings = section(text, "Findings")
    assert "temperature=1" in findings
    assert "greedy_verify_bf16" in findings
    assert "temp=0" in findings
    samp = section(text, "Sampling")
    assert "Observed path: `device-greedy`" in samp
    assert "configured `temperature=1`" in samp


def test_analyze_detects_host_fallback_logits_dtoh(tmp_path):
    """lm_head + logits-sized DtoH with no device sampling kernel is flagged as host-fallback."""
    lm_addr = 0x1000_0000
    regions = [{"kind": "weight", "name": "lm_head.weight", "addr": lm_addr, "size": 16 * 1024 * 1024, "shape": [129280, 64], "dtype": "bfloat16"}]
    kernels = [{"start": 1_000_000, "end": 1_500_000, "name": "MatMulV2_lm_head", "ptrs": [lm_addr]}]
    # 2.07 MB DtoH (8 rows x 129280 vocab x 2B) taking 1.2 ms.
    memcpys = [{"start": 1_510_000, "end": 2_710_000, "bytes": 2_068_480, "kind": 2, "src_kind": 3, "dst_kind": 2, "stream": 1, "node": 0, "corr": 1, "rcorr": 0}]
    cap = tmp_path / "host-fallback"
    _write_synthetic_capture(cap, kernels, {"steps": 1, "batch": 1, "temperature": 1.0, "sms": 24}, regions=regions, memcpys=memcpys)

    out = tmp_path / "report.md"
    analyze.report(str(cap), ceiling=1600.0, steps=1, out=str(out), sms=24)
    text = out.read_text()

    findings = section(text, "Findings")
    assert "logits-sized DtoH copies" in findings
    assert "host CPU" in findings
    samp = section(text, "Sampling")
    assert "Observed path: `host-fallback`" in samp


def test_analyze_clean_device_sampled_emits_no_sampling_warning(tmp_path):
    """temperature=1.0 with sample_verify_bf16 reports device-sampled with zero sampling warnings."""
    lm_addr = 0x1000_0000
    regions = [{"kind": "weight", "name": "lm_head.weight", "addr": lm_addr, "size": 16 * 1024 * 1024, "shape": [129280, 64], "dtype": "bfloat16"}]
    kernels = [
        {"start": 1_000_000, "end": 1_500_000, "name": "MatMulV2_lm_head", "ptrs": [lm_addr]},
        {"start": 1_510_000, "end": 1_540_000, "name": "sample_verify_bf16"},
    ]
    cap = tmp_path / "device-sampled"
    _write_synthetic_capture(cap, kernels, {"steps": 1, "batch": 1, "temperature": 1.0, "top_p": 0.95, "sms": 24}, regions=regions)

    out = tmp_path / "report.md"
    analyze.report(str(cap), ceiling=1600.0, steps=1, out=str(out), sms=24)
    text = out.read_text()

    assert "(Sampling)" not in section(text, "Findings")
    samp = section(text, "Sampling")
    assert "Observed path: `device-sampled`" in samp
    assert "`top_p=0.95`" in samp


def test_diff_flags_greedy_vs_stochastic_sampling_mismatch(tmp_path):
    """ledger diff warns when comparing a temp=0 greedy capture against a temp=1.0 sampled capture."""
    lm_addr = 0x1000_0000
    regions = [{"kind": "weight", "name": "lm_head.weight", "addr": lm_addr, "size": 16 * 1024 * 1024, "shape": [129280, 64], "dtype": "bfloat16"}]
    cap_a = tmp_path / "greedy"
    cap_b = tmp_path / "sampled"
    _write_synthetic_capture(
        cap_a,
        [
            {"start": 1_000_000, "end": 1_500_000, "name": "MatMulV2_lm_head", "ptrs": [lm_addr]},
            {"start": 1_510_000, "end": 1_520_000, "name": "greedy_verify_bf16"},
        ],
        {"steps": 1, "batch": 1, "temperature": 0.0, "sms": 24},
        regions=regions,
    )
    _write_synthetic_capture(
        cap_b,
        [
            {"start": 1_000_000, "end": 1_500_000, "name": "MatMulV2_lm_head", "ptrs": [lm_addr]},
            {"start": 1_510_000, "end": 1_540_000, "name": "sample_verify_bf16"},
        ],
        {"steps": 1, "batch": 1, "temperature": 1.0, "sms": 24},
        regions=regions,
    )

    out = tmp_path / "diff.md"
    diff.report(str(cap_a), str(cap_b), ceiling=1600.0, min_ms=0.05, tolerance=0.03, out=str(out))
    text = out.read_text()
    assert "Sampling mismatch:" in text
    assert "`device-greedy` (`temperature=0`)" in text
    assert "`device-sampled` (`temperature=1`)" in text


def test_sibyl_audit_catches_zero_temperature_profile_and_kernel_mismatch(tmp_path, monkeypatch):
    """sibyl-audit detects sampling_default_temperature=0 / sampling_thinking_temperature=0 and profile-vs-kernel mismatch."""
    pack = tmp_path / "rank_0"
    deps = pack / "deps"
    deps.mkdir(parents=True)

    w_va = 0x1000_0000
    (deps / "fn_verify.bin").write_bytes(b"greedy_verify_bf16\x00")
    args0 = struct.pack("<Q", w_va)
    (deps / "step_args.pak").write_bytes(args0)
    (pack / "omni_memory.plan").write_text(
        "\n".join([
            '"MEMORY_4" 0',
            f'"MAP" {w_va} {2 * 1024 * 1024} 0 1 0',
            f'"LOAD_WEIGHT" {w_va} {2 * 1024 * 1024} "v1|lm_head.weight|raw" "sha_w"',
            '"END"',
        ]) + "\n"
    )
    (pack / "omni_step.plan").write_text(
        "\n".join([
            '"SIBYL_OMNI_STEP_1" 0 8 4 2 1',
            '"BINARY" 1 0 "/remote/deps/b1.bin" "s1" "-" "-"',
            '"FUNCTION" 10 1 "/remote/deps/fn_verify.bin" "sf1"',
            '"STREAM" 1 "acl" 0 0',
            f'"KERNEL" 1 10 48 1 "/remote/deps/step_args.pak@0:{len(args0)}" "a0" "-" "-" "-" "-"',
            '"END"',
        ]) + "\n"
    )

    bad_profile = tmp_path / "bad_profile.json"
    bad_profile.write_text(json.dumps({
        "schema": "sibyl-ascend-recorded-service-v1",
        "sampling_policy": "sampling_default_temperature=0\nsampling_thinking_temperature=0\n",
    }))

    summary = sibyl_audit.audit_pack(str(pack), profile_path=str(bad_profile))
    assert sibyl_audit.has_sampling_issues(summary) is True
    issues = summary["sampling"]["issues"]
    assert any("sampling_default_temperature=0" in i for i in issues)
    assert any("sampling_thinking_temperature=0" in i for i in issues)
    md = sibyl_audit.format_markdown(summary)
    assert "## Sampling Audit" in md

    # --fail-on-sampling exits 1 on zero-temperature profile.
    monkeypatch.setattr(sys, "argv", ["ledger", "sibyl-audit", str(pack), "--profile", str(bad_profile), "--fail-on-sampling"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 1

    # Positive profile + greedy-only step kernel flags kernel mismatch.
    pos_profile = tmp_path / "pos_profile.json"
    pos_profile.write_text(json.dumps({
        "schema": "sibyl-ascend-recorded-service-v1",
        "sampling_policy": "sampling_default_temperature=1\nsampling_thinking_temperature=1\n",
    }))
    mismatch_summary = sibyl_audit.audit_pack(str(pack), profile_path=str(pos_profile))
    assert sibyl_audit.has_sampling_issues(mismatch_summary) is True
    assert any("greedy_verify_bf16" in i for i in mismatch_summary["sampling"]["issues"])

    # Switching to sample_verify_bf16 passes cleanly.
    (deps / "fn_verify.bin").write_bytes(b"sample_verify_bf16\x00")
    clean_summary = sibyl_audit.audit_pack(str(pack), profile_path=str(pos_profile))
    assert sibyl_audit.has_sampling_issues(clean_summary) is False


def test_ascend_import_writes_temperature_and_top_p(tmp_path):
    """ascend-import forwards --temperature and --top-p into run.json for downstream sampling diagnosis."""
    csv_path = tmp_path / "op_summary_20261202.csv"
    csv_path.write_text(
        "Device_id,Model ID,Task ID,Stream ID,Op Name,OP Type,OP State,Task Type,Task Start Time(us),Task Duration(us),Task Wait Time(us),Block Num,Mix Block Num\n"
        "0,1,1,1,sample_verify_bf16,AivKernel,N/A,AI_VECTOR_CORE,1000.000,30.000,0,48,0\n"
    )
    out = tmp_path / "cap"
    ascend_import.import_capture(str(csv_path), str(out), temperature=1.0, top_p=0.95)
    run = json.loads((out / "run.json").read_text())
    assert run["temperature"] == 1.0
    assert run["top_p"] == 0.95

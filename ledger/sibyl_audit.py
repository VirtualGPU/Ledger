"""Audit Sibyl recorded Omni/DiT step and memory plans for redundant items.

    python -m ledger.sibyl_audit <rank dir> [--msprof <msprof dir>] [--export-capture <dir>]
        [--out report.md] [--json summary.json] [--device "Ascend 910B2"] [--sms 24]
        [--fail-on-unused]

Inspects a Sibyl recorded rank directory (`omni_memory.plan` + `omni_step.plan` + `deps/`):
  * joins kernel argument blobs (`step_args.pak@offset:length`), copies, collectives, and
    input/output bindings against every mapped HBM slab, named `LOAD_WEIGHT` tensor, and
    coalesced `LOAD_ZSTD` / `LOAD` residual allocation using `ledger.analyze.Memory`;
  * flags unreferenced (dead) weights, dead residual buffers, dead HBM slabs, unused plan
    declarations (`BINARY`, `ENTRY`, `FUNCTION`, `STREAM`, `EVENT`, `COMM`), redundant
    single-stream or unwaited `RECORD`/`WAIT` event ops, exact duplicate launches, and
    repeated weight reads;
  * optionally joins Ascend CANN `msprof` (`op_summary_*.csv` / `task_time_*.csv`) to attribute
    hardware time to compute, HCCL collectives, and layout/glue kernels, and exports a standard
    Ledger capture (`--export-capture`) ready for `ledger analyze`, `ledger transfers`,
    `ledger steps`, `ledger diff`, and `ledger perfetto`.
"""

import argparse
from collections import Counter, defaultdict
import csv
import json
import os
import shlex
import sys

from ledger import analyze as A
from ledger import ascend_import as AI
from ledger import sampling

_COLLECTIVE_OPS = {"REDUCE", "GATHER", "SCATTER", "ALLTOALL", "ALLREDUCE", "ALLGATHER", "REDUCE_SCATTER"}
_EVENT_OPS = {"RECORD", "WAIT", "RESET", "EVENT_RECORD", "EVENT_WAIT", "EVENT_RESET"}
_COPY_DIR_TO_CUPTI = {0: 9, 1: 1, 2: 2, 3: 8}  # Ascend aclrtMemcpyKind -> CUPTI memcpy kind
_COPY_DIR_NAME = {0: "HtoH", 1: "HtoD", 2: "DtoH", 3: "DtoD"}
_GLUE_KEYWORDS = (
    "Transpose",
    "TransData",
    "Slice",
    "Concat",
    "Pad",
    "Cast",
    "Copy",
    "Fill",
    "Tile",
    "Zero",
    "Broadcast",
    "AsStrided",
)


def _resolve_dep(pack_dir, ref_path):
    """Resolve a plan dependency path locally even when recorded with a remote absolute prefix."""
    if not ref_path or ref_path == "-":
        return None
    local_dep = os.path.join(pack_dir, "deps", os.path.basename(ref_path))
    if os.path.isfile(local_dep):
        return local_dep
    candidate = ref_path if os.path.isabs(ref_path) else os.path.join(pack_dir, ref_path)
    return candidate if os.path.isfile(candidate) else None


def _read_blob_ref(pack_dir, ref_path, cache):
    if not ref_path or ref_path == "-":
        return b""
    sep = "@" if "@" in ref_path else ("#" if "#" in ref_path else None)
    if sep is not None:
        base, span = ref_path.rsplit(sep, 1)
        off_s, len_s = span.split(":", 1)
        off, length = int(off_s), int(len_s)
        full = _resolve_dep(pack_dir, base)
        if not full:
            return b""
        if full not in cache:
            with open(full, "rb") as f:
                cache[full] = f.read()
        return cache[full][off : off + length]
    full = _resolve_dep(pack_dir, ref_path)
    if not full:
        return b""
    with open(full, "rb") as f:
        return f.read()


def parse_memory_plan(path):
    """Parse a Sibyl MEMORY_1..4 plan into structured rows."""
    plan = {
        "magic": "",
        "rank": 0,
        "reserves": [],
        "physicals": [],
        "maps": [],
        "zeros": [],
        "zstd_loads": [],
        "raw_loads": [],
        "weight_sources": [],
        "weight_loads": [],
    }
    with open(path, encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    if not lines:
        return plan
    hdr = shlex.split(lines[0])
    plan["magic"] = hdr[0]
    if len(hdr) > 1:
        plan["rank"] = int(hdr[1])

    for ln in lines[1:]:
        t = shlex.split(ln)
        op = t[0]
        if op == "RESERVE":
            plan["reserves"].append({"addr": int(t[1]), "bytes": int(t[2])})
        elif op == "PHYSICAL":
            plan["physicals"].append({"handle": int(t[1]), "bytes": int(t[2])})
        elif op == "MAP":
            plan["maps"].append({"addr": int(t[1]), "bytes": int(t[2]), "offset": int(t[3]), "handle": int(t[4])})
        elif op == "ZERO":
            plan["zeros"].append({"addr": int(t[1]), "bytes": int(t[2])})
        elif op == "LOAD_ZSTD":
            plan["zstd_loads"].append(
                {"addr": int(t[1]), "bytes": int(t[2]), "path": t[3], "zstd_sha": t[4], "raw_sha": t[5]}
            )
        elif op == "LOAD":
            plan["raw_loads"].append({"addr": int(t[1]), "bytes": int(t[2]), "path": t[3], "sha": t[4]})
        elif op == "WEIGHT_SOURCE":
            plan["weight_sources"].append({"filename": t[1], "file_size": int(t[2])})
        elif op == "LOAD_WEIGHT":
            recipe = t[3]
            parts = recipe.split("|")
            name = parts[1] if len(parts) >= 2 else recipe
            transform = parts[2] if len(parts) >= 3 else ""
            plan["weight_loads"].append(
                {
                    "addr": int(t[1]),
                    "bytes": int(t[2]),
                    "recipe": recipe,
                    "name": name,
                    "transform": transform,
                    "sha": t[4],
                }
            )
    return plan


def parse_step_plan(pack_dir, path):
    """Parse a Sibyl SIBYL_OMNI_STEP_1 (or graph) plan and materialize raw kernel args bytes."""
    cache = {}
    plan = {
        "magic": "",
        "rank": 0,
        "world_size": 1,
        "binaries": {},
        "entries": {},
        "functions": {},
        "streams": {},
        "events": {},
        "comms": {},
        "kernels": [],
        "copies": [],
        "collectives": [],
        "event_ops": [],
        "inputs": [],
        "outputs": [],
    }
    with open(path, encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    if not lines:
        return plan
    hdr = shlex.split(lines[0])
    plan["magic"] = hdr[0]
    if len(hdr) > 2:
        plan["rank"], plan["world_size"] = int(hdr[1]), int(hdr[2])

    for ln in lines[1:]:
        t = shlex.split(ln)
        op = t[0]
        if op == "BINARY":
            plan["binaries"][int(t[1])] = {"from_file": int(t[2]), "path": t[3]}
        elif op == "ENTRY":
            plan["entries"][int(t[1])] = {"binary": int(t[2]), "entry": int(t[3])}
        elif op == "FUNCTION":
            raw = _read_blob_ref(pack_dir, t[3], cache)
            fname = raw.decode("utf-8", errors="replace").rstrip("\x00") if raw else f"fn_{t[1]}"
            plan["functions"][int(t[1])] = {"binary": int(t[2]), "name": fname}
        elif op == "STREAM":
            plan["streams"][int(t[1])] = {"api": t[2]}
        elif op == "EVENT":
            plan["events"][int(t[1])] = {"api": t[2]}
        elif op == "COMM":
            plan["comms"][int(t[1])] = {"size": int(t[2]), "group_rank": int(t[3])}
        elif op in ("KERNEL", "KERNEL_SYSTEM"):
            func_id = int(t[2])
            name = plan["functions"].get(func_id, {}).get("name", f"fn_{func_id}")
            plan["kernels"].append(
                {
                    "op": op,
                    "seq": int(t[1]),
                    "func_id": func_id,
                    "name": name,
                    "blocks": int(t[3]),
                    "stream": int(t[4]),
                    "args": _read_blob_ref(pack_dir, t[5], cache),
                }
            )
        elif op == "COPY":
            plan["copies"].append(
                {
                    "seq": int(t[1]),
                    "dst": int(t[2]),
                    "capacity": int(t[3]),
                    "src": int(t[4]),
                    "bytes": int(t[5]),
                    "direction": int(t[6]),
                    "stream": int(t[7]),
                }
            )
        elif op in _EVENT_OPS:
            norm = op.removeprefix("EVENT_")
            plan["event_ops"].append({"op": norm, "seq": int(t[1]), "event": int(t[2]), "stream": int(t[3])})
        elif op in _COLLECTIVE_OPS:
            plan["collectives"].append(
                {
                    "op": op,
                    "seq": int(t[1]),
                    "group": int(t[2]),
                    "send": int(t[3]),
                    "recv": int(t[4]),
                    "count": int(t[5]),
                    "dtype": int(t[6]),
                    "reduce_op": int(t[7]),
                    "stream": int(t[8]),
                }
            )
        elif op == "INPUT_BIND":
            plan["inputs"].append({"name": t[1], "addr": int(t[2]), "bytes": int(t[3])})
        elif op == "OUTPUT_BIND":
            plan["outputs"].append({"addr": int(t[1]), "bytes": int(t[2])})
    return plan


def _coalesce_residuals(zstd_loads, raw_loads, pack_dir, size_map=None):
    """Group contiguous LOAD_ZSTD / LOAD chunks into logical residual buffers.

    Offline compaction splits large residual buffers into 4 MiB chunks; a kernel argument points
    at the base of chunk 0, so liveness must be tracked per contiguous residual allocation rather
    than per chunk.
    """
    items = []
    for row in zstd_loads:
        disk = 0
        bn = os.path.basename(row["path"])
        if size_map and bn in size_map:
            disk = size_map[bn]
        else:
            p = _resolve_dep(pack_dir, row["path"])
            disk = os.path.getsize(p) if p else 0
        items.append({"addr": row["addr"], "bytes": row["bytes"], "disk_bytes": disk, "path": row["path"]})
    for row in raw_loads:
        p = _resolve_dep(pack_dir, row["path"])
        disk = os.path.getsize(p) if p else row["bytes"]
        items.append({"addr": row["addr"], "bytes": row["bytes"], "disk_bytes": disk, "path": row["path"]})
    items.sort(key=lambda r: r["addr"])

    merged = []
    for it in items:
        if merged and it["addr"] == merged[-1]["addr"] + merged[-1]["bytes"]:
            merged[-1]["bytes"] += it["bytes"]
            merged[-1]["disk_bytes"] += it["disk_bytes"]
            merged[-1]["chunks"] += 1
        else:
            merged.append(
                {
                    "addr": it["addr"],
                    "bytes": it["bytes"],
                    "disk_bytes": it["disk_bytes"],
                    "chunks": 1,
                }
            )
    return merged


def _load_size_map(pack_dir):
    """Optional `zst_sizes.txt` (`<bytes> <path>`) for auditing plans without copying `.zst` payloads."""
    path = os.path.join(pack_dir, "zst_sizes.txt")
    sizes = {}
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            for ln in f:
                parts = ln.strip().split(None, 1)
                if len(parts) == 2 and parts[0].isdigit():
                    sizes[os.path.basename(parts[1])] = int(parts[0])
    return sizes


def _extract_step_msprof(msprof_source, expected_total):
    """Load CANN msprof op_summary & task_time and isolate the step replay window."""
    if not msprof_source:
        return [], [], []
    op_csv = AI._find_csv(msprof_source, "op_summary")
    if not op_csv:
        return [], [], []
    task_csv = AI._find_csv(msprof_source, "task_time") if not os.path.isfile(msprof_source) else None
    ops = AI._load_op_summary(op_csv)
    memcpys = AI._load_memcpys(task_csv)

    # Isolate the step window only when msprof captured extra init/warmup ops before the step.
    window = ops
    if len(ops) > expected_total:
        gaps = [i for i in range(1, len(ops)) if (ops[i]["start"] - ops[i - 1]["end"]) > 50_000_000]
        for idx in reversed(gaps):
            if len(ops) - idx >= expected_total:
                window = ops[idx:]
                break

    comm_ops, compute_ops = [], []
    for op in window:
        name = op["name"]
        is_comm = (
            op["task_type"] == "COMMUNICATION"
            or name.startswith("hcom_")
            or "AlltoAll" in name
            or "AllReduce" in name
            or "AllGather" in name
            or "ReduceScatter" in name
        )
        (comm_ops if is_comm else compute_ops).append(op)
    return compute_ops, comm_ops, memcpys


def _overlap(a0, a_len, b0, b_len):
    return a0 < b0 + b_len and b0 < a0 + a_len


def _check_events(step_plan):
    """Audit EVENT_RECORD / EVENT_WAIT pairs for single-stream or unwaited redundancy."""
    rec_stream = {}
    waited_events = set()
    same_stream_waits = 0
    total_records = 0
    total_waits = 0
    for eo in step_plan["event_ops"]:
        if eo["op"] == "RECORD":
            total_records += 1
            rec_stream[eo["event"]] = eo["stream"]
        elif eo["op"] == "WAIT":
            total_waits += 1
            waited_events.add(eo["event"])
            if rec_stream.get(eo["event"]) == eo["stream"]:
                same_stream_waits += 1
    unwaited_records = sum(1 for ev in rec_stream if ev not in waited_events)
    return {
        "events_declared": len(step_plan["events"]),
        "records": total_records,
        "waits": total_waits,
        "same_stream_waits": same_stream_waits,
        "unwaited_events": unwaited_records,
    }


def _infer_dtype(weight_name, default_dtype):
    if default_dtype:
        return default_dtype
    if "scale" in weight_name:
        return "float32"
    return "bfloat16"


_DTYPE_BYTES = {"float32": 4, "bfloat16": 2, "float16": 2, "int8": 1, "uint8": 1, "float8_e4m3fn": 1}


def _classify_op_category(name):
    lo = name.lower()
    if "hcom_" in lo or "alltoall" in lo or "allgather" in lo or "allreduce" in lo:
        return "HCCL Comm"
    if "flashattention" in lo:
        return "Attention"
    if "quantbatchmatmul" in lo or "matmul" in lo or "gemm" in lo:
        return "GEMM"
    if "dynamicquant" in lo or "quant" in lo:
        return "Quant"
    if "rotary" in lo or "rmsnorm" in lo or "layernorm" in lo or "norm" in lo:
        return "Norm / RoPE"
    if "conv" in lo:
        return "Conv"
    if any(
        k in lo
        for k in (
            "transdata", "transpose", "permute", "slice", "strided", "concat", "pad",
            "gather", "scatter", "cast", "tile", "broadcast", "copy", "view", "contiguous",
            "pack", "unpack", "fill", "zeros", "index", "split",
        )
    ):
        return "Layout / Glue"
    if any(k in lo for k in ("gelu", "silu", "swiglu", "swish", "mul", "add", "sub", "rsqrt", "exp", "div", "pow", "reduce")):
        return "Elementwise"
    return "Other"


def _summarize_time_ledger(compute_ops, comm_ops):
    """Aggregate msprof operator timings by category and detect exposed serial comm."""
    all_ops = [*compute_ops, *comm_ops]
    if not all_ops:
        return {}
    t0 = min(o["start"] for o in all_ops)
    t1 = max(o["end"] for o in all_ops)
    wall_ns = max(1, t1 - t0)
    ivs = sorted((o["start"], o["end"]) for o in all_ops)
    merged = []
    for s, e in ivs:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    busy_ns = sum(e - s for s, e in merged)
    idle_ns = max(0, wall_ns - busy_ns)

    # Compute time spent in communication ops that do not overlap with any compute op.
    comp_ivs = sorted((o["start"], o["end"]) for o in compute_ops)
    comp_merged = []
    for s, e in comp_ivs:
        if comp_merged and s <= comp_merged[-1][1]:
            comp_merged[-1] = (comp_merged[-1][0], max(comp_merged[-1][1], e))
        else:
            comp_merged.append((s, e))
    comm_alone_ns = 0
    for co in comm_ops:
        cs, ce = co["start"], co["end"]
        overlap = 0
        for ms, me in comp_merged:
            if me <= cs:
                continue
            if ms >= ce:
                break
            overlap += min(ce, me) - max(cs, ms)
        comm_alone_ns += max(0, (ce - cs) - overlap)

    cats = defaultdict(lambda: [0, 0.0])
    for o in all_ops:
        cat = _classify_op_category(o["name"])
        cats[cat][0] += 1
        cats[cat][1] += (o["end"] - o["start"]) / 1e6
    return {
        "wall_ms": round(wall_ns / 1e6, 3),
        "busy_ms": round(busy_ns / 1e6, 3),
        "idle_ms": round(idle_ns / 1e6, 3),
        "comm_alone_ms": round(comm_alone_ns / 1e6, 3),
        "categories": [
            {"category": k, "ops": v[0], "ms": round(v[1], 3), "pct": round(v[1] / (wall_ns / 1e6) * 100.0, 2)}
            for k, v in sorted(cats.items(), key=lambda kv: -kv[1][1])
        ],
    }


def export_ledger_capture(
    out_dir,
    mem_plan,
    step_plan,
    residuals,
    compute_ops,
    comm_ops,
    memcpys,
    device="Ascend 910B2",
    sms=24,
    default_dtype="",
    tokens=0,
):
    """Write a standard Ledger capture directory from Sibyl plans + optional msprof timings."""
    os.makedirs(out_dir, exist_ok=True)
    regions = []
    for i, w in enumerate(mem_plan["weight_loads"]):
        dt = _infer_dtype(w["name"], default_dtype)
        eb = _DTYPE_BYTES.get(dt, 2)
        elems = max(1, w["bytes"] // eb)
        regions.append(
            {
                "kind": "weight",
                "name": w["name"] or f"weight_{i}",
                "addr": w["addr"],
                "size": w["bytes"],
                "shape": [elems],
                "dtype": dt,
            }
        )
    for inp in step_plan["inputs"]:
        regions.append(
            {"kind": "cache", "name": f"input.{inp['name']}", "addr": inp["addr"], "size": inp["bytes"], "shape": [inp["bytes"]], "dtype": "uint8"}
        )
    for i, outp in enumerate(step_plan["outputs"]):
        regions.append(
            {"kind": "cache", "name": f"output.{i}", "addr": outp["addr"], "size": outp["bytes"], "shape": [outp["bytes"]], "dtype": "uint8"}
        )
    for i, r in enumerate(residuals):
        regions.append(
            {"kind": "cache", "name": f"residual.{i}@{hex(r['addr'])}", "addr": r["addr"], "size": r["bytes"], "shape": [r["bytes"]], "dtype": "uint8"}
        )
    for i, m in enumerate(mem_plan["maps"]):
        regions.append(
            {"kind": "segment", "name": f"slab.{i}@{hex(m['addr'])}", "addr": m["addr"], "size": m["bytes"], "shape": [m["bytes"]], "dtype": "uint8"}
        )

    with open(os.path.join(out_dir, "regions-sibyl.json"), "w", encoding="utf-8") as f:
        json.dump(regions, f)

    nodes_out, kernels_out = [], []
    synth_ns = compute_ops[-1]["end"] + 100 if compute_ops else 1_000_000_000
    for idx, k in enumerate(step_plan["kernels"], start=1):
        params = [[0, len(k["args"]), k["args"].hex()]] if k["args"] else []
        nodes_out.append({"id": idx, "params": params})
        if idx - 1 < len(compute_ops):
            mo = compute_ops[idx - 1]
            start, end = mo["start"], mo["end"]
            blocks = mo["blocks"] or k["blocks"] or 1
            kname = mo["name"] if k["name"].startswith("fn_") else k["name"]
        else:
            start, end = synth_ns, synth_ns + 10_000
            synth_ns = end + 100
            blocks = k["blocks"] or 1
            kname = k["name"]
        kernels_out.append(
            {"start": start, "end": end, "name": kname, "grid": [blocks, 1, 1], "stream": k["stream"], "node": idx, "corr": idx}
        )

    base_corr = len(kernels_out)
    for j, co in enumerate(comm_ops, start=1):
        kernels_out.append(
            {
                "start": co["start"],
                "end": co["end"],
                "name": co["name"],
                "grid": [co["blocks"], 1, 1],
                "stream": co["stream"],
                "node": 0,
                "corr": base_corr + j,
            }
        )
    kernels_out.sort(key=lambda r: r["start"])
    if kernels_out:
        m_start = max(1, kernels_out[0]["start"] - 1000)
        kernels_out.insert(
            0,
            {"start": m_start, "end": m_start + 500, "name": A.MARKER, "grid": [1, 1, 1], "stream": 0, "node": 0, "corr": 0},
        )

    with open(os.path.join(out_dir, "nodes-0.jsonl"), "w", encoding="utf-8") as f:
        for rec in nodes_out:
            f.write(json.dumps(rec) + "\n")
    with open(os.path.join(out_dir, "kernels-0.jsonl"), "w", encoding="utf-8") as f:
        for rec in kernels_out:
            f.write(json.dumps(rec) + "\n")

    if step_plan["copies"]:
        k_start = kernels_out[0]["start"] if kernels_out else 0
        k_end = kernels_out[-1]["end"] if kernels_out else 0
        win_mc = [m for m in memcpys if k_start - 5_000_000 <= m["start"] <= k_end + 5_000_000]
        mc_out, cp_out = [], []
        for idx, cp in enumerate(step_plan["copies"], start=1):
            st, en = (win_mc[idx - 1]["start"], win_mc[idx - 1]["end"]) if idx - 1 < len(win_mc) else (k_start, k_start + 1000)
            mc_out.append(
                {
                    "start": st,
                    "end": en,
                    "bytes": cp["bytes"],
                    "kind": _COPY_DIR_TO_CUPTI.get(cp["direction"], 8),
                    "src_kind": 3,
                    "dst_kind": 3,
                    "stream": cp["stream"],
                    "node": 0,
                    "corr": idx,
                    "rcorr": 0,
                }
            )
            cp_out.append({"corr": idx, "src": cp["src"], "dst": cp["dst"]})
        with open(os.path.join(out_dir, "memcpys-0.jsonl"), "w", encoding="utf-8") as f:
            for rec in mc_out:
                f.write(json.dumps(rec) + "\n")
        with open(os.path.join(out_dir, "copies-0.jsonl"), "w", encoding="utf-8") as f:
            for rec in cp_out:
                f.write(json.dumps(rec) + "\n")

    run_meta = {"device": device, "backend": "ascend", "steps": 1, "batch": 1, "sms": sms}
    if tokens > 0:
        run_meta["prefill"] = tokens
    with open(os.path.join(out_dir, "run.json"), "w", encoding="utf-8") as f:
        json.dump(run_meta, f, indent=2)
        f.write("\n")


def _find_profile_json(pack_dir, explicit=None):
    """Locate an explicit or co-located Sibyl recorded deployment profile JSON."""
    if explicit:
        return explicit
    for candidate in (
        os.path.join(pack_dir, "profile.json"),
        os.path.join(os.path.dirname(os.path.abspath(pack_dir)), "profile.json"),
    ):
        if os.path.isfile(candidate):
            try:
                with open(candidate, encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict) and "sampling_policy" in data:
                    return candidate
            except (OSError, ValueError):
                continue
    return None


def _audit_sampling(pack_dir, step_plan, profile_path=None):
    """Inspect step sampling kernels and optional Sibyl deployment profile for temp=0 traps."""
    greedy_kernels = sorted({k["name"] for k in step_plan["kernels"] if sampling.classify_kernel(k["name"]) == "greedy"})
    stochastic_kernels = sorted({k["name"] for k in step_plan["kernels"] if sampling.classify_kernel(k["name"]) == "stochastic"})
    resolved = _find_profile_json(pack_dir, explicit=profile_path)
    profile_audit = sampling.audit_sampling_profile(resolved) if resolved else None
    issues = list(profile_audit["issues"]) if profile_audit else []
    if profile_audit and not issues and greedy_kernels and not stochastic_kernels:
        pol = profile_audit["policy"]
        if pol["sampling_default_temperature"] > 0 or pol["sampling_thinking_temperature"] > 0:
            issues.append(
                f"step plan only contains greedy sampling kernel(s) ({', '.join(greedy_kernels)}) while "
                "profile expects positive temperature"
            )
    return {
        "profile_path": resolved,
        "profile_policy": profile_audit["policy"] if profile_audit else None,
        "greedy_kernels": greedy_kernels,
        "stochastic_kernels": stochastic_kernels,
        "issues": issues,
    }


def audit_pack(
    pack_dir,
    msprof_source=None,
    export_capture=None,
    device="Ascend 910B2",
    sms=24,
    default_dtype="",
    tokens=0,
    profile_path=None,
):
    """Run full liveness and redundancy accounting on a Sibyl recorded rank directory."""
    mem_path = os.path.join(pack_dir, "omni_memory.plan")
    if not os.path.isfile(mem_path):
        mem_path = os.path.join(pack_dir, "memory.plan")
    step_path = os.path.join(pack_dir, "omni_step.plan")
    if not os.path.isfile(step_path):
        step_path = os.path.join(pack_dir, "graph.plan")
    if not os.path.isfile(mem_path) or not os.path.isfile(step_path):
        raise SystemExit(f"ledger sibyl-audit: expected omni_memory.plan + omni_step.plan under {pack_dir}")

    mem_plan = parse_memory_plan(mem_path)
    step_plan = parse_step_plan(pack_dir, step_path)
    size_map = _load_size_map(pack_dir)
    residuals = _coalesce_residuals(mem_plan["zstd_loads"], mem_plan["raw_loads"], pack_dir, size_map=size_map)
    expected_total = len(step_plan["kernels"]) + len(step_plan["collectives"])
    compute_ops, comm_ops, memcpys = _extract_step_msprof(msprof_source, expected_total)

    if export_capture:
        export_ledger_capture(
            export_capture,
            mem_plan,
            step_plan,
            residuals,
            compute_ops,
            comm_ops,
            memcpys,
            device=device,
            sms=sms,
            default_dtype=default_dtype,
            tokens=tokens,
        )

    mem_w = A.Memory([{"kind": "weight", "name": f"w:{i}", "addr": w["addr"], "size": w["bytes"], "idx": i} for i, w in enumerate(mem_plan["weight_loads"])])
    mem_r = A.Memory([{"kind": "cache", "name": f"r:{i}", "addr": r["addr"], "size": r["bytes"], "idx": i} for i, r in enumerate(residuals)])
    mem_s = A.Memory([{"kind": "segment", "name": f"s:{i}", "addr": m["addr"], "size": m["bytes"], "idx": i} for i, m in enumerate(mem_plan["maps"])])

    live_w, live_r, live_s = set(), set(), set()
    weight_reads = Counter()

    def mark_addr(va):
        iw = mem_w.find(va)
        if iw is not None:
            live_w.add(mem_w.regions[iw]["idx"])
        ir = mem_r.find(va)
        if ir is not None:
            live_r.add(mem_r.regions[ir]["idx"])
        is_ = mem_s.find(va)
        if is_ is not None:
            live_s.add(mem_s.regions[is_]["idx"])

    used_handles, used_streams, used_events, used_comms = set(), set(), set(), set()
    seen_sigs = Counter()
    exact_dups = 0
    glue_counts = Counter()
    glue_ms = defaultdict(float)

    for idx, k in enumerate(step_plan["kernels"]):
        used_handles.add(k["func_id"])
        used_streams.add(k["stream"])
        sig = (k["func_id"], k["blocks"], k["args"])
        seen_sigs[sig] += 1
        if seen_sigs[sig] > 1:
            exact_dups += 1

        eff_name = compute_ops[idx]["name"] if (idx < len(compute_ops) and k["name"].startswith("fn_")) else k["name"]
        dur_ms = ((compute_ops[idx]["end"] - compute_ops[idx]["start"]) / 1e6) if idx < len(compute_ops) else 0.0
        low = eff_name.lower()
        for kw in _GLUE_KEYWORDS:
            if kw.lower() in low:
                glue_counts[kw] += 1
                glue_ms[kw] += dur_ms
                break

        if k["args"]:
            params = [[0, len(k["args"]), k["args"].hex()]]
            for iw in mem_w.touched(params):
                widx = mem_w.regions[iw]["idx"]
                live_w.add(widx)
                weight_reads[widx] += 1
            for ir in mem_r.touched(params):
                live_r.add(mem_r.regions[ir]["idx"])
            for is_ in mem_s.touched(params):
                live_s.add(mem_s.regions[is_]["idx"])

    for cp in step_plan["copies"]:
        used_streams.add(cp["stream"])
        mark_addr(cp["src"])
        mark_addr(cp["dst"])
    for co in step_plan["collectives"]:
        used_streams.add(co["stream"])
        used_comms.add(co["group"])
        mark_addr(co["send"])
        mark_addr(co["recv"])
    for eo in step_plan["event_ops"]:
        used_streams.add(eo["stream"])
        used_events.add(eo["event"])
    for io_row in (*step_plan["inputs"], *step_plan["outputs"]):
        for ir, res in enumerate(residuals):
            if _overlap(io_row["addr"], io_row["bytes"], res["addr"], res["bytes"]):
                live_r.add(ir)
        mark_addr(io_row["addr"])

    # Propagate liveness from live weights, live residuals, and IO bindings to all overlapped HBM slabs.
    live_ranges = (
        [(mem_plan["weight_loads"][i]["addr"], mem_plan["weight_loads"][i]["bytes"]) for i in live_w]
        + [(residuals[i]["addr"], residuals[i]["bytes"]) for i in live_r]
        + [(r["addr"], r["bytes"]) for r in step_plan["inputs"]]
        + [(r["addr"], r["bytes"]) for r in step_plan["outputs"]]
    )
    for is_, slab in enumerate(mem_plan["maps"]):
        if is_ in live_s:
            continue
        s0, sl = slab["addr"], slab["bytes"]
        if any(_overlap(s0, sl, r0, rl) for r0, rl in live_ranges):
            live_s.add(is_)

    # Propagate liveness across contiguous mapped VMM segments: expandable_segments tensors can span
    # adjacent 2 MiB MAP slabs while kernel arguments only carry the base pointer in the first slab.
    order = sorted(range(len(mem_plan["maps"])), key=lambda i: mem_plan["maps"][i]["addr"])
    pos = 0
    while pos < len(order):
        end = pos + 1
        seg_live = order[pos] in live_s
        seg_hi = mem_plan["maps"][order[pos]]["addr"] + mem_plan["maps"][order[pos]]["bytes"]
        while end < len(order) and mem_plan["maps"][order[end]]["addr"] <= seg_hi:
            if order[end] in live_s:
                seg_live = True
            seg_hi = max(seg_hi, mem_plan["maps"][order[end]]["addr"] + mem_plan["maps"][order[end]]["bytes"])
            end += 1
        if seg_live:
            live_s.update(order[pos:end])
        pos = end

    all_handles = {**step_plan["functions"], **step_plan["entries"]}
    used_bins = {all_handles[fid]["binary"] for fid in used_handles if fid in all_handles}

    dead_weights = [w for i, w in enumerate(mem_plan["weight_loads"]) if i not in live_w]
    dead_residuals = [r for i, r in enumerate(residuals) if i not in live_r]
    dead_slabs = [m for i, m in enumerate(mem_plan["maps"]) if i not in live_s]
    repeated_weights = sorted(
        (
            {"name": mem_plan["weight_loads"][i]["name"], "reads": cnt, "bytes": mem_plan["weight_loads"][i]["bytes"]}
            for i, cnt in weight_reads.items()
            if cnt > 1
        ),
        key=lambda x: (-(x["reads"] - 1) * x["bytes"], -x["reads"]),
    )

    copy_dirs = Counter(_COPY_DIR_NAME.get(c["direction"], str(c["direction"])) for c in step_plan["copies"])
    event_audit = _check_events(step_plan)
    sampling_audit = _audit_sampling(pack_dir, step_plan, profile_path=profile_path)

    return {
        "pack_dir": pack_dir,
        "memory": {
            "magic": mem_plan["magic"],
            "slabs_total": len(mem_plan["maps"]),
            "slabs_total_bytes": sum(m["bytes"] for m in mem_plan["maps"]),
            "slabs_dead": len(dead_slabs),
            "slabs_dead_bytes": sum(m["bytes"] for m in dead_slabs),
            "weights_total": len(mem_plan["weight_loads"]),
            "weights_total_bytes": sum(w["bytes"] for w in mem_plan["weight_loads"]),
            "weights_dead": len(dead_weights),
            "weights_dead_bytes": sum(w["bytes"] for w in dead_weights),
            "weights_dead_top": [
                {"name": w["name"], "bytes": w["bytes"]}
                for w in sorted(dead_weights, key=lambda x: -x["bytes"])[:15]
            ],
            "residuals_total_buffers": len(residuals),
            "residuals_total_chunks": sum(r["chunks"] for r in residuals),
            "residuals_total_bytes": sum(r["bytes"] for r in residuals),
            "residuals_total_disk_bytes": sum(r["disk_bytes"] for r in residuals),
            "residuals_dead_buffers": len(dead_residuals),
            "residuals_dead_chunks": sum(r["chunks"] for r in dead_residuals),
            "residuals_dead_bytes": sum(r["bytes"] for r in dead_residuals),
            "residuals_dead_disk_bytes": sum(r["disk_bytes"] for r in dead_residuals),
            "residuals_dead_top": [
                {"addr": hex(r["addr"]), "bytes": r["bytes"], "disk_bytes": r["disk_bytes"], "chunks": r["chunks"]}
                for r in sorted(dead_residuals, key=lambda x: -x["bytes"])[:10]
            ],
            "zeros_total": len(mem_plan["zeros"]),
            "zeros_total_bytes": sum(z["bytes"] for z in mem_plan["zeros"]),
            "repeated_weights_count": len(repeated_weights),
            "repeated_weights_extra_bytes": sum((r["reads"] - 1) * r["bytes"] for r in repeated_weights),
            "repeated_weights_top": repeated_weights[:10],
        },
        "step": {
            "magic": step_plan["magic"],
            "world_size": step_plan["world_size"],
            "kernels": len(step_plan["kernels"]),
            "kernel_system": sum(1 for k in step_plan["kernels"] if k["op"] == "KERNEL_SYSTEM"),
            "collectives": len(step_plan["collectives"]),
            "collective_ops": dict(Counter(c["op"] for c in step_plan["collectives"])),
            "copies": len(step_plan["copies"]),
            "copy_bytes": sum(c["bytes"] for c in step_plan["copies"]),
            "copy_directions": dict(copy_dirs),
            "events": event_audit,
            "unused_declarations": {
                "binaries": len(step_plan["binaries"]) - len(used_bins),
                "binaries_total": len(step_plan["binaries"]),
                "handles": len(all_handles) - len(used_handles),
                "handles_total": len(all_handles),
                "streams": len(step_plan["streams"]) - len(used_streams),
                "streams_total": len(step_plan["streams"]),
                "events": len(step_plan["events"]) - len(used_events),
                "events_total": len(step_plan["events"]),
                "comms": len(step_plan["comms"]) - len(used_comms),
                "comms_total": len(step_plan["comms"]),
            },
            "exact_duplicate_launches": exact_dups,
            "glue_ops": dict(glue_counts),
            "glue_ms": {k: round(v, 3) for k, v in sorted(glue_ms.items(), key=lambda kv: -kv[1]) if v > 0 or glue_counts[k] > 0},
        },
        "msprof": {
            "attached": bool(compute_ops or comm_ops),
            "compute_ops": len(compute_ops),
            "compute_ms": round(sum(o["end"] - o["start"] for o in compute_ops) / 1e6, 3),
            "comm_ops": len(comm_ops),
            "comm_ms": round(sum(o["end"] - o["start"] for o in comm_ops) / 1e6, 3),
            "time_breakdown": _summarize_time_ledger(compute_ops, comm_ops),
        },
        "sampling": sampling_audit,
    }


def _mib(nbytes):
    return nbytes / (1024 * 1024)


def format_markdown(summary):
    """Render a concise Markdown audit report highlighting every redundant item found."""
    m, s, p = summary["memory"], summary["step"], summary["msprof"]
    u = s["unused_declarations"]
    ev = s["events"]
    lines = [
        f"# Sibyl Recorded Artifact Audit: `{summary['pack_dir']}`",
        "",
        "## Summary",
        "",
        "| category | total | redundant / unused | wasted memory / disk |",
        "|---|---:|---:|---:|",
        f"| HBM slabs (`MAP`) | {m['slabs_total']} ({_mib(m['slabs_total_bytes']):.1f} MiB) | {m['slabs_dead']} | {_mib(m['slabs_dead_bytes']):.1f} MiB HBM |",
        f"| Named weights (`LOAD_WEIGHT`) | {m['weights_total']} ({_mib(m['weights_total_bytes']):.1f} MiB) | {m['weights_dead']} | {_mib(m['weights_dead_bytes']):.1f} MiB HBM |",
        f"| Residual buffers (`LOAD_ZSTD`/`LOAD`) | {m['residuals_total_buffers']} ({m['residuals_total_chunks']} chunks) | {m['residuals_dead_buffers']} ({m['residuals_dead_chunks']} chunks) | {_mib(m['residuals_dead_bytes']):.1f} MiB HBM / {_mib(m['residuals_dead_disk_bytes']):.1f} MiB disk |",
        f"| Unused plan declarations | bins={u['binaries_total']}, handles={u['handles_total']}, streams={u['streams_total']}, events={u['events_total']}, comms={u['comms_total']} | bins={u['binaries']}, handles={u['handles']}, streams={u['streams']}, events={u['events']}, comms={u['comms']} | - |",
        f"| Event ops (`RECORD`/`WAIT`) | rec={ev['records']}, wait={ev['waits']} | same_stream={ev['same_stream_waits']}, unwaited={ev['unwaited_events']} | - |",
        f"| Exact duplicate launches | {s['kernels']} kernels ({s['kernel_system']} system) | {s['exact_duplicate_launches']} | - |",
        f"| Copies (`COPY`) | {s['copies']} ({_mib(s['copy_bytes']):.2f} MiB) | {s['copy_directions'] or '-'} | - |",
        f"| Repeated weight reads | {m['repeated_weights_count']} tensors | extra {m['repeated_weights_extra_bytes'] / 1e9:.2f} GB/step | - |",
    ]
    if p["attached"]:
        lines.append(
            f"| Hardware timing (`msprof`) | {p['compute_ops']} compute + {p['comm_ops']} comm | compute={p['compute_ms']:.2f} ms, comm={p['comm_ms']:.2f} ms | - |"
        )

    if m["weights_dead_top"]:
        lines += ["", "## Dead Weights (never referenced by step plan)", "", "| weight | MiB |", "|---|---:|"]
        for item in m["weights_dead_top"]:
            lines.append(f"| `{item['name']}` | {_mib(item['bytes']):.2f} |")

    if m["residuals_dead_top"]:
        lines += ["", "## Dead Residual Buffers (unreferenced contiguous allocations)", "", "| base addr | chunks | raw MiB | disk MiB |", "|---|---:|---:|---:|"]
        for item in m["residuals_dead_top"]:
            lines.append(f"| `{item['addr']}` | {item['chunks']} | {_mib(item['bytes']):.2f} | {_mib(item['disk_bytes']):.2f} |")

    if m["repeated_weights_top"]:
        lines += ["", "## Repeated Weight Reads", "", "| weight | reads/step | size MiB | extra GB/step |", "|---|---:|---:|---:|"]
        for item in m["repeated_weights_top"]:
            extra_gb = (item["reads"] - 1) * item["bytes"] / 1e9
            lines.append(f"| `{item['name']}` | {item['reads']} | {_mib(item['bytes']):.2f} | {extra_gb:.2f} |")

    if p.get("time_breakdown"):
        tb = p["time_breakdown"]
        lines += [
            "",
            f"## Operator Time Breakdown (`wall={tb['wall_ms']:.2f} ms`, `busy={tb['busy_ms']:.2f} ms`, `idle={tb['idle_ms']:.2f} ms`, `serial_comm={tb['comm_alone_ms']:.2f} ms`)",
            "",
            "| category | ops | ms/step | % wall |",
            "|---|---:|---:|---:|",
        ]
        for row in tb["categories"]:
            lines.append(f"| {row['category']} | {row['ops']} | {row['ms']:.3f} | {row['pct']:.1f}% |")

    if s["glue_ops"]:
        lines += ["", "## Layout / Glue Kernels", "", "| kind | launches | ms/step |", "|---|---:|---:|"]
        for kind, cnt in sorted(s["glue_ops"].items(), key=lambda kv: (-s["glue_ms"].get(kv[0], 0.0), -kv[1])):
            lines.append(f"| `{kind}` | {cnt} | {s['glue_ms'].get(kind, 0.0):.3f} |")

    sa = summary.get("sampling") or {}
    if sa.get("profile_path") or sa.get("greedy_kernels") or sa.get("stochastic_kernels") or sa.get("issues"):
        lines += ["", "## Sampling Audit", ""]
        if sa.get("profile_path"):
            pol = sa.get("profile_policy") or {}
            lines.append(
                f"- Profile: `{sa['profile_path']}` "
                f"(default_temp={pol.get('sampling_default_temperature')}, "
                f"thinking_temp={pol.get('sampling_thinking_temperature')})"
            )
        if sa.get("greedy_kernels"):
            lines.append(f"- Greedy kernels in step plan: {', '.join(f'`{k}`' for k in sa['greedy_kernels'])}")
        if sa.get("stochastic_kernels"):
            lines.append(f"- Stochastic kernels in step plan: {', '.join(f'`{k}`' for k in sa['stochastic_kernels'])}")
        if sa.get("issues"):
            for issue in sa["issues"]:
                lines.append(f"- **Issue**: {issue}")
        else:
            lines.append("- No sampling policy issues found.")

    lines.append("")
    return "\n".join(lines)


def has_sampling_issues(summary):
    return bool((summary.get("sampling") or {}).get("issues"))


def has_redundancy(summary):
    m, u = summary["memory"], summary["step"]["unused_declarations"]
    return any(
        (
            m["slabs_dead"] > 0,
            m["weights_dead"] > 0,
            m["residuals_dead_buffers"] > 0,
            u["binaries"] > 0,
            u["handles"] > 0,
            u["streams"] > 0,
            u["events"] > 0,
            u["comms"] > 0,
        )
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pack_dir", help="Sibyl recorded rank directory containing omni_memory.plan and omni_step.plan")
    ap.add_argument("--msprof", default=None, help="Optional CANN msprof directory or op_summary_*.csv for hardware timings")
    ap.add_argument("--export-capture", default=None, help="Optional output directory to write a standard Ledger capture")
    ap.add_argument("--out", default=None, help="Write Markdown report to this file (default: stdout)")
    ap.add_argument("--json", default=None, help="Optional path to write full JSON summary")
    ap.add_argument("--device", default="Ascend 910B2", help="Device name for exported run.json (default: Ascend 910B2)")
    ap.add_argument("--sms", type=int, default=24, help="AI Core count for exported run.json (default: 24)")
    ap.add_argument("--default-dtype", default="", help="Fallback dtype for weight regions (e.g. bfloat16, int8, float32)")
    ap.add_argument("--tokens", type=int, default=0, help="Active tokens per step (written as prefill in run.json for compute roofline)")
    ap.add_argument("--profile", default=None, help="Optional Sibyl deployment profile.json to audit sampling_policy")
    ap.add_argument("--fail-on-unused", action="store_true", help="Exit 1 if any dead memory regions or unused declarations are found")
    ap.add_argument("--fail-on-sampling", action="store_true", help="Exit 1 if any sampling policy issues (e.g. temp=0 defaults) are found")
    args = ap.parse_args()

    summary = audit_pack(
        args.pack_dir,
        msprof_source=args.msprof,
        export_capture=args.export_capture,
        device=args.device,
        sms=args.sms,
        default_dtype=args.default_dtype,
        tokens=args.tokens,
        profile_path=args.profile,
    )
    report = format_markdown(summary)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(report)
    else:
        sys.stdout.write(report)
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
            f.write("\n")
    if (args.fail_on_unused and has_redundancy(summary)) or (args.fail_on_sampling and has_sampling_issues(summary)):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

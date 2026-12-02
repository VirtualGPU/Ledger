"""Sampling-path and temperature accounting for Ledger captures and Sibyl profiles.

Detects three failure modes that distort benchmarks or silently corrupt model output:
  1. Config vs. kernel mismatch: `run.json` records `temperature > 0`, yet only greedy
     kernels (`greedy_verify_bf16`, `argmax`, ...) executed.
  2. Host-fallback sampling: `lm_head` ran on device followed by full-vocabulary `DtoH`
     copies (>= 256 KiB) with no device sampling kernel.
  3. Zero-temperature deployment profiles: Sibyl `profile.json` sets
     `sampling_default_temperature=0` or `sampling_thinking_temperature=0`, silently forcing
     greedy decoding on omitted temperatures and all thinking turns.
"""

import json
import math
import os
import statistics
from collections import defaultdict

# Minimum single DtoH copy size considered a vocabulary-logits transfer (e.g. 128K x BF16 = 256 KiB).
# Normal token-ID readbacks are tens of bytes (4-64 B).
LOGITS_DTOH_MIN_BYTES = 256 * 1024

_NON_SAMPLING_EXCLUSIONS = (
    "topkgating",
    "topk_gating",
    "moe_align",
    "moe_routing",
    "routing",
    "indexer",
    "flashattention",
    "paged_attention",
)

_GREEDY_PATTERNS = (
    "greedy_verify",
    "greedy_sample",
    "rejection_greedy",
    "_argmax_partial",
    "_argmax_finish",
    "argmax_kernel",
    "argmaxops",
    "argmax_v2",
)

_STOCHASTIC_PATTERNS = (
    "sample_verify",
    "gumbel_sample",
    "gumbel_combine",
    "top_p_sampling",
    "toppsampling",
    "top_k_sampling",
    "topksampling",
    "top_k_top_p_sampling",
    "topktoppsampling",
    "min_p_sampling",
    "minpsampling",
    "sampling_from_probs",
    "samplingfromprobs",
    "sample_with_temperature",
    "apply_temperature",
    "rejection_random_sample",
    "multinomial_sample",
)

_PROFILE_SAMPLING_DEFAULTS = {
    "sampling_default_temperature": 1.0,
    "sampling_default_top_p": 1.0,
    "sampling_thinking_temperature": 1.0,
    "sampling_thinking_top_p": 1.0,
    "sampling_thinking_top_p_with_tools": 0.95,
    "sampling_temperature_max": 2.0,
    "sampling_top_p_min": 0.0,
}


def classify_kernel(name):
    """Classify a kernel name as 'greedy', 'stochastic', or None."""
    lo = (name or "").lower()
    if any(ex in lo for ex in _NON_SAMPLING_EXCLUSIONS):
        return None
    if any(pat in lo for pat in _GREEDY_PATTERNS):
        return "greedy"
    if any(pat in lo for pat in _STOCHASTIC_PATTERNS):
        return "stochastic"
    return None


def _opt_float(val):
    if val is None or isinstance(val, bool):
        return None
    try:
        v = float(val)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _opt_int(val):
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def configured_sampling(run):
    """Extract configured sampling parameters from run.json (top-level or nested under 'sampling')."""
    if not isinstance(run, dict):
        return {"temperature": None, "top_p": None, "top_k": None}
    nested = run.get("sampling") if isinstance(run.get("sampling"), dict) else {}
    temp = _opt_float(run.get("temperature") if "temperature" in run else nested.get("temperature"))
    top_p = _opt_float(run.get("top_p") if "top_p" in run else nested.get("top_p"))
    top_k = _opt_int(run.get("top_k") if "top_k" in run else nested.get("top_k"))
    return {"temperature": temp, "top_p": top_p, "top_k": top_k}


def _scan_logits_dtoh(capture, steps):
    """Count DtoH transfers large enough to carry vocabulary logits (>= 256 KiB)."""
    from ledger.analyze import read_jsonl

    total_bytes = 0
    total_ns = 0
    count = 0
    max_bytes = 0
    for rec in read_jsonl(os.path.join(capture, "memcpys-*.jsonl")):
        if rec.get("kind") != 2:  # CUPTI_ACTIVITY_MEMCPY_KIND_DTOH
            continue
        nbytes = int(rec.get("bytes") or 0)
        if nbytes < LOGITS_DTOH_MIN_BYTES:
            continue
        count += 1
        total_bytes += nbytes
        max_bytes = max(max_bytes, nbytes)
        total_ns += max(int(rec.get("end", 0)) - int(rec.get("start", 0)), 0)
    if not count:
        return None
    per = max(steps, 1)
    return {
        "copies": count,
        "copies_per_step": count / per,
        "mb_per_step": total_bytes / per / 1e6,
        "max_mb": max_bytes / 1e6,
        "ms_per_step": total_ns / per / 1e6,
    }


def _has_lm_head(rows):
    for r in rows:
        for w in r.get("weights") or ():
            if "lm_head" in w.get("name", "").lower():
                return True
        for name in r.get("partial") or ():
            if "lm_head" in name.lower():
                return True
        if "lm_head" in r.get("name", "").lower():
            return True
    return False


def _short_list(names, pretty, limit=3):
    from ledger.analyze import short

    rendered = [f"`{short(pretty.get(n, n), 45)}`" for n in sorted(names)[:limit]]
    if len(names) > limit:
        rendered.append(f"+{len(names) - limit} more")
    return ", ".join(rendered)


def inspect_capture(capture, rows, run, steps, pretty=None):
    """Inspect kernel launches, DtoH copies, and run.json metadata for sampling behavior."""
    pretty = pretty or {}
    cfg = configured_sampling(run)
    by_kernel = defaultdict(lambda: {"kind": "", "us": []})
    greedy_names, stochastic_names = set(), set()

    for r in rows:
        kind = classify_kernel(r["name"])
        if kind is None:
            continue
        entry = by_kernel[r["name"]]
        entry["kind"] = kind
        entry["us"].append(r["us"])
        (greedy_names if kind == "greedy" else stochastic_names).add(r["name"])

    per = max(steps, 1)
    kernels = [
        {
            "name": name,
            "kind": data["kind"],
            "launches_per_step": len(data["us"]) / per,
            "median_us": statistics.median(data["us"]),
            "ms_per_step": sum(data["us"]) / per / 1e3,
        }
        for name, data in sorted(by_kernel.items(), key=lambda kv: -sum(kv[1]["us"]))
    ]

    lm_head = _has_lm_head(rows)
    logits_dtoh = _scan_logits_dtoh(capture, steps) if (capture and lm_head) else None

    if greedy_names and stochastic_names:
        mode = "mixed"
    elif stochastic_names:
        mode = "device-sampled"
    elif greedy_names:
        mode = "device-greedy"
    elif logits_dtoh is not None:
        mode = "host-fallback"
    else:
        mode = "none"

    findings = []
    temp = cfg["temperature"]
    is_prefill = bool((run or {}).get("prefill") or (run or {}).get("tokens"))

    if temp is not None and temp > 0 and mode == "device-greedy":
        findings.append((
            0,
            f"run.json declares `temperature={temp:g}`, but only greedy sampling kernels ran "
            f"({_short_list(greedy_names, pretty)}) — requests may have silently fallen back to `temp=0` (Sampling)",
        ))
    elif mode == "host-fallback":
        cost_ms = logits_dtoh["ms_per_step"] if logits_dtoh["ms_per_step"] >= 0.5 else 0
        findings.append((
            cost_ms,
            f"logits-sized DtoH copies ({logits_dtoh['mb_per_step']:.2f} MB/step, "
            f"{logits_dtoh['copies_per_step']:.1f}/step) ran after `lm_head` with no device sampling kernel — "
            "sampling appears to run on the host CPU (Sampling)",
        ))
    elif not is_prefill and temp is not None and temp == 0.0:
        findings.append((
            0,
            "capture ran with `temperature=0` (greedy); results skip softmax/top-p/top-k and can hide "
            "stochastic-sampling or host-fallback overhead (Sampling)",
        ))
    elif not is_prefill and temp is None and mode == "device-greedy":
        findings.append((
            0,
            f"only greedy sampling kernels ran ({_short_list(greedy_names, pretty)}) with no temperature "
            "recorded in `run.json`; verify whether `temperature=0` was intended (Sampling)",
        ))

    return {
        "configured": cfg,
        "mode": mode,
        "kernels": kernels,
        "logits_dtoh": logits_dtoh,
        "findings": findings,
    }


def format_section(info, pretty, emit):
    """Emit the `## Sampling` Markdown section when sampling activity or metadata is present."""
    cfg = info["configured"]
    if info["mode"] == "none" and cfg["temperature"] is None:
        return
    from ledger.analyze import short

    emit("## Sampling\n")
    parts = [f"Observed path: `{info['mode']}`"]
    if cfg["temperature"] is not None:
        parts.append(f"configured `temperature={cfg['temperature']:g}`")
    if cfg["top_p"] is not None:
        parts.append(f"`top_p={cfg['top_p']:g}`")
    if cfg["top_k"] is not None:
        parts.append(f"`top_k={cfg['top_k']}`")
    emit(", ".join(parts) + ".\n")

    if info["kernels"]:
        emit("| kernel | kind | launches/step | median us | ms/step |")
        emit("|---|---|---|---|---|")
        for k in info["kernels"]:
            label = short(pretty.get(k["name"], k["name"]), 60)
            emit(
                f"| `{label}` | {k['kind']} | {k['launches_per_step']:.1f} | "
                f"{k['median_us']:.1f} | {k['ms_per_step']:.3f} |"
            )
        emit("")

    if info["logits_dtoh"] is not None:
        d = info["logits_dtoh"]
        emit(
            f"Logits-sized DtoH transfers: {d['copies_per_step']:.1f}/step, "
            f"{d['mb_per_step']:.2f} MB/step (max {d['max_mb']:.2f} MB), {d['ms_per_step']:.2f} ms/step.\n"
        )


def compare_sampling(info_a, info_b):
    """Return a concise warning when two diffed captures used mismatched sampling modes or temperatures."""
    ta, tb = info_a["configured"]["temperature"], info_b["configured"]["temperature"]
    ma, mb = info_a["mode"], info_b["mode"]

    temp_diff = ta is not None and tb is not None and not math.isclose(ta, tb, rel_tol=1e-6, abs_tol=1e-6)
    mode_diff = ma != mb and ma != "none" and mb != "none"
    if not temp_diff and not mode_diff:
        return None

    def desc(mode, temp):
        return f"`{mode}` (`temperature={temp:g}`)" if temp is not None else f"`{mode}`"

    return (
        f"Sampling mismatch: A is {desc(ma, ta)}, B is {desc(mb, tb)} — comparing greedy against "
        "stochastic or host-fallback sampling can skew step timings and token equality."
    )


def parse_sampling_policy(text):
    """Parse a Sibyl deployment profile's `sampling_policy` key=value text and collect issues."""
    policy = dict(_PROFILE_SAMPLING_DEFAULTS)
    found = False
    issues = []

    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if "=" not in line:
            continue
        key, raw_val = (part.strip() for part in line.split("=", 1))
        if key not in policy:
            continue
        try:
            value = float(raw_val)
        except ValueError:
            issues.append(f"{key}={raw_val!r} is not a valid number")
            continue
        policy[key] = value
        found = True

    if not found:
        issues.append("sampling_policy sets no explicit sampling keys")
        return {"source": "builtin", "policy": policy, "issues": issues}

    tmax = policy["sampling_temperature_max"]
    pmin = policy["sampling_top_p_min"]
    bounds = (
        ("sampling_temperature_max", tmax, 0.0, 2.0),
        ("sampling_top_p_min", pmin, 0.0, 1.0),
        ("sampling_default_temperature", policy["sampling_default_temperature"], 0.0, tmax),
        ("sampling_thinking_temperature", policy["sampling_thinking_temperature"], 0.0, tmax),
        ("sampling_default_top_p", policy["sampling_default_top_p"], pmin, 1.0),
        ("sampling_thinking_top_p", policy["sampling_thinking_top_p"], pmin, 1.0),
        ("sampling_thinking_top_p_with_tools", policy["sampling_thinking_top_p_with_tools"], pmin, 1.0),
    )
    for name, value, lo, hi in bounds:
        if not math.isfinite(value) or value < lo or value > hi:
            issues.append(f"{name}={value:g} is outside [{lo:g}, {hi:g}]")

    if policy["sampling_default_temperature"] == 0.0:
        issues.append("sampling_default_temperature=0 forces greedy decoding for all requests omitting temperature")
    if policy["sampling_thinking_temperature"] == 0.0:
        issues.append("sampling_thinking_temperature=0 forces greedy decoding for all thinking turns")
    for pkey in ("sampling_default_top_p", "sampling_thinking_top_p", "sampling_thinking_top_p_with_tools"):
        if policy[pkey] == 0.0:
            issues.append(f"{pkey}=0 must be positive")

    return {"source": "profile", "policy": policy, "issues": issues}


def audit_sampling_profile(profile_path):
    """Audit a Sibyl deployment profile JSON file for zero-temperature or invalid sampling policy."""
    with open(profile_path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or "sampling_policy" not in data:
        return None
    parsed = parse_sampling_policy(data.get("sampling_policy") or "")
    parsed["profile_path"] = profile_path
    return parsed

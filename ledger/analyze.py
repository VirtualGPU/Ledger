"""Ledger analysis: join kernel timings with launch parameters and the memory map, then keep the
books per launch.

    python -m ledger.analyze <capture dir> --ceiling-gbps 252 [--steps 40] [--out report.md]

What it reports
  * findings: the largest costs found below, ranked by time per step, each against its reference
    (the bandwidth or compute floor, an idle SM's share, a faster twin of the same kernel);
  * step summary: time, GPU busy time, idle gaps, launches, weight bytes and effective bandwidth;
  * per weight group (layer index folded): how close each weight-streaming launch runs to the
    measured bandwidth ceiling;
  * same kernel, same shape, different speed: launches of one kernel on same-shaped weights whose
    durations split by which weight they read. Such splits come from the surroundings rather than
    the kernel, most often from the preceding kernel's writes being flushed from L2 on our time;
    the report lists the preceding kernels and the caches they touched;
  * repeated reads: weights streamed more than once per step;
  * launches with fewer blocks than SMs, with the time each ran alone (needs the SM count: run.json
    or --sms);
  * with --peak-tflops, weight-streaming launches against both ceilings, bandwidth and compute.

Step markers (`spin_kernel`, launched by examples/vllm_decode.py) are left out of the books; they
cut the window into steps and mark launches from the first draft-model weight of a step on as draft.


Byte counts assume a decode step reads each referenced weight tensor once per launch and ignore
activations, which is accurate when the batch is a handful of tokens.
"""

import argparse
import bisect
import glob
import json
import math
import os
import re
import statistics
import subprocess
import sys
from collections import Counter, defaultdict

from ledger import sampling


def read_jsonl(pattern):
    for path in sorted(glob.glob(pattern)):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        pass  # a line cut short by a killed process


class Memory:
    """Address -> region lookup over the exported memory map. Named regions (weights, caches, buffers)
    win over the allocation segments that contain them: a segment and the first tensor in it start at
    the same address."""

    def __init__(self, regions):
        self.regions = sorted(regions, key=lambda r: (r["kind"] == "segment", r["addr"]))
        self.split = sum(r["kind"] != "segment" for r in self.regions)
        self.starts = [r["addr"] for r in self.regions]

    def _find(self, addr, lo, hi):
        i = bisect.bisect_right(self.starts, addr, lo, hi) - 1
        if i >= lo and addr < self.regions[i]["addr"] + self.regions[i]["size"]:
            return i
        return None

    def find(self, addr):
        i = self._find(addr, 0, self.split)
        return i if i is not None else self._find(addr, self.split, len(self.regions))

    def touched(self, params):
        """Regions referenced by any 8-byte word of the launch parameters, mapped to whether some
        word points at the region's first byte. Words landing mid-region are often not pointers
        (strides, packed fields) and are trusted less."""
        hits = {}
        for _off, size, hexs in params:
            raw = bytes.fromhex(hexs)
            for o in range(0, size - 7, 8):
                v = int.from_bytes(raw[o : o + 8], "little")
                i = self.find(v)
                if i is not None:
                    hits[i] = hits.get(i, False) or v == self.regions[i]["addr"]
        return hits


def group_name(name):
    return re.sub(r"\.\d+\.", ".N.", name)


def unmangle_head(name):
    """First nested identifiers of an Itanium-mangled name, for names c++filt gives up on."""
    if not name.startswith("_ZN"):
        return name
    parts, i = [], 3
    while i < len(name) and len(parts) < 3:
        m = re.match(r"\d+", name[i:])
        if not m:
            break
        n = int(m.group())
        i += len(m.group())
        parts.append(name[i : i + n])
        i += n
        if i < len(name) and name[i] == "I":  # template arguments follow
            return "::".join(parts[:-1] + [parts[-1] + "<…>"])
    return "::".join(parts)


def short(name, n=70):
    name = unmangle_head(name)
    name = name.replace("(anonymous namespace)::", "")
    name = re.sub(r"^void ", "", name)
    name = re.sub(r"\(.*", "", name)
    name = re.sub(r"<.*>", "<…>", name)
    return name if len(name) <= n else name[: n - 3] + "..."


_demangled = {}


def demangle(names):
    """Batch c++filt; names that fail stay mangled."""
    todo = [n for n in set(names) if n not in _demangled]
    if todo:
        try:
            out = subprocess.run(["c++filt"], input="\n".join(todo), capture_output=True, text=True).stdout
            for n, d in zip(todo, out.splitlines()):
                _demangled[n] = d
        except OSError:
            pass
    return {n: _demangled.get(n, n) for n in names}


def module(name):
    return name.rsplit(".", 1)[0]


def processes(capture):
    """Ids of the processes that left kernel records in the capture (one per GPU worker)."""
    paths = glob.glob(os.path.join(capture, "kernels-*.jsonl"))
    return sorted(os.path.basename(p)[len("kernels-"):-len(".jsonl")] for p in paths)


def single_process(capture):
    """Records of several processes cannot share one set of books: every process has its own address
    space, so one's pointers would resolve against another's memory map, and its own GPU, so their
    kernels would count as overlapping on one device."""
    pids = processes(capture)
    if len(pids) > 1:
        raise SystemExit(f"{capture}: kernel records of {len(pids)} processes ({', '.join(pids)}). Run "
                         "'ledger report' on it: it writes one report per process under pid-<pid>/, and "
                         "the other commands take those directories.")


def load(capture):
    single_process(capture)
    regions = []
    for path in glob.glob(os.path.join(capture, "regions-*.json")):
        regions += json.load(open(path))
    mem = Memory(regions)
    nodes = {r["id"]: r for r in read_jsonl(os.path.join(capture, "nodes-*.jsonl"))}
    clones = {r["id"]: r["orig"] for r in read_jsonl(os.path.join(capture, "clones-*.jsonl"))}
    # A runtime launch reaches both the runtime and the driver callback with one correlation id;
    # keep the record that carries the parameters.
    direct = {}
    for r in read_jsonl(os.path.join(capture, "launches-*.jsonl")):
        if r["params"] or r["corr"] not in direct:
            direct[r["corr"]] = r
    kernels = list(read_jsonl(os.path.join(capture, "kernels-*.jsonl")))
    # Kernels still in flight when the window closes (a launch-count window under load) come back
    # with zero timestamps; one of them would stretch the window back to the epoch.
    timed = [k for k in kernels if 0 < k["start"] <= k["end"]]
    if len(timed) < len(kernels):
        print(f"ledger: dropped {len(kernels) - len(timed)} of {len(kernels)} kernel records without "
              "timestamps (still running when the window closed)", file=sys.stderr)
    kernels = sorted(timed, key=lambda k: k["start"])
    return mem, nodes, clones, direct, kernels


def resolve(k, nodes, clones, direct):
    if k["node"]:
        node = k["node"]
        for _ in range(4):  # an exec node may be a clone of a clone
            if node in nodes:
                return nodes[node]
            node = clones.get(node)
            if node is None:
                break
        return None
    return direct.get(k["corr"])


def build(capture, ceiling):
    """One row per kernel launch. A launch streams its largest referenced weight and the tensors of
    the same module (scales); other weight hits are incidental pointers. A launch too short to have
    read its weight at the ceiling only gathered from it (embedding lookups) and streams nothing."""
    mem, nodes, clones, direct, kernels = load(capture)
    rows, unresolved = [], 0
    for k in kernels:
        launch = resolve(k, nodes, clones, direct)
        hits = mem.touched(launch["params"]) if launch and launch["params"] else {}
        unresolved += not (launch and launch["params"])
        weight_hits = [i for i in hits if mem.regions[i]["kind"] == "weight"]
        exact = [i for i in weight_hits if hits[i]]
        weights = sorted((mem.regions[i] for i in (exact or weight_hits)), key=lambda r: -r["size"])
        us = (k["end"] - k["start"]) / 1e3
        streamed = [w for w in weights if module(w["name"]) == module(weights[0]["name"])] if weights else []
        nbytes = sum(w["size"] for w in streamed)
        partial = nbytes > us * 1e3 * ceiling * 1.3
        rows.append(
            {
                "start": k["start"],
                "end": k["end"],
                "us": us,
                "name": k["name"],
                "grid": tuple(k["grid"]),
                "stream": k.get("stream", 0),
                "weights": [] if partial else streamed,
                "weight_bytes": 0 if partial else nbytes,
                "partial": [w["name"] for w in streamed] if partial else [],
                "caches": [mem.regions[i]["name"] for i in hits if mem.regions[i]["kind"] == "cache"],
                "cache_max_bytes": max((mem.regions[i]["size"] for i in hits if mem.regions[i]["kind"] == "cache"), default=0),
            }
        )
    return rows, unresolved, len(mem.regions)


def busy_and_gaps(rows):
    busy, cur_s, cur_e = 0, None, None
    for r in rows:
        if cur_e is None or r["start"] > cur_e:
            if cur_e is not None:
                busy += cur_e - cur_s
            cur_s, cur_e = r["start"], r["end"]
        else:
            cur_e = max(cur_e, r["end"])
    if cur_e is not None:
        busy += cur_e - cur_s
    # The last launch to start need not be the last to end: a collective waiting for another GPU, or a
    # launch on a second stream, can outlast it.
    span = max(r["end"] for r in rows) - rows[0]["start"] if rows else 0
    return span, busy


COLLECTIVE = "ncclDevKernel"  # NCCL's device kernels: one block that moves, or waits for, another GPU's data


def is_collective(r):
    return COLLECTIVE in r["name"]


def waiting(rows):
    """Nanoseconds in which only collectives ran: the GPU is busy by the books, but with a kernel that
    spins until another rank's data arrives."""
    events = sorted([(r["start"], 1, is_collective(r)) for r in rows]
                    + [(r["end"], -1, is_collective(r)) for r in rows])
    total, active, last = 0, [0, 0], None
    for t, kind, collective in events:
        if active[1] and not active[0]:
            total += t - last
        active[collective] += kind
        last = t
    return total


MARKER = "spin_kernel"  # torch.cuda._sleep, launched by examples/vllm_decode.py at the start of each step
DRAFT = ("speculator.", "drafter.", "spec_decode_model.", "draft.")


def split_steps(rows):
    """Cut the window at the step markers: (markers, steps), steps a list of row lists without the
    markers. Rows of a step from its first launch streaming a draft-model weight on are marked
    "draft". Without markers, (None, None).

    A marker is not always a forward pass. With pipeline parallelism every worker is stepped for every
    batch in flight, also while the batch is at another stage: such a tick launches a collective or
    nothing and touches no weight. Its launches join the forward pass before it, and it is not a step."""
    marks = [i for i, r in enumerate(rows) if MARKER in r["name"]]
    if not marks:
        return None, None
    spans = [rows[a + 1 : b] for a, b in zip(marks, marks[1:] + [len(rows)])]
    forward = [any(r["weights"] or r["partial"] for r in span) for span in spans]
    if not any(forward):  # no memory map to tell by: every marker is a step
        forward = [True] * len(spans)
    markers, steps, has_pass = [], [], []
    for mark, span, is_pass in zip(marks, spans, forward):
        if steps and not (is_pass and has_pass[-1]):
            steps[-1].extend(span)
            has_pass[-1] = has_pass[-1] or is_pass
        else:
            markers.append(rows[mark])
            steps.append(list(span))
            has_pass.append(is_pass)
    for step in steps:
        first = next((i for i, r in enumerate(step) if r["weights"] and r["weights"][0]["name"].startswith(DRAFT)), len(step))
        for i, r in enumerate(step):
            r["draft"] = i >= first
    return markers, steps


def precision(dtype):
    """Compute class of a weight dtype. uint8 weights are taken to be packed FP4 (two per byte)."""
    if dtype.startswith("float8"):
        return "fp8", 1
    if dtype in ("bfloat16", "float16"):
        return "bf16", 1
    if dtype == "uint8":
        return "fp4", 2
    if dtype == "int8":
        return "int8", 1
    return dtype, 1


def gemm_flops(r, run):
    """2 * M * elements of the streamed weight, M the rows the launch multiplies: in a prefill step the
    prompt (the draft layers run over it too) shared among the launches that stream the weight in the
    step (a GEMM split into row slices), in decode batch * (1 + draft tokens) for the main model
    and batch for a draft step. The vocabulary projection only runs over the positions that are
    sampled: batch in a prefill or draft step. vLLM's layout; other engines may differ."""
    w = r["weights"][0]
    cls, per_byte = precision(w["dtype"])
    elements = math.prod(w["shape"]) * per_byte
    batch, prefill = run.get("batch", 1), run.get("prefill", 0) or run.get("tokens", 0)
    sampled = "lm_head" in w["name"]
    if prefill:
        m = batch if sampled else round(prefill / r.get("slices", 1))
    elif r.get("draft"):
        m = batch
    else:
        m = batch * (1 + run.get("draft_tokens", 0))
    return cls, m, 2 * m * elements


ACT_BYTES = {"fp8": 1, "bf16": 2, "fp4": 0.5, "int8": 1}  # input activation element, by the weight's compute class


def act_bytes(r, run):
    """Activation bytes a weight GEMM moves at least once: the M x K input, in the weight's precision
    (quantized first for FP8 and FP4), and the M x N output in BF16. Needs the layer widths the vLLM
    regions exporter records for linear layers; 0 for other weights (embeddings, MoE experts)."""
    w = r["weights"][0]
    if "in_features" not in w:
        return 0
    cls, m, _ = gemm_flops(r, run)
    return m * (w["in_features"] * ACT_BYTES.get(cls, 2) + w["out_features"] * 2)


def weight_finding(name, rs, t, b, steps, ceiling, peaks, run):
    """(ms per step, text) for a weight group well short of its floor: the bandwidth floor, or with
    peaks the larger of the bandwidth and compute floors. None when it is close, or when it multiplies
    more than 64 rows and no peaks were given (it may be compute-bound)."""
    cls, m, flops = gemm_flops(rs[0], run)
    mem_us = b / ceiling / 1e3
    if peaks and cls in peaks:
        comp_us = flops / peaks[cls] / 1e6
        floor, what = max(mem_us, comp_us), "compute" if comp_us > mem_us else "bandwidth"
    elif m > 64:
        return None
    else:
        floor, what = mem_us, "bandwidth"
    lost = (t - floor) * len(rs) / steps / 1e3
    if floor >= 0.8 * t or lost < 0.5:
        return None
    return lost, (f"`{name}` runs at {floor / t * 100:.0f}% of its {what} floor, {lost:.2f} ms per step "
                  "short of it (Weight-streaming launches by weight)")


def compute_bound(r, ceiling, peaks, run):
    """Whether a weight launch's compute floor is above its bandwidth floor; without a peak for its
    precision, whether it multiplies more than 64 rows."""
    cls, m, flops = gemm_flops(r, run)
    if peaks and cls in peaks:
        return flops / peaks[cls] / 1e6 > r["bytes"] / ceiling / 1e3
    return m > 64


def weight_key(r):
    """Group a weight-streaming launch by its main weight: folded name + shape + dtype."""
    w = r["weights"][0]
    return group_name(w["name"]), tuple(w["shape"]), w["dtype"]


def load_run(capture):
    path = os.path.join(capture, "run.json")
    return json.load(open(path)) if os.path.exists(path) else {}


def window_steps(capture):
    """Steps in the window: run.json's count (examples/vllm_decode.py), else the step markers (the vLLM
    plugin under `vllm serve`, where the window holds however many steps the load produced)."""
    steps = load_run(capture).get("steps")
    if steps:
        return steps
    steps = sum(MARKER in k["name"] and k["start"] > 0 for k in read_jsonl(os.path.join(capture, "kernels-*.jsonl")))
    if not steps:
        raise SystemExit(f"{capture}: no step count in run.json and no step markers; pass --steps")
    return steps


def count_steps(capture, step_rows):
    """Steps in the window for per-step figures: run.json's count, else the forward passes between the
    step markers (see split_steps), else whatever window_steps can tell."""
    return load_run(capture).get("steps") or len(step_rows or ()) or window_steps(capture)


def report(capture, ceiling, steps, out, peaks=None, sms=None):
    rows, unresolved, n_regions = build(capture, ceiling)
    run = load_run(capture)
    _, step_rows = split_steps(rows)  # marks draft launches
    steps = steps or count_steps(capture, step_rows)
    rows = [r for r in rows if MARKER not in r["name"]]
    for step in step_rows or [rows]:
        slices = Counter(r["weights"][0]["name"] for r in step if r["weights"])
        for r in step:
            if r["weights"]:
                r["slices"] = slices[r["weights"][0]["name"]] / (1 if step_rows else steps)
    for r in rows:
        r["act_bytes"] = act_bytes(r, run) if r["weights"] else 0
        r["bytes"] = r["weight_bytes"] + r["act_bytes"]
    sms = sms or run.get("sms")
    pretty = demangle([r["name"] for r in rows])
    if not rows:
        raise SystemExit("no kernel records in range")
    span, busy = busy_and_gaps(rows)
    weight_total = sum(r["weight_bytes"] for r in rows)
    total_bytes = sum(r["bytes"] for r in rows)
    lines = []
    emit = lines.append
    findings = []  # (ms per step, text): the largest costs found below, listed first

    emit(f"# Ledger report: `{os.path.basename(os.path.abspath(capture))}`\n")
    emit(f"{len(rows)} kernel launches over {steps} steps, {n_regions} memory regions, "
         f"{unresolved} launches without parameters. Bandwidth ceiling {ceiling:.0f} GB/s.\n")
    findings_at = len(lines)
    idle = (span - busy) / steps / 1e6
    if idle >= 1 or idle * 1e6 * steps >= 0.02 * span:
        findings.append((idle, f"the GPU idles {idle:.2f} ms per step between kernels (Step)"))
    wait = waiting(rows)
    wait_ms = wait / steps / 1e6
    if wait_ms >= 0.5:
        findings.append((wait_ms, f"the GPU waits {wait_ms:.2f} ms per step in collectives with no other kernel "
                                  "running, for data from another GPU (Collectives)"))
    emit("## Step\n")
    emit("| | per step |\n|---|---|")
    emit(f"| wall time (first launch to last) | {span / steps / 1e6:.2f} ms |")
    emit(f"| GPU busy | {busy / steps / 1e6:.2f} ms |")
    emit(f"| idle between kernels | {(span - busy) / steps / 1e6:.2f} ms ({(span - busy) / span * 100:.1f}%) |")
    if wait:
        emit(f"| waiting in collectives (part of busy) | {wait_ms:.2f} ms |")
        busy -= wait  # the bandwidth below is over the time the GPU computed
    emit(f"| launches | {len(rows) / steps:.0f} |")
    emit(f"| weight bytes streamed | {weight_total / steps / 1e9:.2f} GB |")
    emit(f"| activation bytes of linear layers | {(total_bytes - weight_total) / steps / 1e9:.2f} GB |")
    emit(f"| effective bandwidth | {total_bytes / busy:.0f} GB/s ({total_bytes / busy / ceiling * 100:.0f}% of ceiling) |")
    emit(f"| floor at ceiling | {total_bytes / steps / ceiling / 1e6:.2f} ms |\n")

    # Per weight group.
    groups = defaultdict(list)
    for r in rows:
        if r["weight_bytes"] >= 1 << 20:
            groups[weight_key(r)].append(r)
    emit("## Weight-streaming launches by weight\n")
    emit("| weight | shape | dtype | launches/step | avg us | MB | act MB | GB/s | % ceiling | lost ms/step |")
    emit("|---|---|---|---|---|---|---|---|---|---|")
    lost_rows = []
    for key, rs in groups.items():
        t = statistics.mean(r["us"] for r in rs)
        b = statistics.mean(r["bytes"] for r in rs)
        lost = sum(r["us"] - r["bytes"] / ceiling / 1e3 for r in rs) / steps / 1e3
        lost_rows.append((lost, key, rs, t, b))
    unjudged = 0
    for lost, key, rs, t, b in sorted(lost_rows, key=lambda x: -x[0]):
        gbps = b / t / 1e3
        finding = weight_finding(key[0], rs, t, b, steps, ceiling, peaks, run)
        if finding:
            findings.append(finding)
        unjudged += finding is None and gemm_flops(rs[0], run)[1] > 64 and not peaks
        act = statistics.mean(r["act_bytes"] for r in rs)
        emit(f"| `{key[0]}` | {list(key[1])} | {key[2]} | {len(rs) / steps:.1f} | {t:.1f} | {(b - act) / 1e6:.1f} | "
             f"{act / 1e6:.1f} | {gbps:.0f} | {gbps / ceiling * 100:.0f}% | {lost:.2f} |")
    emit("")
    if unjudged:
        findings.append((0, f"{unjudged} weight groups multiply more than 64 rows; pass --peak-tflops to judge "
                            "them against the compute ceiling as well (Compute)"))

    # Same kernel, same shape, different speed.
    emit("## Same kernel, same shape, different speed\n")
    by_shape = defaultdict(lambda: defaultdict(list))
    index = {id(r): i for i, r in enumerate(rows)}
    for r in rows:
        if r["weight_bytes"] >= 1 << 20:
            w = r["weights"][0]
            by_shape[(r["name"], r["grid"], tuple(w["shape"]), w["dtype"])][group_name(w["name"])].append(r)
    found = False
    for (name, grid, shape, dtype), subs in by_shape.items():
        if len(subs) < 2:
            continue
        stats = {g: statistics.median(r["us"] for r in rs) for g, rs in subs.items()}
        # Skip cross-module comparisons whose largest touched activation buffer differs by >1.5x
        # (e.g. DiT main blocks with M=5056 vs text refiner blocks with M=512 sharing weight shapes).
        act_sizes = {
            g: statistics.median(r.get("cache_max_bytes", 0) for r in rs)
            for g, rs in subs.items()
        }
        fast = min(stats, key=stats.get)
        for g, t in sorted(stats.items(), key=lambda x: -x[1]):
            if g == fast or t < stats[fast] * 1.15:
                continue
            a_g, a_f = act_sizes[g], act_sizes[fast]
            if a_g > 0 and a_f > 0 and max(a_g, a_f) > 1.5 * min(a_g, a_f):
                continue
            found = True
            extra = (t - stats[fast]) * len(subs[g]) / steps / 1e3
            emit(f"### `{short(pretty[name])}` grid {list(grid)} on {list(shape)} {dtype}\n")
            emit(f"- `{g}`: median **{t:.1f} us** over {len(subs[g])} launches")
            emit(f"- `{fast}`: median {stats[fast]:.1f} us over {len(subs[fast])} launches")
            emit(f"- excess: {t - stats[fast]:.1f} us per launch, **{extra:.2f} ms per step**")
            for label, grp in ((g, subs[g]), (fast, subs[fast])):
                prev = Counter()
                for r in grp:
                    i = index[id(r)]
                    for j in range(i - 1, max(-1, i - 4), -1):  # walk back to the last kernel touching caches
                        if rows[j]["caches"]:
                            prev[short(pretty[rows[j]["name"]], 80)] += 1
                            break
                top = prev.most_common(1)
                if top:
                    emit(f"- last kernel touching caches before `{label}`: `{top[0][0]}` "
                         f"({top[0][1]}/{len(grp)} launches)")
                if label == g:
                    after = f", after `{top[0][0]}`" if top else ""
                    findings.append((extra, f"`{g}` takes {t - stats[fast]:.1f} us longer per launch than `{fast}` "
                                            f"on the same kernel and shape{after} (Same kernel, same shape)"))
            emit("")
    if not found:
        emit("None above 15%.\n")

    # Repeated reads of the same weight within a step.
    emit("## Weights read more than once per step\n")
    reads = Counter()
    last = {}
    for r in rows:
        if r["weights"]:
            reads[r["weights"][0]["name"]] += 1
            last[r["weights"][0]["name"]] = r
    folded = defaultdict(lambda: [0, False, 0.0])  # group -> tensors, compute-bound, reads per tensor per step
    for n, c in reads.items():
        per, size = c / steps, last[n]["weights"][0]["size"]
        if per > 1.5 and size >= 1 << 20:
            f = folded[(group_name(n), size)]
            f[0] += 1
            f[1] = f[1] or compute_bound(last[n], ceiling, peaks, run)
            f[2] = max(f[2], per)
    if folded:
        emit("| weight | tensors | MB each | reads/step | extra GB/step |\n|---|---|---|---|---|")
        for (n, sz), (cnt, bound, per) in sorted(folded.items(), key=lambda kv: -kv[1][0] * kv[0][1] * (kv[1][2] - 1)):
            extra_bytes = cnt * (per - 1) * sz
            emit(f"| `{n}` | {cnt} | {sz / 1e6:.1f} | {per:.1f} | {extra_bytes / 1e9:.2f} |")
            # A compute-bound GEMM split into row slices rereads its weight under its compute time.
            if extra_bytes / ceiling / 1e6 >= 0.5 and not bound:
                findings.append((extra_bytes / ceiling / 1e6, f"`{n}` is read {per:.1f} times per step; the extra "
                                 f"{extra_bytes / 1e9:.2f} GB cost at least that long at the ceiling (Weights read more than once)"))
    else:
        emit("None.")
    emit("")
    gathered = Counter(n for r in rows for n in r["partial"])
    if gathered:
        emit("Partial reads (too short to stream the whole tensor, not counted above): "
             + ", ".join(f"`{n}` ×{c / steps:.1f}/step" for n, c in gathered.most_common(5)) + "\n")

    collectives(rows, steps, pretty, emit)
    sampling_info = sampling.inspect_capture(capture, rows, run, steps, pretty)
    findings.extend(sampling_info["findings"])
    sampling.format_section(sampling_info, pretty, emit)
    if sms:
        for alone_ms, name, grid, gbps in underfilled(rows, steps, sms, pretty, emit):
            # A launch streaming near the ceiling loses little to idle SMs; otherwise count their share.
            idle_ms = alone_ms * (1 - math.prod(grid) / sms)
            if idle_ms >= 0.5 and (gbps is None or gbps < 0.8 * ceiling):
                findings.append((idle_ms, f"`{short(pretty[name], 50)}` runs on {math.prod(grid)} blocks for {sms} SMs "
                                          f"for {alone_ms:.2f} ms per step; the idle SMs' share is {idle_ms:.2f} ms "
                                          "(Launches with fewer blocks than SMs)"))
    if peaks:
        compute(rows, steps, ceiling, peaks, run, emit)

    notes = [text for ms, text in findings if ms == 0]
    top = sorted((f for f in findings if f[0] > 0), key=lambda x: -x[0])[:5]
    summary = ["## Findings\n"]
    if top or notes:
        summary += [f"- **{ms:.2f} ms per step**: {text}" for ms, text in top]
        summary += [f"- {text}" for text in notes]
        if top:
            summary.append("\nEach is the time the item costs against its reference, an upper bound on what fixing it "
                           "saves; the section named in parentheses has the details.\n")
        else:
            summary.append("")
    else:
        summary.append("Nothing above 0.5 ms per step.\n")
    lines[findings_at:findings_at] = summary


    text = "\n".join(lines)
    if out:
        open(out, "w").write(text)
    print(text)


def alone(rows):
    """Set each row's "alone" to the microseconds it ran with no other kernel running: on a parallel
    graph branch a launch's duration overstates what it costs the step."""
    events = sorted([(r["start"], 1, i) for i, r in enumerate(rows)] + [(r["end"], -1, i) for i, r in enumerate(rows)])
    active, last = set(), None
    for r in rows:
        r["alone"] = 0.0
    for t, kind, i in events:
        if len(active) == 1 and last is not None:
            rows[next(iter(active))]["alone"] += (t - last) / 1e3
        if kind == 1:
            active.add(i)
        else:
            active.discard(i)
        last = t


def collectives(rows, steps, pretty, emit):
    """NCCL kernels by name: what the worker spent moving data to and from other GPUs. A collective is
    one block that spins until its peer's data is there, so its time is mostly another rank's: "alone"
    is the part during which this GPU did nothing else."""
    groups = defaultdict(list)
    for r in rows:
        if is_collective(r):
            groups[r["name"]].append(r)
    if not groups:
        return
    alone(rows)
    emit("## Collectives\n")
    emit("| kernel | launches/step | median us | ms/step | alone ms/step |")
    emit("|---|---|---|---|---|")
    for name, rs in sorted(groups.items(), key=lambda kv: -sum(r["alone"] for r in kv[1])):
        emit(f"| `{short(pretty[name], 60)}` | {len(rs) / steps:.1f} | {statistics.median(r['us'] for r in rs):.1f} | "
             f"{sum(r['us'] for r in rs) / steps / 1e3:.2f} | {sum(r['alone'] for r in rs) / steps / 1e3:.2f} |")
    emit("")


def underfilled(rows, steps, sms, pretty, emit):
    """Launches with fewer blocks than SMs: whatever their occupancy, some SMs sit idle. That costs a
    compute-bound kernel time; a bandwidth-bound one may still saturate memory with fewer SMs, so read
    it with the launch's bandwidth. "alone" is the time no other kernel ran next to it."""
    alone(rows)
    groups = defaultdict(list)
    for r in rows:
        if math.prod(r["grid"]) < sms and not is_collective(r):  # a collective is one block by design
            groups[(r["name"], r["grid"])].append(r)
    found = sorted(((sum(r["alone"] for r in rs) / steps / 1e3, k, rs) for k, rs in groups.items()), key=lambda x: -x[0])
    found = [f for f in found if f[0] >= 0.05]
    emit(f"## Launches with fewer blocks than SMs ({sms})\n")
    if not found:
        emit("None above 0.05 ms per step of time alone.\n")
        return []
    emit(f"{sum(f[0] for f in found):.2f} ms per step in launches that cannot use every SM and run alone.\n")
    emit("| kernel | grid | blocks | launches/step | median us | ms/step | alone ms/step | streams | GB/s |")
    emit("|---|---|---|---|---|---|---|---|---|")
    for _, (name, grid), rs in found[:15]:
        ms = sum(r["us"] for r in rs) / steps / 1e3
        w = Counter(group_name(r["weights"][0]["name"]) for r in rs if r["weights"])
        streams = f"`{w.most_common(1)[0][0]}`" if w else ""
        nbytes, us = sum(r["bytes"] for r in rs), sum(r["us"] for r in rs)
        gbps = f"{nbytes / us / 1e3:.0f}" if nbytes >= len(rs) << 20 else ""
        emit(f"| `{short(pretty[name], 60)}` | {list(grid)} | {math.prod(grid)} | {len(rs) / steps:.1f} | "
             f"{statistics.median(r['us'] for r in rs):.1f} | {ms:.2f} | {sum(r['alone'] for r in rs) / steps / 1e3:.2f} | "
             f"{streams} | {gbps} |")
    emit("")
    out = []
    for ms, (name, grid), rs in found:
        nbytes, us = sum(r["bytes"] for r in rs), sum(r["us"] for r in rs)
        out.append((ms, name, grid, nbytes / us / 1e3 if nbytes >= len(rs) << 20 else None))
    return out



def compute(rows, steps, ceiling, peaks, run, emit):
    """Weight-streaming launches against both ceilings: bytes at the bandwidth ceiling and FLOPs at the
    measured peak of their precision. The larger floor says what bounds the launch."""
    groups = defaultdict(list)
    for r in rows:
        if r["weight_bytes"] >= 1 << 20:
            cls, m, flops = gemm_flops(r, run)
            groups[(weight_key(r), cls, m)].append((r, flops))
    emit("## Compute\n")
    emit("M is the tokens of the forward pass (" + ", ".join(f"{k} {v:.0f} TFLOP/s" for k, v in peaks.items()) + ").\n")
    emit("| weight | precision | M | GFLOP | avg us | TFLOP/s | memory floor us | compute floor us | bound |")
    emit("|---|---|---|---|---|---|---|---|---|")
    floor_mem = floor_both = 0.0
    lines = []
    for ((name, _shape, _dtype), cls, m), items in groups.items():
        t = statistics.mean(r["us"] for r, _ in items)
        b = statistics.mean(r["bytes"] for r, _ in items)
        f = statistics.mean(fl for _, fl in items)
        mem_us = b / ceiling / 1e3
        comp_us = f / peaks[cls] / 1e6 if cls in peaks else None
        floor_mem += mem_us * len(items) / steps
        floor_both += max(mem_us, comp_us or 0) * len(items) / steps
        bound = f"no {cls} peak" if comp_us is None else "compute" if comp_us > mem_us else "memory"
        lines.append((t * len(items), f"| `{name}` | {cls} | {m} | {f / 1e9:.2f} | {t:.1f} | {f / t / 1e6:.1f} | "
                                     f"{mem_us:.1f} | {'' if comp_us is None else f'{comp_us:.1f}'} | {bound} |"))
    for _, line in sorted(lines, key=lambda x: -x[0]):
        emit(line)
    emit(f"\nFloor of the weight-streaming launches: {floor_mem / 1e3:.2f} ms per step from bandwidth alone, "
         f"{floor_both / 1e3:.2f} ms with compute.\n")


def parse_peaks(text):
    return {k: float(v) for k, v in (kv.split("=") for kv in text.split(","))} if text else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("capture")
    ap.add_argument("--ceiling-gbps", type=float, required=True, help="measured DRAM read bandwidth")
    ap.add_argument("--steps", type=int, default=None, help="steps in range (default: run.json)")
    ap.add_argument("--peak-tflops", default=None, help="measured peaks per precision, e.g. fp8=200,bf16=100,fp4=400")
    ap.add_argument("--sms", type=int, default=None, help="SM count (default: run.json)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    report(a.capture, a.ceiling_gbps, a.steps, a.out, parse_peaks(a.peak_tflops), a.sms)


if __name__ == "__main__":
    main()

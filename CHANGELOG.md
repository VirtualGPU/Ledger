# Changelog

## Unreleased

- Sampling-path and `temperature=0` diagnostics (`ledger/sampling.py`): `ledger analyze` adds a
  `## Sampling` section and flags silent `temp=0` fallback (configured `temperature > 0` with only
  greedy sampling kernels), logits-sized `DtoH` host-fallback sampling after `lm_head`, and greedy
  `temperature=0` decode runs; `ledger diff` warns on greedy vs. stochastic or temperature
  mismatches between runs; `ledger sibyl-audit` audits Sibyl `profile.json` `sampling_policy` for
  zero default/thinking temperatures (`--profile`, `--fail-on-sampling`); `ledger profile`,
  `examples/vllm_decode.py`, and `ledger ascend-import` accept and record `--temperature` /
  `--top-p` in `run.json`.
- Multi-GPU `vllm serve` captures (tensor and pipeline parallelism): `ledger report` writes one report
  per GPU worker under `pid-<pid>/`, and the analysis refuses to merge the records of several
  processes into one set of books. Step markers of pipeline ticks without a forward pass are folded
  into the step before them, NCCL collectives get their own `## Collectives` section and a
  `waiting in collectives` row instead of counting as underfilled launches, and the plugin warns when
  a worker was forked and will record nothing (`VLLM_WORKER_MULTIPROC_METHOD=spawn`).
- `ledger build` finds CUPTI in pip-installed NVIDIA wheels and links `libcupti.so.<N>` and
  `libcuda.so.1` by file name, so it works inside the official vLLM images.
- Fixed: the vLLM memory-map export failed on models with `ReplicatedLinear` layers (no
  per-partition widths); the per-step idle time went negative when a kernel outlasted the last one to
  start.
- `ledger ceilings --from-profile <VirtualGPU profile JSON> [--device <name>]` caches the bandwidth
  and bf16 compute ceilings from a VirtualGPU GPU profile, so captures can be analyzed without the
  GPU (and Ascend captures without hand-entered ceilings).

## 0.1.0

Initial release of Ledger: per-launch accounting for LLM inference on GPUs.

### Capture and profiling
- CUPTI `LD_PRELOAD` capture library (`capture/libledger.so`) recording per-launch parameters,
  CUDA graph kernel nodes, kernel timings, and linear memory copies without modifying the engine.
- `ledger build` to compile and cache the capture library (and `--access` for the Compute Sanitizer
  access tracer) against the local CUDA toolkit.
- `ledger ceilings` to measure and cache GPU DRAM read bandwidth (`bench/bwtest.cu`) and GEMM
  TFLOP/s (`bench/flops.py`), refusing to measure while other processes use the GPU.
- `ledger profile` to capture a vLLM run and write both `<out>/report.md` and `<out>/trace.json`.
- vLLM `vllm.general_plugins` entry point (`ledger.vllm_plugin`) for profiling live `vllm serve`
  instances.
- SGLang `sglang.srt.plugins` entry point (`ledger.sglang_plugin`) for profiling `sglang serve`.

### Analysis and visualization
- `ledger analyze`: top `## Findings` summary, step bandwidth floor, per-weight efficiency,
  same-kernel/same-shape splits with preceding cache-touching kernel attribution, repeated weight
  reads, underfilled SM launches, and compute-vs-memory floors (`--peak-tflops`). Linear-layer
  activations are counted with the weights.
- `ledger steps`: step-to-step cycle breakdown (GPU busy, intra-step idle, host idle), speculative
  decoding yield, KV-cache attention bandwidth, and SM clock/temperature tracking.
- `ledger diff`: launch-group comparison past run-to-run clock/power-cap drift, template-variant
  pairing, and generated token equality checks; `--fail-above` makes it a CI regression gate.
- `ledger report`: re-generate the combined `analyze` + `steps` report from an existing capture.
- `ledger perfetto`: Chrome Trace Event JSON export (`Steps`, per-CUDA `Stream` with automatic
  concurrency lanes, and `Memcpy` tracks) for Perfetto UI.
- `ledger transfers`: H2D/D2H/D2D memory copy accounting by region, direction, exposed time, and
  pageable host memory.

### Byte-level access tracing and dataflow
- Compute Sanitizer access tracer (`access/libledger_access.so`) with per-node CUDA graph
  execution and TMA tensor-map decoding.
- `ledger dataflow`, `ledger dead-across`, `ledger traffic`, `ledger sass`, `ledger perturb-plan`,
  `ledger perturb-report`, and `ledger sibyl-regions`.

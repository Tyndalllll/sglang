# Expert Weight Offloading for SGLang MoE Layers — UVM Design & Profile Analysis

## Context

SGLang's current MoE expert offloading option (KTransformers) computes offloaded experts on CPU
via AMX/AVX kernels. This plan implements an alternative: **expert weights are stored in CUDA
Unified Memory (managed memory), resident experts are kept on GPU, offloaded experts live on CPU
and are accessible to the GPU via PCIe read-through or on-demand page migration. All compute
stays on GPU.**

**Mutually exclusive with KTransformers** — user picks one strategy.

---

## Core Design: CUDA Unified Memory (UVM)

### Why UVM, not pinned-memory + assembly buffer

An earlier design (v1) used:
- Pinned CPU memory for offloaded expert weights
- Per-layer GPU assembly buffers (resident + LRU cache slots)
- Explicit H2D copies on cache miss
- ID remapping tables
- Dual static/dynamic execution paths for CUDA graph compatibility

**All of that complexity is eliminated by `cudaMallocManaged`.**

### How UVM works for expert offloading

```
cudaMallocManaged → single allocation, accessible from both CPU and GPU
                    at the SAME virtual address from both sides

cudaMemAdvise(resident_experts, PREFER_GPU)          → pages stay on GPU VRAM
cudaMemAdvise(offloaded_experts, PREFER_CPU)          → pages live on CPU DRAM
cudaMemAdvise(all_experts, ACCESSED_BY_GPU)           → GPU can read-through via PCIe
                                                         without triggering a page fault
```

When the MoE kernel reads `w13_weight[any_expert_id]`:
- **Resident expert** (pages on GPU): VRAM bandwidth, zero overhead
- **Offloaded expert** (pages on CPU, ACCESSED_BY_GPU set): PCIe read-through, ~64 GB/s
  No page fault interrupt, no page migration, always correct

### Why CUDA graph capture is unaffected

During `torch.cuda.graph` capture, GPU kernels are **recorded, not executed**. No memory is
accessed during capture. Page placement is irrelevant. The capture records the kernel launch
with the managed memory pointer; replay executes it, and UVM handles any reads transparently.

**Consequence: you do NOT need all expert weights on GPU during capture.** Only warmup passes
(which precede capture and are not part of the graph) actually execute kernels, and they only
access the small subset of experts selected by the warmup batch.

### UVM page management during warmup

- Warmup batch selects ~top-k × num_layers experts (small fraction of total)
- Only those expert pages page-fault to GPU during warmup
- GPU memory is NOT required to hold all experts simultaneously at any point
- UVM driver automatically evicts cold pages when GPU memory fills up

### Memory layout

```
layer.w13_weight  →  managed Tensor[num_local_experts, N, K]
                      ├── [resident_ids]    → PREFER_GPU + ACCESSED_BY_GPU (VRAM)
                      └── [offloaded_ids]   → PREFER_CPU + ACCESSED_BY_GPU (CPU DRAM, PCIe access)

layer.w2_weight   →  same layout
(and any scale tensors for quantized models)
```

`layer.num_local_experts` and `topk_ids` are **unchanged** — the kernel indexes the full tensor
directly. No ID remapping. No assembly buffer. No LRU cache.

---

## CLI Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--expert-offload-num-resident` | int | -1 | Number of experts to keep on GPU (PREFER_GPU). -1 = disabled |
| `--expert-offload-prefetch` | str | "none" | Speculative prefetch strategy: `none`, `speculative`, `frequency` |
| `--expert-offload-resident-selection` | str | "first_n" | How to pick resident experts: `first_n`, `manual` |
| `--expert-offload-resident-ids` | str | None | Comma-separated expert IDs (for `manual` selection) |

`--expert-offload-cache-slots` is removed — UVM manages the GPU working set automatically.

---

## Implementation

### New files

#### `expert_offload/uvm_ops.cu` — CUDA C extension

Provides three operations not available in PyTorch's Python API:

```
uvm_copy_from_tensor(src)           → allocate managed memory, copy src GPU tensor into it
uvm_advise(tensor, advice, device)  → cudaMemAdvise on a tensor (or slice)
uvm_prefetch_async(tensor, device, stream_ptr) → cudaMemPrefetchAsync
```

Built JIT via `torch.utils.cpp_extension.load` on first use.

#### `expert_offload/uvm.py` — Python wrapper

Loads the CUDA extension, exposes Python-level constants and functions:
- `ADVISE_PREFER_GPU`, `ADVISE_PREFER_CPU`, `ADVISE_ACCESSED_BY`
- `CUDA_CPU_DEVICE = -1`
- `uvm_copy_from_tensor()`, `uvm_advise()`, `uvm_prefetch_async()`

#### `expert_offload/manager.py` — UVM manager (simplified)

```
initialize_from_weights(layer):
  For each expert-indexed param (shape[0] == num_local_experts):
    1. Allocate managed tensor (same shape/dtype as original)
    2. Copy original GPU tensor → managed tensor
    3. cudaMemAdvise(resident slice, PREFER_GPU + ACCESSED_BY_GPU)
    4. cudaMemAdvise(offloaded slice, PREFER_CPU + ACCESSED_BY_GPU)
    5. cudaMemPrefetchAsync(resident slice → GPU)   ← keep resident on GPU
    6. cudaMemPrefetchAsync(offloaded slice → CPU)  ← move offloaded to CPU
    7. Free original GPU tensor
    8. Set layer.param = managed tensor (full, not sliced)
  layer.num_local_experts stays unchanged (no shrink)

prefetch_experts(expert_ids, stream):
  Optional: cudaMemPrefetchAsync(managed[eid] → GPU) for predicted experts
  Called from prefill forward pass to warm up GPU for first decode step
```

### Modified files

#### `expert_offload/wrapper.py` — drastically simplified

```python
class ExpertOffloadWrapperMethod(FusedMoEMethodBase):
    def create_weights(self, layer, ...):
        gpu_method.create_weights(...)         # delegate unchanged

    def process_weights_after_loading(self, layer):
        gpu_method.process_weights_after_loading(layer)  # FP8 scale folding etc.
        manager.initialize_from_weights(layer)           # UVM setup

    def create_moe_runner(self, layer, moe_runner_config):
        gpu_method.create_moe_runner(layer, moe_runner_config)  # unchanged
        # num_local_experts NOT overridden — full tensor always in use

    def apply(self, layer, dispatch_output):
        # UVM handles everything transparently.
        # No static/dynamic split. No ID remapping. No temp param swap.
        return gpu_method.apply(layer, dispatch_output)
```

**The dual static/dynamic path is eliminated entirely.**

#### `expert_offload/config.py`

- Remove `num_cache_slots`, `max_active_experts`
- Remove `num_offloaded_experts` (trivially computable)
- Keep: `num_resident_experts`, `prefetch_strategy`, `resident_selection`, `resident_expert_ids`

#### `expert_offload/__init__.py` — update exports

#### `server_args.py`

- Remove `expert_offload_cache_slots` field and argparse entry
- Keep remaining 4 fields

### Removed files

- `expert_offload/weight_cache.py` — LRU bookkeeping no longer needed

---

## Execution Flow

### Initialization (`process_weights_after_loading`)

```
For each expert param:
  GPU tensor [N, D1, D2]
      │ uvm_copy_from_tensor
      ▼
  Managed tensor [N, D1, D2]  ← same virtual address from CPU and GPU
      │
      ├─ slice [resident_ids]:   PREFER_GPU + ACCESSED_BY_GPU
      │                          cudaMemPrefetchAsync → GPU
      │
      └─ slice [offloaded_ids]:  PREFER_CPU + ACCESSED_BY_GPU
                                 cudaMemPrefetchAsync → CPU

  layer.param = managed tensor  (full [N, D1, D2])
  layer.num_local_experts unchanged
```

### Prefill (eager, no CUDA graph)

```
FusedMoE.forward_impl()
    │
    ▼
ExpertOffloadWrapperMethod.apply()
    │
    ▼
gpu_method.apply(layer, dispatch_output)
    │
    ▼
MoE kernel reads w13_weight[topk_ids]:
  resident experts  → VRAM (fast)
  offloaded experts → PCIe read-through via ACCESSED_BY_GPU (correct, ~64 GB/s)
```

### Decode (CUDA graph capture + replay)

**Capture:**
```
Warmup runs: kernel executes, accesses ~150 expert instances (page faults + PCIe reads)
Capture:     kernel recorded as graph node, no execution, no memory access
             managed memory pointer captured in graph node — stable forever
```

**Replay:**
```
[Optional] cudaMemPrefetchAsync(predicted experts → GPU)  on prefetch_stream
           (speculative optimization, not required for correctness)

graph.replay()
    │
    ▼
MoE kernel reads w13_weight[topk_ids]:
  prefetched experts  → VRAM (fast, ~900 GB/s)
  non-prefetched but resident → VRAM (fast)
  offloaded, not prefetched  → PCIe read-through via ACCESSED_BY_GPU (~64 GB/s, correct)
```

**No static/dynamic split. No masked experts. Full correctness always.**

---

## Memory Budget (GLM-5-FP8 on H20 96GB, TP=8)

Per-expert weight size per GPU (TP=8): ~5 MB

| Component | Formula | R=128/256 |
|-----------|---------|-----------|
| Non-expert (attn, embed, etc.) | fixed | ~5 GB |
| Resident experts (GPU VRAM) | 128 x 5MB x 75 layers | ~48 GB |
| Offloaded experts (CPU DRAM) | 128 x 5MB x 75 layers | ~48 GB (CPU) |
| **Total GPU** | | **~53 GB** |
| **Free for KV cache** | | **~43 GB** |

UVM working set: UVM driver keeps recently accessed offloaded expert pages on GPU
(evicts when memory full). This working set is automatic — no configuration needed.

---

## CUDA Graph Compatibility

| Phase | Graph Mode | Expert Access | Quality |
|-------|-----------|---------------|---------|
| Prefill | Eager | PCIe read-through for offloaded | Full |
| Decode | CUDA graph | VRAM for resident/prefetched, PCIe for rest | **Full** |

**Full quality in all phases. No masked experts. No degraded decode.**

---

## Issues from v1 Design — All Eliminated

| v1 Issue | v1 Fix | UVM Status |
|----------|--------|------------|
| OOM during init (dual tensors) | process one param at a time | Eliminated: UVM tensors replace GPU tensors |
| CUDA graph capture failure | dual static/dynamic paths | Eliminated: UVM transparent to graph capture |
| Piecewise CUDA graph auto-enable | reverted | Not needed |
| num_local_experts mismatch | shrink + temp override | Eliminated: num_local_experts unchanged |
| Stale cache hits (IndexError) | rebuild from live state | Eliminated: no LRU cache |
| Decode quality loss | segmented decode (Phase 2) | **Eliminated: PCIe read-through = full quality** |
| moe_modules always empty | walk model.modules() | Not needed |

---

## Profile Analysis: GLM-5-FP8 with Expert Offload

Profiled with one user request on GLM-5-FP8, TP=8, FA3, 200/256 experts resident,
EAGLE speculative decoding (topk=1, draft_tokens=4, steps=3). Traces from TP-0 and TP-1.

### Request Timeline

| Phase | Time |
|-------|------|
| Prefill | 973ms |
| Decode (100 iterations) | 7,318ms |
| **Total** | **8,291ms** |

### Decode Iteration Breakdown (mean 73.2ms/iter)

| Component | Time | % |
|-----------|------|---|
| CUDA synchronize (wait for GPU) | 63.7ms | 87% |
| Forward launch (CPU -> GPU) | 8.5ms | 12% |
| Scheduling + result processing | 1.0ms | 1% |

The GPU is the bottleneck — the CPU spends 87% of its time blocked in
`torch.cuda.Event.synchronize()` waiting for GPU kernels to finish.

### GPU Kernel Breakdown (per decode iteration)

Each decode iteration runs 3 speculative steps x ~50 MoE layers on 2 parallel CUDA streams
(stream 100 and stream 867):

| Kernel | Time/iter | % | Notes |
|--------|-----------|---|-------|
| `fused_moe_kernel` | 30.9ms | 41.5% | MoE expert computation |
| `cross_device_reduce` | 29.6ms | 39.7% | TP-8 all-reduce (NVLink/PCIe) |
| GEMM (deep_gemm + nvjet) | 3.8ms | 5.1% | Dense linear layers |
| Flash Attention | 1.2ms | 1.6% | MLA attention |
| Other (topk, quant, norm) | 9.0ms | 12.1% | |

### Stream Parallelism

Two GPU streams alternate MoE layers in a ping-pong pattern:

```
S100: [moe moe allreduce].......[moe moe allreduce].......
S867: .......[moe moe allreduce].......[moe moe allreduce]
```

Each stream has ~50% utilization (S100: 37.3ms compute / 73.8ms wall, S867: 34.7ms / 73.2ms).
The streams serialize on `cross_device_reduce` because TP all-reduce requires coordination
across all 8 GPUs.

### `fused_moe_kernel` Duration Distribution (decode)

```
p50: 180us, p75: 239us, p90: 300us, p95: 382us, p99: 933us, max: 10.5ms
```

| Range (us) | Count | % |
|------------|-------|---|
| 0 - 100 | 2,359 | 15.7% |
| 100 - 200 | 7,178 | 47.9% |
| 200 - 300 | 3,952 | 26.3% |
| 300+ (slow, likely UVM) | 1,509 | 10.1% |

### `cross_device_reduce` Duration Distribution

Bimodal: 52% at <10us (attention all-reduce, small tensor), 48% at 100-1000us (MoE all-reduce,
large tensor).

### TP-1 Comparison

Nearly identical timings (mean sync: 61.6ms vs TP-0: 63.7ms), confirming balanced load
across tensor parallel ranks.

---

## Expert Offload Impact Analysis

### 1. CPU Hot Path Overhead: NONE

During decode (100 iterations), `wrapper.apply()` is **never called**. CUDA graph replay
bypasses all Python code including the wrapper. The 75 `expert_offload/wrapper.py:apply()`
calls all occur during prefill eager execution. Even there, the wrapper is a trivial
delegation (`return self.gpu_method.apply(layer, dispatch_output)` — line 149).

### 2. Speculative Prefetch: NOT ACTIVE

Despite `--expert-offload-prefetch speculative` being set, `prefetch_experts_on_layer()` is
**never called** during decode. CUDA graph replay skips the Python forward path where prefetch
would be triggered. The prefetch feature is dead code during decode.

### 3. GPU-Side UVM Overhead (the real impact)

10.1% of decode `fused_moe_kernel` calls (1,509/15,000) show elevated latency, likely from
PCIe read-through to offloaded expert weights in CPU DRAM.

| Metric | Value |
|--------|-------|
| Fast calls (<=300us) | 13,491 (89.9%), avg 163.5us |
| Slow calls (>300us) | 1,509 (10.1%), avg 586.3us |
| UVM excess time | ~638ms |
| Total decode fused_moe time | 3,091ms |
| **UVM as % of fused_moe** | **20.6%** |
| **UVM as % of decode wall time** | **8.7%** |
| Per-iteration UVM overhead | ~6.4ms |
| Estimated decode time if all resident | ~6,680ms |

Per-stream breakdown:
- Stream 100: 776 slow calls, 377.8ms excess (~3.78ms/iter)
- Stream 867: 733 slow calls, 260.1ms excess (~2.60ms/iter)

### 4. Prefill UVM Impact

4.0% of prefill `fused_moe_kernel` calls exceed 1ms (up to 16ms). Total slow-call overhead:
~280ms during the 973ms prefill. Prefill touches more diverse experts, causing more offloaded
expert hits.

### 5. Does Not Contribute to the Top Bottleneck

`cross_device_reduce` (39.7% of GPU time) is TP all-reduce on MoE **output tensors** (regular
GPU memory), not on expert weights. Expert offload has **zero impact** on allreduce. The
allreduce bottleneck is purely a function of TP=8 and the tensor sizes involved.

### Summary

| Impact | Magnitude |
|--------|-----------|
| CPU overhead during decode | 0ms (CUDA graph bypasses wrapper) |
| GPU UVM read-through overhead | ~638ms / 7,318ms decode = **8.7%** |
| Speculative prefetch benefit | 0 (not invoked during CUDA graph replay) |
| Impact on allreduce bottleneck | None |

Expert offload contributes **~8.7% overhead** to decode latency, entirely from GPU-side UVM
PCIe read-through. The top bottleneck (`fused_moe` + allreduce = 81.2% of GPU time) is
dominated by the model architecture, not by expert offload.

The speculative prefetch feature is inactive during decode and provides no benefit. If it were
working (e.g., invoked before CUDA graph replay), it could potentially reduce the 8.7% UVM
overhead.

---

## Verification Plan

1. **UVM init test**: Confirm managed tensors are allocated, resident pages on GPU, offloaded pages on CPU (`cudaMemRangeGetAttribute`)
2. **Forward correctness**: Expert offload output == no-offload baseline (within FP tolerance)
3. **CUDA graph test**: Capture succeeds, replay produces correct output, no segfaults
4. **Quality test**: Decode output identical to eager decode (no masked experts)
5. **Memory test**: GPU memory usage ~ resident_experts x expert_size x num_layers + non-expert
6. **Prefetch test** (optional): Enable speculative prefetch, verify throughput improvement vs no prefetch

--

## Test command line
```
python3 -m sglang.launch_server --model-path /models/GLM-5-FP8 \
  --host 0.0.0.0 --port 9090 \
  --page-size 256 \
  --mem-fraction-static 0.85 --tensor-parallel-size 8 \
  --hicache-io-backend kernel \
  --hicache-mem-layout page_first \
  --chunked-prefill-size 16384 \
  --attention-backend flashinfer \
  --reasoning-parser glm45 \
  --decode-log-interval 2 \
  --speculative-algorithm EAGLE \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 4 \
  --speculative-num-steps 3 \
  --tool-call-parser glm47 \
  --expert-offload-num-resident 200 \
  --expert-offload-prefetch speculative \
  --expert-offload-resident-selection frequency \
  --enable-flashinfer-allreduce-fusion
```

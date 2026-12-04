# SenseNova-Loop-9B

The initial adapter targets text generation with the official BF16 checkpoint
on one NVIDIA GPU. Each token runs four Prelude layers, two passes through the
24-layer Core, and four Coda layers. Sampling happens after Coda. Each Core
pass shares the physical layer weights and owns its own full-attention KV,
Gated DeltaNet convolution history, and recurrent SSM state. The two mHC
residual streams are reduced at the end of each Core pass.
[Checkpoint and model card](https://huggingface.co/sensenova/SenseNova-Loop-9B)

| Configuration | Initial scope |
| --- | --- |
| Software | vLLM `0.35.0rc0` and its compatible CUDA build |
| Checkpoint | `sensenova/SenseNova-Loop-9B` at `ca05fa026b14e19a897afaa0c38d07809e84aabb` |
| Device | One RTX 5090 32 GB, driver 610.43.02, PyTorch 2.14.0+cu132 |
| Cache | BF16 attention KV, FP32 GDN SSM state, LBNHC layout, 12 GiB budget and 177,493 reported cache tokens |
| Execution | Eager, synchronous, hybrid KV cache, chunked prefill enabled |
| GPU operators | Triton full attention, FlashInfer GDN prefill and the SenseNova Triton mHC kernels |
| Outside this adapter | Image/video inputs, request-level depth, early exit, CUDA Graphs, prefix caching, speculation, quantized weights, offload, and multi-GPU |

CPU coverage checks config loading and architecture registration, the expanded
layer layout, shared parameter loading, mHC routing, and staged activations with
reordered request rows. [CPU tests](../../tests/plugin/test_sensenova.py)

## Quick Start

Activate the environment with vLLM `0.35.0rc0` and the RLT plugin. Point `MODEL`
to the completed local download containing the tokenizer and all weight shards.
Run these commands from the `vllm-rlt` checkout.

```bash
export CUDA_VISIBLE_DEVICES=0
MODEL=/path/to/SenseNova-Loop-9B
common=(
  "$MODEL" --host 127.0.0.1 --port 8000 --served-model-name sensenova
  --dtype bfloat16 --generation-config vllm --seed 0
  --enforce-eager --no-async-scheduling --enable-chunked-prefill
  --no-enable-prefix-caching --attention-backend TRITON_ATTN
  --max-model-len 8192 --max-num-batched-tokens 512 --max-num-seqs 32
  --kv-cache-memory-bytes 12884901888
)
vllm-rlt serve "${common[@]}" --rlt-trace-steps
```

The adapter supplies its own HF config class. Send text through
`/v1/completions` or `/v1/chat/completions`.

```bash
curl -fsS http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"sensenova","prompt":"The capital of France is","temperature":0,"max_tokens":16}'
```

## Correctness Comparison

First run the stock vLLM scheduler and worker with the same adapter. The
adapter performs one complete forward in that engine. Save the result, stop the
server, and start `vllm-rlt serve` with identical settings.

```bash
VLLM_PLUGINS=rlt vllm serve "${common[@]}"
# Run from another terminal with MODEL set to the same local checkpoint.
python benchmarks/compare-sensenova.py http://127.0.0.1:8000 "$MODEL" artifacts/native-chunked.json

# After restarting with vllm-rlt serve, capture the same prompts.
python benchmarks/compare-sensenova.py http://127.0.0.1:8000 "$MODEL" artifacts/rlt-chunked.json \
  --reference artifacts/native-chunked.json
```

The comparison stores exact prompt and generated token IDs plus sampled-token
logprobs for serial requests, a four-prompt batch in one HTTP request, and
independent concurrent requests. The long prompt crosses the
512-token prefill boundary. Rerun both engines with a 4,096-token batch budget
to compare whole and chunked prefill at the same depth. For cache lifecycle
qualification, also exercise abort/re-admission and forced KV preemption,
then compare the replayed tokens with an uninterrupted request. Inspect the
RLT trace for Prelude, Core depth 0, Core depth 1 and Coda for each span.

On the RTX 5090, the stock-worker comparison produced identical token IDs and
sampled-token logprobs for four prompts across all three modes at the
512-token batch limit. Independent HTTP arrivals can change active batch
shapes and shift a near-tied greedy token. The comparison reports that case
and uses the single HTTP batch for the controlled comparison. The controlled
run matched all 192 generated token
IDs from the official BF16 Transformers 5.18.0 CPU reference, with a maximum
absolute sampled-token logprob difference of 0.130. The reference ran with
PyTorch attention and GDN kernels. [Official Transformers implementation](https://huggingface.co/sensenova/SenseNova-Loop-9B/blob/main/modeling_sensenova_loop.py)

With the 4,096-token budget, the 1,604-token prompt ran as a single prefill.
All four serial RLT completions stayed token-identical to the 512-token
budget and matched the 4,096-token stock-worker logprobs exactly. RLT also
preserved the four batched and concurrent token sequences across the two
budgets. In the 4,096-token stock-worker batch, the Chinese prompt diverged
at generated token 10. Cross-engine batched parity at that budget remains open.

Disconnecting a streaming client after the first token allowed a request with
the same external ID to run again with the original output. Resetting the KV
cache with a second request still running forced it to replay from position 0.
The trace showed the first sampled token included in the replay and the final
16-token sequence matched the uninterrupted request. This exercises forced
cache replay through the development endpoint.

## Benchmark Reproduction

Run the fixed full-depth arms on the same GPU and checkpoint with the same
software, request limits, warmed kernels, operators, graph settings, and KV
capacity. Disable `--rlt-trace-steps` for measurement. Set the same
`--kv-cache-memory-bytes` after checking what can fit both engines. Record the
effective full-attention and GDN backends, cache dtypes and usable capacity,
driver and CUDA versions, and all server flags. The SenseNova Triton mHC
kernels come from vLLM PR #64832 at `202d66c68932`. The two benchmark arms
use the same adapter on the pinned vLLM stack. The native arm uses vLLM's
standard scheduler and worker and performs the entire forward in one step.
[Native PR](https://github.com/vllm-project/vllm/pull/64832)

```bash
workloads=artifacts/sensenova-workloads.json
results=artifacts/sensenova-bench
python benchmarks/sensenova-serving.py "$MODEL" "$workloads" freeze \
  --sharegpt /path/to/ShareGPT_V3_unfiltered_cleaned_split.json
python benchmarks/sensenova-serving.py "$MODEL" "$workloads" run \
  native http://127.0.0.1:8000 "$results"
# Restart the server with RLT and the same effective runtime settings.
python benchmarks/sensenova-serving.py "$MODEL" "$workloads" run \
  rlt-full http://127.0.0.1:8000 "$results"
python benchmarks/sensenova-serving.py "$MODEL" "$workloads" summarize "$results"
```

The script freezes exact synthetic token lengths and 256 distinct ShareGPT
prompts. Its replay uses one full-length warmup and three measured runs per arm
on each of the 14 workloads. The two ShareGPT request counts use prefixes of the
same ordered tokenized list. The source SHA-256 is checked before tokenization
and the frozen workload SHA-256 is written into every result. The frozen file
used on the RTX 5090 had SHA-256
`96e78905446197d335fdb6a53ceca17bd2e9266731db28c9d3452dba9593f07c`.
[ShareGPT source](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/blob/main/ShareGPT_V3_unfiltered_cleaned_split.json)

### RTX 5090 results

Each row reports medians across three runs per arm. Throughput ratios use
RLT / native. Latency ratios use native / RLT. Qualification requires each of
the five ratios to reach 95% in every workload.

| Case | Native tok/s | RLT tok/s | Throughput | TTFT P50 / P95 | TPOT P50 / P95 | Gate |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| W1-C1-N8 | 16.50 | 16.10 | 97.6% | 96.8% / 96.3% | 97.5% / 97.7% | Pass |
| W2-C32-N64 | 466.41 | 445.04 | 95.4% | 75.1% / 99.8% | 96.3% / 94.9% | Fail |
| W3-C4-N8 | 49.95 | 48.64 | 97.4% | 80.2% / 96.2% | 99.7% / 96.7% | Fail |
| W3-C16-N32 | 124.55 | 115.23 | 92.5% | 33.7% / 96.1% | 96.7% / 86.3% | Fail |
| W4-C32-N64 | 142.76 | 143.53 | 100.5% | 256.6% / 99.3% | 61.2% / 60.3% | Fail |

Before reusing attention metadata across identical prepared batches, W1
reached 15.64 tok/s with 63.70 ms median TPOT. Reuse moved this to 16.10 tok/s
and approximately 62 ms, with the same Triton mHC and GDN paths. W4 reaches
parity in throughput while TTFT and TPOT move in opposite directions. Full
fixed-depth performance qualification remains open. Nine workload variants
still require paired measurements. Request-level variable depth is N/A for
this checkpoint.

Two separate PyTorch profiler captures recorded three rounds of four forwards
on the short probe. The ops-only and full traces each contained 8,907 CUDA
kernel events. In the ops-only capture, matrix multiplications accounted for
51.1 ms of 63.5 ms of summed self CUDA time. The fused mHC Sinkhorn kernel
accounted for 1.14 ms. Treat time in this profiled probe as diagnostic data.

[RFC acceptance criteria](https://github.com/InferMatrixLab/vllm-rlt/issues/236#4-performance-acceptance-criteria)

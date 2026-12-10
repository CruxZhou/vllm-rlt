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
| Cache | Hybrid KV cache with BF16 attention KV and FP32 GDN SSM state |
| Execution | Chunked prefill, sync or async scheduling, optional FULL decode CUDA Graphs |
| GPU operators | Triton full attention, FlashInfer GDN prefill and the SenseNova Triton mHC kernels |
| Outside this adapter | Image/video inputs, request-level depth, early exit, prefix caching, speculation, quantized weights, offload, and multi-GPU |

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

For an independent check of model math and weight loading, compare against the
official Transformers implementation at fixed full depth. Keep the tokenized
inputs and sampling settings identical. Report greedy token differences and
logprob differences with the reference runtime and precision.
[Official Transformers implementation](https://huggingface.co/sensenova/SenseNova-Loop-9B/blob/main/modeling_sensenova_loop.py)

## Asynchronous Scheduling and CUDA Graphs

Use the Quick Start options and append the following overrides.

```bash
graph=(
  --no-enforce-eager --async-scheduling --kv-cache-memory-bytes 11811160064
  --long-prefill-token-threshold 256
  -cc.mode=NONE -cc.cudagraph_mode=FULL_DECODE_ONLY
  -cc.decode_cudagraph_capture_request_sizes='[1,2,4,8,16,32]'
)
vllm-rlt serve "${common[@]}" "${graph[@]}"
```

The RLT worker captures one graph per configured decode batch size for
Prelude, each Core visit, and Coda. Prefill and decode shapes without a capture
use eager execution. Each stage retains its intermediate activations until
the next stage consumes them. Graph replay reuses the Triton attention builder's
persistent softmax scratch, which the attention kernel writes and consumes on
the model stream.

For a comparison under this configuration, apply the same overrides to
`VLLM_PLUGINS=rlt vllm serve`. Use the stock worker as the engine baseline
and record effective operators, cache capacity and the capture inventory.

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

Start with the short concurrent, long-prefill and high-concurrency long-prefill
cases by adding
`--workload W2-C32-N64,W3-C4-N8,W3-C16-N32,W4-C32-N64` to both run commands.
The summary reports output throughput as RLT/native and latency as native/RLT.
A workload passes when all five ratios reach 95%. Full fixed-depth performance
qualification requires all 14 workloads. Request-level variable depth is N/A
for this checkpoint.

[RFC acceptance criteria](https://github.com/InferMatrixLab/vllm-rlt/issues/236#4-performance-acceptance-criteria)

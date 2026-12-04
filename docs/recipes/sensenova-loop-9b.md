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
| Device target | One RTX 5090, BF16 weights and attention KV, FP32 GDN SSM state |
| Execution | Eager, synchronous, hybrid KV cache, chunked prefill enabled |
| Qualification pending | Real checkpoint load, GPU token and logprob parity, concurrency and cache lifecycle, W1–W7 |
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
logprobs for serial and concurrent requests. The long prompt crosses the
512-token prefill boundary. Rerun both engines with a 4,096-token batch budget
to compare whole and chunked prefill at the same depth. For cache lifecycle
qualification, also exercise abort/re-admission and forced KV preemption,
then compare the replayed tokens with an uninterrupted request. Inspect the
RLT trace for Prelude, Core depth 0, Core depth 1 and Coda for each span.

Cross-check the architecture against the [official Transformers reference](https://huggingface.co/sensenova/SenseNova-Loop-9B/blob/main/modeling_sensenova_loop.py)
or [native vLLM implementation](https://github.com/vllm-project/vllm/pull/64832)
at full depth. The stock-worker comparison above isolates the engine path
with identical model code. Independent reference outputs are still needed
to qualify the model math and weight loading.

## Benchmark Reproduction

Run the fixed full-depth arms on the same GPU and checkpoint with the same
software, request limits, warmed kernels, operators, graph settings, and KV
capacity. Disable `--rlt-trace-steps` for measurement. Set the same
`--kv-cache-memory-bytes` after checking what can fit both engines. Record the
effective full-attention and GDN backends, cache dtypes and usable capacity,
driver and CUDA versions, and all server flags. The adapter currently uses
PyTorch operations for mHC. The native PR uses dedicated Triton mHC kernels.
Align those paths before using that PR as the performance baseline.

```bash
# Set this to the same frozen corpus for W6 and W7 in both arms.
export RLT_SHAREGPT_PATH=/path/to/sharegpt.json
bash benchmarks/run-sensenova-serving.sh native http://127.0.0.1:8000 "$MODEL"
# Restart the server with RLT and the same effective runtime settings.
bash benchmarks/run-sensenova-serving.sh rlt-full http://127.0.0.1:8000 "$MODEL"
# An optional fourth argument selects a single case, for example W1-C1-N8.
```

The script covers the 14 RFC workload configurations with a fixed seed, warmups
and three measured runs per arm. For W6 and W7, record the corpus SHA-256 and
verify that the sampled 256-request workload and ordering match in both arms.
Keep the raw result JSON and failed request counts. If a workload exhausts
capacity, record it and rerun only after aligning both arms at the new capacity.

| Required measurement | Fixed-depth gate for each case | RTX 5090 results |
| --- | --- | --- |
| Median output throughput | RLT / native ≥ 0.95 | Pending |
| Median per-run TTFT P50 and P95 | Native / RLT ≥ 0.95 for both | Pending |
| Median per-run TPOT P50 and P95 | Native / RLT ≥ 0.95 for both | Pending |
| Variable-depth throughput and quality | N/A for this fixed-depth checkpoint | N/A |

[RFC acceptance criteria](https://github.com/InferMatrixLab/vllm-rlt/issues/236#4-performance-acceptance-criteria)

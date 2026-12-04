#!/usr/bin/env bash
set -euo pipefail

if (( $# < 3 || $# > 4 )); then
  printf 'Usage: %s <native|rlt-full> <base-url> <checkpoint> [workload]\n' "$0" >&2
  exit 2
fi

arm=$1
url=${2%/}
checkpoint=$3
selected=${4:-all}
corpus=${RLT_SHAREGPT_PATH:-}
output_dir=${RLT_BENCH_OUTPUT:-artifacts/sensenova-bench}

case "$arm" in
  native|rlt-full) ;;
  *) printf 'Unknown benchmark arm: %s\n' "$arm" >&2; exit 2 ;;
esac

run_workload() {
  local name=$1 prompt=$2 output=$3 concurrency=$4 requests=$5
  local run
  local -a dataset
  if [[ $name == W6-* || $name == W7-* ]]; then
    if [[ ! -f $corpus ]]; then
      printf 'Set RLT_SHAREGPT_PATH to the frozen ShareGPT JSON file.\n' >&2
      exit 2
    fi
    dataset=(--dataset-name sharegpt --dataset-path "$corpus" --sharegpt-output-len "$output")
  else
    dataset=(--dataset-name random --random-input-len "$prompt" --random-output-len "$output"
      --random-range-ratio 0 --ignore-eos)
  fi
  for run in 1 2 3; do
    vllm bench serve --backend openai --base-url "$url" --endpoint /v1/completions \
      --model "$checkpoint" --tokenizer "$checkpoint" --served-model-name sensenova \
      --seed 0 --temperature 0 --num-warmups 8 --request-rate inf \
      --max-concurrency "$concurrency" --num-prompts "$requests" \
      --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95 \
      --save-result --save-detailed --result-dir "$output_dir" \
      --result-filename "$name-$arm-$run.json" "${dataset[@]}"
  done
}

mkdir -p "$output_dir"
matched=false
while read -r workload prompt output concurrency requests; do
  if [[ $selected == all || $selected == "$workload" ]]; then
    matched=true
    run_workload "$workload" "$prompt" "$output" "$concurrency" "$requests"
  fi
done <<'WORKLOADS'
W1-C1-N8    128  128  1    8
W1-C1-N64   128  128  1   64
W2-C32-N64  128  128 32   64
W3-C1-N8   4096  128  1    8
W3-C1-N64  4096  128  1   64
W3-C4-N8   4096  128  4    8
W3-C16-N32 4096  128 16   32
W4-C32-N64 4096  128 32   64
W5-C8-N32  1024  512  8   32
W5-C8-N64  1024  512  8   64
W6-C8-N64     0  512  8   64
W6-C8-N256    0  512  8  256
W7-C32-N64    0  512 32   64
W7-C32-N256   0  512 32  256
WORKLOADS
if [[ $matched == false ]]; then
  printf 'Unknown workload: %s\n' "$selected" >&2
  exit 2
fi

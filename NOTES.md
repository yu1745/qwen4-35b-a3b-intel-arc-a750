# Qwen4-35B-A3B on Intel Arc A750

See [README.md](README.md#本机实测) for the benchmark hardware.
See [README.md](README.md) for toolchain setup, model-path configuration and clean builds.
The commands below assume `QWEN4_MODEL_PATH` points to the first model shard.

- [Current single-stream configuration](#current-single-stream-configuration)
- [20K–67K Agent decode and cross-turn prefill reuse](#cross-turn-prefill-reuse-and-long-context-agent-decode)
- [Long-context MTP and KV memory at 256K](#long-context-mtp)
- [HTTP inference](#http-inference) and [systemd service](#boot-service-and-dashboard)
- [Earlier Arc A750 experiments](#earlier-arc-a750-experiments)

## Current single-stream configuration

### Experimental XMX prefill with a separate decode workspace

This branch adapts B-22's [PR #1](https://github.com/yu1745/qwen4-35b-a3b-intel-arc-a750/pull/1)
to the single-stream verifier. Large batches can use the space occupied by
the Q6_K output matrix for their temporary activations. Before scoring
the first token the loader restores the overwritten blocks from the mapped
model. There is no second model process or snapshot file. Batches of 512
tokens or fewer use the permanent workspace and do not overwrite the head.
The verifier keeps its captured addresses, FP16 KV history, eight routed
experts and full 248,320-token output. The draft can still use its shortlist.

Run the experimental configuration on loopback with the original model.

```sh
QWEN4_SPLIT_PREFILL=1 QWEN4_QSA_CHUNK=128 QWEN4_MTP_SHORTLIST=2 \
  QWEN4_PF_XMX_ROUTER=1 build/sycl/qwen4_server --device gpu \
  --host 127.0.0.1 --max-ctx 262144 --n-batch 3072
```

Set `QWEN4_SPLIT_REPORT=1` to print the workspace size and reload time.
The engine uses dedicated storage if the workspace exceeds the output
tensor. `QWEN4_MTP_REPORT=1` also prints the verified pair count, accepted
drafts, expert hits and slots for the standard GPU verification graph.
The matrix router can change close top-8 decisions. Leave
`QWEN4_PF_XMX_ROUTER` unset for the original FP32 router.
`QWEN4_SPLIT_PREFILL` only controls workspace reuse. For the original
prefill kernels, use the baseline build at `cb42725`.

To exercise multi-batch prefill, a prefix replay and a short follow-up,
run `python3 tests/test_server.py build/sycl/qwen4_server --device gpu --split-prefill`.
This checks that the output head is restored once across all three calls.

On the A750 with i915 and warm model files, both builds kept 2,754 trunk
expert slots at a context capacity of 262,144. The split build restored
about 300 MB of output weights once per long prompt. The reported first
token latency includes this cost.

| HTTP workload | Build and batch | Runs | Initial prefill tok/s | Mean first token s | Decode tok/s |
| --- | --- | ---: | ---: | ---: | ---: |
| 21K Agent | main, 512 | 2 | 374.77 | 56.43 | 80.73 |
| 21K Agent | split, 3072 | 2 | 766.30 | 27.62 | 82.54 |
| 73K follow-up | main, 512 | 1 | 330.93 | 220.57 | 72.52 |
| 73K follow-up | split, 3072 | 2 | 643.66 | 113.48 | 73.58 |

Each 21K run used the same first request and six follow-up questions.
Decode covers the six follow-ups, with 127 token intervals each. The two
builds continued from their own answers. The last two follow-ups averaged
0.83 and 0.41 tok/s slower with split prefill. The 73K run used the same
two prompts on both builds, with 72,939 and 72,947 tokens, and counted
both responses through their natural stops. The second answer averaged
72.12 tok/s with split prefill and 72.22 tok/s on main. Rates use total
tokens or intervals divided by total phase time. At 4,096 rows the split build
reached 797.37 tok/s prefill but only 74.51 tok/s on 21K follow-ups.

As a separate check, both decoders resumed the same main checkpoints
and produced matching token IDs, expert hits and MTP acceptances over
128 and 384 output tokens. Throughput differed by +1.1% and -0.46%
respectively across two runs per build. A change in the prefill
arithmetic can still change a greedy continuation and its throughput.

### Single-stream defaults

The HTTP server defaults to a 512-token prefill batch. Without workspace
reuse, larger batches can leave less VRAM for experts during decode. Dense
projections consider XMX from 256 rows on sufficiently large grids. The
MoE scheduler can also run XMX on large expert buckets. Set
`QWEN4_MOE_XMX=0` to disable that path or `QWEN4_NO_XMX=1` to disable
XMX prefill. The default sparse verifier uses packed DP4A projections.
When the Level Zero headers and loader are available at build time, the
backend can use an asynchronous copy queue for expert promotions.

- `QWEN4_MTP_SHORTLIST=2` scores the draft vocabulary using signs and row
  scales, then recomputes 7,760 selected logits from the Q6_K weights.
  Leave it unset to use the full draft head. The trunk always scores all
  248,320 tokens and uses eight routed experts.
- `QWEN4_MTP_ADAPT_MARGIN=8` enables adaptive HTTP verification. The first
  proposal's logit lead over the best winner from another vocabulary chunk
  determines whether to draft two more tokens. A window of four positions
  includes one confirmed token and three proposals. On a mismatch the
  engine restores recurrent, convolution, PLE and indexer state at the
  accepted prefix. The setting is optional and requires GPU graphs, packed
  projections, sparse attention and room in the device KV window. Set
  `QWEN4_MTP_REPORT=1` to log window counts. A zero margin forces wide
  windows where possible. With no margin the verifier always uses pairs.
- `QWEN4_PROMO_K=3` is the current default for moving a repeatedly used
  expert into VRAM. Use `QWEN4_PROMO_K=0` for the earlier adaptive policy.
- `QWEN4_QSA_HCACHE_BLOCKS=1024` enables the optional GPU cache for
  selected blocks from pinned host pages. Use a power of two of at least
  32, no larger than the context size in four-token blocks. The cache is
  off by default. It competes with the expert cache for VRAM.

The historical measurements below describe the configurations in use at
the time of each experiment. They include older defaults and sampling runs.

## Long-context MTP

```sh
./build/sycl/qwen4_engine --device gpu --mtp --max-ctx 262144 \
  --prompt-file prompt.txt --n-predict 128
```

`--tokens-file` accepts comma-separated token IDs. The context limit counts the input and
the requested generation together.

The GPU draft and two-token verification switch to sparse QSA when the sequence fills
513 indexer blocks or outgrows its VRAM KV window. The selector ranks each query's
complete blocks independently and keeps the causal tail. Each trunk QSA layer and
the draft hold up to 24,576 rows in VRAM by default. Later rows live in
page-locked host memory. The verification graph reads the two current rows from device memory and
publishes them to the host cache after the step. On rejection the verifier restores the
recurrent state after the first token and truncates the valid KV prefix. Replaying the
rejected position overwrites its raw index key or recomputes its completed pooled key.

With the default window, 2,052 visible positions form the first 513 complete
four-token blocks. The model's indexer selects 512 blocks for each query,
then includes the incomplete tail. Before this boundary every complete block
fits, so the dense kernel can skip scoring and selection. A prompt with
20,000 tokens already has 5,000 complete blocks. The last prompt position
and subsequent generated positions use sparse attention over the selected
history. Sparse decode graphs are recorded on first use and reused by later
requests in the same process.

At 262,144 tokens, the trunk and draft FP16 KV total 5.5 GiB. With the default window,
528 MiB of KV live in VRAM and about 4.98 GiB live in pinned host pages. The pageable
host KV copy brings the host KV payload to about 10.48 GiB. The pooled indexer keys
account for another 176 MiB in VRAM.

With the earlier 8,192-row trunk window on Arc A750, a repeated 262,112-token input
prefilled in 1,433.871 s (182.80 tok/s).
All 32 generated token IDs matched the expected continuation, with 16 GPU draft
and verification steps and zero timeouts. The 5.078 s decode measurement includes the
first synchronization of the trunk's KV pages and sparse graph recording. The engine
reported 7,204 MiB VRAM and the process reached 29,199 MiB peak RSS.

The final build passed `test_gpu_kernels`, `test_moe_bridge`, and `test_quant`. The
128-token short-context output matched the Batch 4 binary exactly. Starting at 4,094
tokens with a 4,096-row VRAM window, forcing 31 rejections produced the same 32 token
IDs as greedy. Both verify rows agreed with the CPU attention reference to a relative
error of 3.69e-7. The launch-by-launch MTP path passed with a 1,024-row window.
Separate seeded-KV tests crossed a rejection and reached both 131,072 and 262,144
exactly, with relative attention errors below 8e-7.

## HTTP inference

Build the `qwen4_server` target with the same CMake configuration as `qwen4_engine`.

```sh
cmake --build build/sycl --target qwen4_server --parallel
QWEN4_MTP_SHORTLIST=2 ./build/sycl/qwen4_server --device gpu
```

The default base URL is `http://127.0.0.1:8000/v1` and the model ID is
`qwen4-35b-a3b`. Use `--model` to set the model path and `--model-id` to
change its API name. Set `QWEN4_API_KEY` to require a bearer token on API routes.
`GET /health` reports readiness. `GET /v1/models` lists the loaded model.

```sh
curl -sS -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "用一句话介绍你自己。"}],
    "max_tokens": 128,
    "stream": true,
    "stream_options": {"include_usage": true}
  }'
```

Send the full message history on each turn. The server serializes inference and reuses
the longest matching retained token prefix on the active conversation path. Up to seven
checkpoints share the same QSA KV history and retain the PLE, DeltaNet, and indexer
state needed to rewind. The cache lives in the server process. After a restart the first
request builds a new prefix.
`usage.prompt_tokens_details.cached_tokens` reports reuse. `cache_prompt: false`
forces a fresh prefill.

The chat endpoint uses greedy decoding with MTP enabled. It validates
`temperature`, `top_p`, `seed`, `presence_penalty`, and `frequency_penalty`
for compatibility and ignores their values. Tool-call argument order is
preserved when the client replays the generated argument string, allowing
the next turn to reuse the generated prefix. The endpoint accepts `stop`
and `max_completion_tokens` (or `max_tokens`). The output budget defaults
to 512 tokens when omitted and is capped at the remaining context. Set
`reasoning_effort` to `low`, `high`, or `xhigh` to receive `reasoning_content`.
The endpoint serves text chat with one choice per request. Pass OpenAI-style
function definitions in `tools` and select tools with `tool_choice`. On a
`tool_calls` finish, execute the listed calls on the client and send their
results as `tool` messages with the matching `tool_call_id`. Streamed calls
arrive in `delta.tool_calls`.

The CPU and Arc A750 integration tests exercise JSON and SSE tool calls, typed
arguments, and tool-result replay. Pi Coding Agent 1.8.0 also exercised the
complete client-side `write`, `read`, and `edit` loops against the local endpoint.

The HTTP smoke test uses the real model on loopback.

```sh
python3 tests/test_server.py build/qwen4_server --device cpu
python3 tests/test_server.py build/sycl/qwen4_server --device gpu --long --vram-cache-mb 0
QWEN4_MTP_SHORTLIST=2 python3 tests/test_server.py build/sycl/qwen4_server \
  --device gpu --adaptive --vram-cache-mb 0
```

With fixed expert placement, the GPU test reused 2,819 tokens from a sparse prefix
and matched the freshly prefetched continuation. A separate run with normal GPU
caching streamed a Chinese response at the 256K server configuration and reused
all 33 prompt tokens on repeat. GPU expert residency can change the rank of
near-tied logits between inference calls, even at temperature zero.

### Boot service and dashboard

Install the SYCL build and the system service template, then enable an instance
for the account that owns the model and has access to the render device.

```sh
cmake --build build/sycl --target qwen4_server --parallel
sudo cmake --install build/sycl
sudo install -m 0644 deploy/qwen4@.service /etc/systemd/system/
sudo install -d /etc/qwen4
sudoedit "/etc/qwen4/$USER.env"
sudo systemctl daemon-reload
sudo systemctl enable --now "qwen4@$USER.service"
```

Open `http://127.0.0.1:8000/` to see live CPU usage, GPU engine utilization,
system memory, process RSS, and VRAM tracked by the inference engine. Device GPU
utilization comes from the i915 PMU when available. `GET /metrics` returns the
same data as JSON. GPU and CPU percentages are sampled across successive reads.

The service defaults to GPU decoding with MTP and listens on loopback. Set
`QWEN4_MODEL_PATH` in `/etc/qwen4/<user>.env` to the absolute path of the first
model shard. Use `QWEN4_SERVER_ARGS` to override server flags and
`QWEN4_SERVER_BIN` to point to a binary installed outside the service's search
path. The file also accepts `QWEN4_API_KEY` for the API routes.
View logs with `journalctl -u "qwen4@$USER.service"`.

## 2026-12-07 Single-stream decode on the Arc A750

The HTTP worker holds the session lock for one generation. Prompt prefill and
prefix restoration finish before decode timing starts. With MTP enabled, a
penalty-free request at temperature zero takes one greedy draft proposal and
verifies two positions in the trunk. In the build measured here, other requests
ran the one-token trunk and sampled from its logits. That build defaulted to
temperature 1 and top_p 1.

Measured a release build before and after the changes on the same GPU. Each CLI
process started fresh and populated its expert cache during prefill. Pairs
alternated order on successive rounds. CLI comparisons used output token IDs.
The short-context MTP fixture can be reproduced with the following command.

```sh
./build_sycl/qwen4_engine --device gpu --mtp --max-ctx 262144 \
  --n-predict 256 --tokens 12162,5028,264,854,11,303,264,2526,13721,539,279,9117,11,1017,11815,449,2235,7397,4600,13
```

The HTTP fixture used a fresh server process per request, SSE, a limit of 128
output tokens, seed 2027, and cache_prompt=false. Its user message was
“用中文连续写一篇长文，讲海水如何塑造海岸。直接从第一段开始，至少八段。”
The service's decode counter measures (completion_tokens - 1) divided by
the elapsed time since the first token. Prefill and startup are outside that interval.

| Single-stream decode | Pairs | Before tok/s, median | After tok/s, median | Change | Faster pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| CLI greedy MTP, 256 tokens | 8 | 73.93 | 75.42 | +2.0% | 8/8 |
| CLI greedy, MTP off, 128 tokens | 3 | 59.12 | 59.93 | +1.4% | 3/3 |
| HTTP greedy MTP, temperature 0 | 3 | 58.10 | 59.35 | +2.2% | 3/3 |
| HTTP sampling, temperature 0.8, top_p 0.9 | 4 | 26.46 | 54.52 | +106.1% | 4/4 |
| HTTP sampling, temperature 1, top_p 1 | 6 | 51.93 | 54.87 | +5.7% | 6/6 |

All HTTP pairs returned identical text and finish reasons and reached the
128-token limit. All eight MTP pairs emitted the same 256 IDs and accepted
117 of 139 proposals.
The median cycle fell from 24.91 to 24.42 ms. At 1.842 emitted tokens per
cycle, 100 tok/s needs 18.42 ms. Replaying the uploads of positions and
embeddings inside the command graphs amortizes host submission. A fused
hyper-connection mix now consults the preceding router's device hit plan.
A row fully served by GPU experts can continue while the CPU processes a
different row. A row with misses still waits for publication and reports timeouts.

The HTTP sampler computes independent exponential weights on the session's
OpenMP threads and sums them in the original token-ID order. For top_p below
one, it orders the most likely 64 candidates first. If their
probability mass does not reach top_p, it selects and sorts progressively
larger groups. The normalization, descending weight and ascending token-ID
tie-break, summation order, and random draw all match a full sort. On 24 real
logit vectors at temperature 0.8 and top_p 0.9, mean sampling time fell from
21.16 to 0.85 ms per draw using six threads. At top_p 1 the isolated
sampler fell from 1.97 to 0.67 ms per draw. Across real and synthetic inputs,
960 seeded draws matched the previous sampler, including ties, insufficient
initial mass, penalties and nonfinite scores.

### Where the verifier spends time

A separate instrumented build recorded Level Zero global timestamps inside
the production two-token command graph over the same 139 steps. Native
command nodes used `zeCommandListAppendWriteGlobalTimestamp` at stage boundaries
within each layer on the device's calibrated 19.2 MHz clock. GPU intervals
include marker overhead. Across 40 layers, one interval between adjacent empty
markers averaged 0.17 ms in aggregate. The instrumented build ran at 59.10 tok/s.
All throughput comparisons above use ordinary release binaries.

| Timed interval | Mean ms per verify step |
| --- | ---: |
| Gated DeltaNet and QSA input/output projections, including the dense index-key projection | 5.41 |
| GPU shared and cached expert gate/up and down | 5.32 |
| Attention and FFN hyper-connection mixes, including GPU waits on CPU rows | 5.16 |
| Router, transfer of routing packages and host notification | 2.50 |
| DeltaNet recurrent update and QSA preparation, attention and merge | 1.89 |
| Full-vocabulary output projection | 1.09 |

The host spent 4.23 ms per instrumented step inside the parallel CPU expert
calls and 18.33 ms waiting for routing notifications. CPU work overlaps
GPU work. The trunk output projection streams 421 MB of packed Q6_K weights in
about 1.09 ms. Speed experiments on the trunk should prioritize the dense
projections and GPU expert kernels. In particular, the Gated DeltaNet QKV and
beta/alpha projection measured 2.39 ms across 30 layers, and the expert gate/up stage
alone measured 3.33 ms per step. A candidate for the former is packing the
static Q5_K weights at load time for coalesced two-token loads while preserving
the accumulation order. For the latter, measure weight traffic with cold routed
experts before changing the IQ4_XS layout or spending VRAM on expanded weights.

Interleaving the two token rows' GPU work-groups and moving the CPU-ready
notification into the expert gate/up kernel gave no consistent gain in two
alternating pilot rounds. Both experiments were removed.

The targeted GPU regression covers both rows hitting, either row missing, both
rows missing, and a timeout when only the second row needs CPU experts. GPU
kernel, CPU expert, quantization, HTTP/SSE, tool call, Chinese repeatability,
and sparse prefix integration tests passed. A forced-rejection decode starting
at a 2,044-token prompt crossed into the sparse graph and reproduced the old
binary's 32 output IDs. The sparse attention self-check reported a maximum
relative difference of 9.7e-7 across those verification steps. The throughput
fixture used a 20-token input and a 256K configured capacity.

### Single-stream follow-up on the Arc A750

The eight-round development comparison used the 20 input IDs and 256-token
greedy MTP command above. Each run started a fresh process. Successive rounds
reversed the order of the four configurations. The two full-residency rows
used a prototype with an independently allocated draft cache. VRAM is the
engine's allocation count.

| Configuration | Median tok/s | Range, tok/s | VRAM, MiB | Faster than previous build |
| --- | ---: | ---: | ---: | ---: |
| Previous build, same run | 75.65 | 74.36–76.08 | 7,204 | — |
| New defaults | 77.51 | 77.05–77.70 | 7,204 | 8/8 |
| All draft experts resident | 78.38 | 78.09–78.56 | 7,732 | 8/8 |
| All draft experts resident, smaller trunk cache | 78.19 | 77.67–78.81 | 7,200 | 8/8 |

All 32 prototype runs emitted the same 256 token IDs and accepted 117 of 139
proposals with zero verification timeouts. In the current engine,
`QWEN4_MTP_PRELOAD=1` reserves 528 MiB **within** the configured expert-cache
budget and preloads all 256 draft experts. Its graph then skips the CPU
routing transfer, notification and wait. `QWEN4_MTP_CACHE_SLOTS` controls
the separate lazy-promotion mode. Full preload is opt-in. On the 1,024-token
fixture, redistributing the default budget between trunk and draft changed
the first output ID at position 243. CPU and GPU experts quantize activations
with different arithmetic.

This command uses the budgeted full-preload configuration.

```sh
ids=12162,5028,264,854,11,303,264,2526,13721,539,279,9117,11,1017,11815,449,2235,7397,4600,13
QWEN4_MTP_PRELOAD=1 ./build_sycl/qwen4_engine --device gpu --mtp \
  --max-ctx 262144 --vram-cache-mb 4480 --n-predict 256 --tokens "$ids"
```

Three kernel measurements used real model weights or the model's full output
dimension. The shared and cached expert gate/up kernel decodes all eight
IQ4_XS indices in a 32-bit weight word together. The existing dot product
consumes the result in its original order. In a direct comparison over eight
rotating two-row routing plans (seven hits per row), median time fell from
81.32 to 64.02 µs. An intermediate four-index implementation took 73.07 µs.
All eight plans produced bit-identical quantized outputs. The two-row DeltaNet
Q5_K projection took 61.77 µs with 64 threads per group, down from 69.06 µs
with 128. Four rotating layers produced bit-identical results. The draft
needs the single highest-scoring token. A dedicated reduction with the same
lower-ID tie-break took 7.65 µs versus 44.71 µs for the previous top-five
kernel. The verifier still returns its top five.

At 78.38 tok/s the complete MTP cycle took 23.50 ms. Median draft and verify
times per cycle were 2.69 and 20.74 ms. At the observed 256/139 tokens per
cycle, 100 tok/s requires 18.42 ms, a further reduction of 5.08 ms.

### Single-stream release measurements

The previous service binary and the candidate used the same model, 4,480 MiB
expert-cache budget, default draft placement and 262,144-token context limit.
Each CLI run used the 20 input IDs above. The order of the three binaries
reversed each round. The timing covers generation after prompt prefill.

| Greedy MTP, 256 output tokens | Median tok/s, 6 runs | Range, tok/s | Median ms/cycle |
| --- | ---: | ---: | ---: |
| Previous release | 74.18 | 73.18–74.64 | 24.83 |
| Optimized draft and verifier, separate submission thread, reduced rollback | 77.62 | 77.41–77.85 | 23.73 |
| With the two-row HC down projection | 78.51 | 78.00–79.00 | 23.46 |

Across all 18 runs, all 256 output IDs matched and 117 of the 139 proposals
were accepted. At that acceptance rate, 100 tok/s requires 18.42 ms per
draft-and-verify cycle. The final build spent a median of 2.97 ms drafting
and 20.50 ms verifying, with 5.04 ms per cycle still to save.

Level Zero can block its caller on a fence after the GPU starts running a
command graph. These graphs can wait for CPU expert results partway through.
A submission worker lets the inference thread handle those requests while the
driver is still inside submission. A probe that held up the submit call for
eight replays observed the GPU finish before it returned in 0/8 inline
replays and 8/8 worker replays. The generated IDs matched. A previous long
generation had stopped mid-decode with an i915 fence timeout and SIGBUS.

On MTP rejection the replacement position overwrites its raw indexer key
or recomputes its pooled key. Omitting the tail checkpoint removes ten
device copies per rejection. A GPU regression compares the pooled keys with
ordinary sequential writes at all four block offsets. The HC down projection
also shares each decoded Q8 weight between the two activation rows while
preserving each row's arithmetic order. In 32 timed graph replays rotating
16 model layers, its median fell from 26.84 to 21.49 µs per launch. The
projection outputs matched bit for bit on every layer.

Six fresh 1,024-token runs on the same prompt reached 82.32–82.52 tok/s
(median 82.43). Each matched all 1,024 IDs from the previous release. One
4,096-token generation crossed the dense-to-sparse QSA transition at 80.21
tok/s. Its entire sequence matched the earlier submission-worker build.
The six short runs each accepted 468/556 proposals, and the 4,096-token run
accepted 1,954/2,142. All seven reported zero verification timeouts.

On the Chinese coastal-erosion SSE fixture above, a fresh process for each
greedy request gave 58.06 to 60.90 tok/s across three alternating pairs.
Every response matched exactly. After a different 32-token warmup, the new
binary completed four greedy requests at a median 63.32 tok/s, all with the
same text as the fresh-process requests. The old binary completed three of
four warm requests with three different texts. Only one matched its fresh
output. With temperature 0.8, top_p 0.9 and seed 2027, warm sampling rose
from 26.94 tok/s (three completed requests) to 56.15 tok/s (four). All
completed sampled responses matched. In each warm mode, the fourth request
to the old binary lost its connection and i915 logged a fence timeout for
that process. All speed samples above exclude prompt-cache hits.

The final GPU kernel and default expert-cache HTTP suites passed, including
SSE, tools, cold Chinese repeatability and a 2,819-token sparse prefix reused
across requests. Exact-ID comparisons also covered greedy, graph-disabled
MTP, forced rejection, host drafts, partial and full draft caching, and
sparse rejection with both indexer preparation kernels.

Device timestamps in the final two-token verifier measured 5.20 ms per cycle
in the input and output projections, 2.55 ms in shared and cached expert
gate/up, and 1.96 ms in expert down. The HC down projection took 1.85 ms
across the layer stack. These measurements include timestamp overhead. The
instrumented run produced the same 256 IDs at 59.09 tok/s.

### Agent conversation with a 20K-token prompt

The installed systemd service handled a serial conversation over the chat
completions SSE endpoint. The fixture contained a tool schema, a previous
assistant tool call and a synthetic project inventory returned by the tool.
The inventory contributed 19,715 tokens. Each follow-up appended the actual
assistant answer and a different user question. All requests generated 128
tokens. Time to first content was measured at the client. Decode speed uses
the server's counter from the first output token onward.

| Request | Input tokens | Cached tokens | First content, s | Decode, tok/s |
| --- | ---: | ---: | ---: | ---: |
| First turn, greedy MTP | 20,028 | 0 | 103.961 | 49.19 |
| Second turn, greedy MTP | 20,198 | 20,028 | 1.388 | 60.58 |
| Third turn, greedy MTP | 20,366 | 20,198 | 1.414 | 58.64 |
| Fourth turn, greedy MTP | 20,536 | 20,366 | 1.445 | 61.86 |
| Fourth prompt replayed, temperature 0.8, top_p 0.9, seed 2027 | 20,536 | 20,536 | 0.060 | 46.63 |

The first prompt prefilled at 192.73 tok/s. Each follow-up reused its previous
prompt and prefilled 168–170 additional tokens. The three follow-ups had a
median 1.414 s to first content and 60.58 tok/s during generation. The
sampling request used the single-token trunk. The server had already handled
a short health-check conversation before this test.

### Cross-turn prefill reuse and long-context Agent decode

The HTTP server matches token IDs on its current conversation path. With the default
`cache_prompt=true`, an extending request restores the last prompt checkpoint and
prefills its suffix. An agent can also retry a question after an earlier tool call.
The server retains checkpoints after the first serialized tool message of at least
4,096 tokens and the two most recent such messages, in addition to the usual boundaries.
Coincident checkpoints share one snapshot. The extra checkpoints live in host RAM.
A different token at the branch point limits reuse to an earlier matching checkpoint.

The GPU draft now keeps track of the prompt rows it shares with the host draft.
Sampled turns, branches and cache resets can shorten that prefix. At the next handoff
the engine copies only new KV rows and newly completed pooled indexer blocks. It also
restores the incomplete block's raw keys. Trunk and draft transfers use contiguous
slices of the existing 4,096-token pages. The trunk uses the pinned host arena for
overflow pages and uploads the resident prefix directly from the host state. This
removes its explicit per-layer host staging buffers, which would total 480 MiB at
the new 24,576-row default. Later positions continue to use pinned pages up to the
262,144-token context limit.

A prototype also reused the trunk state computed during generation of the preceding
assistant answer. On the second 21K request this reduced the fresh suffix from 174
to 46 tokens and time to first content from 1.41 to 0.84 seconds. The greedy text
changed on the identical request. The release restores a prefill checkpoint for the
MTP path and processes the assistant text that the client sends back.

The sparse selector uses a work-group scan to find the radix bucket containing the
512th score. When a bucket has at most 32 entries, it resolves the remaining rank
in local memory. Ties still select lower original block IDs. In an isolated Arc A750
command graph, 15 timed replays per configuration each ran 24 selections over four
rotating score arrays. The median two-query selection at 21,500 positions fell from
80.35 to 41.91 microseconds. At 34,600 positions it fell from 91.75 to 53.14, and
at 262,143 positions from 347.62 to 293.48. The position lists matched for random,
quantized and all-equal scores. The GPU suite also checks a small cutoff bucket
containing both signs of zero against the CPU ordering.

A separate draft-state check crossed the end of the context with a two-token proposal
starting at 262,142. It compared every staged and pinned KV row, every completed pooled
key, and the raw partial-block keys byte for byte with the host input after each sync.
At position 262,143, changing a suffix after row 262,001 synchronized 142 new rows in
1.50 ms. Copying that entire prefix again with the same already allocated buffers took
43.51 ms. Both paths produced the same next draft ID. This check uses synthetic KV
and real draft weights. The default configuration retained 2,754 trunk expert slots
occupying 4,475 MiB. The engine reported 7,524 MiB total GPU allocations with MTP.

The instrumented 21,306-token greedy follow-up reused 21,132 draft rows and completed
72 draft-and-verify cycles. Its text matched the normal response and both reported
128 generated tokens. In the two-row verifier the median time per cycle across all layers was
5.11 ms in input/output projections, 2.59 ms in expert gate/up and 2.00 ms in expert
down. Within sparse attention, indexer scoring took 0.21 ms, selection 0.50 ms,
attention over the selected rows 1.52 ms and merging 0.43 ms. The timestamps add
overhead. End-to-end throughput below comes from the uninstrumented server.

The paired HTTP benchmark uses one serial Agent conversation per service binary.
It starts with a tool schema, a past assistant tool call and a synthetic project
inventory. Two later tool results extend the same history. Each tier begins with one
warmup and alternates three greedy MTP requests with three single-token sampling
requests at temperature 0.8, top_p 0.9 and seed 2027. Each timed request asks for
128 output tokens. Rates use the server's first-to-last-token counter. First-content
latency uses the client's monotonic clock and skips empty SSE chunks. The comparison
feeds reference answers into later turns and checks the full request hash and text.

On the Arc A750, both versions served all 22 requests through the installed systemd
service on loopback. The 21 full responses of 128 tokens and the short branch answer
matched exactly. The warm follow-up measurements are medians of three requests per
decode mode and six requests per latency entry.

| Follow-up input tokens | Greedy MTP before, tok/s | Greedy MTP after, tok/s | Sampling before, tok/s | Sampling after, tok/s | First content before, s | First content after, s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 21,306–22,143 | 60.60 | 65.16 | 46.96 | 53.03 | 1.363 | 1.310 |
| 34,007–34,844 | 59.74 | 64.15 | 42.66 | 47.35 | 1.382 | 1.400 |
| 66,442–67,279 | 57.99 | 62.04 | 40.40 | 42.88 | 1.588 | 1.439 |

Both versions reused the entire preceding prompt on all 18 ordinary follow-ups and
processed 162–174 suffix tokens each time. On the deployed version, the initial
21,132-token cold prompt took 109.59 seconds to first content. Adding a new tool
result at 66,268 tokens reused 34,844 and took 187.72 seconds to process the new
31,424 tokens and return first content. The wider resident KV window increased
engine-reported GPU allocations from 7,204 to 7,524 MiB.

After the conversation reached 67,279 tokens, the benchmark changed the question
immediately after the first tool result. The old service reused 192 of 21,115 input
tokens and took 115.81 seconds to return first content. The deployed service reused
21,087, processed the 28-token suffix and took 0.550 seconds. Both answered
`271828`. With `cache_prompt` omitted, an identical replay then reused all 21,115
tokens in 0.053 seconds to first content. A subsequent question about that answer
reused 21,115 of 21,149 tokens and returned the same number in 0.741 seconds to
first content.

Run the fixture once per binary on an idle server using fresh output filenames.
Use `--greedy-only` for current server comparisons and enable MTP on older builds.
The paired run also checks that the historical tool result survives the branch.

```sh
python3 tools/bench_agent_decode.py --greedy-only --include-64k --branch --output /tmp/agent-before.jsonl
python3 tools/bench_agent_decode.py --greedy-only --include-64k --branch --output /tmp/agent-after.jsonl \
    --reference /tmp/agent-before.jsonl
```

### Sparse attention kernels, adaptive promotion and the host KV block cache

The engine can now save and load a decode snapshot (`--save-state` / `--load-state`).
A snapshot holds the tokens, logits, recurrent and attention state, the GPU draft
state and the expert residency, so long-context decode experiments skip prefill.
`QWEN4_SNAPSHOT_NO_EXPERTS=1` loads it with an empty expert cache, and an expert cache
with a different number of slots also starts empty. `QWEN4_STEP_LOG=<file>` writes one
line per draft-and-verify cycle (MoE hits, lookups, draft and verify ms).
`QWEN4_DUMP_PROMPT=<file>` makes the server write the token IDs of each chat prompt,
which `--tokens-file` can replay. Text differs between configurations at
near-tied logits, so comparisons use time per cycle. Where possible they use switches
that keep allocations and arithmetic identical, so the generated text matches.

Sparse attention over the selected rows now uses `launch_qsa_attn_sel_v3`. It reads K and
V as 16-byte vectors through local memory, keeps scores in registers and processes the
selection in eight-row tiles over 64 splits. The merge (`launch_qsa_attn_merge_v2`) folds
the splits in eight sub-groups. In an isolated replay of a 21K verify step, attention fell
from 162 to about 82 µs per layer and the merge from 37 to about 22 µs. A version with
sub-group shuffles was two to three times slower. Preloading the position indices raised
register pressure and was also slower. A larger selection work-group did not help.

Verify time follows the MoE hit rate: each 1% costs about 0.3 ms per cycle. The long
Agent text reaches 80–85% hits, against 91% on the short fixture. At 21K with three
promotions per token, swaps used the whole 2 GB/s budget. Without the `QWEN4_PROMO_K`
override, the number of promotion candidates per token now adapts between 3 and 8. Every
32 steps the engine compares an average of promoted rows per step with 5 and 10 and moves
k down or up by one. The value appears as `k=` on the `PROMODBG` line.

Selected KV rows beyond the 24,576-row VRAM stage are read from pinned host pages over
PCIe. At 66K, about 60% of the selected rows are there, costing about 2.1 ms per cycle.
Each sparse layer now keeps a 1,024-block VRAM cache of host blocks (four rows per
block). The released cache is 8-way set associative, with set = block & 127 for
1,024 blocks, and evicts the way
wanted least recently. Before attention, `launch_qsa_host_cache_fill` gathers the
selected blocks that lie wholly below the first query row. It keeps the wanted ways,
copies new blocks into victims, and publishes each tag only after its copy is complete.
Steps reselect most of the same blocks, so only new blocks cross PCIe. The GPU draft
layer has its own cache of the same size, cleared on every draft synchronization. The
trunk cache is cleared on device reset and prefix restore.

`QWEN4_QSA_HCACHE_BLOCKS` sets the size. `QWEN4_QSA_HCACHE_OFF=1` keeps the
allocation but reads the host pages,
which gives identical text for A/B timing. The caches add 54 MiB of engine-reported GPU
memory (7,524 to 7,578 MiB) and reduce the trunk expert cache from 2,754 to 2,733
slots. 2,048 blocks was only slightly faster. At 66K with identical text, the trunk
cache reduced the cycle from 30.61 to 29.35 ms, and at 34K from 28.13 to 27.35 ms. The draft cache reduced the draft step by 0.10 to 0.16 ms.

Times per cycle from CLI snapshots before the block caches (1,024 tokens, Agent text,
warm expert residency from the snapshot):

| Context | Before, ms | v3 kernels, k=3, ms | Adaptive k, ms |
| --- | ---: | ---: | ---: |
| short | 22.40 | 22.46 | 22.17 |
| 21K | 28.04 | 26.25 | 25.09 |
| 34K | 29.63 | 29.19 | 28.13 |
| 66K | 31.35 | 30.54 | 29.29 |

These snapshots were saved with 2,754 slots, so with the block caches they load with an
empty expert cache. The cache A/B figures above compare runs that both start that way.

`QWEN4_QSA_SELFCHECK=1` at 66K passed with both caches (136 steps, relative difference
1e-6). The GPU suite checks v3 attention with no cache, with an evicting 64-block cache and on
reuse, and compares every valid cache way byte for byte with the host block.
`tests/test_server.py --long` passed with fixed expert placement.

The paired HTTP benchmark above ran on the previous installed binary and on this build
(medians, same method). Greedy text differs between the two in 16 of 22 responses because
promotion changes expert residency (see near-tied logits above). On the five responses with
identical text, greedy and sampled decode were 10.5–18.6% faster.

| Follow-up input tokens | Greedy MTP before, tok/s | Greedy MTP after, tok/s | Sampling before, tok/s | Sampling after, tok/s | First content before, s | First content after, s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 21,306–22,143 | 65.49 | 71.76 | 52.81 | 53.95 | 1.310 | 1.324 |
| 34,007–34,844 | 65.36 | 72.75 | 47.44 | 52.24 | 1.317 | 1.306 |
| 66,442–67,279 | 62.12 | 71.26 | 43.88 | 49.42 | 1.385 | 1.403 |

### Prefill

Prompt processing on a 21,132-token Agent prompt went from about 193 tok/s (batch 512,
110 s) to 593 tok/s (batch 2048, 35.7 s, MTP draft included); 32,687 tokens run at 592
tok/s. That build used `--n-batch 2048` by default. Against 512 it cost about
420 MB of scratch (2,721 to 2,463 expert slots, hit rate 77.8% to 74.7% after the 21K
prompt), but decode measured the same (62.9 and 63.5 tok/s) and prefill is about 1.5x
faster. Changes, in the order they were measured (6,144 tokens, batch 2048 unless noted):

- MoE experts (`moe_prefill_gpu.hpp`): one work-item per output row decodes its 4-bit
  weights once for a tile of 8 tokens held in local memory, instead of re-decoding per
  four tokens. 64 experts x 64 tokens: 12.75 ms (old TM=4) to 4.2 ms. Streamed experts go
  in groups of 8 (two pinned buffer sets, packing in parallel, one kernel pair per group).
- Sparse attention for prefill chunks past the dense range runs on the GPU (indexer score,
  radix block selection, `launch_qsa_attn_sel_v3`/merge per 32-token chunk) instead of the
  host loop: qsa 6.2 s to 0.96 s at batch 512. `QWEN4_PF_CPU_ATTN=1` keeps the host path,
  `QWEN4_PF_ATTN_CHECK=1` compares each chunk with it (cos 1.0, max diff ~1e-5).
- Dense matmuls of chunks of at least 128 tokens run on the XMX engines
  (`dense_prefill_xmx.hpp`, joint_matrix fp16 x fp16 -> fp32; 128 tokens x 64 rows per
  work-group, weights decoded to fp16 in local memory). Q5_K 2048->12288 at 2048 tokens:
  26 ms (dp4a, 4 TOPS) to 7.1 ms (14.5 TOPS); GDN projections 3.1 s to 0.9 s, HC 2.5 s to
  1.2 s, QSA projections 1.5 s to 1.0 s. Narrow outputs over few tokens (HC down, 260 rows)
  and short chunks stay on dp4a, which is 2-5x faster there; forcing XMX everywhere (to make
  a token's result independent of its chunk) cost too much on short agent turns. Against
  dp4a: cos 0.99999996 per matmul; end to end the logits move as much as changing the batch
  size does on dp4a (cos 0.987-0.993 vs 0.9936). `QWEN4_NO_XMX=1` keeps dp4a.
- The CPU experts of a layer run in the same OpenMP region as the streaming: half the team
  packs and submits the streamed groups, the rest compute CPU buckets (`MoeCpuPrefillJob`),
  and the packers join them after the last group. The region widens its threads' affinity
  to the mask the process had before `setup_bridge` pinned the main thread.
  `QWEN4_PF_PACK_THREADS` and `QWEN4_PF_STREAM_THRESH` (stream threshold once the cache is
  full, default 24; 13-24 measured within noise) are tuning knobs; `QWEN4_PF_DEBUG=1`
  prints a `PFDBG` line per layer.
- The MTP draft ran its eh_proj (8,192 rows x 4096 -> 2048 per 2048-token chunk) on the
  CPU after every chunk: about 0.6 s per chunk plus 0.5 s on the first. The engine now
  computes those rows on the GPU after the trunk forward (`ForwardCapture::mtp_res`, fp16
  activations on the XMX engines; the q8_1 variant changed which near tie the text took)
  and the host draft only runs hc_mix and its attention history
  (`Qwen4MtpDraft::forward_prefill`). 21K: 533 to 593 tok/s. `QWEN4_NO_MTP_GPU_PREFILL=1`
  keeps the host path. The draft's dense weights are now uploaded on the first prompt.

Batch 512 / 1024 / 2048 on the 21K prompt with `--n-predict 1`: 433 / 558 / 650 tok/s.
A cached prefix and a cold run of the same prompt are bit-identical only with
`--vram-cache-mb 0`: with the cache on, small expert buckets go to the CPU or the GPU
depending on what earlier requests left in VRAM (the stream threshold changes once the
cache is full). `tests/test_server.py` compares the sparse prefix with cold inference only
in that mode. Prefill itself is bit-deterministic run to run.

## Earlier Arc A750 experiments

These experiments used the 20-token CLI prompt unless another input length is given.
The 128- and 256-token figures refer to generated tokens.
The profiling copy used `QWEN4_KPROF_STEPS=26:26` and `--no-graph` for individual
kernel timings. In-engine `QWEN4_LAYER_TIMES=1` captured the effect of overlapping work.

### Command graphs, host flags and PCIe

- The early worker bridge ran at 15.4–16.1 tok/s versus 34.1–35.2 with `--no-bridge`.
  A 2 ms pool deadline, inherited single-core affinity and skipped first jobs after resume
  accounted for the apparent pool hangs. Creating the OpenMP team with the full CPU mask
  before pinning the main thread fixed affinity. Concurrent compiles shifted GPU timings
  by up to 1.6×, which is why builds and benchmarks use the same queue.
- A 27.5 ms single-token step spent 9.2 ms idle across 652 submissions. One full-step
  command graph raised throughput from 33.9–34.3 to 45.8–46.0 tok/s. Per-layer replays
  serialized on the in-order queue. Immediate command lists also ran slower.
  The intermediate `--async-moe` launch-ahead path fell from 34.4 to 32.0 tok/s.
  Host submission could block after 8–15 commands while the GPU spun waiting for a later
  host flag, exhausting the bounded poll in about 0.57 s.
- In the host-memory tests, 8 KB reads took 1.8 µs. A polling kernel saw host stores
  with the L1/L2 uncached hint on the exact flag pointer. L1/L3 hints and
  `BIAS_UNCACHED` left stale values. In the `directpkg`
  and `routerhost` trials, indexed annotated stores and system-scope atomics left routing
  headers one step behind until graph completion. A dedicated flag word plus a DMA copy
  of the payload worked. Replacing the flag kernel with a four-byte DMA (`flagcopy`)
  cost 0.12–0.15 ms per step, reducing MTP from 74.60 to 74.02 tok/s.
- `QWEN4_GHOST_PROMOS` attributed about 126 µs of lost GPU progress to each whole expert
  upload. Copy-only queues, paced bursts and copy kernels still stalled compute.
  In a standalone benchmark, 22 transfers cost about 3.18 ms extra as whole copies and almost nothing in
  32 KB pieces. H2D and D2H both showed the stall. D2D did not. Raw Level Zero appends
  still took about 16 µs per piece in the engine and one run wedged i915. The GT reset
  recovered the device. Measured H2D bandwidth was 10.8 GB/s with a 256 MB ReBAR window.
- Graph submission cost about 0.46 µs per live pinned allocation across roughly 900
  allocations. The 32 MiB host arena raised MTP from 58.97 to 59.39 tok/s with identical
  tokens. `QWEN4_NO_PINNED_ARENA=1` selects individual allocations for comparison.
  Two-queue replay overlapped in 400/400 lab trials. Latency-bound kernels gained 2.22×,
  the MoE-hit shape measured 1.00×, and a second queue added about 0.1 ms of GPU time.
  Four queues gave no further gain.

### Expert placement, routing and CPU work

- An aged-LFU trace simulation raised hits from 85.9% to 91.7% at three times the
  promotions. In the engine, `QWEN4_PROMO_K=1` lowered MTP from 56.41 to 53.39 tok/s.
  At `K=2` with `QWEN4_PROMO_WINDOW=32`, hits reached 84.9% and speed fell to 55.88.
  A separate K=1/window-32 sweep reached 89.5% hits but issued 3,650 promotions versus
  2,327 at K=3/window off. Greedy measured 57.95 tok/s at K=3/window off and 57.78
  at K=2/32. With `QWEN4_PROMO_PIECE_KB` at 256 or 1024, DMA time per token fell
  from 14.5 to 8.2 or 7.6 ms, but longer bursts slowed decode. The default stayed
  at K=3, window off and 32 KB pieces.
- Freezing promotions with `QWEN4_STATIC_DECODE_CACHE=1` reduced throughput from
  52.42 to 47.18 tok/s in one trial. It remained useful for checking identical routes.
  Raising `--vram-cache-mb` to 4824 added 33 slots with the same hit count and speed.
  Slot publication two steps after promotion made visibility reproducible. Packing
  slots must stay unavailable until their own DMA completes. Cross-layer promotions
  must consult the candidate layer's miss count.
- Cold CPU expert reads reached about 35 GB/s with two or four misses, versus 46.6 GB/s
  for a plain cold read. Sharing weights across two tokens and preserving each token's
  accumulation order cut the forced-overlap lab from 729 to 413 µs. In routing traces,
  only 15.4% of CPU miss tasks overlapped. End-to-end gains were 0.52% at 128 output
  tokens and 1.18% at 64. Later two-row dot products brought the lab to 356 µs.
- A row-first CPU loop plus `_mm_prefetch` improved the warm-L3 lab from 415 to 375 µs,
  but cold engine calls rose from 308 to 321 µs. The retained loop streams weights by
  expert and row, with exact-order accumulation. For at most two unique experts, fusing
  the down projection and accumulation also skips a 128 KB temporary and one barrier.
- With `--threads 6` as the baseline, eight threads gained 0.6% and ten lost 1.5%.
  Twelve global threads or draft-only `QWEN4_MTP_DRAFT_THREADS=12` lost about 19%.
  `--bridge-workers` at 8 or 11 stayed within noise of 5. Pinning the process with
  `taskset -c 0-5` lost 19%, `KMP_BLOCKTIME=0` lost 6%, and `QWEN4_MTP_PREWAIT=1`
  gave the same speed.
- An eight-subgroup router reduced top-8 selection from 22.4 to 14.2 µs in isolation.
  The engine host loop rose from 15.70 to 15.81 ms, so it was reverted. A later
  four-shuffle top-8 with the lower-ID tie-break raised MTP from 56.86 to 57.68 tok/s
  and greedy from 54.36 to 55.28. With `routerf32`, split-K=2 worked for one token.
  On two tokens its local-memory barrier raised verification time from 20.44 to 20.61 ms.

### GPU kernels and the two-token verifier

- `fastq` GEMVs and the PLE kernels improved decode. The first HC-mix fusion and the
  first replacement MoE-hit kernels produced no engine gain. Only the bit-exact Q6_K
  up/mix from the initial HC kernels shipped. The down kernel reassociated a sum.
  The fused GDN QKVZ and beta/alpha projection, wide-load Q8 GEMVs and streaming BF16
  PLE/indexer GEMVs were retained. `QWEN4_NO_FAST=gdnfuse` cost about 1% in the engine.
- Across 20 MoE kernel variants, LUT gathers, shuffles, SLM, 16-byte loads and split-K
  failed to beat the shipped kernels materially. The 155 MB rotating expert lab put
  gate/up at 43.0 µs against a 40.6 µs load-only floor, and down at 27.0 against
  24.0 µs. Bit-exact PIPE2/PIPE3 improved the lab to 39.5–40.2 µs for gate/up but
  cost 0.6% in the engine. A separate streaming test measured about 11 µs of dispatch
  and memory ramp per short kernel at 2,400 MHz.
- In the two-token GPU expert union, consecutive top-8 sets shared 3.5 experts on average.
  Gate/up fell from 67.3 to 46.1 µs in L3 while down rose from 26.3 to 30.0 µs.
  The median engine host loop rose from 25.79 to 26.34 ms across eight pairs. The later
  `moededup2` attempt also lost, from 74.60 to 72.95 tok/s, as extra registers and
  local memory reduced available work-groups. Batching independent rows (`moehit2`)
  instead raised 256-token MTP from 62.62 to 64.69 tok/s with identical output.
- Splitting each DeltaNet head across two work-groups was bit-exact but reduced MTP
  from 55.70 to 54.91 tok/s. A 512-thread group raised profiled GDN time from 12.47
  to 12.60 ms. The two-token `gdn2` kernel used an eight-slot convolution ring so the
  two updates could share one launch without overwriting history needed by rollback.
- Two-token HC down (`hcdown2`) preserved arithmetic order. Raising its group size to
  512 (`hcdown512`) changed reduction order, lowered 128-token draft acceptance from
  84.1% to 78.9% and slowed verification. Sharing the Q6_K up/mix row inside one
  work-group also regressed, from 57.92 to 55.02 tok/s. Grid batching (`hccomb2`,
  `hcup2`, `qsaprep2`, two-row top-5) kept both rows independently scheduled.
- Fusing the CPU-result wait into the following HC mix (`hcwait`) removed 39 graph
  nodes and skipped PCIe reads on rows with zero misses. Verification saved 1.35–1.60 ms
  per step. In dense attention, omitting unused indexer queries (`skipidxq`) saved a
  further 0.24 ms per verification step. Sparse attention consumes those queries.

### Attention, rollback and numerical checks

- The first single-token GPU QSA graph covered the dense range. Moving 2.1–2.3 ms of
  host attention to the GPU gained only 0.5–1.9% against `QWEN4_NO_QSA_GPU=1` because
  most CPU work had overlapped GPU execution. Two-token GPU attention removed 3.37 ms
  of host work but changed the full verification step from 28.76 to 28.40 ms.
- Early MTP verification updated host KV while the next single-token graph read stale
  device rows. The final top-five order changed at step 33. Tracking the valid prefix
  per layer and poisoning unused rows with `QWEN4_QSA_POISON_STAGE=1` caught the gap.
  Dedicated batch scratch also fixed an overrun when the batch exceeded the device
  window. Tests cover multi-tile attention past position 255, a reset at row zero,
  both verify rows, and a forced rejection followed by a greedy step.
- The first sparse decode graph brought a 6,000-token input from 21.8–22.1 to
  52.5–53.8 tok/s. At 6,127 prompt tokens, replaying 127 fixed continuation tokens
  matched every argmax against host attention. Top-eight logits could still differ
  by 0.2–2.8 after small routing differences accumulated. The sparse self-check needed
  its buffers allocated before graph recording. `QWEN4_QSA_SELFCHECK=1` compared both
  paths. With `QWEN4_NO_QSA_SELECT=1`, long inputs used the launch-by-launch fallback.
  Forcing a graph in that configuration would select blocks 0–511 from unfilled host
  pooled keys after GPU prefill.
- Rejection swaps PLE and recurrent-state pointers. A recorded graph keeps its original
  addresses, so rollback needed mirror graphs and separate dense/sparse selectors.
  Restoring an indexer tail after a non-graph verification read a stale checkpoint.
  With the mirror graphs, `QWEN4_MTP_FORCE_REJECT=1` matched greedy for the first
  54 tokens in the original fixture, as long as normal two-token verification did.
  The later pooled-key rollback tests above cover all four offsets in a block.
- Other parity fixes included double-adding the preceding MoE output at the PLE layer,
  passing a null final HC injection, and skipping later rows in the HC down fallback.
  The two-row router needed separate local storage per row. The repeated-row GEMV
  needed its work-group offsets scaled by rows per thread. The full-logit fallback used
  a byte offset in place of a float offset, and the MTP and greedy dumps had opened the
  same file twice. Passing `ForwardCapture` by reference made greedy top-five
  diagnostics return the current step.
- The 20-token llama.cpp comparison measured first-step logit RMSE 0.27 and cosine
  0.9956. Near a routing tie, rounding at 1e-7 can change top-8 membership. CPU and
  GPU experts differed at about 1e-3, and the PLE square-root gate amplified small
  differences near zero. `QWEN4_PLE_DOUBLE=1` uses two-float arithmetic to isolate
  the PLE effect. `QWEN4_DBG_TENSORS`, `--dump-debug-dir`, `--dump-routing` and
  `--dump-logits-all` locate the first differing layer or step. The reference utility
  and comparison script are in `tools/llama_ref_dump.cpp` and `tools/compare_logits.py`.
- Timeout and copy-failure injection (`QWEN4_FAULT_INJECT=late_host` or `copy_fail`)
  checked that a failed step aborts generation and an incomplete slot stays unavailable.
  The acquire fence before the wait kernel's group barrier protects the CPU-written rows.
  The early review also flagged GGUF alignment and offset validation, PLE head sizes
  and stack vector alignment for follow-up.

### Draft placement and speculation depth

- The first GPU draft had four independent state/layout defects. Offset zero was treated
  as a null weight address, the embedding projection ran on only one stream, the draft
  started without prompt KV and pooled keys, and Q5_K experts used trunk strides. After
  fixing them, the GPU draft reached 54.86 tok/s against 52.50 for the host draft
  (`QWEN4_NO_MTP_GPU=1`, eight alternating pairs). The self-check matched 68/69 CPU
  proposals with `QWEN4_MTP_DEBUG=1` and `QWEN4_MTP_SELFCHECK=1`. The differing
  proposal had a 0.0014-logit margin.
- Synchronous draft-expert uploads regressed about 6%. A separate queue and pinned ring
  hid part of the transfer behind verification. The early 48-slot trial lowered acceptance
  from 84.1% to 74.0%. The cause was a stale device pointer after eviction. Clearing it
  restored 84.2% at 48, 96 and 128 slots. At 96 slots, drafting fell from 0.472 to
  0.463 s while verification rose from 3.191 to 3.236 s. The lazy cache stayed off by
  default. Later tests used 32 KB copies and `QWEN4_MTP_PROMO_K` and `QWEN4_MTP_PROMO_MAX`
  to limit draft promotions. The full-preload results are in the single-stream follow-up above.
- Profiling split an apparent 1.75 ms of draft CPU time into about 1.00 ms waiting on
  the GPU and 0.75 ms executing Q5_K experts. Expanding Q5_K weights from 176 to
  272 bytes per block sped up the dot product only 1.19×, for an estimated 0.3 ms
  per draft step. The down row differed by one ULP.
  The shipped Q8 draft (`mtpq8`) batches four or eight streams per projection and keeps
  HC activations in F32. Draft time fell from 0.543 to 0.477 s for 256 output tokens.
- Self-chaining the single MTP head was tested on 253 trials from a 256-token greedy
  trace. The second proposal matched independently in 52.2% of trials. Both proposals
  matched in 49.8%.

| Drafted tokens | All proposals accepted | Conditional acceptance of last proposal | Expected emitted tokens/cycle |
| ---: | ---: | ---: | ---: |
| 1 | 85.8% | 85.8% | 1.858 |
| 2 | 49.8% | 58.1% | 2.356 |
| 3 | 14.2% | 28.6% | 2.498 |
| 4 | 3.2% | 22.2% | 2.530 |

The experimental T=3 verifier passed forced full and partial rollback and the poisoned
KV tests. The same binary ran at 69.88–70.26 tok/s with one proposal (`QWEN4_MTP_K=1`),
52.96 with two, and 55.75 with two and `hcdown3` disabled. With `QWEN4_MTP_MARGIN`
set to 2/4/6/8/10, throughput was 55.33/62.14/65.04/63.55/67.94 tok/s. At margin 10, the
extra 0.58 token cost 3.5 ms of drafting and about 8.5 ms of verification. T=3 also
added 60 MB of VRAM and 0.18 s of graph recording. The experiment was reverted.

At the end of Batch 4, alternating comparisons with the pre-batch binary measured
59.82 → 67.33 tok/s for MTP 128 (eight pairs), 65.33 → 74.52 for MTP 256 (four),
and 55.61 → 59.02 for greedy 128 (four). All three used the short CLI prompt.

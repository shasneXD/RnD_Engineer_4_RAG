# Shared GPU Job Broker

Runnable Python starter for the Keysight take-home exercise. It includes a deterministic GPU broker, a failure search endpoint, and command-line tools for replaying the workload and evaluating the search. The default mode uses Python 3.10 or later and SQLite from the standard library.

## Run locally

Run these from the directory containing this README. The server uses port `8000` and creates `broker.sqlite3` on first run.

```sh
python3 -m keysight_broker
```

If port `8000` is busy, let the operating system choose a free port.

```sh
python3 -m keysight_broker --port 0
```

Pass `--db :memory:` for a fresh simulation that is cleared when the server stops. Use a file database to test restart recovery.

Run the checks in a separate terminal.

```sh
python3 -m unittest discover -s tests -v
python3 -m scripts.replay_trace
python3 -m scripts.replay_trace --idle-minutes 3
python3 -m scripts.evaluate_retrieval --details
```

## Try the HTTP API

In a second terminal, set `BASE_URL` to the address printed by the server. `GET /clock` should return `{"now": 0}` on a fresh database. Submit the same job twice to see the same job ID. Then advance simulated time and inspect running capacity.

```sh
BASE_URL=http://127.0.0.1:8000
curl -fsS "$BASE_URL/clock"

curl -fsS "$BASE_URL/jobs" \
  -H 'Content-Type: application/json' -H 'Idempotency-Key: demo-1' \
  -d '{"team":"vision","gpus":2,"estimated_minutes":30,"priority":"normal"}'

curl -fsS "$BASE_URL/jobs" \
  -H 'Content-Type: application/json' -H 'Idempotency-Key: demo-1' \
  -d '{"team":"vision","gpus":2,"estimated_minutes":30,"priority":"normal"}'

curl -fsS "$BASE_URL/clock/advance" \
  -H 'Content-Type: application/json' -d '{"target_time":1800}'

curl -fsS "$BASE_URL/nodes"
curl -fsS "$BASE_URL/cost"
```

Search the supplied failures with a question or a multiline log in `query`.

```sh
curl -fsS "$BASE_URL/retrieve" \
  -H 'Content-Type: application/json' \
  -d '{"query":"container killed with exit code 137","limit":3}'
```

| Endpoint | Input and result |
| --- | --- |
| `POST /jobs` | `Idempotency-Key` header and JSON with `team`, `gpus`, `estimated_minutes`, `priority`. Returns the job with HTTP 201 on creation and HTTP 200 for an identical retry. Reusing the key with a different payload returns 409. Keys are global to a database. |
| `GET /jobs/{id}` | Returns the job and its current lifecycle status. |
| `POST /jobs/{id}/cancel` | Cancels a queued or running job and returns its updated record. |
| `POST /jobs/{id}/complete` | Ends a running job with `{"outcome":"succeeded"}` or `{"outcome":"failed"}`. Jobs submitted over HTTP also succeed automatically when their estimated runtime elapses. |
| `GET /queue` | Lists queued jobs in scheduling order. |
| `GET /nodes` | Lists simulated nodes, including their lifecycle status and free GPUs. |
| `GET /clock` | Returns `now`, an integer in simulated seconds. |
| `POST /clock/advance` | Processes events up to the absolute `target_time` in simulated seconds. A fresh API database begins at zero. |
| `GET /cost?start=0&end=1800` | Reports team and total job GPU-hours and provider spend in dollars over `[start, end)`. Omitting bounds uses the database start time and current simulated time. |
| `POST /retrieve` | `query` and optional positive `limit` (default 5). Returns ranked `id`, `team`, `log`, `resolution` and `score` fields. An empty `resolution` means no fix was recorded. |

## Scheduling and billing choices

- High, normal, then low priority, with FIFO ties and no preemption. The scheduler can start a job further down the queue when the earlier job cannot fit. A persistent burst can still leave some teams waiting behind higher-priority work.
- Nodes belong to one team for their entire lifetime. The broker packs jobs onto the tightest same-team fit and launches the smallest fitting node when it needs more capacity. This simplifies isolation and cost ownership. It can also leave GPUs unused while another team waits under the 10-node cap.
- The fake provider models capacity outages in 15-minute blocks with a two-minute retry interval. Accepted launches normally take four to eight minutes to boot, with a 3% chance of a boot failure reported at 15 minutes. Provider state, launches, job changes, and the simulated clock are stored in SQLite. Restart with the same `--db` path to resume. The seed and idle timeout are set when a database is first created.
- The owning team pays for boot, runtime, idle time and failed boots. The report allocates the ten-minute minimum to the window containing launch, then charges each billed second beyond that minimum in the window in which it occurred. Job GPU-hours count GPUs requested times runtime, including time spent on jobs that fail or are cancelled after starting.

## Trace results

The replay sorts timestamps in UTC and uses CSV order to break ties. It accounts for all 494 rows. Lines 88 and 393 request 3 and 16 GPUs and are reported as rejections. The simulator starts and finishes the other 492 jobs using each row's actual runtime and outcome. Both policies total 2,103.7 job GPU-hours and finish within the March 3–10, 2025 UTC trace window. The CLI reports provider cost per team and drains unfinished work after that window when needed.

| Team | 10-minute idle p50 / p95 wait | 3-minute idle p50 / p95 wait | Started within 10 min (10-minute / 3-minute idle) |
| --- | ---: | ---: | ---: |
| forecast | 4.65 / 35.97 min | 4.65 / 35.00 min | 84.4% / 85.9% |
| nlp | 5.20 / 17.03 min | 5.63 / 21.10 min | 90.4% / 89.2% |
| platform | 0.00 / 249.67 min | 3.75 / 217.43 min | 80.0% / 84.0% |
| speech | 6.22 / 28.55 min | 5.75 / 26.07 min | 78.6% / 80.4% |
| vision | 101.78 / 256.45 min | 79.20 / 224.15 min | 31.4% / 28.4% |
| **Total cost** | **$3,020.31** | **$2,904.91** | |

Waits are nearest-rank percentiles of start time minus submission time across jobs that started. The replay reports `starts_within_10_minutes` counts and percentages overall and by team. A start at exactly 600 seconds qualifies, and jobs that never start stay in the denominator of accepted jobs.

With seed 7, shortening idle retention saved $115.40 (3.82%) and lowered vision's p95 wait by about 32 minutes. The overall share meeting the 10-minute target fell from **276 of 492 (56.1%)** to **270 of 492 (54.9%)**. Vision submitted 166 jobs in a five-minute bucket, which helps explain its high median wait. The shorter retention releases node slots sooner and can force more cold starts. It also changes which launches land in provider outage windows, so the comparison applies to this trace and seed.

## Retrieval results

Search scores diagnostic log text with BM25 and adds half the BM25 score of the recorded resolution. It drops `INFO` and `DEBUG` lines and keeps one copy of repeated warning templates, ignoring the duration of per-batch timings when comparing templates. It keeps numeric error codes and indexes both the whole form and the case-split parts of identifiers such as `NaN`. Search also adds the joined form of a hyphenated query term when that form appears in the index. BM25 gives rare matches more weight and discounts repeated terms. Ties break by failure ID. Results include the original log text.

Before ranking, search requires a match in the diagnostic text or two distinct matching terms in a single recorded fix. General context words such as `GPU`, `run`, and `team` can contribute to ranking after a query passes this check. This rejects requests that previously matched only generic log words or a single word in a fix. The no-match response is `{"results": []}`.

| Preprocessing | P@3 | P@5 |
| --- | ---: | ---: |
| Initial baseline | 0.7963 | 0.7333 |
| With compound normalization | 0.8148 | 0.7444 |
| Default with whole identifiers and warning deduplication | 0.8519 | 0.7778 |
| Optional Snowball stemming | **0.8889** | **0.8556** |

These are results on the 18 supplied answerable queries. Each query uses a fixed denominator of `k`, so unused ranks count as misses. Both current modes return a relevant top-three result for **18 of 18** answerable questions and no results for **6 of 6** questions without a labelled match. The evidence check improved the latter from three out of six and preserved the answerable rankings. The index loads the 59 failure logs. The evaluator and regression tests read the question labels.

- `container killed with exit code 137` ranks `F911` and `F912` first because both logs match `container`, `code` and `137`. They tie and both have an empty resolution. A lower-ranked match, `F006`, has a recorded resolution.
- `multi-GPU run hangs then times out in all-reduce` ranks `F027` second in default mode because the joined query term matches `ALLREDUCE` in the log. The other relevant records fall outside the top five. General support questions that mention a diagnostic term, such as asking the cost of a CUDA node, can still return failure logs.
- For the NaN query, relevant results increased from one to three in the top three. For the container-image access query, relevant results fell from three to two in the top three.

### Candidate coverage

The evaluator measures candidate recall across all records that pass the evidence check and receive a positive score, before applying the top-five cutoff. It averages the fraction of labelled records recovered per answerable question. The precision ceilings show the best possible ordering of those same candidates. Use `--details` to see the candidate counts and missing relevant IDs for each question.

| Mode | Candidate recall | P@3 ceiling | P@5 ceiling |
| --- | ---: | ---: | ---: |
| Default | 0.8735 | 0.9444 | 0.9111 |
| Snowball | 0.9198 | 0.9815 | 0.9556 |

- Snowball finds all six relevant all-reduce records somewhere in the candidate list. One lands in the top five, so this query mainly needs better ordering.
- Both modes find only two of six relevant `libcudnn` records and four of nine relevant exit-code-137 records. These queries also need broader candidate coverage.
- A separate regression test checks that `Can I view job 137 in the queue?` returns an empty list and that a real `exit code 137` still retrieves failure logs. Numeric job references are removed from the query terms used for retrieval. This probe is tested separately from the 24 supplied questions.

### Optional stemming mode

[Snowball](https://pypi.org/project/snowballstemmer/3.1.1/) adds English word stems alongside the exact tokens, so forms such as `expires` and `expired` can contribute the same signal. Numeric codes remain exact. If a query shares no literal indexed terms, a result must match at least two distinct stems. The library version and artifact hashes are pinned, and the process uses a bounded cache for recently computed stems.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --require-hashes -r requirements-retrieval.txt
python -m scripts.evaluate_retrieval --stemming --details
python -m keysight_broker --stemming --port 0
```

The all-reduce example ranks `F027` first with stemming. The `libcudnn missing` example moves its first relevant result from rank 1 to rank 2, because stemmed matches also give lost-node logs more weight. On the 59-log corpus, warm in-process p95 was about 0.10 ms with stemming and 0.08 ms in default mode.

## Scope and disclosure

- `keysight_broker/broker.py` holds job state, provider simulation, scheduling and cost accounting. `keysight_broker/api.py` handles HTTP. `keysight_broker/retrieval.py` handles tokenization and ranking. `scripts/` contains the replay and evaluation entry points.
- Advanced fairness, interruptible nodes and semantic retrieval were deferred to keep the starter small. Team aging and evaluating broader paraphrase handling on separately written questions are follow-up experiments.
- OpenAI Codex was used to read the supplied files, create this starter, write regression checks and run the replay and evaluation. Record your own start time, finish time, and time spent including AI-assisted work before submission.

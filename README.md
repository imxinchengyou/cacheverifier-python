# cacheverifier

[![CI](https://github.com/imxinchengyou/cacheverifier-python/actions/workflows/ci.yml/badge.svg)](https://github.com/imxinchengyou/cacheverifier-python/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/cacheverifier)](https://pypi.org/project/cacheverifier/)
[![Python](https://img.shields.io/pypi/pyversions/cacheverifier)](https://pypi.org/project/cacheverifier/)

Python client for **[CacheVerifier](https://www.cacheverifier.com)**, which checks whether
a semantic-cache hit is actually right for the new question before you serve it.

A semantic cache matches on how *similar* two questions look, so "can I cancel my order?"
can get the cached answer to "can I change my order?". CacheVerifier looks at the new
question and the cached answer together and returns approve or reject, in tens of
milliseconds. It sits on top of the cache you already run.

**How it decides.** A small cross-encoder model, fine-tuned on your own feedback, scores
each (question, cached answer) pair. There is **no LLM call** and nothing is generated: the
verdict is a score compared with a threshold. An LLM only enters the picture if *you* choose
one, for example as the optional `judge=` that labels hits your cache didn't serve (see
[LangChain](#reporting-hits-that-werent-served)).

- **Verify the uncertain hits.** Call `verify()` on the candidates in the similarity "gray
  zone", where a plain threshold match might be wrong, so a match that is *close but wrong*
  doesn't become a silent error.
- **Know your real error rate.** Randomized audits of approved hits give a conservative
  (Clopper-Pearson) upper bound on how often a served answer is wrong, measured on your traffic, not a benchmark.
- **Set a risk target.** Conformal Risk Control can report a threshold that keeps wrong
  reuses under a target you set, and the audits can check it on later traffic. It is a
  report (`verify()` doesn't apply it), holds only while traffic resembles the calibration
  data, and covers only the hits you send to `verify()`. An optional online (ACI) threshold
  does change decisions, following what the audits find.
- **Catch drift.** When traffic moves away from what the verifier learned, the dashboard
  flags it; on Team and Scale you also get a webhook alert and it is retrained on your
  feedback automatically.
- **Know which entries to fix.** `entries_to_refresh()` lists the cache entries your
  feedback reported stale, or wrong more often than right, with your own cache keys.
- **Run it in your stack.** On Managed plans, `LocalVerifier` scores with your fine-tuned
  model on your own machines: no network hop, your texts stay with you, nothing metered.

CacheVerifier does **not** run your cache or do similarity search: your cache backend does
its own lookup first.

| | answers | examples |
|---|---|---|
| Static-threshold caches | "how similar is it?" | GPTCache, LiteLLM, Portkey, Redis LangCache |
| Adaptive-threshold caches | "how similar, with a learned per-entry cutoff?" (replaces your cache) | vCache |
| **Verification layer** | "is this cached answer right for this question?" (sits on top of your cache) | **CacheVerifier** |

- Docs / API reference: <https://www.cacheverifier.com/docs>
- Why similarity ≠ correctness: <https://www.cacheverifier.com/why-similarity-fails>
- The research behind it: the core paper, *Synchronous Verified Semantic Caching: An Empirical Study*,
  is on arXiv ([2611.40702](https://arxiv.org/abs/2611.40702)); all four papers, code and raw results are at
  <https://github.com/imxinchengyou/CacheVerifier>
- TypeScript / Node: no npm package yet; the docs have a dependency-free `fetch` client and a
  LangChain.js cache wrapper to copy: <https://www.cacheverifier.com/docs#typescript>

## Install

```bash
pip install cacheverifier
# with the GPTCache adapter:
pip install "cacheverifier[gptcache]"
# with the offline Health Check (adds torch + sentence-transformers):
pip install "cacheverifier[healthcheck]"
# to score with your fine-tuned model on your own machines (same deps):
pip install "cacheverifier[local]"
```

Requires Python 3.9+. The only runtime dependency is `httpx` — the extras above
are opt-in.

## Quickstart

Get a free API key at <https://www.cacheverifier.com>: 20,000 verify calls a month,
fine-tuning, audits and entries to refresh, no card.

```python
from cacheverifier import CacheVerifier

cv = CacheVerifier(api_key="cv_...")

query = "can I change the delivery address after my parcel ships"
candidate = "You can change the delivery address any time before the parcel ships."  # from your cache

result = cv.verify(query, candidate, similarity_score=0.86)
if result.approved:
    answer = candidate                       # verified hit: skip the LLM call
else:
    answer = call_your_llm(query)            # not trustworthy: fall through
    if result.audit:                         # a randomized audit of an approval: report
        cv.feedback(query, candidate,        # whether the cached answer was right
                    was_correct=same_answer(answer, candidate),
                    verification_id=result.verification_id)
```

Every other label you have is worth sending too, whenever you learn it (a thumbs-down, a
reopened ticket, a reviewer's call). Label the cached candidate, not the fresh LLM answer:
was it right for this query? Each `verification_id` takes one label (a second one gets a
409), so an audit you already reported is done.

```python
cv.feedback(query, candidate, was_correct=False, similarity_score=0.86,
            verification_id=result.verification_id)
```

`verify()` returns a `VerifyResult`:

| field | meaning |
|---|---|
| `approved` | serve the cached answer (`True`) or fall through (`False`) |
| `audit` | `True` when an approval was drawn for a randomized audit, so `approved` is `False`: call your LLM, serve its answer, and report whether the cached one matched |
| `verification_id` | set while auditing is on; pass it to `feedback()` |
| `score` / `threshold` | with `decision_rule="threshold"`, `approved` is `score >= threshold` |
| `decision_rule` | `"threshold"`, `"joint"` / `"joint_gap"` (a fitted rule that also uses your `similarity_score`), `"aci"` (online threshold), or `"cold_start"` |
| `model_version` | `"stock"`, `"v<id>"` (fine-tuned), `"cold_start_fail_closed"` / `"cold_start_auto_pending"`, or `"verify_unavailable"` |
| `latency_ms` | server-side inference time |
| `degraded` | `True` when the call failed and this result was synthesized client-side |
| `notice` | why no model decided the call (cold start); `None` otherwise |
| `cold_start` | property: `True` when no model decided the call (`model_version` is `"cold_start_..."`) |
| `shadow` | cold start only: a `ShadowVerdict` with what the shared stock model would have decided. The call is still rejected, so treat it as a preview |

A new account starts in cold start: every call returns `approved=False` until a
Health Check shows the shared model is accurate enough on your data. (The
LangChain and GPTCache integrations hand cold-start hits back to your cache's
own decision instead, see below.) Look at
`result.shadow` to see what it would have decided in the meantime:

```python
result = cv.verify("when does my flight board", "Boarding starts 40 minutes before departure.")
if result.shadow:
    print(result.notice)
    print("stock model would approve:", result.shadow.approved, result.shadow.score)
```

## On your request path

`verify()` runs inline with your traffic, so its defaults are conservative:

- **1s timeout** (`verify_timeout=`), separate from the 10s `timeout=` used for
  fine-tuning / feedback / monitoring calls. Warm verification is tens of
  milliseconds server-side; 1s covers the network round trip and a cold model
  load after a deploy without letting a stuck verifier stall your request.
- **Fails closed.** On a timeout, connection error, 5xx, or a rate-limited 429
  (one carrying `Retry-After`), `verify()` does not raise — it logs a warning on
  the `cacheverifier` logger and returns a `VerifyResult` with `degraded=True`
  and `approved=False`, so you fall through to your LLM exactly as you would on
  a cache miss. Other `4xx` responses still raise `CacheVerifierError`: a bad
  key, a bad request, or a 429 without `Retry-After`, which means your monthly
  verify quota is used up.

```python
cv = CacheVerifier(api_key="cv_...", verify_timeout=1.0, fail_open=False)  # the defaults

# fail_open=True instead returns approved=True on an outage — only if a
# stale-or-near-miss answer is acceptable for that traffic:
cv = CacheVerifier(api_key="cv_...", fail_open=True)
```

There is no formal uptime SLA yet, which is the other reason the fallback path
is a built-in default rather than left to you.

## LangChain

`VerifiedCache` wraps any LangChain cache, typically a semantic one, and only
serves a hit after CacheVerifier approves it; a rejected hit is a miss, so
your model is called as usual. For chat models it verifies against the last
user message.

```bash
pip install "cacheverifier[langchain]"
```

```python
from langchain_core.globals import set_llm_cache
from langchain_redis import RedisSemanticCache
from cacheverifier.integrations.langchain import VerifiedCache

set_llm_cache(
    VerifiedCache(
        RedisSemanticCache(redis_url="redis://localhost:6379", embeddings=embeddings),
        api_key="cv_...",
    )
)
```

Until your workspace has a model of its own (cold start), the service
decides nothing and would reject every hit, which would switch your cache
off. So during cold start `VerifiedCache` serves each hit exactly as the
wrapped cache returned it, the same as without it, and logs a warning the
first time. Pass `cold_start="reject"` to fall through to your model instead,
for example if you loosened the wrapped cache's similarity threshold because
a verifier would be checking its hits.

### Reporting hits that weren't served

When a hit is rejected or picked for a randomized audit, your model answers
anyway. Pass `judge=` and `VerifiedCache` uses that fresh answer: when
LangChain stores it, `judge(question, cached_answer, fresh_answer)` decides
whether the cached answer would have been right (`True` / `False`, or `None`
to skip), and the verdict is sent as feedback, linked to the verdict it is
about. It gives fine-tuning labels on audited and rejected hits, which are
otherwise rare. It runs in a background thread, off your request path, and a
failing judge or report is logged, never raised.

These reports are sent as `label_method="judge"`. Judge labels train your
fine-tunes, but the service leaves them out of every number it certifies
(the audit risk bound, the audited CRC threshold, ACI) until a judge can be
checked: a judge that calls wrong answers right would make those numbers look
better than they are. An audit answered only by the judge still counts as
unreported there; to complete audits, report them yourself with
`feedback(..., verification_id=...)`.

```python
def same_answer(question, cached, fresh):  # -> True, False, or None to skip
    ...  # your own check, e.g. an LLM call or a rule for your domain

set_llm_cache(VerifiedCache(cache, api_key="cv_...", judge=same_answer))
```

The judge is yours because "the same answer" depends on your domain: the
cheap automatic checks we measured (answer embeddings, an NLI model) did no
better than the query similarity your cache already has. Without `judge`,
nothing is reported.

### Checking answers before they are cached

The verifier checks whether a cached answer fits a *new* question. It can't
fix an entry whose answer was already wrong for the question it was written
for: that entry is wrong for every paraphrase it gets matched to. In our
research on real traffic, 30–88% of failed reuses were inherited this way.

Pass `write_check=` to check each answer before it is written:
`write_check(question, answer)` returns `False` to keep it out of the cache
(`True` or `None` caches it as usual). Like `judge`, it is your own check with
your own model; nothing is sent to CacheVerifier. A check that raises is
logged and the answer cached anyway. `write_check_background=True` runs check
and write on a background thread, off your request path.

```python
def fits_own_question(question, answer):  # -> True, False, or None
    ...  # e.g. an LLM call: "does this answer address this question?"

set_llm_cache(VerifiedCache(cache, api_key="cv_...", write_check=fits_own_question))
```

When it pays off: long, free-form answers and a strict risk target. There a
write-time check plus the verifier roughly doubled what could be served at
the same certified risk in our tests. On short FAQ-style answers it gained
little, and a strict check costs hits, because an entry it rejects is never
served. It costs one call of your check per cache write.
`cache.write_gate.checked` / `.skipped` show how many answers it saw and kept
out. For GPTCache, wrap the data manager: `CheckedDataManager(data_manager,
write_check=...)`.

## GPTCache

Drop the verifier into a GPTCache pipeline as its similarity evaluator — no fork required:

```python
from gptcache import cache
from gptcache.similarity_evaluation import SearchDistanceEvaluation
from cacheverifier.integrations.gptcache import CacheVerifierEvaluation

evaluator = CacheVerifierEvaluation(
    api_key="cv_...",
    fallback=SearchDistanceEvaluation(),  # the evaluator you used before
    direct_hit=0.95,                      # optional: trust hits this close without verifying
)
cache.init(similarity_evaluation=evaluator, ...)

# when you learn a served hit's real outcome:
evaluator.report_feedback(query, answer, was_correct=False, similarity_score=0.9)
```

GPTCache applies its `similarity_threshold` to whatever the evaluator returns,
so replacing your evaluator also drops the similarity check it did. With
`fallback` set:

- during cold start, hits are decided by the fallback exactly as before (the
  first one logs a warning); `cold_start="reject"` makes them misses instead.
  Without a fallback, cold-start hits are always misses.
- `direct_hit` serves hits whose fallback score is at least that high without
  a verify call. It uses the same 0–1 scale as GPTCache's `similarity_threshold`.

When the evaluator doesn't let a hit through (a rejection, or a randomized
audit), GPTCache calls your LLM. Compare its answer with the cached one and
call `report_feedback(query, cached_answer, was_correct=...)` with the same
query and cached answer: the evaluator attaches that verdict's
`verification_id` for you, which is what completes an audit.

See [`examples/gptcache_example.py`](examples/gptcache_example.py).

## Labelling near misses

When your cache misses but its nearest entry was fairly close (roughly 0.6
similarity up to your `tau_low`), your model answers anyway, so you can label
that neighbour too and send it with `near_miss=True`. The service uses these
rows only as extra fine-tune training data, never for thresholds, monitoring
or certified numbers. On two support streams this raised correct hits at a
fixed risk budget by 9-29%. Label them for real: marking them all wrong without
checking made the verifier worse.

```python
neighbour = my_cache.nearest(query)               # below your serving threshold
if neighbour and neighbour.similarity >= 0.6:
    cv.feedback(query, neighbour.answer, was_correct=same_answer(query, neighbour.answer, fresh_answer),
                near_miss=True, label_method="judge", similarity_score=neighbour.similarity)
```

The integrations don't do this for you: a wrapped cache never shows them the
entries below its own threshold.

## Entries to refresh

Send your cache's own key with feedback, and the service tells you which
entries to fix: ones reported stale, or wrong more often than right.

```python
cv.feedback(query, cached_answer, was_correct=False, stale=True, cache_entry_id="faq:shipping")

for e in cv.entries_to_refresh():
    my_cache.delete(e["cache_entry_id"])   # or regenerate the answer
    cv.resolve_entry(e["key"])
```

## Fine-tuning

Train a verifier on your own gray-zone labels. The service accepts a job from 20 feedback
rows, but on the hardest data fine-tuning was often a net negative below ~1,000 (see the
[research](https://github.com/imxinchengyou/CacheVerifier)); `dry_run()` and the Health
Check tell you whether it helps on yours before anything is deployed.

```python
job = cv.finetune()                       # or cv.finetune(target_risk=0.01, cost_ratio=5.0)
job = cv.get_finetune_job(job["id"])      # poll until status == "done"
print(job["auc_baseline"], job["auc_tuned"])

# a model can finish as "held_for_review" — promote it explicitly:
if job.get("result_model_version"):
    cv.activate_model_version(job["result_model_version"])
```

`cv.dry_run([...])` reports the same baseline-vs-tuned AUC on examples you pass directly,
without writing anything or deploying a model.

## Local scoring (Managed plans)

`LocalVerifier` runs the model CacheVerifier fine-tuned for you on your own
machines: no network round trip on your request path, and your query and
answer texts stay with you. Fine-tuning, drift monitoring, audits and
certification keep running on the service.

```python
from cacheverifier import LocalVerifier

cv = LocalVerifier(api_key="cv_...")       # downloads your live model in the background
r = cv.verify(query, cached_answer, similarity_score=0.87, cached_query=cached_question)
if r.approved:
    ...                                    # serve from cache
else:
    answer = call_llm(query)
    if r.audit:                            # a randomized audit: report whether the cached answer was right
        cv.feedback(query, cached_answer, was_correct=same_answer(answer, cached_answer), result=r)
```

- It decides exactly as the hosted `/v1/verify` would with that model: every download
  carries reference verdicts from the service, and a model that doesn't reproduce them
  locally is not used.
- When a newer model goes live (after a fine-tune or a scheduled recalibration), it is
  downloaded, checked, and switched to without a restart.
- While auditing is on, each decision is uploaded as scores, verdicts and a keyed hash of
  the pair, never the texts, so audits and `/v1/monitor/risk` work as with the hosted API.
- Until a model is ready, calls go to the hosted API (`fallback="hosted"`, the default)
  or are rejected (`fallback="reject"`). Pass `wait=True` to block until the first
  download finishes (a model is ~330MB).
- The audit draw happens in this client. The risk bound assumes it is independent of
  whether the answer is right, which the client guarantees unless it is modified.
- Not supported yet: the online ACI threshold (local scoring uses the model's fixed one).

## Local Health Check (offline)

`cv.dry_run()` still uploads your examples to the API. If that's a blocker — a
compliance review, or just not wanting production traffic to leave your network —
run the identical stock-vs-fine-tuned evaluation entirely on your own machine:

```bash
pip install "cacheverifier[healthcheck]"

cacheverifier healthcheck traffic.jsonl
cacheverifier healthcheck traffic.jsonl --emit-summary summary.json
```

`traffic.jsonl` is a JSON array or JSONL of `{"query", "candidate_answer", "was_correct"}`
rows **in arrival order** (the train/calibrate/test split is chronological, matching the
hosted service so the numbers are comparable). Optional per row: `"stale": true`.

Nothing is sent anywhere — the base model downloads once from Hugging Face, then it's
fully offline. `--emit-summary` writes an aggregate-only JSON file (AUCs, counts, rates —
no query or answer text) that's safe to share for a human read.

**Choosing the base model.** `--base-model` takes the same values as the hosted
service's `base_model` fine-tune parameter. The defaults differ: the CLI starts from
`ms_marco`, hosted fine-tunes from `nli`. To compare a local run with a hosted fine-tune,
pass `--base-model nli`.

| `--base-model` | model | use for |
|---|---|---|
| `ms_marco` (CLI default) | `cross-encoder/ms-marco-MiniLM-L6-v2` | English traffic |
| `nli` (hosted default) | `cross-encoder/nli-MiniLM2-L6-H768` | English; entailment pretraining, stronger on negation / entity swaps |
| `multilingual` | `BAAI/bge-reranker-base` | Chinese and other non-English traffic (~6 GB RAM to fine-tune) |
| `multilingual_small` | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | same, smaller (~3 GB RAM) |

The English bases read most Chinese characters as unknown tokens, so on Chinese
traffic their result doesn't mean anything — the CLI warns when it sees mostly CJK text
on an English base. You can also pass any Hugging Face model id or a local model
directory. If Hugging Face is unreachable from your network, set `HF_ENDPOINT` to a
mirror, or download the model elsewhere and pass its directory:

```bash
cacheverifier healthcheck traffic.jsonl --base-model multilingual
HF_ENDPOINT=https://hf-mirror.com cacheverifier healthcheck traffic.jsonl --base-model multilingual_small
cacheverifier healthcheck traffic.jsonl --base-model ./models/bge-reranker-base
```

```
results
------------------------------------------------------------------
  train / calibrate / test:         3349 / 419 / 419
  stock verifier   held-out AUC:    0.6120
  fine-tuned       held-out AUC:    0.7080   (delta +0.0960)
  label-noise proxy (disagreement): 11.4%
  ceiling status:                   still_improvable

verdict
------------------------------------------------------------------
  IMPROVED   -- fine-tuning on your own data helps this traffic
```

## Recommended production setup

- Keep randomized audits on (the default for new accounts) and report each audited call
  with `feedback(..., verification_id=r.verification_id)`, or `result=r` on
  `LocalVerifier`. That is what makes the measured error rate real.
- Fine-tune with `cost_ratio=` (how many times worse a wrong reuse is than an extra LLM
  call) instead of the default threshold. ACI (hosted only) is optional: it lets the
  threshold follow the audits, but on the one real drifting stream we tested it gave no
  clear advantage over a fixed threshold.
- Send `cache_entry_id=` with feedback so `entries_to_refresh()` hands back your keys.
- At volume, score locally with `LocalVerifier`.

## Known limits

- The verifier decides whether a cached answer **fits** the new question, not whether that
  answer was true or is still current: a wrong answer your model gave once can be approved
  for every question it fits. Report outdated answers with `stale=True` so
  `entries_to_refresh()` lists them.
- The hosted verifier is **English-only** today. Don't send Chinese or other non-English
  traffic to it; multilingual base models are evaluated in the docs but not deployed.
- Query + answer share a **128-token** input; longer pairs are truncated head and tail.
- Verify endpoints allow about **20 requests/second per API key**. Use `verify_batch()` or
  `LocalVerifier` beyond that.
- No formal uptime SLA yet; `verify()` fails closed by default (see above).
- The shared stock model (`cross-encoder/ms-marco-MiniLM-L6-v2`) is Apache-2.0 but trained
  on MS MARCO, whose terms describe it as for non-commercial research. Fine-tunes start from
  the NLI base (`cross-encoder/nli-MiniLM2-L6-H768`, Apache-2.0) by default.

## API surface

| method | endpoint |
|---|---|
| `verify(query, candidate_answer, similarity_score=..., cached_query=...)` | `POST /v1/verify` |
| `verify_batch(pairs)` | `POST /v1/verify/batch` |
| `feedback(...)` / `feedback_batch(items)` | `POST /v1/feedback` / `/batch` |
| `finetune(...)` / `dry_run(examples, ...)` | `POST /v1/finetune/jobs` / `/dry-run` |
| `get_finetune_job(id)` / `list_finetune_jobs()` | `GET /v1/finetune/jobs[/id]` |
| `activate_model_version(id)` | `POST /v1/finetune/model-versions/{id}/activate` |
| `drift_status()` | `GET /v1/monitor/drift-status` |
| `entries_to_refresh()` / `resolve_entry(key)` | `GET /v1/monitor/entries-to-refresh` / `POST .../{key}/resolve` |
| `gray_zone_threshold()` | `GET /v1/monitor/gray-zone-threshold` |
| `usage()` / `savings()` | `GET /v1/usage/status` / `/savings` |
| `LocalVerifier.verify(...)` / `verify_batch(...)` | local; decisions to `POST /v1/verify/decisions` |
| `LocalVerifier.refresh()` | `GET /v1/models/active` + `/v1/models/{id}/files/{name}` |

Non-2xx responses raise `CacheVerifierError` (`.status_code`, `.detail`).

Monitoring endpoints without a client method yet (`GET /v1/monitor/risk`,
`/v1/monitor/audited-crc-threshold`, `/v1/monitor/judge-agreement`) are in the
[API reference](https://www.cacheverifier.com/docs).

## License

CacheVerifier is developed by LoopDot AI Research, led by Chengyou Xin.

MIT — see [`LICENSE`](LICENSE). (The [research repository](https://github.com/imxinchengyou/CacheVerifier)
is separately licensed; this client is not.)

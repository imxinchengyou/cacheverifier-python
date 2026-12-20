# Changelog

## 0.11.0

- `write_check=` on LangChain `VerifiedCache`, and `CheckedDataManager` for
  GPTCache: a check you supply, `write_check(question, answer)`, runs before
  an answer is cached, and `False` keeps it out. Opt-in; nothing is sent to
  CacheVerifier. `write_check_background=True` (LangChain) runs check and
  write off the request path. A check that raises is logged and the answer
  cached as before.

## 0.10.0

- `feedback(..., near_miss=True)` (also on `LocalVerifier.feedback`): label a
  pair your cache did not serve, its nearest entry below your `tau_low`. The
  service uses these rows only as extra fine-tune training data. Needs a
  service with `near_miss` support; refused with `verification_id` or `stale`.

## 0.9.1

Documentation only; no code changes.

- README opens with what the verifier checks and how it decides: a fine-tuned
  cross-encoder scores each (question, cached answer) pair against a
  threshold, with no LLM call. An LLM is involved only if you pass one as
  `judge=`.
- Quickstart: the free tier's monthly verify calls are stated, and the
  example no longer labels the same `verification_id` twice (the second label
  gets a 409).
- Fine-tuning: the 20-row minimum and the ~1,000-row caveat no longer read as
  contradicting each other.
- The package description says the same.

## 0.9.0

The integrations can report the hits they didn't serve. Until now they never
sent feedback, so audited and rejected hits made through them produced no
labels.

- `VerifiedCache` (LangChain) takes `judge=`, a function
  `judge(question, cached_answer, fresh_answer) -> bool | None`. When a hit is
  rejected or audited and your model answers instead, the fresh answer is
  judged when LangChain stores it, and the verdict is sent as feedback linked
  to that verdict (`verification_id`, or the result itself for a
  `LocalVerifier`). It runs in a background thread; judge and report errors
  are logged, not raised. `close()` waits for queued reports. These reports
  are sent with `label_method="judge"`: they train fine-tunes, but the
  service leaves them out of the audit risk bound, the audited CRC threshold
  and ACI.
- `feedback()` (`CacheVerifier` and `LocalVerifier`) takes
  `label_method="human"|"judge"`. It is sent only when `"judge"`, so
  existing calls send the same request as before.
- `CacheVerifierEvaluation.report_feedback` attaches the `verification_id` of
  the matching unserved hit (same query and cached answer) on its own, and
  takes an explicit `verification_id=`.

## 0.8.0

The integrations no longer switch your cache off during cold start. While a
workspace has no model of its own, `/v1/verify` rejects every call; an
integration sends every hit, so that rejected all of them, silently.

- `VerifiedCache` (LangChain) now serves cold-start hits exactly as the
  wrapped cache returned them, and logs the service's notice once. Pass
  `cold_start="reject"` for the old behavior.
- `CacheVerifierEvaluation` (GPTCache) takes `fallback=`, the evaluator it
  replaces (e.g. `SearchDistanceEvaluation()`): during cold start GPTCache
  decides with it exactly as before. Without a fallback, cold-start hits stay
  misses, now with a warning saying how to keep them. `direct_hit=` serves
  hits whose fallback score is at least that high without a verify call.
- `VerifyResult.cold_start`: True when no model decided the call.

## 0.7.1

README only, no code change, so the PyPI page matches the docs: the
`VerifyResult` table lists `audit`, `verification_id` and `decision_rule`;
the quickstart reports audited calls; certified thresholds are described as
informational, valid while traffic resembles the calibration data, and
covering only verified hits; the offline Health Check notes that the CLI
defaults to `ms_marco` while hosted fine-tunes default to `nli`; known limits
cover the stock model's MS MARCO training-data terms.

## 0.7.0

`entries_to_refresh()` lists the cache entries your feedback reported stale,
or wrong more often than right, and `resolve_entry(key)` marks one refreshed
(`GET /v1/monitor/entries-to-refresh`, every plan). `feedback()` (on both
`CacheVerifier` and `LocalVerifier`) takes `cache_entry_id`, your own key for
the entry, which the list hands back so you can refresh or drop it directly.

## 0.6.0

New `LocalVerifier` (`pip install "cacheverifier[local]"`, Managed plans):
scores gray-zone hits on your own machines with the model CacheVerifier
fine-tuned for you, deciding exactly as the hosted `/v1/verify` would. It
downloads the live model, checks it against reference verdicts from the
service before using it, switches to newer models as they go live, and, while
auditing is on, uploads each decision without the texts so audits and risk
monitoring keep working. Falls back to the hosted API until a model is ready.

`CacheVerifier.verify()` takes `similarity_score`, `cached_query` and
`runner_up_similarity_score` (all optional), which a fine-tuned model's joint
rules use; before this the client couldn't send them. `feedback()` takes
`cached_query` and `verification_id`. `VerifyResult` gains `decision_rule`,
`audit` and `verification_id`, which the API already returned.

The offline Health Check now truncates long inputs exactly as the service
does since its verifier-core 0.7.0: a long query next to a short answer keeps
the room the answer doesn't need, instead of being cut to half the budget.

## 0.5.0

New LangChain integration: `cacheverifier.integrations.langchain.VerifiedCache`
wraps any LangChain cache (e.g. `RedisSemanticCache`) and verifies each hit
before it is served; a rejected hit becomes a miss. Install with
`pip install "cacheverifier[langchain]"`.

`VerifyResult` gains two optional fields, both None unless the server sends
them:

- `notice`: the plain-language reason a call wasn't decided by a model (cold
  start), which the API already returned but the client dropped.
- `shadow`: on a cold-start call, a `ShadowVerdict` with what the shared stock
  model would have decided (`approved`, `score`, `threshold`, `latency_ms`).
  The call itself is still rejected, so this is a preview: your first calls
  on a new account show what the model thinks before anything is served.

## 0.4.1

`verify()` and `verify_batch()` now treat a **rate-limited 429** (one with a
`Retry-After` header) like a 5xx: they log a warning and return a `degraded`
result (`approved=False` by default, per `fail_open`) instead of raising
`CacheVerifierError`. A rate limit is transient load on your request path, so
it should fall through to your LLM like an outage rather than throw. A 429
*without* `Retry-After` means the monthly verify quota is used up and still
raises, as do other 4xx responses (bad key, bad request).
`CacheVerifierError` gains a `retry_after` attribute. Upgrade before the
hosted service switches its rate-limit response from 503 to the documented
429.

## 0.4.0

`cacheverifier healthcheck --base-model` picks the model the local Health
Check starts from: `ms_marco` (default, unchanged), `nli`, `multilingual` or
`multilingual_small` — the same choices as the hosted service's `base_model`
— or any Hugging Face model id / local model directory. Chinese and other
non-English traffic should use a multilingual base; the CLI now warns when
most of the input is CJK text and the base is English-only. The NLI base's
3-class head is scored `P(entailment) - P(contradiction)` for the stock
baseline and re-initialized to a single logit for fine-tuning, matching the
hosted service. `--emit-summary` records the base model (a local directory
is recorded only as "local directory").

## 0.3.1

`cacheverifier healthcheck` now actually fine-tunes. It passed no
`warmup_steps` to `CrossEncoder.fit`, whose default of 10000 kept a typical
run below a few percent of its learning rate, so `auc_tuned` came back equal
(or nearly equal) to `auc_baseline`. Warmup is now 10% of total steps and the
default is 3 epochs (`--epochs`), the same as the hosted service since
verifier-core 0.2.0. On a 500-row later holdout this took LmArena AUC from
0.903 to 0.932 and AmazonHelp from 0.551 to 0.700. Runs take about 3x as long.

## 0.3.0

Make the request-path defaults safe. `verify()` and `verify_batch()` now use a
separate **1s timeout** (`verify_timeout=`, vs the unchanged 10s `timeout=` for
control-plane calls), and on a timeout / connection error / 5xx they **fail
closed** instead of raising: you get a synthetic `VerifyResult` with
`degraded=True` and `approved=False` (fall through to your LLM). Pass
`fail_open=True` to have those cases return `approved=True` instead. 4xx
responses (bad key, bad request, rate limit) still raise `CacheVerifierError`.
`VerifyResult` gains a `degraded` field; `model_version` is
`"verify_unavailable"` on a synthesized result. The GPTCache adapter takes the
same `verify_timeout` / `fail_open` arguments and returns `0.0` (don't reuse) on
a verifier outage by default.

## 0.2.0

Add a `cacheverifier` console script with a `healthcheck` subcommand:
`cacheverifier healthcheck traffic.jsonl` runs the hosted Health Check
Report's stock-vs-fine-tuned held-out AUC evaluation (`POST /v1/finetune/dry-run`)
entirely offline — no queries or answers leave the machine. Needs the new
`healthcheck` extra (`pip install "cacheverifier[healthcheck]"`: torch,
sentence-transformers, numpy); the base client stays `httpx`-only.
`--emit-summary` writes an aggregate-only JSON file with no text.

## 0.1.0

Initial release: thin `httpx`-based client for `/v1/verify`, `/v1/verify/batch`,
`/v1/feedback`(`/batch`), fine-tune jobs + dry run, drift and gray-zone-threshold
monitoring, and usage/savings. GPTCache `SimilarityEvaluation` adapter under
`cacheverifier.integrations.gptcache`.

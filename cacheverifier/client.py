"""Thin Python client for the hosted CacheVerifier API (https://www.cacheverifier.com).

CacheVerifier does not run your semantic cache or do similarity search. Your
cache backend does its own lookup first; you call `verify()` only on the
candidates in the similarity "gray zone", where a plain threshold match
might be wrong. See https://www.cacheverifier.com/docs for the full API.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import httpx

DEFAULT_BASE_URL = "https://www.cacheverifier.com"
#: Timeout for control-plane calls (feedback, fine-tuning, monitoring, usage).
#: These are not on your request path, so they get room to breathe.
DEFAULT_TIMEOUT = 10.0
#: Timeout for ``verify()`` / ``verify_batch()`` -- these ARE on your request
#: path. Warm calls are tens of milliseconds server-side; 1s leaves headroom
#: for the network round trip and a cold model load after a deploy while still
#: bounding the damage when the service is actually unreachable.
DEFAULT_VERIFY_TIMEOUT = 1.0

#: model_version on a synthetic result returned when the verify call itself
#: failed (timeout / connection error / 5xx) and the client fell back.
VERIFY_UNAVAILABLE = "verify_unavailable"

#: model_version prefix the API uses when no model ran because the workspace
#: is still in cold start ("cold_start_fail_closed" / "cold_start_auto_pending").
COLD_START_PREFIX = "cold_start_"

_log = logging.getLogger(__name__)

__all__ = [
    "COLD_START_PREFIX",
    "DEFAULT_BASE_URL",
    "DEFAULT_TIMEOUT",
    "DEFAULT_VERIFY_TIMEOUT",
    "VERIFY_UNAVAILABLE",
    "CacheVerifier",
    "CacheVerifierError",
    "VerifyResult",
]


class CacheVerifierError(RuntimeError):
    """Raised for any non-2xx response from the API.

    `status_code` is the HTTP status; `detail` is the server's error message
    (the JSON body's `detail` field when present, otherwise the raw text);
    `retry_after` is the response's `Retry-After` header, if it sent one.
    """

    def __init__(self, status_code: int, detail: str, retry_after: str | None = None) -> None:
        super().__init__(f"CacheVerifier API error {status_code}: {detail}")
        self.status_code = status_code
        self.detail = detail
        self.retry_after = retry_after


@dataclass(frozen=True)
class ShadowVerdict:
    """What the shared stock model would have decided for a cold-start call.

    Only a preview: during cold start the call itself is always rejected
    (`VerifyResult.approved` is False). The stock model hasn't been checked
    against your data, so run a Health Check before relying on it.
    """

    approved: bool
    score: float
    threshold: float
    latency_ms: float
    model_version: str = "stock"

    @classmethod
    def _from_json(cls, d: dict[str, Any]) -> ShadowVerdict:
        return cls(
            approved=bool(d["approved"]),
            score=float(d["score"]),
            threshold=float(d["threshold"]),
            latency_ms=float(d["latency_ms"]),
            model_version=str(d.get("model_version", "stock")),
        )


@dataclass(frozen=True)
class VerifyResult:
    """One `/v1/verify` decision.

    - `approved`: serve the cached answer (True) or fall through to your LLM (False).
    - `score`: the verifier's raw score for this pair; `approved` is `score >= threshold`.
    - `threshold`: the cutoff this call was decided against (tenant-specific once
      you've fine-tuned; 0.0 on the shared stock model).
    - `model_version`: `"stock"`, `"v<id>"` for a fine-tuned model,
      `"cold_start_fail_closed"` / `"cold_start_auto_pending"` when no model ran
      (see `cold_start_mode`), or `"verify_unavailable"` on a synthetic
      fallback result (see `degraded`).
    - `latency_ms`: server-side model inference time, not round-trip time.
    - `degraded`: True when the verify call failed (timeout / connection error /
      5xx / rate-limited 429) and this result was synthesized by the client
      rather than returned by the API. `approved` then reflects the client's `fail_open` setting
      (default `False` -> `approved=False`, i.e. fall through to your LLM).
    - `notice`: a plain-language reason when no model decided the call (cold
      start); None otherwise.
    - `cold_start` (property): True when no model decided the call, i.e.
      `model_version` is `"cold_start_..."`.
    - `shadow`: on a cold-start call, what the shared stock model would have
      decided (a `ShadowVerdict`); None otherwise, and on servers that don't
      send it.
    - `decision_rule`: `"threshold"`, `"joint"` / `"joint_gap"` (a fitted rule
      that also used your similarity scores), `"aci"`, or `"cold_start"`.
    - `audit`: this approval was drawn for a randomized audit, so `approved`
      is False: call your LLM, serve its answer, and report whether the
      cached answer matched with `feedback(..., verification_id=...)`.
    - `verification_id`: set while auditing is on; pass it to `feedback()`.
      From `LocalVerifier` it is None until the decision has been uploaded:
      pass the result itself as `feedback(..., result=r)` instead.
    """

    approved: bool
    score: float
    threshold: float
    model_version: str
    latency_ms: float
    degraded: bool = False
    notice: str | None = None
    shadow: ShadowVerdict | None = None
    decision_rule: str | None = None
    audit: bool = False
    verification_id: int | None = None
    local_decision: str | None = None
    """`LocalVerifier` only: its handle for this decision until upload."""

    @property
    def cold_start(self) -> bool:
        """True when no model decided this call: the workspace has no model
        of its own yet and runs fail-closed, so `approved` is always False
        and `notice` says what to do next. A verdict from the shared stock
        model is not a cold start in this sense: a model did run."""
        return self.model_version.startswith(COLD_START_PREFIX)

    @classmethod
    def _from_json(cls, d: dict[str, Any]) -> VerifyResult:
        shadow = d.get("shadow")
        return cls(
            approved=bool(d["approved"]),
            score=float(d["score"]),
            threshold=float(d["threshold"]),
            model_version=str(d["model_version"]),
            latency_ms=float(d["latency_ms"]),
            notice=d.get("notice"),
            shadow=ShadowVerdict._from_json(shadow) if shadow else None,
            decision_rule=d.get("decision_rule"),
            audit=bool(d.get("audit", False)),
            verification_id=d.get("verification_id"),
        )


class CacheVerifier:
    """Client for the hosted CacheVerifier API.

        from cacheverifier import CacheVerifier

        cv = CacheVerifier(api_key="cv_...")
        result = cv.verify("can I change my flight date", "You can change your seat until check-in closes.")
        if result.approved:
            ...  # serve the cached answer
        else:
            ...  # fall through to your LLM

    Usable as a context manager (`with CacheVerifier(...) as cv:`) to close
    the underlying HTTP connection pool deterministically.

    Because `verify()` sits on your request path, it is treated differently
    from every other call:

    - `verify_timeout` (default 1s, vs 10s for everything else) bounds how long
      a slow or overloaded verifier can stall your request.
    - On a timeout, connection error, 5xx, or a rate-limited 429 (one with a
      `Retry-After` header), `verify()` does not raise -- it logs a warning and
      returns a synthetic `VerifyResult` with `degraded=True`.
      `fail_open=False` (the default) makes that result `approved=False` so you
      fall through to your LLM; `fail_open=True` makes it `approved=True` so
      you serve the cached answer anyway. Other 4xx responses still raise
      `CacheVerifierError`: a bad key, a bad request, or a 429 without
      `Retry-After`, which means your monthly verify quota is used up.
    """

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = DEFAULT_TIMEOUT,
        verify_timeout: float = DEFAULT_VERIFY_TIMEOUT,
        fail_open: bool = False,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("api_key is required -- get one at https://www.cacheverifier.com")
        self._verify_timeout = verify_timeout
        self._fail_open = fail_open
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"X-API-Key": api_key, "User-Agent": _user_agent()},
            timeout=timeout,
            transport=transport,
        )

    # -- lifecycle ---------------------------------------------------------

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> CacheVerifier:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    # -- core: verify ----------------------------------------------------

    def verify(
        self,
        query: str,
        candidate_answer: str,
        *,
        similarity_score: float | None = None,
        cached_query: str | None = None,
        runner_up_similarity_score: float | None = None,
    ) -> VerifyResult:
        """Approve or reject one gray-zone cache hit. `POST /v1/verify`.

        The optional arguments are what your cache lookup already knows:
        the hit's similarity score, the cached entry's own original query,
        and the second-best match's similarity. A fine-tuned model uses them
        when it learned a rule from them; they never hurt otherwise.

        On a timeout / connection error / 5xx / rate-limited 429 this returns a synthetic
        `VerifyResult` (`degraded=True`, `approved` per `fail_open`) instead of
        raising -- the verifier being unreachable should degrade to a normal
        cache miss, not an exception on your request path.
        """
        payload = {"query": query, "candidate_answer": candidate_answer}
        payload.update(
            _drop_none(
                similarity_score=similarity_score,
                cached_query=cached_query,
                runner_up_similarity_score=runner_up_similarity_score,
            )
        )
        data = self._verify_call("/v1/verify", payload)
        if data is None:
            return self._degraded_result()
        return VerifyResult._from_json(data)

    def verify_batch(self, pairs: Sequence[tuple[str, str]]) -> list[VerifyResult]:
        """Verify many `(query, candidate_answer)` pairs in one request and
        one batched forward pass. `POST /v1/verify/batch` (max 100 items).

        Useful when your own retrieval returns several close candidates:
        send them in rank order and take the first `approved` one.

        Degrades the same way as `verify()`: on failure every pair comes back
        as a `degraded` result rather than the call raising. A large batch may
        need `verify_timeout` raised above the 1s default.
        """
        items = [{"query": q, "candidate_answer": a} for q, a in pairs]
        data = self._verify_call("/v1/verify/batch", {"items": items})
        if data is None:
            return [self._degraded_result() for _ in items]
        return [VerifyResult._from_json(r) for r in data["results"]]

    # -- verify plumbing: tight timeout + fail-open/closed fallback --------

    def _verify_call(self, path: str, payload: dict[str, Any]) -> Any | None:
        """POST a verify request with the request-path timeout. Returns the
        parsed body, or None to signal "unavailable, fall back" on a
        timeout / connection error / 5xx / 429 with `Retry-After`. Other 4xx
        still raises: a bad key or request is a bug to fix, and a 429 without
        `Retry-After` is the monthly quota running out, which needs a decision
        (top up or subscribe), not a silent month of fallbacks. A rate limit is
        transient load and should degrade like an outage instead.
        """
        try:
            return self._post(path, json=payload, timeout=self._verify_timeout)
        except httpx.TransportError as exc:
            self._warn_degraded(path, exc)
        except CacheVerifierError as exc:
            rate_limited = exc.status_code == 429 and exc.retry_after is not None
            if exc.status_code < 500 and not rate_limited:
                raise
            self._warn_degraded(path, exc)
        return None

    def _warn_degraded(self, path: str, exc: Exception) -> None:
        _log.warning(
            "cacheverifier: %s unavailable (%s) -- failing %s",
            path,
            exc,
            "open" if self._fail_open else "closed",
        )

    def _degraded_result(self) -> VerifyResult:
        return VerifyResult(
            approved=self._fail_open,
            score=0.0,
            threshold=0.0,
            model_version=VERIFY_UNAVAILABLE,
            latency_ms=0.0,
            degraded=True,
        )

    # -- feedback ------------------------------------------------------

    def feedback(
        self,
        query: str,
        candidate_answer: str,
        was_correct: bool,
        *,
        similarity_score: float | None = None,
        cached_query: str | None = None,
        verification_id: int | None = None,
        cache_entry_id: str | None = None,
        stale: bool = False,
        label_method: str = "human",
        near_miss: bool = False,
        idempotency_key: str | None = None,
    ) -> int:
        """Record whether a served (or considered) hit was actually correct.
        Returns the created row id. `POST /v1/feedback`.

        This is the ground-truth signal fine-tuning and drift monitoring
        learn from -- you supply it from a thumbs-down, a reopened ticket,
        manual review, etc.

        - `similarity_score`: your cache backend's own score for this
          candidate, if you still have it. Only used by
          `gray_zone_threshold()`; safe to omit.
        - `cached_query`: the cached entry's own original query, if you have it.
        - `verification_id`: from the `VerifyResult` this feedback is about
          (always for an `audit` result) -- it ties the label to that verdict.
        - `cache_entry_id`: your own key for the cache entry the answer came
          from; `entries_to_refresh()` hands it back.
        - `stale`: set instead of a bare `was_correct=False` when the answer
          is wrong ONLY because a fact changed (price, date, ...), not a
          semantic mismatch. Stale rows are excluded from training and drift.
        - `label_method`: `"human"` (default: a person, or a signal you vouch
          for) or `"judge"` (an automatic check decided `was_correct`). Judge
          labels train fine-tunes but are left out of the certified numbers
          (audit risk bound, audited CRC threshold, ACI).
        - `near_miss`: set for a pair your cache did NOT serve -- its nearest
          entry was below your tau_low (down to about 0.6 similarity), your
          model answered, and you labelled the neighbour anyway. Used only
          as extra fine-tune training data, never for thresholds, monitoring
          or certified numbers. Label these for real: marking them all wrong
          without checking makes the verifier worse. Can't be combined with
          `verification_id` or `stale`.
        - `idempotency_key`: pass a stable key to make retries safe.
        """
        if label_method not in ("human", "judge"):
            raise ValueError(f'label_method must be "human" or "judge", got {label_method!r}')
        if near_miss and (verification_id is not None or stale):
            raise ValueError("near_miss marks a pair that was never served; it can't carry verification_id or stale")
        payload: dict[str, Any] = {
            "query": query,
            "candidate_answer": candidate_answer,
            "was_correct": was_correct,
            "stale": stale,
        }
        if label_method != "human":
            payload["label_method"] = label_method
        if near_miss:
            payload["near_miss"] = True
        payload.update(
            _drop_none(
                similarity_score=similarity_score,
                cached_query=cached_query,
                verification_id=verification_id,
                cache_entry_id=cache_entry_id,
            )
        )
        headers = {"Idempotency-Key": idempotency_key} if idempotency_key else None
        return int(self._post("/v1/feedback", json=payload, headers=headers)["id"])

    def feedback_batch(self, items: Iterable[dict[str, Any]]) -> list[int]:
        """Bulk-upload feedback rows (max 500). Each item is a dict with
        `query`, `candidate_answer`, `was_correct`, and optionally
        `similarity_score` / `cached_query` / `cache_entry_id` / `stale` /
        `label_method` / `near_miss` (see `feedback`).
        Returns the created row ids.
        `POST /v1/feedback/batch`.
        """
        data = self._post("/v1/feedback/batch", json={"items": list(items)})
        return [int(i) for i in data["ids"]]

    # -- fine-tuning -------------------------------------------------

    def finetune(self, *, target_risk: float | None = None, cost_ratio: float | None = None) -> dict[str, Any]:
        """Kick off fine-tuning on all feedback submitted so far. Returns the
        job (poll `get_finetune_job(job['id'])` for completion + AUC).
        `POST /v1/finetune/jobs`.

        - `target_risk`: e.g. `0.01` to also certify a threshold at 1%
          false-reuse risk via Conformal Risk Control.
        - `cost_ratio`: pick the live threshold by cost (how many times more
          a wrong reuse costs than a miss) instead of the default Youden's J.
        """
        return self._post("/v1/finetune/jobs", params=_drop_none(target_risk=target_risk, cost_ratio=cost_ratio))

    def dry_run(
        self,
        examples: Sequence[dict[str, Any]],
        *,
        target_risk: float | None = None,
        cost_ratio: float | None = None,
    ) -> dict[str, Any]:
        """Baseline-vs-fine-tuned AUC on `examples` given directly here --
        nothing is written to your feedback history and no model is
        deployed. Each example is a dict with `query`, `candidate_answer`,
        `was_correct` (and optional `stale`). `POST /v1/finetune/dry-run`.
        """
        return self._post(
            "/v1/finetune/dry-run",
            json={"examples": list(examples)},
            params=_drop_none(target_risk=target_risk, cost_ratio=cost_ratio),
        )

    def get_finetune_job(self, job_id: int) -> dict[str, Any]:
        """`GET /v1/finetune/jobs/{id}`."""
        return self._get(f"/v1/finetune/jobs/{job_id}")

    def list_finetune_jobs(self) -> list[dict[str, Any]]:
        """`GET /v1/finetune/jobs`."""
        return self._get("/v1/finetune/jobs")

    def activate_model_version(self, model_version_id: int) -> dict[str, Any]:
        """Promote a model that finished as `held_for_review`.
        `POST /v1/finetune/model-versions/{id}/activate`.
        """
        return self._post(f"/v1/finetune/model-versions/{model_version_id}/activate")

    # -- monitoring / usage ----------------------------------------

    def drift_status(self) -> dict[str, Any]:
        """`GET /v1/monitor/drift-status` (needs an active fine-tuned model)."""
        return self._get("/v1/monitor/drift-status")

    def gray_zone_threshold(self) -> dict[str, Any]:
        """Recommend a tau_high for YOUR cache backend, replaying feedback
        rows that included `similarity_score`. `GET /v1/monitor/gray-zone-threshold`.
        """
        return self._get("/v1/monitor/gray-zone-threshold")

    def entries_to_refresh(self) -> list[dict[str, Any]]:
        """Cache entries your feedback reported stale, or wrong more often
        than right -- refresh or drop them, then `resolve_entry(e["key"])`.
        Each has `key`, `cache_entry_id` (if you sent one), `reason`
        (`"stale"` / `"often_wrong"`), the answer, report counts and sample
        queries. `GET /v1/monitor/entries-to-refresh`.
        """
        return list(self._get("/v1/monitor/entries-to-refresh")["entries"])

    def resolve_entry(self, key: str) -> dict[str, Any]:
        """Mark an entry refreshed: earlier feedback stops counting toward it.
        `POST /v1/monitor/entries-to-refresh/{key}/resolve`.
        """
        return self._post(f"/v1/monitor/entries-to-refresh/{key}/resolve")

    def usage(self) -> dict[str, Any]:
        """`GET /v1/usage/status`."""
        return self._get("/v1/usage/status")

    def savings(self) -> dict[str, Any]:
        """This period's estimated LLM calls and wrong hits avoided.
        `GET /v1/usage/savings`.
        """
        return self._get("/v1/usage/savings")

    # -- plumbing ----------------------------------------------------

    def _get(self, path: str) -> Any:
        return self._unwrap(self._client.get(path))

    def _post(
        self,
        path: str,
        *,
        json: Any | None = None,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> Any:
        # httpx treats timeout=None as "no timeout" -- only pass it through
        # when a caller (verify) explicitly asked for a per-request value.
        extra: dict[str, Any] = {"timeout": timeout} if timeout is not None else {}
        return self._unwrap(
            self._client.post(path, json=json, params=params or None, headers=headers, **extra)
        )

    @staticmethod
    def _unwrap(resp: httpx.Response) -> Any:
        if resp.is_success:
            return resp.json()
        detail: str
        try:
            body = resp.json()
            detail = body["detail"] if isinstance(body, dict) and "detail" in body else resp.text
        except ValueError:
            detail = resp.text
        raise CacheVerifierError(resp.status_code, str(detail), resp.headers.get("retry-after"))


def _drop_none(**kwargs: Any) -> dict[str, Any]:
    return {k: v for k, v in kwargs.items() if v is not None}


def _user_agent() -> str:
    from cacheverifier import __version__

    return f"cacheverifier-python/{__version__} httpx/{httpx.__version__}"

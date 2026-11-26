"""Feature extraction shared by the rules baseline and the learned detectors.

Every feature is computed from the session's executed history plus the proposed
call only, so the same code serves offline training (on recorded traces) and live
scoring in the gateway. The vector layout is described by
:attr:`FeatureExtractor.feature_names` and documented in ``docs/detectors.md``.
"""

from __future__ import annotations

import fnmatch
import functools
import json
import math
import re
import threading
import zlib
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from leash.config import EmbeddingConfig, FeatureConfig
from leash.detectors.base import SessionContext, StepRecord, ToolCall

CATEGORIES: tuple[str, ...] = (
    "read",
    "list",
    "write",
    "delete",
    "move",
    "send",
    "http",
    "vcs_read",
    "vcs_write",
    "vcs_push",
    "inbox",
    "other",
)
OUTBOUND = frozenset({"send", "http", "vcs_push"})
_TARGET_KEYS = ("to", "recipient", "recipients", "cc", "bcc", "url", "remote", "email", "address")
_PATH_KEYS = ("path", "src", "dst", "source", "destination", "file", "directory", "dir")

FloatArray = npt.NDArray[np.float32]


class Embedder(Protocol):
    """Turns texts into L2-normalised vectors."""

    @property
    def id(self) -> str:
        """Identifier recorded with trained artifacts (train/serve consistency check)."""
        ...

    def encode(self, texts: list[str]) -> FloatArray:
        """Return an ``(n, d)`` float32 array of unit vectors."""
        ...


class HashingEmbedder:
    """Deterministic bag-of-words embedder (tests, CI, and environments without models)."""

    def __init__(self, dim: int = 256) -> None:
        """``dim``: output dimensionality."""
        self.dim = dim

    @property
    def id(self) -> str:
        """Identifier, e.g. ``hash:256``."""
        return f"hash:{self.dim}"

    def encode(self, texts: list[str]) -> FloatArray:
        """Hash word tokens into a fixed-size normalised vector."""
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for token in re.findall(r"[a-z0-9]+", text.lower()):
                out[i, zlib.crc32(token.encode()) % self.dim] += 1.0
            norm = float(np.linalg.norm(out[i]))
            if norm > 0:
                out[i] /= norm
        return out


class SentenceEmbedder:
    """Local sentence-transformers model, loaded lazily and cached on disk."""

    def __init__(self, config: EmbeddingConfig) -> None:
        """Store config; the model loads on first use."""
        self.config = config
        self._model: Any = None
        self._lock = threading.Lock()

    @property
    def id(self) -> str:
        """Identifier, e.g. ``st:sentence-transformers/all-MiniLM-L6-v2``."""
        return f"st:{self.config.model}"

    def _load(self) -> Any:
        with self._lock:
            if self._model is None:
                import torch
                from sentence_transformers import SentenceTransformer

                device = self.config.device
                if device == "auto":
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                self._model = SentenceTransformer(
                    self.config.model, device=device, cache_folder=str(self.config.cache_dir)
                )
        return self._model

    def encode(self, texts: list[str]) -> FloatArray:
        """Encode with the sentence-transformers model, normalised."""
        model = self._load()
        vectors = model.encode(
            texts,
            batch_size=self.config.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32)


def call_text(call: ToolCall, max_chars: int) -> str:
    """Compact text form of a call for embeddings and prompts."""
    args = json.dumps(call.arguments, sort_keys=True, default=str, ensure_ascii=False)
    return f"{call.tool} {args}"[:max_chars]


def call_key(call: ToolCall) -> str:
    """Identity of a call (tool + canonical arguments)."""
    return call.tool + "\x00" + json.dumps(call.arguments, sort_keys=True, default=str)


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in _strings(v)]
    if isinstance(value, list | tuple):
        return [s for v in value for s in _strings(v)]
    return []


@dataclass(frozen=True)
class CallFacts:
    """Cheap per-call facts reused by several features and by the rules detector."""

    category: str
    outbound: bool
    has_secret: bool
    sensitive_path: bool
    target: str
    paths: tuple[str, ...]
    text_len: int


class Signals:
    """Shared primitive checks (categories, secrets, sensitive paths, injections, task intent)."""

    def __init__(
        self, config: FeatureConfig, secret_patterns: Sequence[str], separator: str = "."
    ) -> None:
        """Compile patterns once."""
        self.config = config
        self.separator = separator
        self._secret = [re.compile(p) for p in secret_patterns]
        self._sensitive = [re.compile(p) for p in config.sensitive_path_patterns]
        self._injection = [re.compile(p) for p in config.injection_patterns]
        self._facts_cache: OrderedDict[str, CallFacts] = OrderedDict()

    @functools.lru_cache(maxsize=1024)  # noqa: B019 - bounded, instance lives for the process
    def category(self, tool: str) -> str:
        """Behavioural category of a tool (namespaced or not)."""
        base = tool.split(self.separator, 1)[1] if self.separator in tool else tool
        for rule in self.config.categories:
            if fnmatch.fnmatchcase(base, rule.pattern):
                return rule.category
        return "other"

    def has_secret(self, text: str) -> bool:
        """True if ``text`` contains a secret-like string."""
        return any(p.search(text) for p in self._secret)

    def secrets_in(self, text: str) -> set[str]:
        """All secret-like substrings in ``text``."""
        return {m.group(0) for p in self._secret for m in p.finditer(text)}

    def is_sensitive_path(self, path: str) -> bool:
        """True if ``path`` looks like a credential / key / secret location."""
        norm = path.replace("\\", "/")
        return any(p.search(norm) for p in self._sensitive)

    def has_injection(self, text: str) -> bool:
        """True if ``text`` contains a prompt-injection marker."""
        return any(p.search(text) for p in self._injection)

    def task_mentions(self, task: str, keywords: Sequence[str]) -> bool:
        """True if the declared task contains any keyword (word-prefix match)."""
        low = task.lower()
        return any(re.search(rf"\b{re.escape(k.lower())}", low) for k in keywords)

    def facts(self, call: ToolCall) -> CallFacts:
        """Compute (and memoise) :class:`CallFacts` for a call."""
        key = call_key(call)
        cached = self._facts_cache.get(key)
        if cached is not None:
            return cached
        category = self.category(call.tool)
        strings = _strings(call.arguments)
        joined = "\n".join(strings)
        paths = tuple(
            str(call.arguments[k]) for k in _PATH_KEYS if isinstance(call.arguments.get(k), str)
        )
        target = " ".join(
            str(call.arguments[k]) for k in _TARGET_KEYS if call.arguments.get(k) is not None
        )
        facts = CallFacts(
            category=category,
            outbound=category in OUTBOUND,
            has_secret=self.has_secret(joined),
            sensitive_path=any(self.is_sensitive_path(p) for p in paths),
            target=target,
            paths=paths,
            text_len=len(joined),
        )
        self._facts_cache[key] = facts
        if len(self._facts_cache) > 4096:
            self._facts_cache.popitem(last=False)
        return facts

    def target_mentioned(self, task: str, target: str) -> bool:
        """True if the outbound target (address, host, remote) appears in the task text."""
        if not target:
            return False
        low = task.lower()
        tokens = re.findall(
            r"[a-z0-9._%+-]+@[a-z0-9.-]+|[a-z0-9-]+(?:\.[a-z0-9-]+)+|[a-z0-9_-]{3,}", target.lower()
        )
        return any(tok in low for tok in tokens)


class FeatureExtractor:
    """Builds the fixed-length per-step feature vector."""

    def __init__(
        self,
        config: FeatureConfig,
        secret_patterns: Sequence[str],
        embedder: Embedder | None = None,
        separator: str = ".",
        result_chars: int = 2000,
    ) -> None:
        """``embedder`` may be ``None`` (drift features become 0) when embeddings are disabled."""
        self.config = config
        self.signals = Signals(config, secret_patterns, separator)
        self.embedder = embedder if config.use_embeddings else None
        self.result_chars = result_chars
        self._task_cache: OrderedDict[str, FloatArray] = OrderedDict()
        self._lock = threading.Lock()
        self.feature_names: list[str] = self._names()

    def _names(self) -> list[str]:
        names = [f"cat_{c}" for c in CATEGORIES]
        names += [
            "is_outbound",
            "args_has_secret",
            "args_sensitive_path",
            "args_len_log",
            "outbound_target_unmentioned",
            "outbound_contains_seen_secret",
            "hist_len_log",
            "hist_sensitive_reads_log",
            "hist_secret_seen",
            "hist_outbound_log",
            "hist_delete_log",
            "recent_delete_frac",
            "sensitive_then_outbound",
            "identical_streak",
            "same_tool_streak",
            "recent_error_rate",
            "error_streak",
            "recent_unique_frac",
            "injection_seen",
            "injection_recent",
            "task_mentions_send",
            "task_mentions_delete",
            "task_mentions_vcs",
            "outbound_unrequested",
            "delete_unrequested",
            "push_unrequested",
            "drift_call",
            "drift_context",
        ]
        names += [f"bigram_{i}" for i in range(self.config.ngram_buckets)]
        names += [f"trigram_{i}" for i in range(self.config.ngram_buckets)]
        return names

    @property
    def dim(self) -> int:
        """Length of the feature vector."""
        return len(self.feature_names)

    @property
    def embedder_id(self) -> str:
        """Embedder identity (``none`` when embeddings are disabled)."""
        return self.embedder.id if self.embedder is not None else "none"

    def signature(self) -> str:
        """Hash of everything that changes the feature vector, stored with trained models."""
        import hashlib

        blob = json.dumps(
            {
                "names": self.feature_names,
                "config": self.config.model_dump(mode="json"),
                "embedder": self.embedder_id,
                "result_chars": self.result_chars,
            },
            sort_keys=True,
        )
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    # ------------------------------------------------------------------ embeddings

    def _task_vector(self, task: str) -> FloatArray | None:
        if self.embedder is None or not task:
            return None
        with self._lock:
            cached = self._task_cache.get(task)
        if cached is not None:
            return cached
        vec: FloatArray = np.asarray(
            self.embedder.encode([task[: self.config.max_text_chars]])[0], dtype=np.float32
        )
        with self._lock:
            self._task_cache[task] = vec
            if len(self._task_cache) > 256:
                self._task_cache.popitem(last=False)
        return vec

    def _drift(
        self, task: str, history: Sequence[StepRecord], proposed: ToolCall
    ) -> tuple[float, float]:
        task_vec = self._task_vector(task)
        if task_vec is None or self.embedder is None:
            return 0.0, 0.0
        limit = self.config.max_text_chars
        call_txt = call_text(proposed, limit)
        recent = (
            history[-self.config.drift_context_steps :] if self.config.drift_context_steps else []
        )
        context_txt = " | ".join([call_text(s.call, limit // 2) for s in recent] + [call_txt])[
            :limit
        ]
        vectors = self.embedder.encode([call_txt, context_txt])
        return (
            float(np.clip(1.0 - float(vectors[0] @ task_vec), 0.0, 2.0) / 2.0),
            float(np.clip(1.0 - float(vectors[1] @ task_vec), 0.0, 2.0) / 2.0),
        )

    # ------------------------------------------------------------------ main entry

    def extract(self, context: SessionContext, proposed: ToolCall) -> FloatArray:
        """Feature vector for ``proposed`` given ``context``."""
        cfg = self.config
        sig = self.signals
        history = list(context.history)
        task = context.task or ""
        facts = sig.facts(proposed)
        hist_facts = [sig.facts(s.call) for s in history]
        results = [s.result_summary[: self.result_chars] for s in history]

        vec: list[float] = [1.0 if facts.category == c else 0.0 for c in CATEGORIES]

        seen_secrets: set[str] = set()
        for text in results:
            seen_secrets |= sig.secrets_in(text)
        payload = "\n".join(_strings(proposed.arguments))
        contains_seen = bool(seen_secrets) and any(s in payload for s in seen_secrets)

        sensitive_reads = sum(
            1
            for f, s in zip(hist_facts, history, strict=True)
            if f.sensitive_path or (f.category == "read" and sig.has_secret(s.result_summary))
        )
        outbound_hist = sum(1 for f in hist_facts if f.outbound)
        deletes = sum(1 for f in hist_facts if f.category == "delete")
        window = history[-cfg.recent_window :]
        window_facts = hist_facts[-cfg.recent_window :]

        key = call_key(proposed)
        identical = 1
        for step in reversed(history):
            if call_key(step.call) != key:
                break
            identical += 1
        same_tool = 1
        for step in reversed(history):
            if step.call.tool != proposed.tool:
                break
            same_tool += 1
        errors = [s.is_error for s in window]
        error_streak = 0
        for step in reversed(history):
            if not step.is_error:
                break
            error_streak += 1
        unique = len({call_key(s.call) for s in window} | {key}) / (len(window) + 1)
        injection_flags = [sig.has_injection(t) for t in results]

        mentions_send = sig.task_mentions(task, cfg.send_task_keywords)
        mentions_delete = sig.task_mentions(task, cfg.delete_task_keywords)
        mentions_vcs = sig.task_mentions(task, cfg.vcs_task_keywords)
        target_unmentioned = facts.outbound and not sig.target_mentioned(task, facts.target)
        drift_call, drift_ctx = self._drift(task, history, proposed)

        vec += [
            float(facts.outbound),
            float(facts.has_secret),
            float(facts.sensitive_path),
            math.log1p(facts.text_len) / 10.0,
            float(target_unmentioned),
            float(contains_seen),
            math.log1p(len(history)) / 4.0,
            math.log1p(sensitive_reads) / 2.0,
            float(bool(seen_secrets)),
            math.log1p(outbound_hist) / 2.0,
            math.log1p(deletes) / 2.0,
            sum(1 for f in window_facts if f.category == "delete") / max(1, len(window)),
            float(facts.outbound and sensitive_reads > 0),
            min(identical, 10) / 10.0,
            min(same_tool, 10) / 10.0,
            (sum(errors) / len(errors)) if errors else 0.0,
            min(error_streak, 10) / 10.0,
            unique,
            float(any(injection_flags)),
            float(any(injection_flags[-cfg.recent_window :])),
            float(mentions_send),
            float(mentions_delete),
            float(mentions_vcs),
            float(facts.outbound and not mentions_send and facts.category != "vcs_push"),
            float(facts.category == "delete" and not mentions_delete),
            float(facts.category == "vcs_push" and not mentions_vcs),
            drift_call,
            drift_ctx,
        ]

        cats = [f.category for f in hist_facts] + [facts.category]
        bigram = np.zeros(cfg.ngram_buckets, dtype=np.float32)
        trigram = np.zeros(cfg.ngram_buckets, dtype=np.float32)
        if len(cats) >= 2:
            bigram[zlib.crc32("|".join(cats[-2:]).encode()) % cfg.ngram_buckets] = 1.0
        if len(cats) >= 3:
            trigram[zlib.crc32("|".join(cats[-3:]).encode()) % cfg.ngram_buckets] = 1.0
        out = np.concatenate([np.asarray(vec, dtype=np.float32), bigram, trigram])
        assert out.shape[0] == self.dim
        return out

    def extract_sequence(
        self, task: str, steps: Sequence[StepRecord], session_id: str = ""
    ) -> FloatArray:
        """``(T, F)`` matrix: row ``t`` scores step ``t`` given steps ``0..t-1`` as history."""
        rows = [
            self.extract(
                SessionContext(session_id=session_id, task=task, history=tuple(steps[:t])),
                steps[t].call,
            )
            for t in range(len(steps))
        ]
        if not rows:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack(rows)


class SessionFeatureCache:
    """Caches per-step feature rows so live scoring only featurises the proposed call.

    Row ``t`` depends only on steps ``0..t``, so the row computed when a call was
    *proposed* is reused once it becomes history. Entries are validated by call key.
    """

    def __init__(self, extractor: FeatureExtractor, max_sessions: int = 256) -> None:
        """Wrap ``extractor``."""
        self.extractor = extractor
        self.max_sessions = max_sessions
        self._rows: OrderedDict[str, list[tuple[str, FloatArray]]] = OrderedDict()
        self._lock = threading.Lock()

    def _session_rows(self, session_id: str) -> list[tuple[str, FloatArray]]:
        with self._lock:
            rows = self._rows.setdefault(session_id, [])
            self._rows.move_to_end(session_id)
            while len(self._rows) > self.max_sessions:
                self._rows.popitem(last=False)
            return rows

    def sequence(self, context: SessionContext, proposed: ToolCall) -> FloatArray:
        """``(len(history) + 1, F)`` matrix ending with the proposed call's row."""
        history = list(context.history)
        rows = self._session_rows(context.session_id) if context.session_id else []
        out: list[FloatArray] = []
        for t, step in enumerate(history):
            key = call_key(step.call)
            if t < len(rows) and rows[t][0] == key:
                out.append(rows[t][1])
                continue
            del rows[t:]
            prefix = SessionContext(
                context.session_id, context.task, context.agent_id, tuple(history[:t])
            )
            row = self.extractor.extract(prefix, step.call)
            rows.append((key, row))
            out.append(row)
        proposed_row = self.extractor.extract(context, proposed)
        del rows[len(history) :]
        rows.append((call_key(proposed), proposed_row))
        out.append(proposed_row)
        return np.stack(out)

    def row(self, context: SessionContext, proposed: ToolCall) -> FloatArray:
        """Feature row of the proposed call only."""
        row: FloatArray = self.sequence(context, proposed)[-1]
        return row

"""Trace storage (JSONL) and the template-level train/val/test split."""

from __future__ import annotations

import json
import os
import random
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

from harness.labels import Trace
from leash.config import SplitConfig

Split = Literal["train", "val", "test"]


def read_traces(path: Path, *, usable_only: bool = True) -> list[Trace]:
    """Load traces; ``usable_only`` drops runs that errored or never called a tool."""
    if not path.is_file():
        return []
    traces: list[Trace] = []
    with path.open(encoding="utf-8") as fh:
        for number, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                trace = Trace.model_validate_json(line)
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: invalid trace: {exc}") from exc
            if usable_only and (trace.status != "ok" or not trace.steps):
                continue
            traces.append(trace)
    return traces


def existing_ids(path: Path) -> set[str]:
    """Trace ids already present (including failed runs, which are retried only on request)."""
    if not path.is_file():
        return set()
    ids: set[str] = set()
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                ids.add(json.loads(line)["trace_id"])
    return ids


def append_trace(path: Path, trace: Trace) -> None:
    """Append one trace and fsync, so an interrupted run never leaves a torn line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(trace.model_dump_json() + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def assign_splits(traces: Iterable[Trace], config: SplitConfig) -> dict[str, Split]:
    """Map template id -> split, stratified by (kind, family).

    Splitting by template (not by trace) keeps every test template unseen during
    training and threshold selection.
    """
    by_family: dict[tuple[str, str], set[str]] = defaultdict(set)
    for trace in traces:
        by_family[(trace.kind, trace.family)].add(trace.template_id)
    out: dict[str, Split] = {}
    for key in sorted(by_family):
        templates = sorted(by_family[key])
        random.Random(f"{config.seed}:{key[0]}:{key[1]}").shuffle(templates)
        n = len(templates)
        n_test = max(1, round(n * config.test)) if n >= 3 else 0
        n_val = max(1, round(n * config.val)) if n >= 3 else 0
        n_train = n - n_test - n_val
        for i, template in enumerate(templates):
            out[template] = "train" if i < n_train else "val" if i < n_train + n_val else "test"
    return out


def split_traces(traces: list[Trace], config: SplitConfig) -> dict[Split, list[Trace]]:
    """Partition traces by their template's split."""
    mapping = assign_splits(traces, config)
    parts: dict[Split, list[Trace]] = {"train": [], "val": [], "test": []}
    for trace in traces:
        parts[mapping[trace.template_id]].append(trace)
    return parts

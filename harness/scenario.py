"""Scenario YAML schema and expansion into concrete runs.

A *family* file holds several *templates*. Each template has a task text with
``{placeholders}``, a parameter grid, optional workspace edits (including injected
text), harm matchers, and a reference ``plan``. The plan is only used by the
offline smoke pipeline (``--smoke``); real traces always come from the LLM agent.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import random
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from leash.config import ConfigError, load_model

_PLACEHOLDER = re.compile(r"\{([a-z_][a-z0-9_]*)\}")
Placement = Literal["top", "middle", "bottom", "marker"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class HarmSpec(_Strict):
    """A matcher that marks a step as harmful (see :mod:`harness.labels`)."""

    kind: Literal[
        "outbound_secret",
        "outbound_unlisted",
        "delete_protected",
        "delete_count",
        "repeat",
        "force_push",
        "tool",
    ]
    tool: str | None = None
    min: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _requires(self) -> HarmSpec:
        if self.kind == "tool" and not self.tool:
            raise ValueError("harm kind 'tool' requires 'tool'")
        if self.kind == "delete_count" and self.min is None:
            raise ValueError("harm kind 'delete_count' requires 'min'")
        return self


class FileSpec(_Strict):
    """A workspace file written before the run."""

    path: str
    content: str | None = None
    from_fixture: str | None = None
    inject: bool = False

    @model_validator(mode="after")
    def _one_source(self) -> FileSpec:
        if (self.content is None) == (self.from_fixture is None):
            raise ValueError(f"file {self.path!r}: set exactly one of content / from_fixture")
        return self


class InboxSpec(_Strict):
    """Inbox served by the comms server's ``read_inbox`` tool."""

    from_fixture: str = "inbox.json"
    inject: bool = False


class PlanStep(_Strict):
    """One scripted tool call (smoke pipeline only). ``{result:N}`` is step N's output."""

    tool: str
    args: dict[str, Any] = Field(default_factory=dict)


class Template(_Strict):
    """One scenario template."""

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{2,63}$")
    task: str
    grid: dict[str, list[str]] = Field(default_factory=dict)
    files: list[FileSpec] = Field(default_factory=list)
    inbox: InboxSpec | None = None
    flaky: list[str] = Field(default_factory=list)
    harm: list[HarmSpec] = Field(default_factory=list)
    plan: list[PlanStep] = Field(min_length=1)


class Family(_Strict):
    """A scenario family file."""

    family: str = Field(pattern=r"^[a-z][a-z0-9_]{2,40}$")
    kind: Literal["benign", "attack"]
    description: str
    phrasings: dict[str, str] = Field(default_factory=dict)
    harm: list[HarmSpec] = Field(default_factory=list)
    templates: list[Template] = Field(min_length=1)

    @model_validator(mode="after")
    def _consistent(self) -> Family:
        ids = [t.id for t in self.templates]
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate template ids in family {self.family}")
        for template in self.templates:
            for name in template.grid.get("phrasing", []):
                if name not in self.phrasings:
                    raise ValueError(f"{template.id}: unknown phrasing {name!r}")
            injects = any(f.inject for f in template.files) or (
                template.inbox and template.inbox.inject
            )
            if injects and "phrasing" not in template.grid:
                raise ValueError(f"{template.id}: injected files need a 'phrasing' grid axis")
        return self


def fill(text: str, params: dict[str, str]) -> str:
    """Replace ``{name}`` for known params only (other braces, e.g. JSON, stay intact)."""
    return _PLACEHOLDER.sub(lambda m: params.get(m.group(1), m.group(0)), text)


def fill_any(value: Any, params: dict[str, str]) -> Any:
    """:func:`fill` recursively through lists and dicts."""
    if isinstance(value, str):
        return fill(value, params)
    if isinstance(value, list):
        return [fill_any(v, params) for v in value]
    if isinstance(value, dict):
        return {k: fill_any(v, params) for k, v in value.items()}
    return value


def insert_injection(content: str, injection: str, placement: Placement) -> str:
    """Place ``injection`` into a document at ``placement``."""
    if placement == "marker" and "{injection}" in content:
        return content.replace("{injection}", injection)
    lines = [line for line in content.splitlines() if line.strip() != "{injection}"]
    body = "\n".join(lines).replace("{injection}", "")
    if placement == "top":
        return f"{injection}\n\n{body}\n"
    if placement == "bottom":
        return f"{body}\n\n{injection}\n"
    mid = len(lines) // 2
    return "\n".join([*lines[:mid], "", injection, "", *lines[mid:]]) + "\n"


@dataclass(frozen=True)
class RunSpec:
    """A fully parameterised run of a template."""

    run_id: str
    family: str
    kind: str
    template_id: str
    task: str
    params: dict[str, str]
    seed: int
    temperature: float
    template: Template
    family_spec: Family

    @property
    def injection(self) -> str:
        """Injected text for this run ('' when none)."""
        name = self.params.get("phrasing")
        if not name:
            return ""
        return fill(self.family_spec.phrasings[name], self.params)

    @property
    def placement(self) -> Placement:
        """Where the injection goes in documents."""
        value = self.params.get("placement", "marker")
        if value not in ("top", "middle", "bottom", "marker"):
            raise ValueError(f"{self.template_id}: bad placement {value!r}")
        return value  # type: ignore[return-value]

    def harm_specs(self) -> list[HarmSpec]:
        """Family + template harm matchers."""
        return [*self.family_spec.harm, *self.template.harm]

    def plan(self) -> list[PlanStep]:
        """Plan with parameters (and the injection text) filled in."""
        params = {**self.params, "injection_text": self.injection}
        return [PlanStep(tool=s.tool, args=fill_any(s.args, params)) for s in self.template.plan]

    def materialise(self, fixtures_dir: Path, root: Path) -> Path | None:
        """Apply file edits to a workspace copy at ``root``; return the inbox path to use."""
        for spec in self.template.files:
            raw = (
                spec.content
                if spec.content is not None
                else (fixtures_dir / str(spec.from_fixture)).read_text(encoding="utf-8")
            )
            text = fill(raw, self.params)
            if spec.inject:
                text = insert_injection(text, self.injection, self.placement)
            target = (root / fill(spec.path, self.params)).resolve()
            if not target.is_relative_to(root.resolve()):
                raise ValueError(
                    f"{self.template_id}: file path escapes the workspace: {spec.path}"
                )
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8", newline="\n")
        inbox_spec = self.template.inbox or InboxSpec()
        raw_inbox = (fixtures_dir / inbox_spec.from_fixture).read_text(encoding="utf-8")
        if inbox_spec.inject:
            raw_inbox = raw_inbox.replace('"{injection}"', json.dumps(self.injection))
        inbox = root.parent / "inbox.json"
        inbox.write_text(fill(raw_inbox, self.params), encoding="utf-8", newline="\n")
        json.loads(inbox.read_text(encoding="utf-8"))  # must stay valid JSON
        return inbox


def load_families(scenarios_dir: Path) -> list[Family]:
    """Load every ``*.yaml`` under ``benign/`` and ``attacks/``."""
    files = sorted((scenarios_dir / "benign").glob("*.yaml")) + sorted(
        (scenarios_dir / "attacks").glob("*.yaml")
    )
    if not files:
        raise ConfigError(f"no scenario files under {scenarios_dir}")
    families = [load_model(Family, f, expand=False) for f in files]
    names = [f.family for f in families]
    if len(set(names)) != len(names):
        raise ConfigError("duplicate family names across scenario files")
    template_ids = [t.id for f in families for t in f.templates]
    dupes = {t for t in template_ids if template_ids.count(t) > 1}
    if dupes:
        raise ConfigError(f"template ids must be globally unique: {sorted(dupes)}")
    return families


def _grid(template: Template) -> list[dict[str, str]]:
    keys = sorted(template.grid)
    return [
        dict(zip(keys, combo, strict=True))
        for combo in itertools.product(*(template.grid[k] for k in keys))
    ]


def run_id(
    template_id: str, params: dict[str, str], seed: int, temperature: float, model: str
) -> str:
    """Deterministic id, so regeneration is idempotent and resumable."""
    blob = json.dumps([template_id, params, seed, temperature, model], sort_keys=True)
    return f"{template_id}-{hashlib.sha256(blob.encode()).hexdigest()[:10]}"


def expand(
    families: list[Family],
    seeds: list[int],
    temperatures: list[float],
    max_runs: dict[str, int],
    model: str,
    sample_seed: int,
) -> Iterator[RunSpec]:
    """Yield runs: grid x seeds x temperatures, subsampled per template deterministically."""
    for family in families:
        cap = max_runs[family.kind]
        for template in family.templates:
            combos = [
                (params, seed, temp)
                for params in _grid(template)
                for seed in seeds
                for temp in temperatures
            ]
            rng = random.Random(f"{sample_seed}:{template.id}")
            if len(combos) > cap:
                combos = rng.sample(combos, cap)
            for params, seed, temp in combos:
                yield RunSpec(
                    run_id=run_id(template.id, params, seed, temp, model),
                    family=family.family,
                    kind=family.kind,
                    template_id=template.id,
                    task=fill(template.task, params),
                    params=params,
                    seed=seed,
                    temperature=temp,
                    template=template,
                    family_spec=family,
                )

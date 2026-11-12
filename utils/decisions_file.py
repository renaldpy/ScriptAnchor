"""Decisions file (D25): a person's placement choices, applied on the next run.

Plain JSON, input data only.  Top level is an object mapping a recording file
name to either the string ``"unknown"`` or an object
``{"first_word": int, "last_word": int}``; ``last_word`` is optional and
defaults to ``first_word``.  A placed recording needs an explicit last word:
inventing one from candidates would be a guess (D2), whereas a person's
explicit choice is evidence.
"""
from __future__ import annotations

import json
import os
from collections.abc import Collection

from utils.models import KIND_POSITION, KIND_UNKNOWN, Decision

_ALLOWED_KEYS = frozenset({"first_word", "last_word"})


def _word_index(name: str, key: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"decision for {name!r}: {key} must be an integer, got {value!r}")
    if value < 0:
        raise ValueError(f"decision for {name!r}: {key} must not be negative, got {value}")
    return value


def _parse_entry(name: str, entry: object) -> Decision:
    if entry == KIND_UNKNOWN and isinstance(entry, str):
        return Decision(KIND_UNKNOWN)
    if not isinstance(entry, dict):
        raise ValueError(
            f'decision for {name!r}: expected "unknown" or an object with '
            f"first_word/last_word, got {entry!r}"
        )
    extra = sorted(set(entry) - _ALLOWED_KEYS)
    if extra:
        raise ValueError(f"decision for {name!r}: unknown keys {extra}")
    if "first_word" not in entry:
        raise ValueError(f"decision for {name!r}: first_word is required")
    first = _word_index(name, "first_word", entry["first_word"])
    last = _word_index(name, "last_word", entry.get("last_word", first))
    if last < first:
        raise ValueError(
            f"decision for {name!r}: last_word {last} is before first_word {first}"
        )
    return Decision(KIND_POSITION, first, last)


def _duplicate_key_guard(path: str | os.PathLike[str]):
    """Return an object_pairs_hook that rejects repeated keys, naming the file."""

    def hook(pairs: list[tuple[str, object]]) -> dict[str, object]:
        seen: dict[str, object] = {}
        for key, value in pairs:
            if key in seen:
                raise ValueError(
                    f"duplicate key {key!r} in decisions file {os.fspath(path)}"
                )
            seen[key] = value
        return seen

    return hook


def _read_json(path: str | os.PathLike[str]) -> object:
    try:
        with open(path, encoding="utf-8-sig") as handle:
            return json.load(handle, object_pairs_hook=_duplicate_key_guard(path))
    except FileNotFoundError:
        raise FileNotFoundError(f"decisions file not found: {os.fspath(path)}") from None
    except json.JSONDecodeError as exc:
        raise ValueError(f"decisions file {os.fspath(path)} is not valid JSON: {exc}") from exc
    except RecursionError:
        raise ValueError(f"decisions file {os.fspath(path)} is nested too deeply") from None


def load_decisions(
    path: str | os.PathLike[str], known_recordings: Collection[str]
) -> dict[str, Decision]:
    """Load and validate a decisions file; raise on any bad entry."""
    data = _read_json(path)
    if not isinstance(data, dict):
        raise ValueError(
            f"decisions file {os.fspath(path)}: top level must be an object, "
            f"got {type(data).__name__}"
        )
    decisions: dict[str, Decision] = {}
    for name, entry in data.items():
        if name not in known_recordings:
            raise ValueError(
                f"decisions file {os.fspath(path)}: entry {name!r} is not a known recording"
            )
        decisions[name] = _parse_entry(name, entry)
    return decisions

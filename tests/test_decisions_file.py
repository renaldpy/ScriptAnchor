"""Tests for utils.decisions_file (D25)."""
import json

import pytest

from utils.decisions_file import load_decisions
from utils.models import Decision

KNOWN = {"a.m4a", "b.m4a", "c.m4a"}


def write(tmp_path, content) -> str:
    path = tmp_path / "decisions.json"
    path.write_text(
        content if isinstance(content, str) else json.dumps(content), encoding="utf-8"
    )
    return str(path)


def test_valid_file_loads(tmp_path):
    path = write(tmp_path, {
        "a.m4a": "unknown",
        "b.m4a": {"first_word": 10, "last_word": 14},
        "c.m4a": {"first_word": 7},
    })
    assert load_decisions(path, KNOWN) == {
        "a.m4a": Decision("unknown"),
        "b.m4a": Decision("position", 10, 14),
        "c.m4a": Decision("position", 7, 7),
    }


def test_empty_object_file_loads_to_no_decisions(tmp_path):
    assert load_decisions(write(tmp_path, {}), KNOWN) == {}


def test_unknown_recording_name_rejected_naming_the_entry(tmp_path):
    path = write(tmp_path, {"ghost.m4a": "unknown"})
    with pytest.raises(ValueError) as err:
        load_decisions(path, KNOWN)
    assert "ghost.m4a" in str(err.value)
    assert "not a known recording" in str(err.value)


@pytest.mark.parametrize(
    "content",
    [
        ["a.m4a"],
        {"a.m4a": 5},
        {"a.m4a": "maybe"},
        {"a.m4a": {"first_word": 1, "extra": 2}},
        {"a.m4a": {"first_word": True}},
        {"a.m4a": {"first_word": 1, "last_word": True}},
        {"a.m4a": {"first_word": 1.5}},
        {"a.m4a": {"first_word": -1}},
        {"a.m4a": {"first_word": 5, "last_word": -2}},
        {"a.m4a": {"first_word": 5, "last_word": 4}},
        {"a.m4a": {"last_word": 4}},
        "{not json",
    ],
)
def test_bad_shape_rejected(tmp_path, content):
    with pytest.raises(ValueError):
        load_decisions(write(tmp_path, content), KNOWN)


def test_bad_entry_error_names_the_entry(tmp_path):
    with pytest.raises(ValueError, match="b.m4a"):
        load_decisions(write(tmp_path, {"b.m4a": {"first_word": -1}}), KNOWN)


def test_invalid_json_error_names_the_path(tmp_path):
    path = write(tmp_path, "{not json")
    with pytest.raises(ValueError, match="decisions.json"):
        load_decisions(path, KNOWN)


def test_missing_file_raises_file_not_found_naming_the_path(tmp_path):
    with pytest.raises(FileNotFoundError, match="nope.json"):
        load_decisions(str(tmp_path / "nope.json"), KNOWN)


def test_duplicate_recording_key_rejected_naming_it(tmp_path):
    path = write(tmp_path, '{"a.m4a": "unknown", "a.m4a": {"first_word": 1}}')
    with pytest.raises(ValueError, match=r"duplicate key 'a\.m4a'.*decisions\.json"):
        load_decisions(path, KNOWN)


def test_utf8_bom_file_loads(tmp_path):
    path = tmp_path / "bom.json"
    path.write_bytes(b"\xef\xbb\xbf" + b'{"a.m4a": "unknown"}')
    assert load_decisions(str(path), KNOWN) == {"a.m4a": Decision("unknown")}


def test_non_ascii_recording_name_loads(tmp_path):
    name = "café take éè.m4a"
    path = tmp_path / "u.json"
    path.write_text(json.dumps({name: "unknown"}, ensure_ascii=False), encoding="utf-8")
    assert load_decisions(str(path), {name}) == {name: Decision("unknown")}

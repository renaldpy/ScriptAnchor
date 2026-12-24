"""
Auto-correction for unknown phrases: if an unknown phrase is close
enough to a same-length slice of its segment's aligned master-script
window, treat them as the same sentence automatically instead of
asking a human.

ponytail: naive sliding-window scan over difflib.SequenceMatcher --
fine at these sizes (a handful to a few dozen words per window), no
need for the engine's edlib-based verifier here.
"""

import difflib


def best_match(
    unknown_tokens: list[str],
    master_window_words: list[str],
) -> tuple[list[str] | None, float]:
    """Best-matching slice of `master_window_words` by character-level
    similarity to `unknown_tokens`, and its ratio (0.0 if nothing to compare).

    Compares joined strings, not token lists: ASR mis-splits ("chad gpt"
    for "chatgpt") or mis-merges across the same spoken word, so the
    candidate window's token count is also tried at +/-1 from the
    phrase's own length, not just an exact match.
    """
    n = len(unknown_tokens)
    if n == 0 or not master_window_words:
        return None, 0.0

    target = " ".join(unknown_tokens).lower()
    best_ratio, best_slice = 0.0, None

    for length in (n - 1, n, n + 1):
        if length < 1 or length > len(master_window_words):
            continue
        for i in range(len(master_window_words) - length + 1):
            window = master_window_words[i:i + length]
            ratio = difflib.SequenceMatcher(
                None, target, " ".join(window).lower()
            ).ratio()
            if ratio > best_ratio:
                best_ratio, best_slice = ratio, window

    return best_slice, best_ratio


def suggest_correction(
    unknown_tokens: list[str],
    master_window_words: list[str],
    threshold: float = 0.85,
) -> list[str] | None:
    """best_match's slice, only if its ratio clears `threshold`; else None."""
    slice_, ratio = best_match(unknown_tokens, master_window_words)
    return slice_ if ratio >= threshold else None


if __name__ == "__main__":
    # ponytail: smallest check that fails if the logic breaks.
    assert suggest_correction(["chatgpt"], ["use", "chatgpt", "daily"], 0.85) == ["chatgpt"]
    assert suggest_correction(["nvidea"], ["buy", "nvidia", "stock"], 0.8) == ["nvidia"]
    assert suggest_correction(["completely", "unrelated"], ["the", "quick", "brown", "fox"], 0.85) is None
    assert suggest_correction([], ["anything"]) is None
    slice_, ratio = best_match(["nvidea"], ["buy", "nvidia", "stock"])
    assert slice_ == ["nvidia"] and ratio > 0.8
    assert best_match([], ["anything"]) == (None, 0.0)
    print("ok")

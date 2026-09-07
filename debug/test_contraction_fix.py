"""
Quick sanity check for the canonical_mapping contraction fix.

Before the fix:
  canonicalize_text("doesn't") -> canonical_mapping=[0]  (only 1 entry, missing 'not')

After the fix:
  canonicalize_text("doesn't") -> canonical_mapping=[0, 0]  (both tokens map to raw index 0)
"""
from utils.canonical_pipeline import canonicalize_text

# --- single contraction ---
r, _ = canonicalize_text("doesn't")
print("=== Single contraction: doesn't ===")
print("canonical_words  :", r.canonical_words)
print("canonical_mapping:", r.canonical_mapping)
assert len(r.canonical_words) == len(r.canonical_mapping), \
    "FAIL: length mismatch"
assert all(m == 0 for m in r.canonical_mapping), \
    f"FAIL: expected all 0s, got {r.canonical_mapping}"
print("PASS\n")

# --- sentence with contraction mid-way ---
sentence = "The company doesn't plan to lay off workers"
r2, _ = canonicalize_text(sentence)
print("=== Sentence with mid-word contraction ===")
print("canonical_words  :", r2.canonical_words)
print("canonical_mapping:", r2.canonical_mapping)
assert len(r2.canonical_words) == len(r2.canonical_mapping), \
    "FAIL: length mismatch"
# raw words: ['the','company','doesn't','plan','to','lay','off','workers'] -> indices 0..7
# "doesn't" is raw index 2, expands to 2 canonical tokens, both should map to 2
raw_words = [w for w in sentence.lower().split()]
print("raw_words        :", raw_words)
max_idx = max(r2.canonical_mapping)
assert max_idx < len(raw_words), \
    f"FAIL: canonical_mapping max index {max_idx} >= raw word count {len(raw_words)}"
print(f"PASS  (max mapping index {max_idx} < {len(raw_words)} raw words)\n")

print("All checks passed.")

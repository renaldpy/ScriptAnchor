import re


# --------------------------------------------------
# Regexes
# --------------------------------------------------

SPACE_RE = re.compile(r"\s+")

# Split hyphens only between letters.
# second-place -> second place
# AI-powered   -> AI powered
# 2024-2025    -> unchanged
LETTER_HYPHEN_RE = re.compile(
    r"(?<=[A-Za-z])-(?=[A-Za-z])"
)

# Remove punctuation from text while preserving
# '.', '$', '%' for later number normalization.
TEXT_PUNCT_RE = re.compile(
    r"[^\w\s'$%.]"
)

# Remove punctuation from a single token.
# Same behaviour, but operates on one word only.
WORD_PUNCT_RE = re.compile(
    r"[^\w'$%.]"
)


# --------------------------------------------------
# Text normalization
# --------------------------------------------------

def normalize_text(
    text: str,
) -> str:
    """
    Normalize an entire piece of text.

    This stage is allowed to modify whitespace.

    Examples
    --------
    second-place
        -> second place

    AI-powered
        -> ai powered

    Hello, world.
        -> hello world.

    $135 billion
        -> $135 billion
    """

    text = text.lower()

    # Split hyphenated words.
    text = LETTER_HYPHEN_RE.sub(
        " ",
        text,
    )

    # Remove punctuation while preserving
    # decimal points, %, and $.
    text = TEXT_PUNCT_RE.sub(
        "",
        text,
    )

    text = SPACE_RE.sub(
        " ",
        text,
    )

    return text.strip()


# --------------------------------------------------
# Tokenization
# --------------------------------------------------

def tokenize(
    text: str,
) -> list[str]:
    """
    Tokenize normalized text.

    Tokenization should never perform additional
    normalization beyond whitespace splitting.
    """

    return normalize_text(text).split()


# --------------------------------------------------
# Token normalization
# --------------------------------------------------

def normalize_word(text: str) -> str:
    """
    Normalize a single token.

    Preserves:
        24.3
        100%
        $135

    Removes:
        word.
        word,
        word!
    """

    text = text.lower()

    # Decimal number
    if re.fullmatch(
        r"\d+\.\d+",
        text,
    ):
        return text


    # Currency / percentage numbers
    if re.fullmatch(
        r"[$]?\d+(?:\.\d+)?%?",
        text,
    ):
        return text


    # Normal words
    text = re.sub(
        r"[^\w\s'$%]",
        "",
        text,
    )

    return text


# --------------------------------------------------
# Token normalization helper
# --------------------------------------------------

def normalize_words(
    words: list[str],
) -> list[str]:
    """
    Normalize every token individually.
    """

    return [
        normalize_word(word)
        for word in words
    ]



# --------------------------------------------------
# Split into sentences
# --------------------------------------------------

def split_into_sentences(
    tokens: list[str],
) -> list[list[str]]:

    sentences = []

    current = []

    for token in tokens:

        current.append(token)

        # Ignore trailing quotes/brackets
        candidate = token.rstrip("\"'”’)]}")

        if (
            candidate.endswith(("!", "?"))
            or (
                candidate.endswith(".")
                and not candidate.endswith("..")
            )
        ):
            sentences.append(current)
            current = []

    if current:
        sentences.append(current)

    return sentences
import re

from text_to_num import find_numbers

from utils.models import NormalizedTokens

from engine.currency_expand import expand_symbols_tokens

# --------------------------------------------------
# Regex (token-level, anchored)
# --------------------------------------------------

PERCENT_SYMBOL_RE = re.compile(r"^(\d+(?:\.\d+)?)%$", re.IGNORECASE)
CURRENCY_TOKEN_RE = re.compile(r"^\$(\d+(?:\.\d+)?)$")


PERCENT_COMPOUND_RE = re.compile(
    r"^(one|two|three|four|five|six|seven|eight|nine|ten)percent$",
    re.IGNORECASE,
)


# --------------------------------------------------
# Token adapter required by text_to_num.find_numbers
# --------------------------------------------------

class _Tok:
    __slots__ = ("_s", "_is_magnitude_without_number")

    def __init__(self, s, is_magnitude_without_number=False):
        self._s = s
        self._is_magnitude_without_number = is_magnitude_without_number

    def text(self):
        return self._s

    def not_a_number_part(self):
        return self._is_magnitude_without_number

    def nt_separated(self, previous):
        return False


# --------------------------------------------------
# Stage 1: symbol expansion, token-level
# --------------------------------------------------

#expand_token_symbol
# MASSIVE FILE THAT DOES ALOT OF OPERATIONS

# --------------------------------------------------
# Stage 2: fix ASR-glued compounds ("twopercent")
# --------------------------------------------------

def normalize_percent_compound_tokens(words, origin):
    out_words, out_origin = [], []
    for w, o in zip(words, origin):
        m = PERCENT_COMPOUND_RE.match(w)
        if m:
            out_words.extend([m.group(1), "percent"])
            out_origin.extend([o, o])
        else:
            out_words.append(w)
            out_origin.append(o)
    return out_words, out_origin


# --------------------------------------------------
# Stage 3: spoken-number -> digit conversion, token-level
# --------------------------------------------------

def convert_numbers_tokens(words, origin):
    # First, identify magnitude words without preceding numbers
    magnitude_words = {'million', 'billion', 'trillion', 'quadrillion', 'thousand', 'hundred'}
    
    toks = []
    for i, w in enumerate(words):
        is_magnitude_without_number = False
        if w.lower() in magnitude_words:
            # Check if previous token is a number word or digit
            if i == 0:
                is_magnitude_without_number = True
            else:
                prev = words[i-1].lower()
                # Check if previous token is a number word
                number_words = {'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten',
                               'eleven', 'twelve', 'thirteen', 'fourteen', 'fifteen', 'sixteen', 'seventeen', 
                               'eighteen', 'nineteen', 'twenty', 'thirty', 'forty', 'fifty', 'sixty', 'seventy',
                               'eighty', 'ninety', 'hundred'}
                if prev in number_words or prev.replace('.', '').isdigit():
                    is_magnitude_without_number = False
                else:
                    is_magnitude_without_number = True
        
        toks.append(_Tok(w, is_magnitude_without_number))
    
    occurrences = find_numbers(toks, "en", threshold=0)

    out_words, out_origin = [], []
    i = 0
    
    for occ in occurrences:
        while i < occ.start:
            out_words.append(words[i])
            out_origin.append(origin[i])
            i += 1

        out_words.append(occ.text)
        out_origin.append(origin[occ.start])
        i = occ.end

    while i < len(words):
        out_words.append(words[i])
        out_origin.append(origin[i])
        i += 1

    return out_words, out_origin


# --------------------------------------------------
# Main API
# --------------------------------------------------

def expand_numbers(words: list[str]) -> NormalizedTokens:
    origin = list(range(len(words)))
    tokens = list(words)

    tokens, origin = expand_symbols_tokens(tokens, origin)
    tokens, origin = normalize_percent_compound_tokens(tokens, origin)
    tokens, origin = convert_numbers_tokens(tokens, origin)

    return NormalizedTokens(
        canonical_words=tokens,
        canonical_mapping=origin,
    )
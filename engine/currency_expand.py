"""
Currency/percent token expansion using babel + pycountry.

Design:
  - CODE -> plural-aware name is derived from babel/pycountry, so EVERY
    ISO-4217 code (178 of them) works out of the box, and disambiguated
    correctly: AUD -> "Australian dollar(s)", CAD -> "Canadian dollar(s)",
    SGD -> "Singapore dollar(s)", not just "dollar".
  - SYMBOL -> CODE stays a curated table. This is unavoidable: symbols are
    inherently ambiguous ("$" alone is used by 20+ currencies) or colloquial/
    non-ISO (e.g. "RM" for MYR, "Rs" for INR/PKR/NPR...). We pick the most
    common real-world default for each symbol; override per-project if your
    source material is region-specific (e.g. force "$" -> AUD for AU content).
  - Every match point strips trailing sentence punctuation (",", ".", etc.)
    before matching, and reattaches it to the end of the expanded phrase.
    Real transcripts have "$100," and "RM4.5 million." constantly — matching
    only clean tokens silently drops currency expansion (or the punctuation
    itself) in the majority of real sentences.
"""
import re
from functools import lru_cache

from babel import numbers
import pycountry

MAGNITUDE_WORDS = {
    "hundred" ,"thousand", "million", "billion", "trillion", "quadrillion",
    "quintillion", "sextillion", "septillion", "octillion", "nonillion",
}
# ---------------------------------------------------------------------------
# Trailing punctuation helper — strip for matching, reattach on output
# ---------------------------------------------------------------------------
_TRAILING_PUNCT_RE = re.compile(r"^(.*?)([.,;:!?]*)$")


def _split_trailing_punct(word: str) -> tuple[str, str]:
    core, punct = _TRAILING_PUNCT_RE.match(word).groups()
    return core, punct


# ---------------------------------------------------------------------------
# 1. SYMBOL -> ISO 4217 code (curated; ambiguous/colloquial symbols by nature)
# ---------------------------------------------------------------------------
SYMBOL_TO_CODE = {
    # ============================================================
    # 1. DOLLAR FAMILY (disambiguated variants first, bare "$" defaults to USD)
    # ============================================================
    "US$": "USD", "A$": "AUD", "AU$": "AUD", "CA$": "CAD",
    "S$": "SGD", "SG$": "SGD", "HK$": "HKD", "NT$": "TWD", "NZ$": "NZD",
    "MX$": "MXN", "EC$": "XCD", "TT$": "TTD", "J$": "JMD",
    "K$": "KYD", "L$": "LRD", "N$": "NAD", "R$": "BRL", "SI$": "SBD",
    "SR$": "SRD", "Z$": "ZWL", "$": "USD",  # bare $ defaults to USD

    # ============================================================
    # 2. EURO / POUND / YEN-YUAN / OTHER MAJOR SYMBOLS
    # ============================================================
    "€": "EUR",       # Euro
    "£": "GBP",       # British Pound
    "¥": "JPY",       # Japanese Yen
    "元": "CNY",      # Chinese Yuan (character)
    "￥": "CNY",      # Chinese Yuan (alternate symbol)
    "₹": "INR",       # Indian Rupee
    "₩": "KRW",       # Korean Won
    "₪": "ILS",       # Israeli New Shekel
    "₫": "VND",       # Vietnamese Dong
    "₴": "UAH",       # Ukrainian Hryvnia
    "₦": "NGN",       # Nigerian Naira
    "₱": "PHP",       # Philippine Peso
    "฿": "THB",       # Thai Baht
    "₨": "PKR",       # Pakistani Rupee (also used for other rupee currencies)
    "R": "ZAR",       # South African Rand
    "Fr": "CHF",      # Swiss Franc
    "₺": "TRY",       # Turkish Lira
    "₽": "RUB",       # Russian Ruble
    "₡": "CRC",       # Costa Rican Colón
    "₵": "GHS",       # Ghanaian Cedi

    # ============================================================
    # 3. ASEAN & SOUTHEAST ASIAN REGIONAL SYMBOLS
    # ============================================================
    "RM": "MYR",      # Malaysian Ringgit
    "Rp": "IDR",      # Indonesian Rupiah
    "B$": "BND",      # Brunei Dollar (default for bare "B$"; also used for Barbadian Dollar -- override per-project if needed)
    "₭": "LAK",       # Lao Kip
    "៛": "KHR",       # Cambodian Riel

    # ============================================================
    # 4. EUROPEAN REGIONAL SYMBOLS & SHORTHAND
    # ============================================================
    "kr": "SEK",      # Swedish Krona (default for bare "kr"; also used for Danish/Norwegian Krone -- override per-project if needed)
    "Dkr": "DKK",     # Danish Krone (alternate)
    "Nkr": "NOK",     # Norwegian Krone (alternate)
    "Skr": "SEK",     # Swedish Krona (alternate)
    "Kč": "CZK",      # Czech Koruna
    "Ft": "HUF",      # Hungarian Forint
    "zł": "PLN",      # Polish Złoty
    "lei": "RON",     # Romanian Leu
    "лв": "BGN",      # Bulgarian Lev
    "Kn": "HRK",      # Croatian Kuna (now replaced by EUR, but kept for legacy)
    "₤": "GBP",       # Lira sign (used for GBP, but also Turkish Lira)
    "L": "HNL",       # Honduran Lempira
    "S/.": "PEN",     # Peruvian Sol
    "Bs.": "BOB",     # Bolivian Boliviano
    "₲": "PYG",       # Paraguayan Guarani

    # ============================================================
    # 5. MIDDLE EASTERN & NORTH AFRICAN SYMBOLS
    # ============================================================
    "د.ج": "DZD",     # Algerian Dinar
    "د.م.": "MAD",    # Moroccan Dirham
    "DT": "TND",      # Tunisian Dinar
    "LD": "LYD",      # Libyan Dinar
    "E£": "EGP",      # Egyptian Pound
    "LE": "EGP",      # Egyptian Pound (alternate)
    "JD": "JOD",      # Jordanian Dinar
    "KD": "KWD",      # Kuwaiti Dinar
    "BD": "BHD",      # Bahraini Dinar
    "RO": "OMR",      # Omani Rial
    "QR": "QAR",      # Qatari Riyal
    "SR": "SAR",      # Saudi Riyal
    "YR": "YER",      # Yemeni Rial
    "ID": "IQD",      # Iraqi Dinar
    "LS": "SYP",      # Syrian Pound
    "£S": "SYP",      # Syrian Pound (alternate)
    "LL": "LBP",      # Lebanese Pound
    "NIS": "ILS",     # New Israeli Shekel (non-ISO but common)

    # ============================================================
    # 6. AFRICAN REGIONAL SYMBOLS
    # ============================================================
    "KSh": "KES",     # Kenyan Shilling
    "TSh": "TZS",     # Tanzanian Shilling
    "USh": "UGX",     # Ugandan Shilling
    "MWK": "MWK",     # Malawian Kwacha (often written as MK)
    "MK": "MWK",      # Malawian Kwacha (alternate)
    "ZMW": "ZMW",     # Zambian Kwacha
    "Br": "ETB",      # Ethiopian Birr
    "Ar": "MGA",      # Malagasy Ariary
    "GH₵": "GHS",     # Ghanaian Cedi
    "P": "BWP",       # Botswana Pula (default for bare "P"; also used for Philippine Peso -- override per-project if needed)
    "Le": "SLL",      # Sierra Leonean Leone

    # ============================================================
    # 7. OCEANIAN & PACIFIC REGIONAL SYMBOLS
    # ============================================================
    "K": "PGK",       # Papua New Guinean Kina (default for bare "K"; also used for Myanmar Kyat -- override per-project if needed)
    "VT": "VUV",      # Vanuatu Vatu
    "ST": "WST",      # Samoan Tala
    "T$": "TOP",      # Tongan Pa'anga
    "FJ$": "FJD",     # Fijian Dollar

    # ============================================================
    # 8. SOUTH ASIAN REGIONAL SYMBOLS
    # ============================================================
    "Rs.": "INR",     # Indian Rupee (also used for PKR, LKR, NPR)
    "Tk.": "BDT",     # Bangladeshi Taka
    "Re.": "INR",     # Indian Rupee (singular)
    "Rs": "NPR",      # Nepalese Rupee (default for bare "Rs"; also used for Pakistani/Sri Lankan Rupee -- override per-project if needed)
    "Nu.": "BTN",     # Bhutanese Ngultrum
    "MVR": "MVR",     # Maldivian Rufiyaa (also written as Rf)
    "Rf": "MVR",      # Maldivian Rufiyaa (alternate)

    # ============================================================
    # 9. LATIN AMERICAN REGIONAL SYMBOLS
    # ============================================================
    "B/.": "PAB",     # Panamanian Balboa
    "Q": "GTQ",       # Guatemalan Quetzal
    "Bs": "VES",      # Venezuelan Bolívar
    "C$": "CAD",      # Canadian Dollar (default for bare "C$"; also used for Nicaraguan Córdoba -- override per-project if needed)
    "Col$": "COP",    # Colombian Peso
    "CLP$": "CLP",    # Chilean Peso
    "ARG$": "ARS",    # Argentine Peso
    "UYU": "UYU",     # Uruguayan Peso
    "Gs.": "PYG",     # Paraguayan Guarani (alternate)

    # ============================================================
    # 10. NON-ISO UNOFFICIAL CODES (commonly used regionally)
    # ============================================================
    "IMP": "GBP",     # Isle of Man Pound (pegged to GBP)
    "JEP": "GBP",     # Jersey Pound (pegged to GBP)
    "KID": "AUD",     # Kiribati Dollar (pegged to AUD)
    "NTD": "TWD",     # New Taiwan Dollar (common non-ISO)
    "CNH": "CNY",     # Chinese Yuan (offshore)
    "RMB": "CNY",     # Chinese Yuan (Renminbi - commonly used but not ISO)
    "DOP": "DOP",     # Dominican Peso
}

    
# Match longest symbols first so "US$" isn't chopped into "U","S","$" etc.
_SYMS_SORTED = sorted(SYMBOL_TO_CODE, key=len, reverse=True)
_SYM_PATTERN = "|".join(re.escape(s) for s in _SYMS_SORTED)
CURRENCY_TOKEN_RE = re.compile(rf"^({_SYM_PATTERN})(\d+(?:\.\d+)?)$")
_SYMBOL_STANDALONE_RE = re.compile(rf"^({_SYM_PATTERN})$")

NUMBER_RE = re.compile(r"^\d+(?:\.\d+)?$")
PERCENT_SYMBOL_RE = re.compile(r"^(\d+(?:\.\d+)?)%$")

# ---------------------------------------------------------------------------
# 2. CODE -> spoken name, via babel (handles plural forms + disambiguation)
# ---------------------------------------------------------------------------
_VALID_CODES = {c.alpha_3 for c in pycountry.currencies}


def _normalize_code(word: str) -> str | None:
    """'USD,' 'usd' 'U.S.D' 'U.S.D.' -> 'USD' if it's a real ISO code."""
    core, _ = _split_trailing_punct(word)
    candidate = core.replace(".", "").upper()
    
    # Check symbol mapping first (catches CZK, NOK, SEK, UGX, GHS, etc.)
    if candidate in SYMBOL_TO_CODE:
        return SYMBOL_TO_CODE[candidate]
    
    # Then check ISO codes
    if candidate in _VALID_CODES:
        return candidate
    
    return None


@lru_cache(maxsize=None)
def _spoken_name(code: str, plural: bool) -> list[str]:
    """
    Return the spoken currency name as a list of words, stripped of country qualifiers.
    
    'USD', plural=True -> ['dollars']
    'USD', plural=False -> ['dollar']
    'GBP', plural=True -> ['pounds']
    'GBP', plural=False -> ['pound']
    """
    name = numbers.get_currency_name(code, count=(2 if plural else 1), locale="en")
    words = name.lower().split()
    
    # Keep only the last word (the currency name without country qualifier)
    return [words[-1]] if words else [name.lower()]


def _is_plural_amount(amount_str: str, has_magnitude: bool = False) -> bool:
    """
    Determine if a currency amount should be plural.
    
    Args:
        amount_str: The numeric amount
        has_magnitude: Whether there's a magnitude word (million, billion, etc.)
    
    Returns:
        True if plural, False if singular
    """
    try:
        amount = float(amount_str)
        
        # If there's a magnitude word, it's plural unless it's exactly "1"
        # AND there's no preceding article like "a" (handled separately)
        if has_magnitude:
            return amount != 1
        
        return amount != 1
    except ValueError:
        return True

def _magnitude_core(word: str) -> str | None:
    """Return the lowercase magnitude word if `word` (minus trailing
    punctuation) is one, else None."""
    core, _ = _split_trailing_punct(word)
    core = core.lower()
    return core if core in MAGNITUDE_WORDS else None


# ---------------------------------------------------------------------------
# 3. Token expansion
# ---------------------------------------------------------------------------
def expand_symbols_tokens(words, origin):
    out_words, out_origin = [], []
    i, n = 0, len(words)

    while i < n:
        w = words[i]
        w_core, w_punct = _split_trailing_punct(w)

        # --- Case A: symbol glued to number: "$100", "RM50,", "A$2.5." ---
        m = CURRENCY_TOKEN_RE.match(w_core)
        if m:
            symbol, amount = m.group(1), m.group(2)
            code = SYMBOL_TO_CODE[symbol]

            # $135 billion -> 135 billion dollars (magnitude forces plural unless amount=1)
            if i + 1 < n and _magnitude_core(words[i + 1]):
                mag_core, mag_punct = _split_trailing_punct(words[i + 1])
                currency_name = _spoken_name(code, _is_plural_amount(amount, has_magnitude=True))
                if currency_name and mag_punct:
                    currency_name[-1] = currency_name[-1] + mag_punct
                out_words.extend([amount, mag_core] + currency_name)
                out_origin.extend([origin[i], origin[i + 1]] + [origin[i]] * len(currency_name))
                i += 2
                continue

            currency_name = _spoken_name(code, _is_plural_amount(amount))
            if currency_name and w_punct:
                currency_name[-1] = currency_name[-1] + w_punct
            out_words.extend([amount] + currency_name)
            out_origin.extend([origin[i]] + [origin[i]] * len(currency_name))
            i += 1
            continue

        # --- Case C: currency code + number: "USD 100", "GHS 100", "CZK 100" ---
        code = _normalize_code(w_core)
        if code and i + 1 < n:
            next_core, next_punct = _split_trailing_punct(words[i + 1])
            if NUMBER_RE.match(next_core):
                # Check for magnitude after number: "USD 135 billion"
                if i + 2 < n and _magnitude_core(words[i + 2]):
                    mag_core, mag_punct = _split_trailing_punct(words[i + 2])
                    currency_name = _spoken_name(code, _is_plural_amount(next_core, has_magnitude=True))
                    if currency_name and mag_punct:
                        currency_name[-1] = currency_name[-1] + mag_punct
                    out_words.extend([next_core, mag_core] + currency_name)
                    out_origin.extend([origin[i + 1], origin[i + 2]] + [origin[i]] * len(currency_name))
                    i += 3
                    continue
                
                currency_name = _spoken_name(code, _is_plural_amount(next_core))
                if currency_name and next_punct:
                    currency_name[-1] = currency_name[-1] + next_punct
                out_words.extend([next_core] + currency_name)
                out_origin.extend([origin[i + 1]] + [origin[i]] * len(currency_name))
                i += 2
                continue

        # --- Case A2: symbol and number as separate tokens: "RM 50", "$ 100." ---
        sm = _SYMBOL_STANDALONE_RE.match(w_core)
        if sm and i + 1 < n:
            num_core, num_punct = _split_trailing_punct(words[i + 1])
            if NUMBER_RE.match(num_core):
                symbol = sm.group(1)
                code = SYMBOL_TO_CODE[symbol]

                # RM 4.5 million -> 4.5 million ringgits (magnitude forces plural unless amount=1)
                if i + 2 < n and _magnitude_core(words[i + 2]):
                    mag_core, mag_punct = _split_trailing_punct(words[i + 2])
                    currency_name = _spoken_name(code, _is_plural_amount(num_core, has_magnitude=True))
                    if currency_name and mag_punct:
                        currency_name[-1] = currency_name[-1] + mag_punct
                    out_words.extend([num_core, mag_core] + currency_name)
                    out_origin.extend([origin[i + 1], origin[i + 2]] + [origin[i]] * len(currency_name))
                    i += 3
                    continue

                currency_name = _spoken_name(code, _is_plural_amount(num_core))
                if currency_name and num_punct:
                    currency_name[-1] = currency_name[-1] + num_punct
                out_words.extend([num_core] + currency_name)
                out_origin.extend([origin[i + 1]] + [origin[i]] * len(currency_name))
                i += 2
                continue

        # --- Case B: number + magnitude + code word: "100 million USD." ---
        if NUMBER_RE.match(w_core) and i + 2 < n and _magnitude_core(words[i + 1]):
            code = _normalize_code(words[i + 2])
            if code:
                _, code_punct = _split_trailing_punct(words[i + 2])
                mag_core, _ = _split_trailing_punct(words[i + 1])
                currency_name = _spoken_name(code, _is_plural_amount(w_core, has_magnitude=True))
                if currency_name and code_punct:
                    currency_name[-1] = currency_name[-1] + code_punct
                out_words.extend([w_core, mag_core] + currency_name)
                out_origin.extend([origin[i], origin[i + 1]] + [origin[i + 2]] * len(currency_name))
                i += 3
                continue

        # --- percent: "2%", "2%," ---
        m = PERCENT_SYMBOL_RE.match(w_core)
        if m:
            out_words.extend([m.group(1), "percent" + w_punct])
            out_origin.extend([origin[i], origin[i]])
            i += 1
            continue

        out_words.append(w)
        out_origin.append(origin[i])
        i += 1

    return out_words, out_origin
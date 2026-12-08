import re
import unicodedata
from pyvi import ViTokenizer
from vsfc_resources import STOPWORDS, VI_CHARS, EN_WORDS


def strip_diacritics(s):
    s = unicodedata.normalize("NFD", s)
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return s.replace("\u0111", "d").replace("\u0110", "D")


def lower_clean(s):
    s = unicodedata.normalize("NFC", str(s)).lower()
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def tokenize(s):
    return ViTokenizer.tokenize(s)


def remove_stop(s):
    return " ".join(w for w in s.split() if w not in STOPWORDS)


def is_english(s):
    s = lower_clean(s)
    if any(c in VI_CHARS for c in s):
        return False
    words = s.split()
    return len(words) > 0 and sum(w in EN_WORDS for w in words) >= 1


PREP = {
    "raw":      lambda s: lower_clean(s),
    "tok":      lambda s: tokenize(lower_clean(s)),
    "tok_stop": lambda s: remove_stop(tokenize(lower_clean(s))),
    "ascii":    lambda s: strip_diacritics(lower_clean(s)),
}

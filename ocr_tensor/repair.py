"""Clean recognizer output that confuses lookalike glyphs.

Digits and letters are repaired from the shape of the token. Rare lookalikes
are kept when the word already uses that script, and folded when the rest of
the word is plain Latin.
"""

from __future__ import annotations

import re

_BASIC = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
_TURKISH = set("\u00e7\u011f\u0131\u0130\u00f6\u015f\u00fc\u00c7\u011e\u00d6\u015e\u00dc")
_POLISH = set("\u0105\u0107\u0119\u0142\u0144\u00f3\u015b\u017a\u017c\u0104\u0106\u0118\u0141\u0143\u00d3\u015a\u0179\u017b")

# Rare glyphs the Latin model inserts into English.
_FOLD = {
    "\u0131": "i",
    "\u0142": "l",
    "\u0141": "L",
    "\u015f": "s",
    "\u015e": "S",
    "\u00df": "ss",
    "\u017f": "s",
}


_NUMBER_CHARS = set("0123456789Il|OoSsGgZzBb")
_NUMBER_MAP = str.maketrans(
    {
        "I": "1",
        "l": "1",
        "|": "1",
        "i": "1",
        "O": "0",
        "o": "0",
        "S": "5",
        "s": "5",
        "G": "6",
        "g": "6",
        "Z": "2",
        "z": "2",
        "B": "8",
        "b": "8",
    }
)
_ROMAN = set("IVXLCDMivxlcdm")


_WHOLE = {
    "awd": "and",
    "Awd": "And",
    "AWD": "AND",
    "uithin": "within",
    "Uithin": "Within",
    "kv": "in",
    "Kv": "In",
    "Reuealed": "Revealed",
    "reuealed": "revealed",
}


def repair_word(word: str) -> str:
    if not word:
        return word
    word = _repair_shapes(word)
    word = re.sub(r"([,.;:])\1+", r"\1", word)
    word = _repair_number(word)
    word = _fold_false_marks(word)
    word = _repair_digits(word)
    word = _repair_i_onset(word)
    word = _split_of(word)
    if " " in word:
        return " ".join(_repair_case(part) for part in word.split(" "))
    return _repair_case(word)


def _repair_shapes(word: str) -> str:
    """Italic lookalikes that are the same on every page, not one book."""
    if word in _WHOLE:
        return _WHOLE[word]
    chars: list[str] = []
    for index, ch in enumerate(word):
        prev = word[index - 1] if index else ""
        nxt = word[index + 1] if index + 1 < len(word) else ""
        if ch == "\u00a1" and (prev.isalpha() or nxt.isalpha()):
            chars.append("i")
        elif ch in "\u02cc\u00b8" and not nxt.isalnum():
            chars.append(",")
        else:
            chars.append(ch)
    fixed = "".join(chars)
    if len(fixed) > 5 and fixed.lower().endswith("tiow"):
        ending = "tion" if fixed[-1].islower() else "TION"
        fixed = fixed[:-4] + ending
    return fixed


def _repair_number(word: str) -> str:
    """1/I/l and 0/O inside a number, on any page. A lone I stays a word."""
    roman = _repair_roman(word)
    if roman != word:
        return roman
    punct = ""
    body = word
    if len(word) >= 2 and word[-1] in ".)":
        punct = word[-1]
        body = word[:-1]
    # "1." read as "I." is a list marker. The word "I" has no dot.
    if punct and body in ("I", "l", "|"):
        return "1" + punct
    if len(body) > 8 or any(ch not in _NUMBER_CHARS for ch in body):
        return word
    digits = sum(ch.isdigit() for ch in body)
    if digits == 0:
        if 2 <= len(body) <= 4 and any(ch in "Oo" for ch in body) and all(ch in "IlOo0" for ch in body):
            return body.translate(_NUMBER_MAP) + punct
        return word
    return body.translate(_NUMBER_MAP) + punct


def _repair_roman(word: str) -> str:
    """viii read as v111. Only when the other letters are already roman."""
    if len(word) < 2 or not any(ch in "1l" for ch in word):
        return word
    letters = [ch for ch in word if ch.isalpha()]
    if not letters or any(ch not in _ROMAN for ch in letters):
        return word
    if not any(ch.upper() in "VXLCDM" for ch in letters):
        return word
    lower = letters[0].islower()
    out = []
    for ch in word:
        if ch in "1l":
            out.append("i" if lower else "I")
        else:
            out.append(ch)
    return "".join(out)


def _repair_i_onset(word: str) -> str:
    """English has no ln/ls/lt onsets. Those are i read as l."""
    if len(word) >= 2 and word[0] == "l" and word[1].isalpha() and word[1].lower() not in "aeiouy":
        word = "i" + word[1:]
    if word.lower().startswith("frst"):
        word = word[0] + "i" + word[1:]
    return word


def _split_of(word: str) -> str:
    """Split of+Word and punctuation stuck to the next word. Keep offer, office."""
    word = re.sub(r"(?<=[a-z])of(?=[A-Z])", " of ", word)
    word = re.sub(r"([,.:;])(?=[A-Za-z0-9])", r"\1 ", word)
    lower = word.lower()
    if lower.startswith("of") and not lower.startswith(("off", "often")) and len(word) > 2:
        if word[2:3].isalpha():
            word = word[:2] + " " + word[2:]
    return word


def _fold_false_marks(word: str) -> str:
    if any(ch in _TURKISH for ch in word) and sum(ch in _TURKISH for ch in word) >= 2:
        return word
    if any(ch in _POLISH for ch in word) and sum(ch in _POLISH for ch in word) >= 2:
        return word
    basic = sum(ch in _BASIC or ch in ".,;:'-" for ch in word)
    if basic < max(1, len(word) // 2):
        return word
    return "".join(_FOLD.get(ch, ch) for ch in word)


def _repair_digits(word: str) -> str:
    letters = sum(ch.isalpha() for ch in word)
    digits = sum(ch.isdigit() for ch in word)
    others = sum(ch.isalpha() and ch not in "Oo" for ch in word)
    chars = list(word)
    if digits >= 1 and others == 0 and any(ch in "Oo" for ch in chars):
        return "".join("0" if ch in "Oo" else ch for ch in chars)
    if letters >= digits and letters >= 1:
        for i, ch in enumerate(chars):
            prev = chars[i - 1] if i else ""
            nxt = chars[i + 1] if i + 1 < len(chars) else ""
            if ch == "1" and (prev.isalpha() or nxt.isalpha()):
                chars[i] = "I" if prev.isupper() and nxt.isupper() else "i"
            elif ch == "0" and (prev.isalpha() or nxt.isalpha()):
                upper = (prev.isupper() or nxt.isupper()) and not (prev.islower() or nxt.islower())
                chars[i] = "O" if upper else "o"
        if len(chars) == 2 and chars[0] == "1" and chars[1].isalpha():
            chars[0] = "i"
    elif digits > letters and digits >= 2:
        for i, ch in enumerate(chars):
            if ch in "Oo":
                chars[i] = "0"
            elif ch in "lI" and not any(c.isalpha() and c not in "lI" for c in chars):
                chars[i] = "1"
    return "".join(chars)


def _repair_case(word: str) -> str:
    if len(word) < 2:
        return word
    if len(word) == 2 and word[0].islower() and word[1].isupper():
        return word.lower()
    internal_upper = sum(ch.isupper() for ch in word[1:])
    if internal_upper == 0:
        return word
    # One internal capital before a lowercase tail is a name: McGarry.
    if internal_upper == 1 and word[-1].islower() and word[0].isupper():
        return word
    if any(ch.islower() for ch in word):
        fixed = word.lower()
        if word[0].isupper():
            fixed = fixed[0].upper() + fixed[1:]
        return fixed
    return word

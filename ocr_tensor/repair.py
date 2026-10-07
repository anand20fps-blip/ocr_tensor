"""Clean recognizer output that confuses lookalike glyphs.

Digits and letters are repaired from the shape of the token. Rare lookalikes
are kept when the word already uses that script, and folded when the rest of
the word is plain Latin.
"""

from __future__ import annotations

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


def repair_word(word: str) -> str:
    if not word:
        return word
    word = _fold_false_marks(word)
    word = _repair_digits(word)
    word = _repair_i_onset(word)
    word = _split_of(word)
    if " " in word:
        return " ".join(_repair_case(part) for part in word.split(" "))
    return _repair_case(word)


def _repair_i_onset(word: str) -> str:
    """English has no ln/ls/lt onsets. Those are i read as l."""
    if len(word) >= 2 and word[0] == "l" and word[1].isalpha() and word[1].lower() not in "aeiouy":
        word = "i" + word[1:]
    if word.lower().startswith("frst"):
        word = word[0] + "i" + word[1:]
    return word


def _split_of(word: str) -> str:
    """Split of+word when the scan left no space. Keep offer, office, often."""
    lower = word.lower()
    if lower.startswith("off") or lower.startswith("often") or lower.startswith("of"):
        if lower.startswith("off") or lower.startswith("often") or len(word) <= 2:
            return word
        if lower.startswith("of"):
            return word[:2] + " " + word[2:]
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

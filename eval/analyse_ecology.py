"""Compare ocr_tensor Ecology text with the Abby reference and count failure patterns."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from pathlib import Path

ABBY = Path(r"D:\ocr\pdf_to_document\output\Ecology_abby_review\ocr_b\Ecology.txt")
OURS = Path(r"D:\ocr\ocr_tensor\output\Ecology\Ecology.txt")


def pages(text: str, pat: str) -> dict[int, str]:
    parts = re.split(pat, text)
    out: dict[int, str] = {}
    it = iter(parts[1:])
    for num, body in zip(it, it):
        out[int(num)] = body
    return out


def fold_tokens(text: str) -> list[str]:
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.findall(r"[a-z0-9']+", text.lower())


def main() -> None:
    abby = pages(ABBY.read_text(encoding="utf-8"), r"----- Page (\d+) -----\n")
    ours = pages(OURS.read_text(encoding="utf-8"), r"--- page (\d+) ---\n")
    print("pages abby=%s ours=%s" % (len(abby), len(ours)))

    inter = abby_n = ours_n = 0
    worst: list[tuple[float, int]] = []
    for num in sorted(set(abby) & set(ours)):
        a = fold_tokens(abby[num])
        b = fold_tokens(ours[num])
        ca, cb = Counter(a), Counter(b)
        hit = sum((ca & cb).values())
        inter += hit
        abby_n += len(a)
        ours_n += len(b)
        recall = hit / len(a) if a else 1.0
        worst.append((recall, num))
    print("folded-token recall %.3f" % (inter / abby_n))
    print("folded-token precision %.3f" % (inter / ours_n))
    worst.sort()
    print("worst pages", [(n, round(r, 2)) for r, n in worst[:8]])
    print("best pages", [(n, round(r, 2)) for r, n in worst[-5:]])

    text = OURS.read_text(encoding="utf-8")
    words = re.findall(r"\S+", text)
    print("whitespace tokens", len(words))

    digit_in_word = [w for w in words if re.search(r"[A-Za-z]", w) and re.search(r"\d", w)]
    glued = [w for w in words if re.search(r"(?i)(of|and|the)[a-z]{3,}", w) and len(w) > 6]
    mixed_case = [w for w in words if re.search(r"[a-z][A-Z]|[A-Z]{2,}[a-z]", w)]
    print("digit mixed into a word", len(digit_in_word), "e.g.", digit_in_word[:12])
    print("likely glued of/and/the", len(glued), "e.g.", glued[:12])
    print("mixed case", len(mixed_case), "e.g.", mixed_case[:12])

    odd: Counter[str] = Counter()
    for ch in text:
        if ord(ch) > 127:
            odd[ch] += 1
    print("non-ascii chars", sum(odd.values()), "distinct", len(odd))
    shown = []
    for ch, n in odd.most_common(20):
        shown.append("U+%04X x%d" % (ord(ch), n))
    print("top non-ascii", ", ".join(shown))

    # Real substitution patterns, not proper names like McGarry.
    one_for_letter = [w for w in words if re.search(r"[A-Za-z][01O][A-Za-z]|[01O][A-Za-z]{2,}|[A-Za-z]{2,}[01O]", w)]
    ofthe = re.findall(r"(?i)\bof[a-z]{3,}", text)
    awd = re.findall(r"(?i)\bawd\b", text)
    print("0/1/O stuck inside a word", len(one_for_letter))
    print("of+letters glued", len(ofthe), "e.g.", ofthe[:15])
    print("awd for and", len(awd))

    # Diacritics we emitted that Abby does not use on that page.
    false_marks = 0
    samples = []
    for num in sorted(set(abby) & set(ours)):
        allowed = {ch for ch in abby[num] if ord(ch) > 127}
        for ch in ours[num]:
            if ord(ch) > 127 and ch not in allowed:
                false_marks += 1
                if len(samples) < 12:
                    samples.append("p%d U+%04X" % (num, ord(ch)))
    from ocr_tensor.repair import repair_word

    repaired_pages = {}
    for num, body in ours.items():
        parts = []
        for tok in re.findall(r"\s+|\S+", body):
            if tok.isspace():
                parts.append(tok)
            else:
                fixed = repair_word(tok)
                fixed = re.sub(r"^([Oo]f)(?=[A-Z])", r"\1 ", fixed)
                parts.append(fixed)
        repaired_pages[num] = "".join(parts)

    inter2 = n2 = 0
    for num in sorted(set(abby) & set(repaired_pages)):
        a = fold_tokens(abby[num])
        b = fold_tokens(repaired_pages[num])
        hit = sum((Counter(a) & Counter(b)).values())
        inter2 += hit
        n2 += len(a)
    print("repaired folded-token recall %.3f" % (inter2 / n2))


if __name__ == "__main__":
    main()

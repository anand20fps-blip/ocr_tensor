"""Score ocr_tensor on Buswell against the PDF text layer.

Bag-of-words metrics ignore column order. Sequence overlap is reported
separately so a reading-order failure is not counted as a wrong letter.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

import numpy as np
import pymupdf

from ocr_tensor.charset import recognizer_alphabet
from ocr_tensor.latin_crnn import _decode, _get_model, fit_image
from ocr_tensor.repair import repair_word
from ocr_tensor.segment import word_boxes

PDF = r"D:\ocr\datasets\test_data\Buswell_text-printer-file_April2024-reprint.pdf"
DPI = 300
TOKEN = re.compile(r"[0-9A-Za-z\u00c0-\u024f\u1e00-\u1eff']+")
ACCENT = re.compile(r"[\u00c0-\u024f\u1e00-\u1eff]")
CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")


def fold(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in text if not unicodedata.combining(ch)).casefold()


# This PDF draws IAST dots and Korean breves as spacing marks, not composed letters.
_DOT_BELOW = {
    "n": "\u1e47",
    "N": "\u1e46",
    "t": "\u1e6d",
    "T": "\u1e6c",
    "d": "\u1e0d",
    "D": "\u1e0c",
    "s": "\u1e63",
    "S": "\u1e62",
    "m": "\u1e43",
    "M": "\u1e42",
    "h": "\u1e25",
    "H": "\u1e24",
    "l": "\u1e37",
    "L": "\u1e36",
    "r": "\u1e5b",
    "R": "\u1e5a",
}
_BREVE = {"o": "\u014f", "O": "\u014e", "u": "\u016d", "U": "\u016c"}


def normalize_truth(text: str) -> str:
    out: list[str] = []
    i = 0
    while i < len(text):
        ch = text[i]
        nxt = text[i + 1] if i + 1 < len(text) else ""
        if nxt == "\u02d9" and ch in _DOT_BELOW:
            out.append(_DOT_BELOW[ch])
            i += 2
            continue
        if nxt == "\u02d8" and ch in _BREVE:
            out.append(_BREVE[ch])
            i += 2
            continue
        out.append(ch)
        i += 1
    return unicodedata.normalize("NFC", "".join(out))


def tokens(text: str) -> list[str]:
    return TOKEN.findall(text)


def pr(hit: int, truth: int, pred: int) -> str:
    recall = hit / truth if truth else 0.0
    precision = hit / pred if pred else 0.0
    return f"recall {recall:.3f}  precision {precision:.3f}  ({hit}/{truth})"


def overlap(truth: list[str], pred: list[str]) -> int:
    return sum((Counter(truth) & Counter(pred)).values())


def raw_decode(logits: np.ndarray, alphabet: str) -> list[str]:
    labels = logits.argmax(axis=-1)
    words: list[str] = []
    for seq in labels:
        chars: list[str] = []
        prev = -1
        for index in seq.tolist():
            if index == prev:
                continue
            prev = index
            if index <= 0 or index > len(alphabet):
                continue
            chars.append(alphabet[index - 1])
        words.append("".join(chars))
    return words


def nearest(word: str, pool: list[str]) -> str:
    target = fold(word)
    best = ""
    best_dist = 99
    for other in pool:
        other_f = fold(other)
        if abs(len(other_f) - len(target)) > 3:
            continue
        dist = _edit(target, other_f)
        if dist < best_dist:
            best_dist = dist
            best = other
            if dist == 0:
                break
    return best if best_dist <= 2 else ""


def _edit(a: str, b: str) -> int:
    if a == b:
        return 0
    if abs(len(a) - len(b)) > 3:
        return 9
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def classify(word: str, guess: str, alphabet: set[str]) -> str:
    if any(ch.isalpha() and ch not in alphabet for ch in word):
        return "glyph_not_in_model"
    if guess and word.casefold() == guess.casefold() and word != guess:
        return "case"
    if guess and fold(word) == fold(guess):
        return "wrong_diacritic"
    if guess and fold(word) != fold(guess):
        if any(ch.isdigit() for ch in word + guess):
            return "digit_letter"
        if abs(len(fold(word)) - len(fold(guess))) >= 2:
            return "split_or_glue"
        return "wrong_letter"
    return "dropped"


def choose_pages(doc: pymupdf.Document) -> list[int]:
    scored: list[tuple[int, int, int]] = []
    for i, page in enumerate(doc):
        text = page.get_text("text")
        words = len(tokens(text))
        if words < 40:
            continue
        accents = len(ACCENT.findall(text))
        scored.append((i + 1, accents, words))
    by_accent = sorted(scored, key=lambda item: item[1], reverse=True)[:8]
    step = max(1, len(scored) // 16)
    spread = scored[::step][:16]
    pages = sorted({item[0] for item in by_accent + spread})
    return pages


def main() -> None:
    alphabet = set(recognizer_alphabet())
    doc = pymupdf.open(PDF)
    pages = choose_pages(doc)
    print(f"file pages {doc.page_count}  scored pages {len(pages)}  dpi {DPI}")

    outside: Counter[str] = Counter()
    for page in doc:
        for ch in page.get_text("text"):
            if ch.isalpha() and ch not in alphabet and ord(ch) > 127:
                if not CJK.match(ch):
                    outside[ch] += 1
    print("latin-like letters in the book that the model cannot emit:")
    for ch, count in outside.most_common(15):
        print(f"  U+{ord(ch):04X} x{count}")

    model, labels = _get_model(None)
    exact_hit = exact_t = exact_p = 0
    fold_hit = fold_t = fold_p = 0
    acc_hit = acc_t = acc_p = 0
    acc_word_hit = acc_word_t = 0
    cjk_t = cjk_kept = 0
    unsupported_seen: Counter[str] = Counter()
    causes: Counter[str] = Counter()
    examples: dict[str, list[str]] = {}
    repair_changes = 0
    repair_hurt = 0

    for number in pages:
        page = doc[number - 1]
        truth = normalize_truth(page.get_text("text"))
        pix = page.get_pixmap(dpi=DPI, alpha=False)
        image = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        boxes = word_boxes(image)
        if boxes:
            batch = np.stack([fit_image(box.crop(image)) for box in boxes]).astype("float32")
            logits = model.predict(batch, batch_size=32, verbose=0)
            raw_words = raw_decode(logits, labels)
            pred_words = [repair_word(word) for word in raw_words]
        else:
            raw_words, pred_words = [], []
        pred = " ".join(word for word in pred_words if word)
        for raw, fixed in zip(raw_words, pred_words):
            if raw != fixed:
                repair_changes += 1
                if raw in truth and fixed not in truth:
                    repair_hurt += 1

        t_tok, p_tok = tokens(truth), tokens(pred)
        t_fold, p_fold = [fold(w) for w in t_tok], [fold(w) for w in p_tok]
        exact_hit += overlap(t_tok, p_tok)
        exact_t += len(t_tok)
        exact_p += len(p_tok)
        fold_hit += overlap(t_fold, p_fold)
        fold_t += len(t_fold)
        fold_p += len(p_fold)

        for ch in ACCENT.findall(truth):
            if ch not in alphabet:
                unsupported_seen[ch] += 1
        t_acc, p_acc = ACCENT.findall(truth), ACCENT.findall(pred)
        acc_hit += overlap(t_acc, p_acc)
        acc_t += len(t_acc)
        acc_p += len(p_acc)
        t_aw = [w for w in t_tok if ACCENT.search(w)]
        p_aw = Counter(w for w in p_tok if ACCENT.search(w))
        for word in t_aw:
            acc_word_t += 1
            if p_aw[word]:
                p_aw[word] -= 1
                acc_word_hit += 1

        truth_cjk = CJK.findall(truth)
        cjk_t += len(truth_cjk)
        pred_cjk = Counter(CJK.findall(pred))
        for ch in truth_cjk:
            if pred_cjk[ch]:
                pred_cjk[ch] -= 1
                cjk_kept += 1

        missed = list((Counter(t_tok) - Counter(p_tok)).elements())
        pred_pool = list(dict.fromkeys(p_tok))
        for word in missed[:80]:
            guess = nearest(word, pred_pool)
            cause = classify(word, guess, alphabet)
            causes[cause] += 1
            bucket = examples.setdefault(cause, [])
            if len(bucket) < 6:
                shown = f"p{number} {word} -> {guess or '?'}"
                bucket.append(shown.encode("ascii", "backslashreplace").decode())
        print(f"page {number} tokens {len(t_tok)} accents {len(t_acc)}", flush=True)

    print("---")
    print("exact tokens     ", pr(exact_hit, exact_t, exact_p))
    print("folded tokens    ", pr(fold_hit, fold_t, fold_p))
    print("accent characters", pr(acc_hit, acc_t, acc_p))
    print("accent words     ", pr(acc_word_hit, acc_word_t, acc_word_hit))
    print("cjk characters   ", pr(cjk_kept, cjk_t, cjk_kept))
    print(f"repair changed {repair_changes} words, hurt a truth word {repair_hurt} times")
    print("printed accent letters the model has no class for:")
    for ch, count in unsupported_seen.most_common(10):
        print(f"  U+{ord(ch):04X} x{count}")
    print("miss causes (sample of unmatched truth tokens):")
    for cause, count in causes.most_common():
        print(f"  {cause} {count}")
        for line in examples.get(cause, []):
            print(f"    {line}")


if __name__ == "__main__":
    main()

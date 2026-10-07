"""Character inventories beyond the trained Latin head.

The Latin CRNN stays on Latin, digits, and punctuation. These groups are the
additional alphabets (accented Latin extensions, Greek, Cyrillic, and the
other writing systems) so they can be trained as their own heads instead of
being mixed into English recognition.
"""

from __future__ import annotations


def _span(start: int, end: int) -> str:
    return "".join(chr(code) for code in range(start, end + 1))


def script_alphabets() -> dict[str, str]:
    return {
        "greek": _span(0x0391, 0x03A9) + _span(0x03B1, 0x03C9) + "\u0386\u0388\u0389\u038a\u038c\u038e\u038f\u03aa\u03ab\u03ac\u03ad\u03ae\u03af\u03cc\u03cd\u03ce\u03ca\u03cb\u0390\u03b0",
        "cyrillic": _span(0x0410, 0x044F) + "\u0401\u0451\u0404\u0454\u0406\u0456\u0407\u0457\u0490\u0491\u040e\u045e",
        "arabic": _span(0x0621, 0x063A) + _span(0x0641, 0x064A) + "\u064b\u064c\u064d\u064e\u064f\u0650\u0651\u0652",
        "hebrew": _span(0x05D0, 0x05EA),
        "devanagari": _span(0x0905, 0x0939) + _span(0x093E, 0x094D) + _span(0x0966, 0x096F),
        "bengali": _span(0x0985, 0x09B9) + _span(0x09E6, 0x09EF),
        "tamil": _span(0x0B85, 0x0BBE) + "\u0B82\u0B83\u0BCD" + _span(0x0BE6, 0x0BEF),
        "telugu": _span(0x0C05, 0x0C39) + _span(0x0C66, 0x0C6F),
        "kannada": _span(0x0C85, 0x0CB9) + _span(0x0CE6, 0x0CEF),
        "malayalam": _span(0x0D05, 0x0D39) + _span(0x0D66, 0x0D6F),
        "thai": _span(0x0E01, 0x0E3A) + _span(0x0E40, 0x0E5B),
        "hangul": _span(0x3131, 0x3163) + "\uac00\ub098\ub2e4\ub77c\ub9c8\ubc14\uc0ac\uc544\uc790\ucc28\uce74\ud0c0\ud30c\ud558",
        "georgian": _span(0x10D0, 0x10F0),
        "armenian": _span(0x0531, 0x0556) + _span(0x0561, 0x0586),
        "hiragana": _span(0x3041, 0x3096),
        "katakana": _span(0x30A1, 0x30FA) + "\u30fc",
        "cjk_core": "\u96f6\u4e00\u4e8c\u4e09\u56db\u4e94\u516d\u4e03\u516b\u4e5d\u5341\u767e\u5343\u4e07\u5104\u7684\u662f\u4e0d\u4e86\u4eba\u6211\u5728\u6709\u4ed6\u8fd9\u4e2a\u4eec\u4e2d\u6765\u4e0a\u5927\u4e3a\u548c\u56fd\u5730\u5230\u4ee5\u8bf4\u65f6\u8981\u5c31\u51fa\u4f1a\u53ef\u4e5f\u4f60\u5bf9\u751f\u80fd\u800c\u5b50\u90a3\u5f97\u4e8e\u7740\u4e0b\u81ea\u4e4b\u5e74\u8fc7\u53d1\u540e\u4f5c\u91cc\u7528\u9053\u884c\u6240\u7136\u5bb6\u79cd\u4e8b\u6210\u65b9\u591a\u7ecf\u4e48\u53bb\u6cd5\u5b66\u5982\u90fd\u540c\u73b0\u5f53\u6ca1\u52a8\u9762\u8d77\u770b\u5b9a\u5929\u5206\u8fd8\u8fdb\u597d\u5c0f\u90e8\u5176\u4e9b\u4e3b\u6837\u7406\u5fc3\u5979\u672c\u524d\u5f00\u4f46\u56e0\u53ea\u4ece\u60f3\u5b9e",
    }

from ocr_tensor.charset import recognizer_alphabet


def test_allowlist_includes_accents_and_turkish():
    alphabet = recognizer_alphabet()
    needed = (
        "\u00c0\u00c1\u00c2\u00c3\u00c4\u00c5\u00c6\u00c7"
        "\u00c8\u00c9\u00ca\u00cb\u00d1\u00d6\u00dc\u00df"
        "\u00e0\u00e1\u00e2\u00e3\u00e4\u00e5\u00e6\u00e7"
        "\u00e8\u00e9\u00ea\u00eb\u00f1\u00f6\u00fc\u00ff"
        "\u00f8\u0142\u0110\u00de\u0153"
        "\u00e7\u011f\u0131\u0130\u00f6\u015f\u00fc"
        "\u00c1\u00c9\u00cd\u00d3\u00da\u00e1\u00e9\u00ed\u00f3\u00fa"
        ".,;:!?-\u2014'\"()"
    )
    for ch in needed:
        assert ch in alphabet, ch
    assert " " not in alphabet

from ocr_tensor.repair import repair_word


def test_repairs_letter_digit_confusions():
    assert repair_word("Ser1eS") == "Series"
    assert repair_word("2OO9") == "2009"
    assert repair_word("perm1SS1On") == "permission"
    assert repair_word("ln") == "in"
    assert repair_word("lnto") == "into"
    assert repair_word("lmportant") == "important"
    assert repair_word("ofthe") == "of the"
    assert repair_word("ofEarth") == "of Earth"
    assert repair_word("often") == "often"
    assert repair_word("lS") == "is"
    assert repair_word("US") == "US"
    assert repair_word("long") == "long"


def test_repairs_numbers_without_touching_words():
    assert repair_word("I2O") == "120"
    assert repair_word("IO") == "10"
    assert repair_word("2oos") == "2005"
    assert repair_word("G2") == "62"
    assert repair_word("s8") == "58"
    assert repair_word("v111") == "viii"
    assert repair_word("I") == "I"
    assert repair_word("I.") == "1."
    assert repair_word("II") == "II"
    assert repair_word("IS") == "IS"


def test_keeps_real_accents_and_names():
    assert "\u00e9" in repair_word("D\u00e9sir\u00e9")
    assert repair_word("V\u00e1clav") == "V\u00e1clav"
    assert repair_word("McGarry") == "McGarry"
    assert repair_word("\u00e7\u011f\u0131\u00f6\u015f\u00fc") == "\u00e7\u011f\u0131\u00f6\u015f\u00fc"

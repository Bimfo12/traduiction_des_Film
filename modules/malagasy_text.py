"""Normalisation du texte malgache avant synthèse vocale MMS (facebook/mms-tts-mlg).

Le tokenizer MMS ignore les chiffres : les nombres sont donc convertis en lettres.
Adapté de malagasy-tts/malagasy_tts/text/normalizer.py.
"""

import re

_UNITS = ["aotra", "iray", "roa", "telo", "efatra", "dimy", "enina", "fito", "valo", "sivy"]
_TENS = {1: "folo", 2: "roapolo", 3: "telopolo", 4: "efapolo", 5: "dimampolo",
         6: "enimpolo", 7: "fitopolo", 8: "valopolo", 9: "sivifolo"}


def number_to_malagasy(n: int) -> str:
    """Convertit un entier (0 à 999 999 999) en mots malgaches."""
    if n < 0:
        return "miiba " + number_to_malagasy(-n)
    if n < 10:
        return _UNITS[n]
    if n < 100:
        tens, unit = divmod(n, 10)
        if unit == 0:
            return _TENS[tens]
        return f"{_UNITS[unit]} amby {_TENS[tens]}"
    if n < 1000:
        hundreds, rest = divmod(n, 100)
        head = "zato" if hundreds == 1 else f"{_UNITS[hundreds]} zato"
        return head if rest == 0 else f"{head} sy {number_to_malagasy(rest)}"
    if n < 1_000_000:
        thousands, rest = divmod(n, 1000)
        head = "arivo" if thousands == 1 else f"{number_to_malagasy(thousands)} arivo"
        return head if rest == 0 else f"{head} sy {number_to_malagasy(rest)}"
    if n < 1_000_000_000:
        millions, rest = divmod(n, 1_000_000)
        head = "iray tapitrisa" if millions == 1 else f"{number_to_malagasy(millions)} tapitrisa"
        return head if rest == 0 else f"{head} sy {number_to_malagasy(rest)}"
    return str(n)


def replace_numbers_with_words(text: str) -> str:
    """Remplace chaque nombre arabe du texte par sa transcription malgache."""
    return re.sub(r"\b\d+\b", lambda m: number_to_malagasy(int(m.group(0))), text)

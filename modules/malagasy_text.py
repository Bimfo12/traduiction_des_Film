"""
Préparation du texte malgache pour facebook/mms-tts-mlg.

Le vocabulaire du modèle est très restreint (a b d e f g h i j k l m n o p r s t v y z,
ì ò ô à ỳ, espace, apostrophe, tiret) : chiffres, ponctuation et lettres c/q/u/w/x sont
simplement ignorés, ce qui mange des mots entiers et supprime toutes les pauses.
On normalise donc le texte, on écrit les nombres en toutes lettres et on découpe aux
signes de ponctuation pour pouvoir réinsérer de vraies pauses.
"""

from __future__ import annotations

import re
import unicodedata
from typing import List, Tuple

MMS_ALLOWED = set("abdefghijklmnoprstvyz ìòôàỳ'-")

_UNITS = ["aotra", "iray", "roa", "telo", "efatra", "dimy", "enina", "fito", "valo", "sivy"]
_UNITS_COMPOUND = ["", "iraika", "roa", "telo", "efatra", "dimy", "enina", "fito", "valo", "sivy"]
_TENS = ["", "folo", "roapolo", "telopolo", "efapolo", "dimampolo", "enimpolo", "fitopolo", "valopolo", "sivifolo"]
_HUNDREDS = ["", "zato", "roan-jato", "telon-jato", "efa-jato", "dimam-jato", "enin-jato", "fiton-jato", "valon-jato", "sivin-jato"]

_CHAR_MAP = {
    "é": "e", "è": "e", "ê": "e", "ë": "e", "œ": "e", "æ": "e",
    "á": "a", "â": "a", "ä": "a", "ã": "a", "å": "a",
    "í": "i", "î": "i", "ï": "i",
    "ó": "o", "õ": "o", "ö": "o",
    "ú": "o", "ù": "o", "û": "o", "ü": "o", "u": "o",
    "ý": "y", "ÿ": "y", "ñ": "n", "ç": "s",
    "q": "k", "w": "v", "x": "ks",
}

_TYPOGRAPHY = {
    "’": "'", "‘": "'", "ʼ": "'", "`": "'", "´": "'",
    "«": " ", "»": " ", "“": " ", "”": " ", '"': " ",
    "—": ", ", "–": ", ", "…": ".", "(": ", ", ")": ", ",
    "&": " sy ", "%": " isan-jato ", "+": " sy ", "=": " mitovy ",
}


def _below_100(n: int) -> str:
    if n < 10:
        return _UNITS[n]
    tens, units = divmod(n, 10)
    if tens == 1:
        return "folo" if units == 0 else f"{_UNITS_COMPOUND[units]} ambin'ny folo"
    return _TENS[tens] if units == 0 else f"{_UNITS_COMPOUND[units]} amby {_TENS[tens]}"


def _join_ascending(parts: List[str]) -> str:
    """Joint des groupes du plus petit au plus grand : 'sy', ou 'amby' après un chiffre isolé."""
    if len(parts) > 1 and parts[0] in _UNITS[1:]:
        compound = _UNITS_COMPOUND[_UNITS.index(parts[0])]
        return " sy ".join([f"{compound} amby {parts[1]}"] + parts[2:])
    return " sy ".join(parts)


def _below_1000(n: int) -> str:
    hundreds, rest = divmod(n, 100)
    parts: List[str] = []
    if rest:
        parts.append(_below_100(rest))
    if hundreds:
        parts.append(_HUNDREDS[hundreds])
    return _join_ascending(parts)


def number_to_words(n: int) -> str:
    """Écrit un entier en malgache (ordre ascendant, ex: 125 -> 'dimy amby roapolo sy zato')."""
    if n < 0:
        return "ambin'ny aotra " + number_to_words(-n)
    if n < 1000:
        return _UNITS[0] if n == 0 else _below_1000(n)
    if n >= 1_000_000_000:
        return " ".join(_UNITS[int(d)] if d != "0" else _UNITS[0] for d in str(n))

    millions, rest = divmod(n, 1_000_000)
    thousands, units = divmod(rest, 1000)
    parts: List[str] = []
    if units:
        parts.append(_below_1000(units))
    if thousands:
        parts.append("arivo" if thousands == 1 else f"{_below_1000(thousands)} arivo")
    if millions:
        parts.append(f"{_below_1000(millions)} tapitrisa" if millions != 1 else "iray tapitrisa")
    return _join_ascending(parts)


def _expand_numbers(text: str) -> str:
    def _decimal(match: re.Match) -> str:
        whole, frac = match.group(1), match.group(2)
        frac_words = " ".join(_UNITS[int(d)] for d in frac)
        return f" {number_to_words(int(whole))} faingo {frac_words} "

    text = re.sub(r"(\d+)[.,](\d+)", _decimal, text)
    text = re.sub(r"(?<=\d)[ \u00a0](?=\d{3}\b)", "", text)
    return re.sub(r"\d+", lambda m: f" {number_to_words(int(m.group(0)))} ", text)


def normalize_for_mms(text: str) -> str:
    """Ne garde que des caractères connus du vocabulaire MMS (sans ponctuation)."""
    text = unicodedata.normalize("NFC", text).lower()
    # Le malgache n'a ni "u" ni "q" : "ou" -> "o", "qu" -> "k" (ex: Édouard, quel)
    text = text.replace("ou", "o").replace("qu", "k")
    out: List[str] = []
    for i, ch in enumerate(text):
        if ch in MMS_ALLOWED:
            out.append(ch)
        elif ch == "c":
            nxt = text[i + 1] if i + 1 < len(text) else ""
            out.append("s" if nxt in "eiyéèêîï" else "k")
        elif ch in _CHAR_MAP:
            out.append(_CHAR_MAP[ch])
        else:
            out.append(" ")
    cleaned = re.sub(r"\s+", " ", "".join(out)).strip(" -'")
    return cleaned


def prepare_chunks(text: str, max_chars: int = 160) -> List[Tuple[str, str]]:
    """
    Découpe un texte malgache en morceaux prononçables par MMS-TTS.
    Retourne [(texte_normalisé, pause)] avec pause in {"strong", "weak", "none"}.
    """
    text = unicodedata.normalize("NFC", text)
    for src, dst in _TYPOGRAPHY.items():
        text = text.replace(src, dst)
    text = _expand_numbers(text)

    chunks: List[Tuple[str, str]] = []
    for piece, delim in re.findall(r"([^.!?;:,\n]*)([.!?;:,\n]*)", text):
        cleaned = normalize_for_mms(piece)
        if not cleaned:
            if chunks and set(delim) - {","}:
                chunks[-1] = (chunks[-1][0], "strong")
            continue
        pause = "none"
        if delim:
            pause = "weak" if set(delim) <= {","} else "strong"

        words = cleaned.split(" ")
        current: List[str] = []
        for word in words:
            if current and len(" ".join(current + [word])) > max_chars:
                chunks.append((" ".join(current), "none"))
                current = []
            current.append(word)
        chunks.append((" ".join(current), pause))
    return chunks

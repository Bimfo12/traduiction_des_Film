"""
Étape 3 : Transcription audio et Préparation de la Traduction (Malgache / Manuelle ou Automatique).

Fonctionnalités :
1. Transcription automatique avec Faster-Whisper : supporte les vidéos en Français ou en Anglais
   (détection automatique de la langue avec 'auto').
2. Traduction en Malgache par complétion manuelle :
   - Génère un fichier texte clair 'dialogues_malgache.txt' avec les répliques en malgache laissées VIDES (MG: ).
   - L'utilisateur peut écouter chaque segment et remplir ses traductions directement dans le fichier texte.
   - Synchronisation automatique entre 'dialogues_malgache.txt' et 'dialogues_traduits.json'.
3. Poursuite du pipeline sur commande terminal une fois le texte complété.
"""

from __future__ import annotations

import ctypes
import glob
import json
import os
import re
import site
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Permet l'import direct de config quel que soit le dossier d'exécution
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from faster_whisper import WhisperModel

# Patch de compatibilité PyAV >= 19 (metadata_errors supprimé de av.open)
try:
    import av
    if not getattr(av.open, "_is_patched", False):
        _orig_av_open = av.open

        def _patched_av_open(*args, **kwargs):
            try:
                return _orig_av_open(*args, **kwargs)
            except TypeError as exc:
                if "metadata_errors" in str(exc):
                    kwargs.pop("metadata_errors", None)
                    return _orig_av_open(*args, **kwargs)
                raise

        _patched_av_open._is_patched = True
        av.open = _patched_av_open
except ImportError:
    pass

import config
from modules import audio_utils

# Phrases que Whisper invente sur du bruit ou des cris inintelligibles
_HALLUCINATIONS_WHISPER = {
    "thank you", "thanks for watching", "thank you for watching", "you", "bye",
    "merci", "merci d'avoir regardé cette vidéo", "sous-titres réalisés par la communauté d'amara.org",
    "sous-titrage st' 501", "subtitles by the amara.org community",
}


def _normaliser_cle(texte: str) -> str:
    return re.sub(r"[^\w' ]+", "", texte.lower()).strip()


def _est_hallucination(texte: str) -> bool:
    return _normaliser_cle(texte) in _HALLUCINATIONS_WHISPER


# Sous-titres / génériques que Whisper invente sur de la musique ou du bruit
_MOTIFS_PARASITES = re.compile(
    r"\(eu\)|amara\.org|sous-titr|subtitle|заставк|музык|♪|©|www\.|\.com\b|^\s*[\[(].*[\])]\s*$",
    re.IGNORECASE,
)
_INTERJECTION = re.compile(r"^(?:a+h*|ah+|o+h*|oh+|n+o+|e+h+|h+a+|u+h+|ye+a+h*|hey|wo+a?h*)$", re.IGNORECASE)


def _cle_mot(mot: str) -> str:
    return re.sub(r"[^\w']+", "", mot.lower())


def _supprimer_boucles(mots: List[str]) -> List[str]:
    """
    Whisper bouclait sur les cris et le bruit ("Ah! Ah! Ah!...", "I'm not sure... I'm not sure...").
    Une suite d'au moins 4 répétitions consécutives est réduite à une seule occurrence si c'est une
    interjection, et supprimée sinon.
    """
    cles = [_cle_mot(m) for m in mots]
    i = 0
    sortie: List[str] = []
    while i < len(mots):
        boucle = None
        for n in range(1, 9):
            unite = cles[i:i + n]
            if len(unite) < n or not any(unite):
                continue
            repetitions = 1
            while cles[i + repetitions * n:i + (repetitions + 1) * n] == unite:
                repetitions += 1
            if repetitions >= 4:
                boucle = (n, repetitions)
                break
        if boucle is None:
            sortie.append(mots[i])
            i += 1
            continue
        n, repetitions = boucle
        if n == 1 and _INTERJECTION.match(cles[i]):
            sortie.append(mots[i])
        i += n * repetitions
    return sortie


def _nettoyer_transcription(texte: str, duree_sec: Optional[float] = None) -> str:
    """Retire ce qui n'est pas de la parole (hallucinations, boucles, cris onomatopéiques, comptages)."""
    t = texte.strip()
    if not t or _est_hallucination(t) or _MOTIFS_PARASITES.search(t):
        return ""
    if re.fullmatch(r"[\d\s.,]+", t) and len(re.findall(r"\d+", t)) >= 3:
        return ""
    # Lettres étirées : "AHHHHHHH" -> "AHH"
    t = re.sub(r"(?i)([^\W\d_])\1{3,}", lambda m: m.group(0)[:2], t)
    t = " ".join(_supprimer_boucles(t.split()))
    letters = [c for c in t if c.isalpha()]
    if not letters or (all(c.isascii() for c in letters) and not re.search(r"[aeiouy]", t, re.IGNORECASE)):
        return ""  # "Grrr", "Rrrr" : aucun mot à doubler
    if duree_sec and len(t) / max(duree_sec, 0.5) > 28:
        return ""  # débit impossible : boucle ou hallucination
    return t


def _normaliser_texte_crie(texte: str) -> str:
    """
    Whisper transcrit souvent les cris en MAJUSCULES ("WORTHY!"), ce qui dégrade fortement
    les modèles de traduction. On repasse en casse de phrase en conservant la ponctuation.
    """
    lettres = [c for c in texte if c.isalpha()]
    if len(lettres) < 3 or sum(c.isupper() for c in lettres) / len(lettres) < 0.7:
        return texte
    minuscule = re.sub(r"[^\W\d_]+(?:'[^\W\d_]+)*", lambda m: m.group(0).lower(), texte)
    minuscule = re.sub(r"\bi\b", "I", minuscule)
    return re.sub(r"(^|[.!?]\s+)([^\W\d_])", lambda m: m.group(1) + m.group(2).upper(), minuscule)


def _estimer_duree_paroles(texte: str, caracteres_par_seconde: float = 14.0) -> float:
    """
    Estimation de la durée de parole en secondes.
    Utile pour avertir si une réplique risque d'être trop longue.
    """
    if not texte:
        return 0.0

    propre = "".join(ch for ch in texte if ch.isalnum() or ch.isspace())
    return max(0.30, len(propre) / caracteres_par_seconde)


def _longueur_texte_effective(texte: str) -> int:
    """
    Mesure la longueur parlée effective d'un texte (caractères alphanumériques + espaces simples).
    Retourne la longueur normalisée brute si aucune lettre/chiffre n'est présente.
    """
    if not texte:
        return 0

    normalise = " ".join(texte.split())
    if not normalise:
        return 0

    propre = re.sub(r"\s+", " ", "".join(ch for ch in normalise if ch.isalnum() or ch.isspace())).strip()
    return len(propre) if propre else len(normalise)


def _est_traduction_valide(candidat: str, original: str, eos_trouve: bool = True) -> bool:
    """Vérifie qu'une traduction candidate est complète et sans répétition anormale."""
    candidat = (candidat or "").strip()
    if not candidat or not eos_trouve:
        return False

    if any(ch.isalnum() for ch in original) and not any(ch.isalnum() for ch in candidat):
        return False

    # Écarte les boucles de répétition (ex: "je ne je ne je ne je ne")
    if re.search(r"\b(\w+)(?:\s+\1){3,}", candidat.lower()) and not re.search(
        r"\b(\w+)(?:\s+\1){3,}", original.lower()
    ):
        return False

    return True


def _decouper_phrases_longues(texte: str, tokenizer, max_tokens: int = 350) -> List[str]:
    """Découpe un texte très long par phrases afin d'éviter toute troncature à 512 tokens."""
    texte = (texte or "").strip()
    if not texte:
        return []

    def _nb_tokens(chunk: str) -> int:
        encoded = tokenizer([chunk], return_tensors="pt", padding=False, truncation=False)
        input_ids = encoded["input_ids"]
        return int(input_ids.shape[-1]) if hasattr(input_ids, "shape") else len(input_ids[0])

    if _nb_tokens(texte) <= max_tokens:
        return [texte]

    phrases = [p.strip() for p in re.split(r"(?<=[.!?…])\s+", texte) if p.strip()]
    if len(phrases) <= 1:
        return [texte]

    morceaux: List[str] = []
    courant = ""
    for phrase in phrases:
        candidat = f"{courant} {phrase}".strip() if courant else phrase
        if courant and _nb_tokens(candidat) > max_tokens:
            morceaux.append(courant)
            courant = phrase
        else:
            courant = candidat
    if courant:
        morceaux.append(courant)

    return morceaux


def _extraire_candidats_generation(
    outputs,
    tokenizer,
    max_length: int = 512,
) -> List[Tuple[str, float, bool]]:
    """Extrait (texte, score, eos_trouve) depuis le retour de model.generate()."""
    sequences = outputs.sequences if hasattr(outputs, "sequences") else outputs
    raw_scores = getattr(outputs, "sequences_scores", None)

    eos_id = getattr(tokenizer, "eos_token_id", None)
    pad_id = getattr(tokenizer, "pad_token_id", None)

    resultats: List[Tuple[str, float, bool]] = []
    for idx, seq in enumerate(sequences):
        seq_list = seq.tolist() if hasattr(seq, "tolist") else list(seq)
        eos_trouve = len(seq_list) < max_length or (
            eos_id is not None and eos_id != pad_id and int(eos_id) in seq_list[1:]
        )
        texte = tokenizer.decode(seq, skip_special_tokens=True).strip()
        if raw_scores is not None:
            score = float(raw_scores[idx].item() if hasattr(raw_scores[idx], "item") else raw_scores[idx])
        else:
            score = -float(idx)
        resultats.append((texte, score, eos_trouve))

    return resultats


def _generer_candidats_marian(
    model,
    tokenizer,
    text: str,
    device,
    num_beams: int,
    length_penalty: float,
    max_length: int = 512,
    forced_bos_token_id: Optional[int] = None,
) -> List[Tuple[str, float, bool]]:
    """Génère plusieurs traductions candidates via beam search pour un length_penalty donné."""
    inputs = tokenizer([text], return_tensors="pt", padding=True, truncation=True, max_length=max_length)
    inputs = {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}

    gen_kwargs = {
        "max_length": max_length,
        "num_beams": num_beams,
        "num_return_sequences": num_beams,
        "length_penalty": length_penalty,
        "early_stopping": True,
        "return_dict_in_generate": True,
        "output_scores": True,
    }
    if forced_bos_token_id is not None:
        gen_kwargs["forced_bos_token_id"] = forced_bos_token_id

    with torch.no_grad():
        try:
            outputs = model.generate(**inputs, **gen_kwargs)
        except TypeError:
            # Repli si un modèle/wrapper n'accepte pas tous les arguments étendus
            fallback_kwargs = {"max_length": max_length}
            if forced_bos_token_id is not None:
                fallback_kwargs["forced_bos_token_id"] = forced_bos_token_id
            outputs = model.generate(**inputs, **fallback_kwargs)

    return _extraire_candidats_generation(outputs, tokenizer, max_length=max_length)


def _enregistrer_passe_candidats(
    stock: Dict[str, Dict],
    bruts: List[Tuple[str, float, bool]],
    original: str,
    pass_penalty: float,
) -> List[Dict]:
    """Normalise les scores d'une passe de beam search et fusionne les candidats uniques."""
    non_vides = [(txt, score, eos) for txt, score, eos in bruts if txt]
    if not non_vides:
        return []

    best_score = max(score for _, score, _ in non_vides)
    scale = max(abs(best_score), 1.0)
    entrees_passe: List[Dict] = []

    for txt, score, eos in non_vides:
        cand_len = _longueur_texte_effective(txt)
        norm_quality_loss = max(0.0, (best_score - score) / scale)
        valide = _est_traduction_valide(txt, original, eos_trouve=eos)
        entree = {
            "text": txt,
            "length": cand_len,
            "norm_quality_loss": norm_quality_loss,
            "pass_penalty": pass_penalty,
            "valid": valide,
        }
        entrees_passe.append(entree)

        precedent = stock.get(txt)
        score_courant = norm_quality_loss + pass_penalty
        if precedent is None or (entree["valid"] and not precedent["valid"]) or (
            entree["valid"] == precedent["valid"]
            and score_courant < precedent["norm_quality_loss"] + precedent["pass_penalty"]
        ):
            stock[txt] = entree

    return entrees_passe


def _selectionner_meilleur_candidat(
    candidats: List[Dict],
    orig_len: int,
    quality_weight: float = 0.35,
) -> str:
    """Choisit le candidat combinant proximité de longueur et qualité linguistique."""
    if not candidats:
        return ""

    valides = [c for c in candidats if c["valid"]]
    pool = valides if valides else candidats

    denom = max(orig_len, 8)

    def _cout(c: Dict) -> Tuple[float, float]:
        length_err = abs(c["length"] - orig_len) / denom
        cout_total = length_err + quality_weight * c["norm_quality_loss"] + c["pass_penalty"]
        # En cas d'égalité stricte, préfère la formulation légèrement plus compacte pour le doublage
        return (cout_total, float(c["length"]))

    meilleur = min(pool, key=_cout)
    return meilleur["text"]


def traduire_texte_longueur_proche(
    text: str,
    tokenizer,
    model,
    device=None,
    match_length: bool = True,
    tolerance: float = 0.15,
    num_beams: int = 6,
    quality_weight: float = 0.35,
    max_length: int = 512,
    forced_bos_token_id: Optional[int] = None,
) -> str:
    """
    Traduit un texte (MarianMT ou NLLB-200) en sélectionnant une traduction complète et naturelle
    dont la longueur est la plus proche possible de celle du texte original.
    """
    if not text or not text.strip() or model is None or tokenizer is None:
        return ""

    if device is None:
        try:
            device = next(model.parameters()).device
        except Exception:
            device = torch.device("cpu")

    morceaux = _decouper_phrases_longues(text, tokenizer, max_tokens=350)
    if len(morceaux) > 1:
        traduits = [
            traduire_texte_longueur_proche(
                morceau,
                tokenizer=tokenizer,
                model=model,
                device=device,
                match_length=match_length,
                tolerance=tolerance,
                num_beams=num_beams,
                quality_weight=quality_weight,
                max_length=max_length,
                forced_bos_token_id=forced_bos_token_id,
            )
            for morceau in morceaux
        ]
        return " ".join(t for t in traduits if t).strip()

    texte_propre = morceaux[0]

    if not match_length or num_beams <= 1:
        inputs = tokenizer([texte_propre], return_tensors="pt", padding=True, truncation=True, max_length=max_length)
        inputs = {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}
        gen_kwargs = {"max_length": max_length}
        if forced_bos_token_id is not None:
            gen_kwargs["forced_bos_token_id"] = forced_bos_token_id
        with torch.no_grad():
            translated = model.generate(**inputs, **gen_kwargs)
        seq = translated.sequences[0] if hasattr(translated, "sequences") else translated[0]
        return tokenizer.decode(seq, skip_special_tokens=True).strip()

    orig_len = _longueur_texte_effective(texte_propre)
    lower_bound = orig_len * (1.0 - tolerance)
    upper_bound = orig_len * (1.0 + tolerance)

    def _dans_tolerance(entrees: List[Dict]) -> bool:
        for e in entrees:
            if not e["valid"] or e["norm_quality_loss"] > 0.45:
                continue
            if lower_bound <= e["length"] <= upper_bound or abs(e["length"] - orig_len) <= 2:
                return True
        return False

    stock: Dict[str, Dict] = {}

    # Passe 1 : léger biais de concision pour garder un débit adapté au doublage
    passe1 = _enregistrer_passe_candidats(
        stock,
        _generer_candidats_marian(
            model,
            tokenizer,
            texte_propre,
            device,
            num_beams=num_beams,
            length_penalty=0.6,
            max_length=max_length,
            forced_bos_token_id=forced_bos_token_id,
        ),
        original=texte_propre,
        pass_penalty=0.0,
    )

    if passe1 and not _dans_tolerance(passe1):
        valides_p1 = [e for e in passe1 if e["valid"]] or passe1
        min_len = min(e["length"] for e in valides_p1)
        max_len = max(e["length"] for e in valides_p1)

        if min_len > upper_bound:
            # Passe 2 : encourage des formulations plus courtes et idiomatiques
            passe2 = _enregistrer_passe_candidats(
                stock,
                _generer_candidats_marian(
                    model,
                    tokenizer,
                    texte_propre,
                    device,
                    num_beams=num_beams,
                    length_penalty=-0.2,
                    max_length=max_length,
                    forced_bos_token_id=forced_bos_token_id,
                ),
                original=texte_propre,
                pass_penalty=0.04,
            )
            valides_p2 = [e for e in passe2 if e["valid"]] or passe2
            min_len_p2 = min((e["length"] for e in valides_p2), default=min_len)
            if not _dans_tolerance(passe2) and min_len_p2 > orig_len * (1.0 + tolerance + 0.10):
                # Passe 3 : recherche encore plus compacte si toutes les variantes restent nettement trop longues
                _enregistrer_passe_candidats(
                    stock,
                    _generer_candidats_marian(
                        model,
                        tokenizer,
                        texte_propre,
                        device,
                        num_beams=num_beams,
                        length_penalty=-0.6,
                        max_length=max_length,
                        forced_bos_token_id=forced_bos_token_id,
                    ),
                    original=texte_propre,
                    pass_penalty=0.08,
                )
        elif max_len < lower_bound:
            # Passe 2 : encourage une traduction un peu plus étoffée si elle est trop courte
            _enregistrer_passe_candidats(
                stock,
                _generer_candidats_marian(
                    model,
                    tokenizer,
                    texte_propre,
                    device,
                    num_beams=num_beams,
                    length_penalty=1.4,
                    max_length=max_length,
                    forced_bos_token_id=forced_bos_token_id,
                ),
                original=texte_propre,
                pass_penalty=0.04,
            )

    return _selectionner_meilleur_candidat(
        list(stock.values()),
        orig_len=orig_len,
        quality_weight=quality_weight,
    )


def generer_fichier_texte_traduction(
    dialogues: List[Dict],
    txt_path: Path,
    target_lang: str = "mg",
    source_lang: Optional[str] = None,
) -> Path:
    """
    Génère un fichier texte propre et lisible pour la traduction manuelle vers `target_lang`.
    Préserve le texte déjà saisi si disponible.
    """
    txt_path = Path(txt_path).resolve()
    txt_path.parent.mkdir(parents=True, exist_ok=True)
    lang_info = config.get_language_info(target_lang)
    tag = "MG" if lang_info["code"] == "mg" else lang_info["code"].upper()
    source_arg = f" --source-lang {source_lang}" if source_lang else ""

    lignes = [
        "# ==============================================================================",
        f"# {lang_info['flag']} FICHIER DE TRADUCTION ({lang_info['name'].upper()}) DES RÉPLIQUES DU FILM",
        "# ==============================================================================",
        "# INSTRUCTIONS :",
        f"# 1. Complétez votre traduction sur la ligne '{tag}: ' pour chaque réplique.",
        "# 2. Vous pouvez écouter l'audio original dans le dossier 'segments/' de votre workspace.",
        "# 3. Ne modifiez pas les lignes d'en-tête [REPLIQUE ...] ni 'ORIGINAL:'.",
        "# 4. Une fois terminé, enregistrez ce fichier et lancez la commande suivante :",
        f"#      python pipeline.py <nom_video> --step 4{source_arg}",
        "# ==============================================================================\n",
    ]

    for d in dialogues:
        idx = d["index"]
        speaker = d["speaker"]
        start = d["start"]
        end = d["end"]
        duration = d["duration"]
        orig_text = d.get("original_text", "").strip()
        tgt_text = d.get("target_text") or d.get("malgache_text") or d.get("french_text") or ""

        audio_ref = Path(d.get("audio_segment_original", "")).name if d.get("audio_segment_original") else ""

        lignes.append(f"[REPLIQUE {idx:05d}] [{start:06.2f}s -> {end:06.2f}s] (Durée: {duration:.2f}s) Acteur: {speaker}")
        if audio_ref:
            lignes.append(f"AUDIO: {audio_ref}")
        lignes.append(f"ORIGINAL: {orig_text}")
        lignes.append(f"{tag}: {tgt_text.strip()}\n")

    txt_path.write_text("\n".join(lignes), encoding="utf-8")
    return txt_path


def generer_fichier_texte_malgache(dialogues: List[Dict], txt_path: Path) -> Path:
    """Rétrocompatibilité : génère le fichier texte manuel pour le malgache."""
    return generer_fichier_texte_traduction(dialogues, txt_path, target_lang="mg")


def synchroniser_dialogues_depuis_txt(
    txt_path: Path,
    json_path: Optional[Path] = None,
    target_lang: Optional[str] = None,
) -> Tuple[List[Dict], int, int]:
    """
    Lit un fichier texte de traduction complété par l'utilisateur,
    met à jour les dialogues et synchronise 'dialogues_traduits.json'.

    Retourne :
        (dialogues_a_jour, nombre_completes, nombre_vides)
    """
    txt_path = Path(txt_path).resolve()
    if not txt_path.is_file():
        raise FileNotFoundError(f"Fichier de dialogues introuvable : {txt_path}")

    # Charger le JSON existant s'il existe pour conserver les métadonnées audio
    base_dialogues: Dict[int, Dict] = {}
    if json_path and Path(json_path).is_file():
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                for item in json.load(f):
                    base_dialogues[item["index"]] = item
        except Exception:
            pass

    content = txt_path.read_text(encoding="utf-8")

    # Regex pour extraire chaque bloc de réplique (supporte MG:, FR:, EN:, TRAD:, etc.)
    pattern = re.compile(
        r"\[REPLIQUE\s+(\d+)\]"
        r"(?:.*?\[([\d\.]+)s\s*->\s*([\d\.]+)s\])?"
        r"(?:.*?Acteur:\s*([A-Za-z0-9_]+))?"
        r"(?:.*?AUDIO:\s*([^\n]+))?"
        r".*?ORIGINAL:\s*([^\n]*)"
        r".*?(?:MG|TRAD|[A-Z]{2,5}(?:-[A-Z]{2})?):\s*([^\n]*)",
        re.DOTALL
    )

    updated_dialogues = []
    nb_completes = 0
    nb_vides = 0
    resolved_target = config.resolve_language_code(target_lang or config.TARGET_LANGUAGE)

    for match in pattern.finditer(content):
        idx = int(match.group(1))
        start_str = match.group(2)
        end_str = match.group(3)
        speaker_str = match.group(4)
        audio_name = match.group(5)
        orig_text = match.group(6).strip()
        tgt_text = match.group(7).strip()

        base = base_dialogues.get(idx, {})
        start = float(start_str) if start_str else base.get("start", 0.0)
        end = float(end_str) if end_str else base.get("end", 0.0)
        duration = round(end - start, 3) if end > start else base.get("duration", 0.0)
        speaker = speaker_str if speaker_str else base.get("speaker", "V1")

        audio_path = base.get("audio_segment_original")
        if not audio_path and audio_name:
            audio_path = str(txt_path.parent / "segments" / audio_name.strip())

        if tgt_text:
            nb_completes += 1
        else:
            nb_vides += 1

        entry = {
            "index": idx,
            "speaker": speaker,
            "start": round(start, 3),
            "end": round(end, 3),
            "duration": round(duration, 3),
            "audio_segment_original": audio_path,
            "original_text": orig_text or base.get("original_text", ""),
            "target_language": base.get("target_language", resolved_target),
            "target_text": tgt_text,
            "french_text": tgt_text,  # Rétrocompatibilité avec les étapes suivantes
        }
        if entry["target_language"] == "mg":
            entry["malgache_text"] = tgt_text
        updated_dialogues.append(entry)

    updated_dialogues = sorted(updated_dialogues, key=lambda d: (d["start"], d["index"]))

    if json_path:
        json_path = Path(json_path).resolve()
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(updated_dialogues, f, ensure_ascii=False, indent=2)

    return updated_dialogues, nb_completes, nb_vides


def _preparer_cuda12_pour_whisper() -> bool:
    """Garantit que libcublas.so.12 est accessible pour faster-whisper/ctranslate2 (ex. Colab CUDA 13)."""
    if sys.platform != "linux":
        return True

    def _can_load() -> bool:
        try:
            ctypes.CDLL("libcublas.so.12")
            return True
        except OSError:
            return False

    if _can_load():
        return True

    def _find_nvidia_lib_dirs() -> List[str]:
        dirs = []
        for sp in site.getsitepackages():
            dirs.extend(glob.glob(os.path.join(sp, "nvidia", "*", "lib")))
        return sorted(set(dirs))

    lib_dirs = _find_nvidia_lib_dirs()
    has_cublas12 = any(os.path.isfile(os.path.join(d, "libcublas.so.12")) for d in lib_dirs)

    if not has_cublas12:
        try:
            print("📦 Installation des librairies CUDA 12 pour faster-whisper...")
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", "-q", "nvidia-cublas-cu12", "nvidia-cudnn-cu12"]
            )
            lib_dirs = _find_nvidia_lib_dirs()
        except Exception as e:
            print(f"⚠️ Installation CUDA 12 impossible ({e}).")

    if lib_dirs:
        try:
            with open("/etc/ld.so.conf.d/nvidia-cu12.conf", "w", encoding="utf-8") as f:
                f.write("\n".join(lib_dirs) + "\n")
            subprocess.run(["ldconfig"], check=False)
        except OSError:
            pass

        for lib_name in ("libcublasLt.so.12", "libcublas.so.12", "libcudnn.so.9"):
            for d in lib_dirs:
                lib_path = os.path.join(d, lib_name)
                if os.path.isfile(lib_path):
                    try:
                        ctypes.CDLL(lib_path, mode=ctypes.RTLD_GLOBAL)
                    except OSError:
                        pass

    return _can_load()


class TranscripteurTraducteur:
    """
    Gère la transcription audio (Faster-Whisper) et la traduction multilingue
    (NLLB-200 multilingue, MarianMT pour EN->FR, ou manuelle).
    """

    def __init__(
        self,
        whisper_model_size: str = config.WHISPER_MODEL,
        translation_model_name: str = config.TRANSLATION_MODEL,
        device: str = config.DEVICE,
        compute_type: str = config.WHISPER_COMPUTE_TYPE,
        source_lang: str = config.SOURCE_LANGUAGE,
        target_lang: str = config.TARGET_LANGUAGE,
        translation_engine: str = getattr(config, "TRANSLATION_ENGINE", "auto"),
        multilingual_model_name: str = getattr(config, "MULTILINGUAL_TRANSLATION_MODEL", "facebook/nllb-200-distilled-600M"),
        manual_mode: Optional[bool] = None,
        load_whisper: bool = True,
    ):
        self.whisper_model_size = whisper_model_size
        self.device = device
        self.torch_device = torch.device(device)
        self.source_lang = (
            "auto"
            if not source_lang or str(source_lang).strip().lower() == "auto"
            else config.resolve_language_code(source_lang)
        )
        self.target_lang = config.resolve_language_code(target_lang)
        self.translation_engine = (translation_engine or "auto").strip().lower()
        self.multilingual_model_name = multilingual_model_name
        mg_model = getattr(config, "MALAGASY_TRANSLATION_MODEL", None)
        default_model = getattr(config, "MULTILINGUAL_TRANSLATION_MODEL", multilingual_model_name)
        if mg_model and "mg" in (self.target_lang, self.source_lang) and multilingual_model_name == default_model:
            self.multilingual_model_name = mg_model
        self._language_votes: Dict[str, int] = {}
        self.manual_mode = getattr(config, "MANUAL_TRANSLATION", False) if manual_mode is None else bool(manual_mode)

        whisper_device = device
        whisper_compute = compute_type
        if load_whisper and whisper_device == "cuda" and not _preparer_cuda12_pour_whisper():
            print("⚠️ libcublas.so.12 indisponible pour Faster-Whisper, bascule Whisper sur CPU (int8).")
            whisper_device = "cpu"
            whisper_compute = "int8"

        self.whisper_device = whisper_device
        self.whisper = None
        if load_whisper:
            print(f"Chargement du modèle de transcription Faster-Whisper ({whisper_device})...")
            self.whisper = WhisperModel(
                whisper_model_size,
                device=whisper_device,
                compute_type=whisper_compute
            )
            print("✓ Faster-Whisper chargé avec succès.")

        self.translator = None
        self.tokenizer = None
        self.nllb_model = None
        self.nllb_tokenizer = None

        if not self.manual_mode:
            pivot_mg = self.target_lang == "mg" and getattr(config, "MALAGASY_PIVOT_FRENCH", True)
            use_marian = (
                self.translation_engine == "marian"
                or (
                    self.translation_engine == "auto"
                    and self.source_lang in ("auto", "en")
                    and (self.target_lang == "fr" or pivot_mg)
                )
            )
            if use_marian:
                try:
                    from transformers import MarianMTModel, MarianTokenizer
                    print(f"Chargement du modèle de traduction MarianMT ({translation_model_name})...")
                    self.tokenizer = MarianTokenizer.from_pretrained(translation_model_name)
                    self.translator = MarianMTModel.from_pretrained(translation_model_name)
                    self.translator.to(self.torch_device)
                    print("✓ MarianMT chargé.")
                except Exception as e:
                    print(f"⚠️ MarianMT non disponible ({e}), bascule vers NLLB-200 multilingue.")
                    self._charger_nllb()

            if self.translator is None or self.target_lang != "fr":
                self._charger_nllb()

    def _charger_nllb(self) -> bool:
        """Charge le modèle multilingue NLLB-200 (200 langues dont Malgache plt_Latn)."""
        if self.nllb_model is not None and self.nllb_tokenizer is not None:
            return True
        try:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            print(f"Chargement du modèle de traduction multilingue NLLB-200 ({self.multilingual_model_name})...")
            self.nllb_tokenizer = AutoTokenizer.from_pretrained(self.multilingual_model_name)
            self.nllb_model = AutoModelForSeq2SeqLM.from_pretrained(self.multilingual_model_name)
            self.nllb_model.to(self.torch_device)
            self.nllb_model.eval()
            print("✓ NLLB-200 multilingue chargé avec succès.")
            return True
        except Exception as e:
            print(f"⚠️ NLLB-200 non disponible ({e}), repli sur le texte original / mode manuel.")
            return False

    def _lancer_whisper(self, audio, language: Optional[str]) -> Dict:
        """Transcrit un signal (chemin ou tableau 16 kHz) et retourne texte + indicateurs de confiance."""
        if self.whisper is None:
            raise RuntimeError("Le modèle Whisper n'a pas été chargé.")
        segments, info = self.whisper.transcribe(
            audio,
            language=language,
            beam_size=config.WHISPER_BEAM_SIZE,
            # Les fichiers sont déjà des répliques découpées par la diarisation : le VAD de Whisper
            # supprimerait le début ou la fin d'une phrase criée.
            vad_filter=False,
            condition_on_previous_text=False,
            temperature=list(config.WHISPER_TEMPERATURES),
            compression_ratio_threshold=config.WHISPER_COMPRESSION_RATIO_THRESHOLD,
            # Par défaut Whisper jette les cris (no_speech élevé + logprob faible) : on filtre nous-mêmes.
            log_prob_threshold=None,
            no_speech_threshold=None,
        )
        kept = [seg for seg in segments if seg.text.strip()]
        text = " ".join(seg.text.strip() for seg in kept).strip()
        duree = len(audio) / 16000.0 if isinstance(audio, np.ndarray) else None
        text = _nettoyer_transcription(text, duree)
        if kept and text:
            weights = [max(seg.end - seg.start, 0.05) for seg in kept]
            avg_logprob = float(np.average([seg.avg_logprob for seg in kept], weights=weights))
            no_speech = float(np.average([seg.no_speech_prob for seg in kept], weights=weights))
        else:
            avg_logprob, no_speech = -99.0, 1.0
        return {
            "text": text,
            "avg_logprob": avg_logprob,
            "no_speech_prob": no_speech,
            "language": getattr(info, "language", None),
            "language_probability": float(getattr(info, "language_probability", 1.0) or 0.0),
        }

    def _langue_dominante(self) -> Optional[str]:
        total = sum(self._language_votes.values())
        if total < 5:
            return None
        lang, votes = max(self._language_votes.items(), key=lambda kv: kv[1])
        return lang if votes / total >= 0.7 else None

    @staticmethod
    def _score_resultat(res: Dict) -> float:
        if not res["text"] or _est_hallucination(res["text"]):
            return -100.0
        return res["avg_logprob"] - 1.5 * max(0.0, res["no_speech_prob"] - 0.5)

    def _est_confiant(self, res: Dict) -> bool:
        return (
            bool(res["text"])
            and not _est_hallucination(res["text"])
            and res["avg_logprob"] >= config.WHISPER_RETRY_MIN_AVG_LOGPROB
            and res["no_speech_prob"] <= config.WHISPER_RETRY_MAX_NO_SPEECH_PROB
        )

    def transcrire_audio(
        self,
        audio_path: str | Path,
        fallback_audio_path: str | Path | None = None,
        start: float | None = None,
        end: float | None = None,
    ) -> Tuple[str, str]:
        """
        Transcrit un segment audio.
        Détecte automatiquement la langue parlée si source_lang est 'auto'.

        Les voix criées / saturées sont reprises avec d'autres traitements du signal
        (filtre passe-bande, puis mixage original `fallback_audio_path` sur [start, end])
        et on garde la transcription la plus fiable.

        Retourne : (texte_transcrit, langue_detectee)
        """
        lang_param = None if (not self.source_lang or self.source_lang.lower() == "auto") else self.source_lang

        samples, sr = audio_utils.read_mono_slice(audio_path)
        candidates: List[Tuple[np.ndarray, str]] = [(audio_utils.prepare_for_whisper(samples, sr, "normal"), "normal")]
        if config.WHISPER_RETRY_DIFFICULT_AUDIO:
            candidates.append((audio_utils.prepare_for_whisper(samples, sr, "bandpass"), "bandpass"))
            if fallback_audio_path and start is not None and end is not None and Path(fallback_audio_path).is_file():
                mix, mix_sr = audio_utils.read_mono_slice(fallback_audio_path, start, end)
                if mix.size:
                    candidates.append((audio_utils.prepare_for_whisper(mix, mix_sr, "normal"), "mixage"))

        def _run_all() -> Dict:
            best: Optional[Dict] = None
            for audio, label in candidates:
                res = self._lancer_whisper(audio, lang_param)
                res["variant"] = label
                if best is None or self._score_resultat(res) > self._score_resultat(best):
                    best = res
                if self._est_confiant(res):
                    break
            return best

        try:
            best = _run_all()
        except RuntimeError as exc:
            err_msg = str(exc).lower()
            if self.whisper_device == "cuda" and ("libcublas" in err_msg or "cudnn" in err_msg):
                print("⚠️ Erreur CUDA 12 Faster-Whisper, bascule automatique de Whisper sur CPU (int8)...")
                self.whisper_device = "cpu"
                self.whisper = WhisperModel(
                    self.whisper_model_size,
                    device="cpu",
                    compute_type="int8"
                )
                best = _run_all()
            else:
                raise

        # Langue auto peu fiable (typique d'un cri) : on réessaie avec la langue dominante du film
        detected = best.get("language") or self.source_lang or "inconnu"
        if lang_param is None:
            dominant = self._langue_dominante()
            if (
                dominant
                and detected != dominant
                and best["language_probability"] < config.WHISPER_LANGUAGE_RETRY_PROB
            ):
                audio = candidates[0][0]
                retry = self._lancer_whisper(audio, dominant)
                retry["variant"] = best["variant"]
                if self._score_resultat(retry) >= self._score_resultat(best) - 0.3:
                    best, detected = retry, dominant
                    best["language"] = dominant
            elif best["text"] and best["language_probability"] >= 0.7:
                self._language_votes[detected] = self._language_votes.get(detected, 0) + 1

        text = best["text"]
        bruit = best["no_speech_prob"] > config.WHISPER_REJECT_NO_SPEECH_PROB and best["avg_logprob"] < -1.0
        if not text or _est_hallucination(text) or bruit or best["avg_logprob"] < config.WHISPER_ACCEPT_MIN_AVG_LOGPROB:
            return "", detected
        if best["variant"] != "normal":
            print(f"  🔁 Transcription retrouvée via la variante « {best['variant']} » (voix forte/saturée).")
        return text, detected

    def _get_nllb_forced_bos_id(self, tgt_nllb: str) -> Optional[int]:
        if self.nllb_tokenizer is None:
            return None
        lang_map = getattr(self.nllb_tokenizer, "lang_code_to_id", None)
        if isinstance(lang_map, dict) and tgt_nllb in lang_map:
            return int(lang_map[tgt_nllb])
        tok_id = self.nllb_tokenizer.convert_tokens_to_ids(tgt_nllb)
        return int(tok_id) if tok_id is not None else None

    def _traduire_paire(self, text: str, src_canonical: str, tgt_canonical: str) -> str:
        """Traduit directement d'une langue canonique `src_canonical` vers `tgt_canonical`."""
        if not text or not text.strip():
            return ""
        if src_canonical == tgt_canonical:
            return text.strip()

        match_len = getattr(config, "TRANSLATION_MATCH_LENGTH", True)
        tolerance = float(getattr(config, "TRANSLATION_LENGTH_TOLERANCE", 0.15))
        num_beams = int(getattr(config, "TRANSLATION_NUM_BEAMS", 6))
        quality_weight = float(getattr(config, "TRANSLATION_LENGTH_QUALITY_WEIGHT", 0.35))

        # Cas 1 : MarianMT chargé pour EN -> FR
        if (
            self.translator is not None
            and self.tokenizer is not None
            and tgt_canonical == "fr"
            and (src_canonical == "en" or self.translation_engine == "marian")
        ):
            return traduire_texte_longueur_proche(
                text=text,
                tokenizer=self.tokenizer,
                model=self.translator,
                device=self.torch_device,
                match_length=match_len,
                tolerance=tolerance,
                num_beams=num_beams,
                quality_weight=quality_weight,
            )

        # Cas 2 : NLLB-200 multilingue (toutes les autres paires dont FR -> MG et Malgache plt_Latn)
        if self._charger_nllb() and self.nllb_model is not None and self.nllb_tokenizer is not None:
            src_nllb = config.get_nllb_code(src_canonical, fallback="eng_Latn")
            tgt_nllb = config.get_nllb_code(tgt_canonical)
            self.nllb_tokenizer.src_lang = src_nllb
            forced_bos_id = self._get_nllb_forced_bos_id(tgt_nllb)
            return traduire_texte_longueur_proche(
                text=text,
                tokenizer=self.nllb_tokenizer,
                model=self.nllb_model,
                device=self.torch_device,
                match_length=match_len,
                tolerance=tolerance,
                num_beams=num_beams,
                quality_weight=quality_weight,
                forced_bos_token_id=forced_bos_id,
            )

        return ""

    def traduire_avec_pivot(
        self,
        text: str,
        detected_source_lang: Optional[str] = None,
    ) -> Tuple[str, Optional[str]]:
        """
        Traduit le texte vers `self.target_lang`.
        Si `self.target_lang == 'mg'` et que la source n'est pas le français,
        passe d'abord par le français (source -> fr -> mg) pour améliorer la fidélité.

        Retourne : (texte_final, texte_francais_pivot_ou_None)
        """
        if not text or not text.strip():
            return "", None
        if getattr(config, "NORMALIZE_SHOUTED_TEXT", True):
            text = _normaliser_texte_crie(text)

        effective_src = detected_source_lang if self.source_lang == "auto" else self.source_lang
        src_canonical = config.resolve_language_code(effective_src, default=effective_src or "en") if effective_src else "en"
        if src_canonical == self.target_lang:
            return text.strip(), None

        use_fr_pivot = (
            self.target_lang == "mg"
            and getattr(config, "MALAGASY_PIVOT_FRENCH", True)
            and src_canonical not in ("fr", "mg")
        )
        if use_fr_pivot:
            french_pivot = self._traduire_paire(text, src_canonical, "fr")
            if not french_pivot:
                return self._traduire_paire(text, src_canonical, "mg"), None
            malagasy_text = self._traduire_paire(french_pivot, "fr", "mg")
            return (malagasy_text or french_pivot), french_pivot

        return self._traduire_paire(text, src_canonical, self.target_lang), None

    def traduire_texte(self, text: str, detected_source_lang: Optional[str] = None) -> str:
        """
        Traduit automatiquement le texte vers `self.target_lang` en privilégiant
        une longueur proche du texte original (avec pivot français pour le malgache).
        """
        translated, _ = self.traduire_avec_pivot(text, detected_source_lang=detected_source_lang)
        return translated


def transcrire_et_traduire(
    segments_data: List[Dict],
    output_dir: str | Path,
    device: str = config.DEVICE,
    whisper_model_size: str = config.WHISPER_MODEL,
    source_lang: str = config.SOURCE_LANGUAGE,
    target_lang: str = config.TARGET_LANGUAGE,
    translation_engine: str = getattr(config, "TRANSLATION_ENGINE", "auto"),
    manual_mode: Optional[bool] = None,
) -> List[Dict]:
    """
    Parcourt chaque segment audio, transcrit les paroles originales,
    puis traduit automatiquement vers `target_lang` (ou prépare un fichier manuel).
    """
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    target_lang = config.resolve_language_code(target_lang)
    lang_info = config.get_language_info(target_lang)
    lang_tag = target_lang.upper()
    manual_mode = getattr(config, "MANUAL_TRANSLATION", False) if manual_mode is None else bool(manual_mode)
    subtitle_segments = [bool(seg.get("original_text")) for seg in segments_data]
    use_subtitles = bool(subtitle_segments) and all(subtitle_segments)
    if any(subtitle_segments) and not use_subtitles:
        raise ValueError("Les segments doivent tous provenir des sous-titres ou tous être transcrits.")
    if use_subtitles and (not source_lang or source_lang.lower() == "auto"):
        raise ValueError("Indiquez la langue des sous-titres avec --source-lang (par exemple --source-lang en).")

    json_path = output_dir / "dialogues_traduits.json"
    if target_lang == "mg":
        txt_filename = getattr(config, "DIALOGUES_MALGACHE_TXT", "dialogues_malgache.txt")
    else:
        txt_filename = f"dialogues_{target_lang}.txt"
    txt_path = output_dir / txt_filename

    print("=" * 60)
    if manual_mode:
        print(f"📝 ÉTAPE 3 : TRANSCRIPTION & TRADUCTION MANUELLE ({lang_info['flag']} {lang_info['name'].upper()})")
        print("=" * 60)
        print(f"Langue source demandée : {source_lang} (détection auto si 'auto')")
        print(f"Langue cible           : {lang_info['flag']} {lang_info['name']} ({target_lang})")
        print("Mode de traduction     : Manuel (répliques laissées vides à compléter)")
    else:
        print(f"📝 ÉTAPE 3 : TRANSCRIPTION & TRADUCTION AUTOMATIQUE ({lang_info['flag']} {lang_info['name'].upper()})")
        print("=" * 60)
        print(f"Langue source demandée : {source_lang} (détection auto si 'auto')")
        print(f"Langue cible           : {lang_info['flag']} {lang_info['name']} ({target_lang} / {lang_info['nllb_code']})")
        print(f"Moteur de traduction   : {translation_engine.upper()}")
    print(f"Segments à traiter     : {len(segments_data)}")

    # Vérifier s'il existe déjà un travail en cours uniquement en mode manuel
    existing_manual_texts: Dict[int, Tuple[str, str]] = {}
    if manual_mode and txt_path.is_file():
        try:
            prev_dialogues, _, _ = synchroniser_dialogues_depuis_txt(txt_path, target_lang=target_lang)
            for d in prev_dialogues:
                val = d.get("target_text") or d.get("malgache_text")
                if val:
                    existing_manual_texts[d["index"]] = (val, d.get("original_text", ""))
            if existing_manual_texts:
                print(f"✨ {len(existing_manual_texts)} traduction(s) préexistante(s) conservée(s).")
        except Exception as e:
            print(f"⚠️ Note sur fichier texte existant : {e}")

    if manual_mode and use_subtitles:
        current_texts = {seg["index"]: seg["original_text"] for seg in segments_data}
        if any(current_texts.get(idx) != original for idx, (_, original) in existing_manual_texts.items()):
            raise ValueError(
                f"Les sous-titres ont changé : déplacez ou sauvegardez {txt_path} "
                "avant de régénérer les traductions manuelles."
            )

    trans_engine = TranscripteurTraducteur(
        whisper_model_size=whisper_model_size,
        device=device,
        source_lang=source_lang,
        target_lang=target_lang,
        translation_engine=translation_engine,
        manual_mode=manual_mode,
        load_whisper=not use_subtitles,
    )

    texts_dir = output_dir / "texts"
    texts_dir.mkdir(parents=True, exist_ok=True)

    # Mixage original (voix + musique) : dernier recours quand Demucs a abîmé une voix criée
    original_mix_path = output_dir / "audio_original.wav"
    if not original_mix_path.is_file():
        original_mix_path = None

    dialogues = []
    total = len(segments_data)

    for i, seg in enumerate(segments_data, start=1):
        idx = seg["index"]
        audio_file = seg["audio_path"]
        speaker = seg["speaker"]
        start = seg["start"]
        end = seg["end"]
        duration = seg["duration"]
        seg_text_file = texts_dir / f"text_{idx:05d}_{speaker}.txt"

        print(f"\n[{i}/{total}] Réplique de {speaker} ({start:.2f}s -> {end:.2f}s, {duration:.2f}s)")

        if use_subtitles:
            original_text, lang_detected = seg["original_text"], source_lang
        else:
            original_text, lang_detected = trans_engine.transcrire_audio(
                audio_file,
                fallback_audio_path=original_mix_path,
                start=start,
                end=end,
            )
        if not original_text:
            seg_text_file.write_text("", encoding="utf-8")
            print("  (Aucune parole détectée, fichier texte vide créé, réplique ignorée)")
            continue

        print(f"  🗣️ [{lang_detected.upper()}] : \"{original_text}\"")

        # 2. Traduction automatique vers `target_lang` OU mode manuel
        french_pivot_text: Optional[str] = None
        if manual_mode:
            previous_text, previous_original = existing_manual_texts.get(idx, ("", ""))
            target_text = previous_text if not use_subtitles or previous_original == original_text else ""
            if target_text:
                print(f"  {lang_info['flag']} [{lang_tag} déjà renseigné] : \"{target_text}\"")
            else:
                print(f"  {lang_info['flag']} [{lang_tag} laissé vide] : (à compléter dans {txt_path.name})")
        else:
            detected_canonical = config.resolve_language_code(lang_detected, default=lang_detected.lower())
            if detected_canonical == target_lang:
                target_text = original_text
                print(f"  {lang_info['flag']} [{lang_tag} déjà dans la langue cible] : \"{target_text}\"")
            else:
                translated, french_pivot_text = trans_engine.traduire_avec_pivot(
                    original_text,
                    detected_source_lang=lang_detected,
                )
                target_text = translated or original_text
                if french_pivot_text:
                    print(f"  🇫🇷 [FR pivot] : \"{french_pivot_text}\"")
                orig_len = _longueur_texte_effective(original_text)
                target_len = _longueur_texte_effective(target_text)
                ratio = (target_len / orig_len) if orig_len > 0 else 1.0
                print(
                    f"  {lang_info['flag']} [{lang_tag} traduit] ({orig_len} → {target_len} car., {ratio:.2f}x) : "
                    f"\"{target_text}\""
                )

        # Un fichier texte dédié par segment audio à traduire
        seg_text_file.write_text(target_text.strip(), encoding="utf-8")

        entry = {
            "index": idx,
            "speaker": speaker,
            "start": start,
            "end": end,
            "duration": duration,
            "audio_segment_original": audio_file,
            "video_segment_path": seg.get("video_segment_path"),
            "music_segment_path": seg.get("music_segment_path"),
            "text_file": str(seg_text_file),
            "original_language": lang_detected,
            "original_text": original_text,
            "target_language": target_lang,
            "target_text": target_text,
            "french_text": target_text,  # Rétrocompatibilité
        }
        if french_pivot_text:
            entry["french_pivot_text"] = french_pivot_text
        if target_lang == "mg":
            entry["malgache_text"] = target_text
        dialogues.append(entry)

    # Sauvegarde des dialogues en JSON (et en TXT si mode manuel)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(dialogues, f, ensure_ascii=False, indent=2)

    if manual_mode:
        generer_fichier_texte_traduction(
            dialogues, txt_path, target_lang=target_lang,
            source_lang=source_lang if use_subtitles else None,
        )
        tag = "MG" if target_lang == "mg" else lang_tag
        print("\n" + "=" * 70)
        print(f"✅ ÉTAPE 3 TERMINÉE : FICHIER TEXTE ({lang_info['name'].upper()}) PRÊT !")
        print("=" * 70)
        print(f"📄 Fichier texte à compléter :")
        print(f"   👉 {txt_path}")
        print("\n📌 PROCÉDURE À SUIVRE :")
        print("  1. Ouvrez le fichier ci-dessus avec votre éditeur de texte.")
        print(f"  2. Pour chaque réplique, écrivez la traduction après '{tag}: '.")
        print("  3. Enregistrez les modifications du fichier.")
        print("  4. Lancez ensuite la commande suivante dans le terminal pour continuer :")
        source_arg = f" --source-lang {source_lang}" if use_subtitles else ""
        print(f"     👉 python pipeline.py <nom_de_la_video> --target-lang {target_lang} --step 4{source_arg}")
        print("=" * 70 + "\n")
    else:
        print("\n" + "=" * 70)
        print(f"✅ ÉTAPE 3 TERMINÉE : {len(dialogues)} réplique(s) traduite(s) en {lang_info['name']} ({lang_tag}) !")
        print(f"📄 Fichier JSON généré : {json_path}")
        print(f"📝 Fichiers texte individuels ({len(segments_data)}) : {texts_dir}")
        print("=" * 70 + "\n")

    return dialogues


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python step3_translation.py <chemin_segments_info.json> [dossier_sortie] [target_lang]")
        sys.exit(1)

    json_in = Path(sys.argv[1])
    out_dir = sys.argv[2] if len(sys.argv) >= 3 else json_in.parent
    tgt_lang = sys.argv[3] if len(sys.argv) >= 4 else config.TARGET_LANGUAGE

    with open(json_in, "r", encoding="utf-8") as f_in:
        segments_input = json.load(f_in)

    transcrire_et_traduire(segments_input, out_dir, target_lang=tgt_lang)

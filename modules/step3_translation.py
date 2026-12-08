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
import shutil
import site
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Permet l'import direct de config quel que soit le dossier d'exécution
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import soundfile as sf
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

    with torch.no_grad():
        try:
            outputs = model.generate(**inputs, **gen_kwargs)
        except TypeError:
            # Repli si un modèle/wrapper n'accepte pas tous les arguments étendus
            outputs = model.generate(**inputs, max_length=max_length)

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
) -> str:
    """
    Traduit un texte avec MarianMT en sélectionnant une traduction complète et naturelle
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
            )
            for morceau in morceaux
        ]
        return " ".join(t for t in traduits if t).strip()

    texte_propre = morceaux[0]

    if not match_length or num_beams <= 1:
        inputs = tokenizer([texte_propre], return_tensors="pt", padding=True, truncation=True, max_length=max_length)
        inputs = {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}
        with torch.no_grad():
            translated = model.generate(**inputs, max_length=max_length)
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

    # Passe 1 : léger biais de concision (le français étant souvent ~15-25 % plus long que l'anglais)
    passe1 = _enregistrer_passe_candidats(
        stock,
        _generer_candidats_marian(
            model, tokenizer, texte_propre, device, num_beams=num_beams, length_penalty=0.6, max_length=max_length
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
                    model, tokenizer, texte_propre, device, num_beams=num_beams, length_penalty=-0.2, max_length=max_length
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
                        model, tokenizer, texte_propre, device, num_beams=num_beams, length_penalty=-0.6, max_length=max_length
                    ),
                    original=texte_propre,
                    pass_penalty=0.08,
                )
        elif max_len < lower_bound:
            # Passe 2 : encourage une traduction un peu plus étoffée si elle est trop courte
            _enregistrer_passe_candidats(
                stock,
                _generer_candidats_marian(
                    model, tokenizer, texte_propre, device, num_beams=num_beams, length_penalty=1.4, max_length=max_length
                ),
                original=texte_propre,
                pass_penalty=0.04,
            )

    return _selectionner_meilleur_candidat(
        list(stock.values()),
        orig_len=orig_len,
        quality_weight=quality_weight,
    )


def generer_fichier_texte_malgache(dialogues: List[Dict], txt_path: Path) -> Path:
    """
    Génère un fichier texte propre et lisible pour la traduction en malgache.
    Laisse la ligne 'MG: ' vide pour que l'utilisateur puisse la compléter manuellement,
    ou préserve le texte déjà saisi si disponible.
    """
    txt_path = Path(txt_path).resolve()
    txt_path.parent.mkdir(parents=True, exist_ok=True)

    lignes = [
        "# ==============================================================================",
        "# 🇲🇬 FICHIER DE TRADUCTION EN MALGACHE DES RÉPLIQUES DU FILM",
        "# ==============================================================================",
        "# INSTRUCTIONS :",
        "# 1. Complétez votre traduction en malgache sur la ligne 'MG: ' pour chaque réplique.",
        "# 2. Vous pouvez écouter l'audio original dans le dossier 'segments/' de votre workspace.",
        "# 3. Ne modifiez pas les lignes d'en-tête [REPLIQUE ...] ni 'ORIGINAL:'.",
        "# 4. Une fois terminé, enregistrez ce fichier et lancez la commande suivante :",
        "#      python main.py <nom_video> --continuer",
        "#    (ou : python pipeline.py <nom_video> --step 4)",
        "# ==============================================================================\n",
    ]

    for d in dialogues:
        idx = d["index"]
        speaker = d["speaker"]
        start = d["start"]
        end = d["end"]
        duration = d["duration"]
        orig_text = d.get("original_text", "").strip()
        mg_text = d.get("malgache_text") or d.get("target_text") or ""

        # Nom du fichier audio de la réplique
        audio_ref = Path(d.get("audio_segment_original", "")).name if d.get("audio_segment_original") else ""

        lignes.append(f"[REPLIQUE {idx:05d}] [{start:06.2f}s -> {end:06.2f}s] (Durée: {duration:.2f}s) Acteur: {speaker}")
        if audio_ref:
            lignes.append(f"AUDIO: {audio_ref}")
        lignes.append(f"ORIGINAL: {orig_text}")
        lignes.append(f"MG: {mg_text.strip()}\n")

    txt_path.write_text("\n".join(lignes), encoding="utf-8")
    return txt_path


def synchroniser_dialogues_depuis_txt(
    txt_path: Path,
    json_path: Optional[Path] = None
) -> Tuple[List[Dict], int, int]:
    """
    Lit le fichier texte 'dialogues_malgache.txt' complété par l'utilisateur,
    met à jour les dialogues et synchronise 'dialogues_traduits.json'.

    Retourne :
        (dialogues_a_jour, nombre_completes, nombre_vides)
    """
    txt_path = Path(txt_path).resolve()
    if not txt_path.is_file():
        raise FileNotFoundError(f"Fichier de dialogues malgache introuvable : {txt_path}")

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

    # Regex pour extraire chaque bloc de réplique
    pattern = re.compile(
        r"\[REPLIQUE\s+(\d+)\]"
        r"(?:.*?\[([\d\.]+)s\s*->\s*([\d\.]+)s\])?"
        r"(?:.*?Acteur:\s*([A-Za-z0-9_]+))?"
        r"(?:.*?AUDIO:\s*([^\n]+))?"
        r".*?ORIGINAL:\s*([^\n]*)"
        r".*?MG:\s*([^\n]*)",
        re.DOTALL
    )

    updated_dialogues = []
    nb_completes = 0
    nb_vides = 0

    for match in pattern.finditer(content):
        idx = int(match.group(1))
        start_str = match.group(2)
        end_str = match.group(3)
        speaker_str = match.group(4)
        audio_name = match.group(5)
        orig_text = match.group(6).strip()
        mg_text = match.group(7).strip()

        # Récupérer l'élément de base ou reconstruire
        base = base_dialogues.get(idx, {})
        start = float(start_str) if start_str else base.get("start", 0.0)
        end = float(end_str) if end_str else base.get("end", 0.0)
        duration = round(end - start, 3) if end > start else base.get("duration", 0.0)
        speaker = speaker_str if speaker_str else base.get("speaker", f"V1")

        audio_path = base.get("audio_segment_original")
        if not audio_path and audio_name:
            audio_path = str(txt_path.parent / "segments" / audio_name.strip())

        if mg_text:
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
            "malgache_text": mg_text,
            "target_text": mg_text,
            "french_text": mg_text,  # Rétrocompatibilité avec les étapes suivantes
        }
        updated_dialogues.append(entry)

    # Trier par start
    updated_dialogues = sorted(updated_dialogues, key=lambda d: (d["start"], d["index"]))

    # Synchroniser dans le JSON si un chemin est fourni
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
    Gère la transcription audio (Faster-Whisper) et la traduction (manuelle ou automatique).
    """

    def __init__(
        self,
        whisper_model_size: str = config.WHISPER_MODEL,
        translation_model_name: str = config.TRANSLATION_MODEL,
        device: str = config.DEVICE,
        compute_type: str = config.WHISPER_COMPUTE_TYPE,
        source_lang: str = config.SOURCE_LANGUAGE,
        target_lang: str = config.TARGET_LANGUAGE,
    ):
        self.whisper_model_size = whisper_model_size
        self.device = device
        self.source_lang = source_lang
        self.target_lang = target_lang

        whisper_device = device
        whisper_compute = compute_type
        if whisper_device == "cuda" and not _preparer_cuda12_pour_whisper():
            print("⚠️ libcublas.so.12 indisponible pour Faster-Whisper, bascule Whisper sur CPU (int8).")
            whisper_device = "cpu"
            whisper_compute = "int8"

        self.whisper_device = whisper_device
        print(f"Chargement du modèle de transcription Faster-Whisper ({whisper_device})...")
        self.whisper = WhisperModel(
            whisper_model_size,
            device=whisper_device,
            compute_type=whisper_compute
        )
        print("✓ Faster-Whisper chargé avec succès.")

        self.translator = None
        self.tokenizer = None

        # Modèle MarianMT uniquement si traduction automatique demandée vers le français
        if not getattr(config, "MANUAL_TRANSLATION", False) and target_lang == "fr":
            try:
                from transformers import MarianMTModel, MarianTokenizer
                print(f"Chargement du modèle de traduction automatique MarianMT ({translation_model_name})...")
                self.tokenizer = MarianTokenizer.from_pretrained(translation_model_name)
                self.translator = MarianMTModel.from_pretrained(translation_model_name)
                self.torch_device = torch.device(device)
                self.translator.to(self.torch_device)
                print("✓ MarianMT chargé.")
            except Exception as e:
                print(f"⚠️ MarianMT non disponible ({e}), repli sur la traduction manuelle.")

    def transcrire_audio(self, audio_path: str | Path) -> Tuple[str, str]:
        """
        Transcrit un segment audio.
        Détecte automatiquement si la langue parlée est le Français ou l'Anglais
        si source_lang est 'auto'.
        
        Retourne : (texte_transcrit, langue_detectee)
        """
        lang_param = None if (not self.source_lang or self.source_lang.lower() == "auto") else self.source_lang

        def _run_transcribe():
            segments, info = self.whisper.transcribe(
                str(audio_path),
                language=lang_param,
                beam_size=config.WHISPER_BEAM_SIZE,
                vad_filter=True,
                condition_on_previous_text=False,
                vad_parameters={"min_silence_duration_ms": 350},
            )
            texts = [segment.text.strip() for segment in segments if segment.text.strip()]
            return texts, info

        try:
            texts, info = _run_transcribe()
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
                texts, info = _run_transcribe()
            else:
                raise

        detected_lang = getattr(info, "language", self.source_lang or "inconnu")
        return _joindre_fragments_texte(texts), detected_lang

    def transcrire_audio_avec_mots(
        self,
        audio_path: str | Path,
        min_silence_duration_ms: int = 450,
    ) -> Tuple[List[Dict], str]:
        """
        Transcrit un fichier audio continu avec horodatage mot-à-mot (`word_timestamps=True`)
        afin de regrouper les mots en phrases complètes avant traduction/découpage.
        """
        lang_param = None if (not self.source_lang or self.source_lang.lower() == "auto") else self.source_lang

        def _run_transcribe_words():
            segments, info = self.whisper.transcribe(
                str(audio_path),
                language=lang_param,
                beam_size=config.WHISPER_BEAM_SIZE,
                vad_filter=True,
                condition_on_previous_text=False,
                word_timestamps=True,
                vad_parameters={"min_silence_duration_ms": min_silence_duration_ms},
            )
            collected_words: List[Dict] = []
            for segment in segments:
                seg_words = getattr(segment, "words", None)
                if seg_words:
                    for w in seg_words:
                        w_txt = getattr(w, "word", "")
                        if not w_txt or not w_txt.strip():
                            continue
                        w_start = float(getattr(w, "start", segment.start) or segment.start)
                        w_end = float(getattr(w, "end", segment.end) or segment.end)
                        collected_words.append({
                            "start": w_start,
                            "end": max(w_start, w_end),
                            "word": w_txt,
                        })
                elif getattr(segment, "text", "").strip():
                    collected_words.append({
                        "start": float(segment.start),
                        "end": max(float(segment.start), float(segment.end)),
                        "word": " " + segment.text.strip(),
                    })
            return collected_words, info

        try:
            words, info = _run_transcribe_words()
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
                words, info = _run_transcribe_words()
            else:
                raise

        detected_lang = getattr(info, "language", self.source_lang or "inconnu")
        return words, detected_lang

    def traduire_texte(self, text: str) -> str:
        """
        Traduit automatiquement avec MarianMT en privilégiant une longueur proche
        du texte original, ou retourne une chaîne vide si indisponible.
        """
        if not text or not text.strip() or self.translator is None or self.tokenizer is None:
            return ""

        return traduire_texte_longueur_proche(
            text=text,
            tokenizer=self.tokenizer,
            model=self.translator,
            device=self.torch_device,
            match_length=getattr(config, "TRANSLATION_MATCH_LENGTH", True),
            tolerance=float(getattr(config, "TRANSLATION_LENGTH_TOLERANCE", 0.15)),
            num_beams=int(getattr(config, "TRANSLATION_NUM_BEAMS", 6)),
            quality_weight=float(getattr(config, "TRANSLATION_LENGTH_QUALITY_WEIGHT", 0.35)),
        )


_ABBREVIATIONS_FIN_PHRASE = {
    "mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.", "st.", "vs.", "etc.",
    "e.g.", "i.e.", "u.s.", "u.k.", "a.m.", "p.m.", "no.", "vol.", "fig.",
    "m.", "mme.", "mlle.", "pr.", "av.", "bd.", "cf.", "env.", "ex.",
}


def _joindre_fragments_texte(fragments: List[str]) -> str:
    """Joint des fragments transcrits en supprimant les '...' artificiels de coupure intermédiaire."""
    propres = [f.strip() for f in fragments if f and f.strip()]
    if not propres:
        return ""
    assembles: List[str] = []
    for idx, frag in enumerate(propres):
        if idx < len(propres) - 1:
            frag = re.sub(r"(?:\.\.\.|…)+$", "", frag).strip()
        if frag:
            assembles.append(frag)
    return " ".join(assembles).strip()


def _est_phrase_complete(texte: str) -> bool:
    """
    Indique si *texte* se termine par une ponctuation finale de phrase complète
    (., !, ?) et non par une suspension (...), une virgule ou une abréviation.
    """
    if not texte or not texte.strip():
        return False

    cleaned = texte.strip().rstrip(" \t\r\n\"'”’»)]}")
    if not cleaned:
        return False

    if cleaned.endswith("...") or cleaned.endswith("..") or cleaned.endswith("…"):
        return False

    if cleaned[-1] not in ".!?":
        return False

    last_token = cleaned.split()[-1].strip("(\"'“‘«[{").lower()
    if last_token in _ABBREVIATIONS_FIN_PHRASE:
        return False

    return True


def _construire_texte_depuis_mots(words: List[Dict]) -> str:
    """Reconstruit une phrase propre depuis une liste de mots Whisper."""
    if not words:
        return ""
    morceaux: List[str] = []
    last_idx = len(words) - 1
    for i, w in enumerate(words):
        raw = str(w.get("word") or "")
        if i < last_idx:
            # Supprime les points de suspension intermédiaires d'une coupure Whisper
            raw = re.sub(r"(?:\.\.\.|…)+(?=\s*$)", "", raw)
        morceaux.append(raw)
    return " ".join("".join(morceaux).split()).strip()


def _speaker_a_instant(timestamp: float, segments_data: List[Dict]) -> Optional[str]:
    """Retourne le locuteur dont un segment diarisation couvre *timestamp*, ou None."""
    for seg in segments_data:
        if float(seg["start"]) <= timestamp <= float(seg["end"]):
            return str(seg["speaker"])
    return None


def _decouper_mots_en_phrases(
    words: List[Dict],
    max_pause_seconds: float = 1.20,
    segments_data: Optional[List[Dict]] = None,
    speaker_change_pause: float = 0.55,
) -> List[Dict]:
    """
    Regroupe les mots Whisper horodatés en phrases complètes.
    Ne coupe que sur ponctuation finale complète (., !, ?), ou sur une pause longue /
    changement net de locuteur accompagné d'une pause.
    """
    if not words:
        return []

    phrases: List[Dict] = []
    current_words: List[Dict] = []

    def _flush() -> None:
        nonlocal current_words
        if not current_words:
            return
        texte = _construire_texte_depuis_mots(current_words)
        if texte:
            phrases.append({
                "start": float(current_words[0]["start"]),
                "end": max(float(current_words[0]["start"]), float(current_words[-1]["end"])),
                "text": texte,
            })
        current_words = []

    for idx, w in enumerate(words):
        w_text = str(w.get("word") or "")
        if not w_text.strip():
            continue

        if current_words:
            gap = float(w["start"]) - float(current_words[-1]["end"])
            if gap >= max_pause_seconds:
                _flush()
            elif segments_data and gap >= speaker_change_pause:
                spk_prev = _speaker_a_instant(float(current_words[-1]["end"]), segments_data)
                spk_next = _speaker_a_instant(float(w["start"]), segments_data)
                if spk_prev and spk_next and spk_prev != spk_next:
                    _flush()

        current_words.append(w)

        next_w = words[idx + 1] if idx + 1 < len(words) else None
        if next_w is not None:
            next_raw = str(next_w.get("word") or "")
            # Ne jamais couper à l'intérieur d'un même mot/nombre (ex: "3.5", "U.S.")
            if next_raw and not next_raw[0].isspace():
                continue

        cand_text = _construire_texte_depuis_mots(current_words)
        if _est_phrase_complete(cand_text):
            if next_w is not None and cand_text.rstrip(" \t\r\n\"'”’»)]}").endswith("."):
                next_gap = float(next_w["start"]) - float(current_words[-1]["end"])
                next_alpha = next_raw.lstrip()
                if next_gap < 0.45 and next_alpha and next_alpha[0].islower():
                    continue
            _flush()

    _flush()
    return phrases


def _assigner_locuteur_par_chevauchement(
    start: float,
    end: float,
    segments_data: List[Dict],
    fallback_speaker: str = "V1",
) -> str:
    """Détermine l'acteur dominant d'une phrase par durée de chevauchement avec `segments_data`."""
    if not segments_data:
        return fallback_speaker

    overlaps: Dict[str, float] = {}
    for seg in segments_data:
        ov = min(end, float(seg["end"])) - max(start, float(seg["start"]))
        if ov > 0:
            spk = str(seg["speaker"])
            overlaps[spk] = overlaps.get(spk, 0.0) + ov

    if overlaps:
        return max(overlaps.items(), key=lambda item: item[1])[0]

    mid = 0.5 * (start + end)
    nearest = min(
        segments_data,
        key=lambda seg: abs(0.5 * (float(seg["start"]) + float(seg["end"])) - mid),
    )
    return str(nearest["speaker"])


def _trouver_audio_continu(output_dir: Path, segments_data: List[Dict]) -> Optional[Path]:
    """Recherche la piste audio continue (`vocals.wav` ou `audio_original.wav`) pour la transcription."""
    search_roots = [output_dir]
    for seg in segments_data:
        ap = seg.get("audio_path")
        if ap:
            p = Path(ap).resolve()
            if p.parent.name == "segments":
                search_roots.append(p.parent.parent)
            break

    candidates: List[Path] = []
    for root in search_roots:
        candidates.extend([
            root / "vocals.wav",
            root / "htdemucs" / "audio_original" / "vocals.wav",
            root / "htdemucs_ft" / "audio_original" / "vocals.wav",
        ])
        for match in sorted(root.glob("htdemucs*/*/vocals.wav")):
            candidates.append(match)
        candidates.append(root / "audio_original.wav")

    for cand in candidates:
        if cand.is_file() and cand.stat().st_size > 256:
            return cand.resolve()
    return None


def _extraire_segment_audio_depuis_source(
    source_wav: Path,
    start_sec: float,
    end_sec: float,
    output_wav: Path,
) -> None:
    """Extrait [start_sec, end_sec] depuis `source_wav` vers un WAV PCM 16-bit."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    info = sf.info(str(source_wav))
    sr = int(info.samplerate)
    s_frame = max(0, min(info.frames, int(round(start_sec * sr))))
    e_frame = max(s_frame + 1, min(info.frames, int(round(end_sec * sr))))
    frames_to_read = max(1, e_frame - s_frame)

    if s_frame < info.frames:
        data, _ = sf.read(
            str(source_wav),
            start=s_frame,
            frames=min(frames_to_read, info.frames - s_frame),
            dtype="float32",
            always_2d=True,
        )
    else:
        data = np.zeros((1, max(1, info.channels)), dtype="float32")

    data = np.clip(data, -1.0, 1.0)
    if data.ndim == 2 and data.shape[1] == 1:
        data = data[:, 0]
    sf.write(str(output_wav), data, sr, subtype="PCM_16")


def _concatener_audios_segments(
    group_segments: List[Dict],
    output_wav: Path,
) -> None:
    """Concatène plusieurs segments audio en insérant le silence exact des intervalles intermédiaires."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    chunks: List[np.ndarray] = []
    target_sr: Optional[int] = None
    target_ch: Optional[int] = None
    prev_end: Optional[float] = None

    for seg in group_segments:
        ap = Path(seg["audio_path"])
        data, sr = sf.read(str(ap), dtype="float32", always_2d=True)
        if target_sr is None:
            target_sr = int(sr)
            target_ch = int(data.shape[1])
        elif int(sr) != target_sr or int(data.shape[1]) != target_ch:
            # Harmonise via canal mono/stéréo si nécessaire
            if data.shape[1] != target_ch:
                if target_ch == 1:
                    data = data.mean(axis=1, keepdims=True)
                else:
                    data = np.repeat(data[:, :1], target_ch, axis=1)

        if prev_end is not None:
            gap_sec = max(0.0, float(seg["start"]) - prev_end)
            gap_frames = int(round(gap_sec * target_sr))
            if gap_frames > 0:
                chunks.append(np.zeros((gap_frames, target_ch), dtype="float32"))

        chunks.append(data)
        prev_end = float(seg["end"])

    if not chunks or target_sr is None:
        raise RuntimeError("Impossible de concaténer des segments vides.")

    merged = np.clip(np.vstack(chunks), -1.0, 1.0)
    if merged.ndim == 2 and merged.shape[1] == 1:
        merged = merged[:, 0]
    sf.write(str(output_wav), merged, target_sr, subtype="PCM_16")


def _synchroniser_segments_et_json(
    segments_data: List[Dict],
    new_segments: List[Dict],
    output_dir: Path,
) -> None:
    """Met à jour `segments_data` en place et réécrit `segments_info.json`."""
    segments_data[:] = new_segments
    seg_info_path = output_dir / "segments_info.json"
    with open(seg_info_path, "w", encoding="utf-8") as f:
        json.dump(new_segments, f, ensure_ascii=False, indent=2)


def _nettoyer_anciens_fichiers(directory: Path, pattern: str, keep_paths: set[Path]) -> None:
    """Supprime les fichiers obsolètes qui ne font plus partie de la liste finale."""
    if not directory.is_dir():
        return
    for old_file in directory.glob(pattern):
        if old_file.resolve() not in keep_paths:
            old_file.unlink(missing_ok=True)


def _preparer_segments_phrases_completes_continu(
    continuous_audio: Path,
    segments_data: List[Dict],
    trans_engine: TranscripteurTraducteur,
    output_dir: Path,
) -> List[Dict]:
    """
    Transcrit la piste audio continue avec `word_timestamps=True`, regroupe les mots
    en phrases complètes, aligne les locuteurs, et reconstruit des segments audio
    contenant chacun une phrase complète.
    """
    print(f"🔎 Découpage par phrases complètes sur la piste continue : {continuous_audio.name}")
    words, detected_lang = trans_engine.transcrire_audio_avec_mots(continuous_audio)

    max_pause = float(getattr(config, "SENTENCE_MAX_PAUSE_SECONDS", 1.20))
    phrases = _decouper_mots_en_phrases(
        words=words,
        max_pause_seconds=max_pause,
        segments_data=segments_data,
    )

    if not phrases:
        return []

    info = sf.info(str(continuous_audio))
    total_dur = info.frames / info.samplerate
    pad_sec = float(getattr(config, "SENTENCE_PADDING_SECONDS", 0.06))
    guard_sec = float(getattr(config, "SEGMENT_GUARD_SECONDS", 0.05))

    # Calcule des bornes [start, end] propres sans chevauchement
    bounds: List[Tuple[float, float]] = []
    for p in phrases:
        s = max(0.0, float(p["start"]) - pad_sec)
        e = min(total_dur, float(p["end"]) + pad_sec)
        if e <= s:
            e = min(total_dur, s + 0.15)
        bounds.append((s, e))

    for idx in range(len(bounds) - 1):
        cur_s, cur_e = bounds[idx]
        nxt_s, nxt_e = bounds[idx + 1]
        if cur_e + guard_sec > nxt_s:
            mid = 0.5 * (float(phrases[idx]["end"]) + float(phrases[idx + 1]["start"]))
            new_cur_e = max(cur_s + 0.05, mid - 0.5 * guard_sec)
            new_nxt_s = min(nxt_e - 0.05, mid + 0.5 * guard_sec)
            if new_nxt_s <= new_cur_e:
                new_cur_e = max(cur_s + 0.05, float(phrases[idx]["end"]))
                new_nxt_s = max(new_cur_e + 0.01, float(phrases[idx + 1]["start"]))
            bounds[idx] = (cur_s, new_cur_e)
            bounds[idx + 1] = (new_nxt_s, nxt_e)

    segments_dir = output_dir / "segments"
    segments_dir.mkdir(parents=True, exist_ok=True)

    prepared: List[Dict] = []
    new_segments_data: List[Dict] = []
    kept_seg_files: set[Path] = set()

    for idx, (phrase, (s_sec, e_sec)) in enumerate(zip(phrases, bounds), start=1):
        speaker = _assigner_locuteur_par_chevauchement(s_sec, e_sec, segments_data)
        seg_wav = (segments_dir / f"segment_{idx:05d}_{speaker}.wav").resolve()
        _extraire_segment_audio_depuis_source(continuous_audio, s_sec, e_sec, seg_wav)
        kept_seg_files.add(seg_wav)

        dur = round(max(0.05, e_sec - s_sec), 3)
        seg_entry = {
            "index": idx,
            "speaker": speaker,
            "start": round(s_sec, 3),
            "end": round(e_sec, 3),
            "duration": dur,
            "audio_path": str(seg_wav),
        }
        new_segments_data.append(seg_entry)
        prepared.append({
            **seg_entry,
            "original_text": phrase["text"],
            "lang_detected": detected_lang,
        })

    _nettoyer_anciens_fichiers(segments_dir, "segment_*.wav", kept_seg_files)
    _synchroniser_segments_et_json(segments_data, new_segments_data, output_dir)
    print(f"✅ {len(prepared)} phrase(s) complète(s) extraite(s) (au lieu de {len(words)} mots isolés).")
    return prepared


def _preparer_segments_phrases_completes_fusion(
    segments_data: List[Dict],
    trans_engine: TranscripteurTraducteur,
    output_dir: Path,
) -> List[Dict]:
    """
    Mode de repli lorsque seule la liste des segments découpés est disponible :
    fusionne les segments audio consécutifs dont la phrase est incomplète et
    re-transcrit l'audio complet fusionné avant traduction.
    """
    ordered = sorted(segments_data, key=lambda s: (float(s["start"]), int(s["index"])))
    max_merge_gap = float(getattr(config, "SENTENCE_MERGE_MAX_GAP_SECONDS", 1.50))
    max_duration = float(getattr(config, "SENTENCE_MAX_DURATION_SECONDS", 25.0))

    segments_dir = output_dir / "segments"
    segments_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = output_dir / "_tmp_sentence_merge"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    prepared: List[Dict] = []
    new_segments_data: List[Dict] = []

    try:
        i = 0
        new_idx = 0
        while i < len(ordered):
            seg = ordered[i]
            text, lang = trans_engine.transcrire_audio(seg["audio_path"])
            if not text:
                i += 1
                continue

            group = [seg]
            current_text = text
            current_lang = lang
            j = i + 1

            while not _est_phrase_complete(current_text) and j < len(ordered):
                nxt = ordered[j]
                gap = float(nxt["start"]) - float(group[-1]["end"])
                merged_dur = float(nxt["end"]) - float(group[0]["start"])
                if gap > max_merge_gap or merged_dur > max_duration:
                    break

                candidate_group = group + [nxt]
                tmp_wav = tmp_dir / f"merge_{i}_{j}.wav"
                _concatener_audios_segments(candidate_group, tmp_wav)
                merged_text, merged_lang = trans_engine.transcrire_audio(tmp_wav)
                if not merged_text:
                    break

                group = candidate_group
                current_text = merged_text
                current_lang = merged_lang
                j += 1

            new_idx += 1
            # Locuteur majoritaire en durée dans le groupe fusionné
            dur_by_speaker: Dict[str, float] = {}
            for g in group:
                spk = str(g["speaker"])
                dur_by_speaker[spk] = dur_by_speaker.get(spk, 0.0) + max(0.01, float(g["end"]) - float(g["start"]))
            speaker = max(dur_by_speaker.items(), key=lambda item: item[1])[0]

            s_sec = float(group[0]["start"])
            e_sec = float(group[-1]["end"])
            dur = round(max(0.05, e_sec - s_sec), 3)

            staged_wav = tmp_dir / f"segment_{new_idx:05d}_{speaker}.wav"
            if len(group) == 1:
                shutil.copy2(str(group[0]["audio_path"]), str(staged_wav))
            else:
                _concatener_audios_segments(group, staged_wav)

            final_wav = (segments_dir / f"segment_{new_idx:05d}_{speaker}.wav").resolve()
            seg_entry = {
                "index": new_idx,
                "speaker": speaker,
                "start": round(s_sec, 3),
                "end": round(e_sec, 3),
                "duration": dur,
                "audio_path": str(final_wav),
                "_staged_wav": str(staged_wav),
            }
            new_segments_data.append(seg_entry)
            prepared.append({
                **seg_entry,
                "original_text": current_text,
                "lang_detected": current_lang,
            })
            i = j

        kept_files: set[Path] = set()
        clean_segments_data: List[Dict] = []
        for entry in new_segments_data:
            staged = Path(entry.pop("_staged_wav"))
            dest = Path(entry["audio_path"])
            shutil.move(str(staged), str(dest))
            kept_files.add(dest.resolve())
            clean_segments_data.append(entry)

        for p_entry in prepared:
            p_entry.pop("_staged_wav", None)

        _nettoyer_anciens_fichiers(segments_dir, "segment_*.wav", kept_files)
        _synchroniser_segments_et_json(segments_data, clean_segments_data, output_dir)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return prepared


def transcrire_et_traduire(
    segments_data: List[Dict],
    output_dir: str | Path,
    device: str = config.DEVICE,
    whisper_model_size: str = config.WHISPER_MODEL,
    source_lang: str = config.SOURCE_LANGUAGE,
    target_lang: str = config.TARGET_LANGUAGE,
) -> List[Dict]:
    """
    Transcrit les dialogues par phrases complètes (FR ou EN), puis traduit en français
    ou prépare le fichier texte pour la complétion des paroles en malgache.

    Args:
        segments_data: Liste des segments issus de l'étape 2.
        output_dir: Dossier de travail.

    Returns:
        Liste des segments préparés.
    """
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "dialogues_traduits.json"
    txt_path = output_dir / getattr(config, "DIALOGUES_MALGACHE_TXT", "dialogues_malgache.txt")

    manual_mode = getattr(config, "MANUAL_TRANSLATION", False)
    complete_sentences = bool(getattr(config, "TRANSCRIBE_COMPLETE_SENTENCES", True))

    print("=" * 60)
    if manual_mode:
        print("📝 ÉTAPE 3 : TRANSCRIPTION & PRÉPARATION DE LA TRADUCTION MALGACHE")
        print("=" * 60)
        print(f"Langue source demandée : {source_lang} (détection automatique du Français/Anglais si 'auto')")
        print(f"Langue cible           : Malgache ({target_lang})")
        print("Mode de traduction     : Manuel (paroles en malgache laissées vides à compléter)")
    else:
        print("📝 ÉTAPE 3 : TRANSCRIPTION & TRADUCTION AUTOMATIQUE EN FRANÇAIS")
        print("=" * 60)
        print(f"Langue source demandée : {source_lang} (détection automatique du Français/Anglais si 'auto')")
        print(f"Langue cible           : Français ({target_lang})")
        print(f"Mode de traduction     : Automatique ({getattr(config, 'TRANSLATION_MODEL', 'MarianMT')})")
    print(f"Segments initiaux      : {len(segments_data)}")

    # Vérifier s'il existe déjà un travail en cours uniquement en mode manuel
    existing_mg_texts: Dict[int, str] = {}
    existing_mg_by_orig: Dict[str, str] = {}
    if manual_mode and txt_path.is_file():
        try:
            prev_dialogues, _, _ = synchroniser_dialogues_depuis_txt(txt_path)
            for d in prev_dialogues:
                mg_val = (d.get("malgache_text") or "").strip()
                if mg_val:
                    existing_mg_texts[d["index"]] = mg_val
                    orig_val = (d.get("original_text") or "").strip()
                    if orig_val:
                        existing_mg_by_orig[orig_val] = mg_val
            if existing_mg_texts:
                print(f"✨ {len(existing_mg_texts)} traduction(s) malgache(s) préexistante(s) conservée(s).")
        except Exception as e:
            print(f"⚠️ Note sur fichier texte existant : {e}")

    trans_engine = TranscripteurTraducteur(
        whisper_model_size=whisper_model_size,
        device=device,
        source_lang=source_lang,
        target_lang=target_lang
    )

    texts_dir = output_dir / "texts"
    texts_dir.mkdir(parents=True, exist_ok=True)

    prepared_segments: Optional[List[Dict]] = None
    if complete_sentences:
        continuous_audio = _trouver_audio_continu(output_dir, segments_data)
        if continuous_audio is not None:
            prepared_segments = _preparer_segments_phrases_completes_continu(
                continuous_audio=continuous_audio,
                segments_data=segments_data,
                trans_engine=trans_engine,
                output_dir=output_dir,
            )
        elif segments_data:
            print("🔎 Fusion préalable des segments incomplets avant transcription...")
            prepared_segments = _preparer_segments_phrases_completes_fusion(
                segments_data=segments_data,
                trans_engine=trans_engine,
                output_dir=output_dir,
            )

    items_to_process = prepared_segments if prepared_segments is not None else segments_data
    dialogues = []
    kept_text_files: set[Path] = set()
    total = len(items_to_process)

    for i, seg in enumerate(items_to_process, start=1):
        idx = seg["index"]
        audio_file = seg["audio_path"]
        speaker = seg["speaker"]
        start = seg["start"]
        end = seg["end"]
        duration = seg["duration"]
        seg_text_file = (texts_dir / f"text_{idx:05d}_{speaker}.txt").resolve()

        print(f"\n[{i}/{total}] Réplique de {speaker} ({start:.2f}s -> {end:.2f}s, {duration:.2f}s)")

        # 1. Transcription Faster-Whisper (déjà effectuée sur phrase complète si prepared_segments)
        if "original_text" in seg:
            original_text = seg["original_text"]
            lang_detected = seg.get("lang_detected", source_lang or "inconnu")
        else:
            original_text, lang_detected = trans_engine.transcrire_audio(audio_file)

        if not original_text:
            seg_text_file.write_text("", encoding="utf-8")
            kept_text_files.add(seg_text_file)
            print("  (Aucune parole détectée, fichier texte vide créé, réplique ignorée)")
            continue

        print(f"  🗣️ [{lang_detected.upper()}] : \"{original_text}\"")

        # 2. Traduction automatique en français OU mode manuel
        if manual_mode:
            target_text = existing_mg_by_orig.get(original_text) or existing_mg_texts.get(idx, "")
            if target_text:
                print(f"  🇲🇬 [MG déjà renseigné] : \"{target_text}\"")
            else:
                print(f"  🇲🇬 [MG laissé vide] : (à compléter dans {txt_path.name})")
        else:
            if lang_detected and lang_detected.lower().startswith("fr"):
                target_text = original_text
                print(f"  🇫🇷 [FR déjà en français] : \"{target_text}\"")
            else:
                target_text = trans_engine.traduire_texte(original_text) or original_text
                orig_len = _longueur_texte_effective(original_text)
                target_len = _longueur_texte_effective(target_text)
                ratio = (target_len / orig_len) if orig_len > 0 else 1.0
                print(
                    f"  🇫🇷 [FR traduit] ({orig_len} → {target_len} car., {ratio:.2f}x) : "
                    f"\"{target_text}\""
                )

        # Un fichier texte dédié par segment audio à traduire (même nombre que les segments audio/vidéo/musique)
        seg_text_file.write_text(target_text.strip(), encoding="utf-8")
        kept_text_files.add(seg_text_file)

        dialogues.append({
            "index": idx,
            "speaker": speaker,
            "start": start,
            "end": end,
            "duration": duration,
            "audio_segment_original": audio_file,
            "video_segment_path": seg.get("video_segment_path"),
            "music_segment_path": seg.get("music_segment_path"),
            "text_file": str(seg_text_file),
            "original_text": original_text,
            "malgache_text": target_text,
            "target_text": target_text,
            "french_text": target_text,
        })

    _nettoyer_anciens_fichiers(texts_dir, "text_*.txt", kept_text_files)

    # Sauvegarde des dialogues en JSON (et en TXT si mode manuel)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(dialogues, f, ensure_ascii=False, indent=2)

    if manual_mode:
        generer_fichier_texte_malgache(dialogues, txt_path)
        print("\n" + "=" * 70)
        print("✅ ÉTAPE 3 TERMINÉE : FICHIER TEXTE EN MALGACHE PRÊT !")
        print("=" * 70)
        print(f"📄 Fichier texte à compléter :")
        print(f"   👉 {txt_path}")
        print("\n📌 PROCÉDURE À SUIVRE :")
        print("  1. Ouvrez le fichier ci-dessus avec votre éditeur de texte.")
        print("  2. Pour chaque réplique, écrivez la traduction en malgache après 'MG: '.")
        print("  3. Enregistrez les modifications du fichier.")
        print("  4. Lancez ensuite la commande suivante dans le terminal pour continuer :")
        print(f"     👉 python main.py <nom_de_la_video> --continuer")
        print(f"     (ou : python pipeline.py <nom_de_la_video> --step 4)")
        print("=" * 70 + "\n")
    else:
        print("\n" + "=" * 70)
        print(f"✅ ÉTAPE 3 TERMINÉE : {len(dialogues)} réplique(s) traduite(s) en français !")
        print(f"📄 Fichier JSON généré : {json_path}")
        print(f"📝 Fichiers texte individuels ({len(dialogues)}) : {texts_dir}")
        print("=" * 70 + "\n")

    return dialogues


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python step3_translation.py <chemin_segments_info.json> [dossier_sortie]")
        sys.exit(1)

    json_in = Path(sys.argv[1])
    out_dir = sys.argv[2] if len(sys.argv) >= 3 else json_in.parent

    with open(json_in, "r", encoding="utf-8") as f_in:
        segments_input = json.load(f_in)

    transcrire_et_traduire(segments_input, out_dir)

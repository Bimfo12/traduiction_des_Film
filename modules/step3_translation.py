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
        return " ".join(texts).strip(), detected_lang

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


def transcrire_et_traduire(
    segments_data: List[Dict],
    output_dir: str | Path,
    device: str = config.DEVICE,
    whisper_model_size: str = config.WHISPER_MODEL,
    source_lang: str = config.SOURCE_LANGUAGE,
    target_lang: str = config.TARGET_LANGUAGE,
) -> List[Dict]:
    """
    Parcourt chaque segment audio, transcrit les paroles originales (FR ou EN),
    puis prépare le fichier texte pour la complétion des paroles en malgache.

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

<<<<<<< HEAD
    manual_mode = getattr(config, "MANUAL_TRANSLATION", False)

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
=======
    manual_mode = getattr(config, "MANUAL_TRANSLATION", True)

    print("=" * 60)
    print("📝 ÉTAPE 3 : TRANSCRIPTION & PRÉPARATION DE LA TRADUCTION")
    print("=" * 60)
    print(f"Langue source demandée : {source_lang} (détection automatique du Français/Anglais si 'auto')")
    print(f"Langue cible           : {target_lang}")
    print(f"Mode de traduction     : {'Manuel (à compléter dans le fichier texte)' if manual_mode else 'Automatique (MarianMT)'}")
>>>>>>> 59ea149 (Sauvegarde des modifications locales)
    print(f"Segments à traiter     : {len(segments_data)}")

    # Vérifier s'il existe déjà un travail en cours uniquement en mode manuel
    existing_mg_texts: Dict[int, str] = {}
    if manual_mode and txt_path.is_file():
        try:
            prev_dialogues, _, _ = synchroniser_dialogues_depuis_txt(txt_path)
            for d in prev_dialogues:
                if d.get("malgache_text"):
                    existing_mg_texts[d["index"]] = d["malgache_text"]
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

        # 1. Transcription Faster-Whisper
        original_text, lang_detected = trans_engine.transcrire_audio(audio_file)
        if not original_text:
            seg_text_file.write_text("", encoding="utf-8")
            print("  (Aucune parole détectée, fichier texte vide créé, réplique ignorée)")
            continue

        print(f"  🗣️ [{lang_detected.upper()}] : \"{original_text}\"")

<<<<<<< HEAD
        # 2. Traduction automatique en français OU mode manuel
        if manual_mode:
            target_text = existing_mg_texts.get(idx, "")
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
=======
        # 2. Texte cible : récupère l'existant, traduit automatiquement si configuré, sinon vide
        malgache_text = existing_mg_texts.get(idx, "")
        if malgache_text:
            print(f"  ✓ [Traduction déjà renseignée] : \"{malgache_text}\"")
        elif not manual_mode and trans_engine.translator is not None:
            malgache_text = trans_engine.traduire_texte(original_text)
            print(f"  🌐 [Traduit auto ({target_lang.upper()})] : \"{malgache_text}\"")
        else:
            print(f"  ✏️ [À compléter] : (dans {txt_path.name})")
>>>>>>> 59ea149 (Sauvegarde des modifications locales)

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

    # Sauvegarde des dialogues en JSON (et en TXT si mode manuel)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(dialogues, f, ensure_ascii=False, indent=2)

<<<<<<< HEAD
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
        print(f"📝 Fichiers texte individuels ({len(segments_data)}) : {texts_dir}")
        print("=" * 70 + "\n")
=======
    generer_fichier_texte_malgache(dialogues, txt_path)

    # Affichage des instructions pour l'utilisateur
    print("\n" + "=" * 70)
    if manual_mode:
        print("✅ ÉTAPE 3 TERMINÉE : FICHIER TEXTE DE TRADUCTION PRÊT !")
        print("=" * 70)
        print("📄 Fichier texte à compléter :")
        print(f"   👉 {txt_path}")
        print("\n📌 PROCÉDURE À SUIVRE :")
        print("  1. Ouvrez le fichier ci-dessus avec votre éditeur de texte (ou Google Drive).")
        print("  2. Pour chaque réplique, écrivez la traduction après 'MG: '.")
        print("  3. Enregistrez les modifications du fichier.")
        print("  4. Lancez ensuite la commande suivante pour continuer :")
        print("     👉 python main.py <nom_de_la_video> --continuer")
        print("     (ou : python pipeline.py <nom_de_la_video> --step 4)")
    else:
        print("✅ ÉTAPE 3 TERMINÉE : TRANSCRIPTION ET TRADUCTION AUTOMATIQUE PRÊTES !")
        print("=" * 70)
        print(f"📄 Fichiers générés : {json_path} & {txt_path}")
    print("=" * 70 + "\n")
>>>>>>> 59ea149 (Sauvegarde des modifications locales)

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

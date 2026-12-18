"""
Extraction par OCR des sous-titres intégrés (incrustés) dans la vidéo.

Utilisé lorsque l'utilisateur choisit la méthode de transcription 'ocr' au lieu de
la transcription audio classique ('whisper'). Le reste du pipeline (diarisation,
traduction, clonage vocal / TTS et fusion vidéo) reste identique.
"""

from __future__ import annotations

import difflib
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

# Correspondance code langue canonique -> code EasyOCR
_EASYOCR_LANG_MAP: Dict[str, str] = {
    "zh-cn": "ch_sim",
    "zh": "ch_sim",
    "zh-tw": "ch_tra",
    "mg": "en",  # Le malgache utilise l'alphabet latin : le modèle latin 'en'/'fr' convient
}

# Langues EasyOCR qui utilisent un modèle distinct du latin pur (associables avec 'en')
_NON_LATIN_EASYOCR_CODES = {
    "ch_sim",
    "ch_tra",
    "ja",
    "ko",
    "ar",
    "ru",
    "uk",
    "hi",
    "th",
    "fa",
    "ur",
    "bn",
    "ta",
    "te",
}

# Mots-outils fréquents pour la détection légère de langue sur texte latin
_LATIN_STOPWORDS: Dict[str, set[str]] = {
    "fr": {
        "le", "la", "les", "un", "une", "des", "du", "de", "et", "est", "sont",
        "je", "tu", "il", "elle", "nous", "vous", "ils", "elles", "on", "ce",
        "cette", "ces", "dans", "pour", "pas", "que", "qui", "quoi", "avec",
        "sur", "mais", "ou", "donc", "ne", "se", "mon", "ton", "son", "oui", "non",
        "suis", "es", "avez", "avons", "être", "avoir", "faire", "aller", "tout",
    },
    "en": {
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
        "i", "you", "he", "she", "it", "we", "they", "me", "him", "her", "us",
        "this", "that", "these", "those", "in", "on", "at", "for", "to", "of",
        "and", "or", "but", "not", "with", "what", "who", "where", "when", "why",
        "how", "have", "has", "had", "do", "does", "did", "will", "would", "can",
        "my", "your", "his", "their", "yes", "no",
    },
    "es": {
        "el", "la", "los", "las", "un", "una", "unos", "unas", "y", "es", "son",
        "yo", "tú", "él", "ella", "nosotros", "vosotros", "ellos", "qué", "quién",
        "cómo", "dónde", "para", "por", "con", "sin", "pero", "no", "sí", "que",
        "del", "al", "en", "mi", "tu", "su", "está", "están", "tengo", "tienes",
    },
    "de": {
        "der", "die", "das", "ein", "eine", "einen", "einem", "und", "ist", "sind",
        "ich", "du", "er", "sie", "es", "wir", "ihr", "nicht", "mit", "auf", "für",
        "von", "zu", "im", "in", "den", "dem", "des", "aber", "oder", "was", "wer",
        "wie", "wo", "ja", "nein", "haben", "hat", "bin", "bist", "auch", "noch",
    },
    "it": {
        "il", "lo", "la", "i", "gli", "le", "un", "uno", "una", "e", "è", "sono",
        "io", "tu", "lui", "lei", "noi", "voi", "loro", "che", "chi", "come",
        "dove", "per", "con", "ma", "non", "sì", "no", "di", "da", "in", "su",
        "del", "della", "questo", "quello", "ho", "hai", "ha", "abbiamo",
    },
    "pt": {
        "o", "a", "os", "as", "um", "uma", "e", "é", "são", "eu", "tu", "ele",
        "ela", "nós", "eles", "elas", "que", "quem", "como", "onde", "para", "por",
        "com", "sem", "mas", "não", "sim", "do", "da", "em", "no", "na", "meu",
        "seu", "sua", "está", "estão", "tenho", "tem", "você",
    },
    "nl": {
        "de", "het", "een", "en", "is", "zijn", "ik", "jij", "je", "hij", "zij",
        "wij", "we", "jullie", "niet", "geen", "met", "voor", "van", "op", "in",
        "aan", "maar", "of", "wat", "wie", "waar", "hoe", "ja", "nee", "heb", "heeft",
    },
    "mg": {
        "ny", "sy", "ary", "dia", "no", "fa", "izay", "izy", "aho", "ianao",
        "isika", "izahay", "izy ireo", "tsy", "mbola", "efa", "ao", "amin",
        "ho", "avy", "misy", "tsara", "eny", "tsia", "manao", "ahoana", "iza",
    },
    "pl": {
        "i", "w", "na", "z", "do", "nie", "tak", "to", "jest", "są", "ja", "ty",
        "on", "ona", "my", "wy", "oni", "co", "kto", "gdzie", "jak", "ale", "czy",
    },
    "tr": {
        "ve", "bir", "bu", "şu", "o", "ben", "sen", "biz", "siz", "onlar", "değil",
        "evet", "hayır", "ne", "kim", "nerede", "nasıl", "için", "ile", "ama", "var",
    },
    "ro": {
        "și", "în", "la", "cu", "de", "pe", "nu", "da", "eu", "tu", "el", "ea",
        "noi", "voi", "ei", "ele", "este", "sunt", "ce", "cine", "unde", "cum", "dar",
    },
}

_DIACRITIC_HINTS: Dict[str, str] = {
    "fr": "éèêëàâùûîïçœæ",
    "es": "ñ¿¡áéíóúü",
    "de": "äöüß",
    "pt": "ãõçáéíóúâêô",
    "it": "àèéìòóù",
    "pl": "ąćęłńóśźż",
    "tr": "çğıİöşü",
    "ro": "ăâîșțşţ",
}


def resolve_ocr_languages(
    source_lang: str | None = None,
    explicit_langs: Optional[Sequence[str] | str] = None,
) -> List[str]:
    """
    Détermine la liste de codes langue à passer à EasyOCR.
    """
    if explicit_langs:
        if isinstance(explicit_langs, str):
            raw_items = [part.strip() for part in explicit_langs.split(",") if part.strip()]
        else:
            raw_items = [str(part).strip() for part in explicit_langs if str(part).strip()]
        resolved: List[str] = []
        for item in raw_items:
            mapped = _EASYOCR_LANG_MAP.get(item.lower())
            if mapped is None:
                canonical = config.resolve_language_code(item, default=item.lower())
                mapped = _EASYOCR_LANG_MAP.get(canonical, canonical)
            if mapped and mapped not in resolved:
                resolved.append(mapped)
        if resolved:
            return resolved

    if not source_lang or str(source_lang).strip().lower() == "auto":
        return ["fr", "en"]

    canonical = config.resolve_language_code(source_lang, default=str(source_lang).strip().lower())
    mapped = _EASYOCR_LANG_MAP.get(canonical, canonical)

    if mapped in _NON_LATIN_EASYOCR_CODES:
        return [mapped, "en"]
    if mapped == "en":
        return ["en"]
    # EasyOCR associe sans problème une langue latine avec 'en' pour lire noms propres/chiffres
    return [mapped, "en"]


def detect_text_language(text: str, default: str = "en") -> str:
    """
    Détecte la langue probable d'un texte extrait par OCR (scripts Unicode + heuristique/langdetect).
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return default

    # 1. Détection déterministe par alphabet/script
    if re.search(r"[\uac00-\ud7af\u1100-\u11ff]", cleaned):
        return "ko"
    if re.search(r"[\u3040-\u30ff]", cleaned):
        return "ja"
    if re.search(r"[\u4e00-\u9fff]", cleaned):
        return "zh-cn"
    if re.search(r"[\u0600-\u06ff]", cleaned):
        return "ar"
    if re.search(r"[\u0400-\u04ff]", cleaned):
        if re.search(r"[єіїґЄІЇҐ]", cleaned):
            return "uk"
        return "ru"
    if re.search(r"[\u0900-\u097f]", cleaned):
        return "hi"

    # 2. Scorage léger par mots-outils & diacritiques sur script latin
    words = re.findall(r"[a-zA-ZÀ-ÿĀ-ž]+", cleaned.lower())
    scores: Dict[str, float] = {lang: 0.0 for lang in _LATIN_STOPWORDS}

    for word in words:
        for lang, sw_set in _LATIN_STOPWORDS.items():
            if word in sw_set:
                scores[lang] += 1.0

    # Indices lexicaux fréquents propres au français / anglais avec apostrophe
    lowered = cleaned.lower()
    if re.search(r"\b(?:c'est|j'ai|n'est|qu'il|qu'on|d'un|l'on|aujourd'hui)\b", lowered):
        scores["fr"] += 2.5
    if re.search(r"\b(?:i'm|you're|don't|didn't|can't|won't|it's|that's|we're)\b", lowered):
        scores["en"] += 2.5

    for lang, chars in _DIACRITIC_HINTS.items():
        hits = sum(1 for ch in lowered if ch in chars)
        if hits:
            scores[lang] = scores.get(lang, 0.0) + hits * 0.6

    best_lang, best_score = max(scores.items(), key=lambda kv: kv[1])
    sorted_scores = sorted(scores.values(), reverse=True)
    second_score = sorted_scores[1] if len(sorted_scores) > 1 else 0.0

    # Si l'heuristique est clairement discriminante, on évite les erreurs de langdetect sur phrases courtes
    if best_score >= 2.0 and best_score >= second_score + 1.0:
        return best_lang

    # 3. Essai optionnel avec langdetect si installé
    if len(cleaned) >= 12:
        try:
            from langdetect import detect
            detected = detect(cleaned)
            return config.resolve_language_code(detected, default=detected)
        except Exception:
            pass

    if best_score > 0:
        return best_lang

    return default


def infer_dominant_language(texts: Sequence[str], default: str = "en") -> str:
    """Estime la langue majoritaire sur l'ensemble des sous-titres extraits du film."""
    votes: Counter[str] = Counter()
    for txt in texts:
        cleaned = (txt or "").strip()
        if not cleaned:
            continue
        lang = detect_text_language(cleaned, default="")
        if lang:
            votes[lang] += max(1, len(cleaned))
    if not votes:
        return default
    return votes.most_common(1)[0][0]


def _clean_ocr_text(text: str) -> str:
    """Nettoie les artefacts fréquents de l'OCR sur sous-titres."""
    if not text:
        return ""
    txt = re.sub(r"\s+", " ", text).strip()
    # Retire les barres verticales/tirets isolés en début ou fin dus aux bordures vidéo
    txt = re.sub(r"^[|_~•·]+\s*", "", txt)
    txt = re.sub(r"\s*[|_~•·]+$", "", txt)
    txt = re.sub(r"\s+([,.;:!?])", r"\1", txt)
    txt = txt.strip()
    if not any(ch.isalnum() for ch in txt):
        return ""
    return txt


def _normalize_for_compare(text: str) -> str:
    """Normalise un texte pour comparer la similarité entre deux frames consécutives."""
    txt = (text or "").lower()
    txt = re.sub(r"[^\w\s]", "", txt)
    return re.sub(r"\s+", " ", txt).strip()


def _text_similarity(a: str, b: str) -> float:
    """Calcule un score de similarité [0.0, 1.0] entre deux sous-titres OCR."""
    na = _normalize_for_compare(a)
    nb = _normalize_for_compare(b)
    if not na and not nb:
        return 1.0
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    return difflib.SequenceMatcher(None, na, nb).ratio()


def _is_same_subtitle(a: str, b: str, threshold: float = 0.85) -> bool:
    """Détermine si deux chaînes OCR correspondent au même sous-titre affiché à l'écran."""
    if _text_similarity(a, b) >= threshold:
        return True
    na = _normalize_for_compare(a)
    nb = _normalize_for_compare(b)
    if not na or not nb:
        return False
    shorter, longer = (na, nb) if len(na) <= len(nb) else (nb, na)
    # Gère le cas où une frame lit un mot partiel / bruité inclus dans le sous-titre complet
    return len(shorter) >= 6 and shorter in longer and (len(shorter) / len(longer)) >= 0.65


def _choose_better_candidate(a: str, b: str) -> str:
    """Choisit la meilleure version parmi deux lectures OCR du même sous-titre."""
    alnum_a = sum(1 for c in a if c.isalnum())
    alnum_b = sum(1 for c in b if c.isalnum())
    if alnum_b != alnum_a:
        return b if alnum_b > alnum_a else a
    return b if len(b) > len(a) else a


def _merge_segment_frame_texts(
    frame_texts: Sequence[str],
    similarity_threshold: float = 0.85,
) -> List[str]:
    """
    Regroupe les détections OCR consécutives identiques/similaires à l'intérieur d'un segment
    tout en conservant plusieurs phrases si les sous-titres changent au cours du segment.
    """
    merged: List[str] = []
    for raw in frame_texts:
        txt = _clean_ocr_text(raw)
        if not txt:
            continue
        if not merged:
            merged.append(txt)
            continue
        if _is_same_subtitle(merged[-1], txt, threshold=similarity_threshold):
            merged[-1] = _choose_better_candidate(merged[-1], txt)
        else:
            # Évite les répétitions non adjacentes à cause d'un micro-clignotement d'1 frame
            if len(merged) >= 2 and _is_same_subtitle(merged[-2], txt, threshold=similarity_threshold):
                merged[-2] = _choose_better_candidate(merged[-2], txt)
            else:
                merged.append(txt)
    return merged


def _crop_subtitle_region(
    frame_rgb: np.ndarray,
    top_ratio: float,
    bottom_ratio: float,
    left_ratio: float,
    right_ratio: float,
) -> np.ndarray:
    """Découpe la zone des sous-titres dans une image RGB."""
    h, w = frame_rgb.shape[:2]
    y1 = max(0, min(h - 1, int(round(h * top_ratio))))
    y2 = max(y1 + 1, min(h, int(round(h * bottom_ratio))))
    x1 = max(0, min(w - 1, int(round(w * left_ratio))))
    x2 = max(x1 + 1, min(w, int(round(w * right_ratio))))
    return frame_rgb[y1:y2, x1:x2]


def _upscale_if_small(crop_rgb: np.ndarray, min_crop_height: int) -> np.ndarray:
    """Agrandit légèrement la bande sous-titre sur les vidéos basse résolution (ex: 480p)."""
    h, w = crop_rgb.shape[:2]
    if h <= 0 or w <= 0 or h >= min_crop_height:
        return crop_rgb
    scale = min(2.5, max(1.5, float(min_crop_height) / float(h)))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    pil_img = Image.fromarray(crop_rgb)
    resized = pil_img.resize((new_w, new_h), Image.Resampling.BICUBIC)
    return np.asarray(resized)


def _frames_are_similar(prev_rgb: np.ndarray, curr_rgb: np.ndarray) -> bool:
    """Détecte rapidement si deux crops vidéo consécutifs sont visuellement quasi identiques."""
    if prev_rgb.shape != curr_rgb.shape:
        return False
    diff = np.abs(prev_rgb.astype(np.int16) - curr_rgb.astype(np.int16))
    mean_diff = float(diff.mean())
    if mean_diff > 1.8:
        return False
    p99 = float(np.percentile(diff, 99))
    return p99 < 14.0


def _group_ocr_detections_to_text(
    detections: Sequence[Tuple[Sequence[Sequence[float]], str, float]],
    min_confidence: float,
) -> str:
    """
    Trie les boîtes OCR de haut en bas puis de gauche à droite, filtre les faibles confiances
    et reconstruit un texte propre sur une ou plusieurs lignes.
    """
    items = []
    for bbox, text, conf in detections:
        if float(conf) < min_confidence:
            continue
        cleaned = _clean_ocr_text(text)
        if not cleaned:
            continue
        xs = [float(pt[0]) for pt in bbox]
        ys = [float(pt[1]) for pt in bbox]
        y_min, y_max = min(ys), max(ys)
        x_min = min(xs)
        height = max(1.0, y_max - y_min)
        y_center = (y_min + y_max) / 2.0
        items.append((y_center, x_min, height, cleaned))

    if not items:
        return ""

    items.sort(key=lambda it: (it[0], it[1]))

    lines: List[List[Tuple[float, float, float, str]]] = []
    for item in items:
        if not lines:
            lines.append([item])
            continue
        last_line = lines[-1]
        ref_y = sum(x[0] for x in last_line) / len(last_line)
        ref_h = max(x[2] for x in last_line)
        if abs(item[0] - ref_y) <= 0.55 * max(ref_h, item[2]):
            last_line.append(item)
        else:
            lines.append([item])

    line_texts: List[str] = []
    for line in lines:
        line.sort(key=lambda it: it[1])
        line_texts.append(" ".join(it[3] for it in line))

    return _clean_ocr_text(" ".join(line_texts))


def _compute_sample_offsets(duration_sec: float, sample_fps: float) -> List[float]:
    """Calcule les instants d'échantillonnage relatifs dans un intervalle [0, duration_sec]."""
    dur = max(0.05, float(duration_sec))
    fps = max(0.5, float(sample_fps))
    count = max(2, min(40, int(round(dur * fps)) + 1))
    if dur <= 0.35:
        return [dur * 0.25, dur * 0.75]
    start_pad = min(0.08, dur * 0.1)
    end_pad = max(start_pad + 0.02, dur - min(0.08, dur * 0.1))
    return [float(t) for t in np.linspace(start_pad, end_pad, count)]


def _extract_cropped_frames_cv2(
    video_path: Path,
    start_sec: float,
    end_sec: float,
    sample_fps: float,
    crop_ratios: Tuple[float, float, float, float],
) -> List[np.ndarray]:
    """Extrait les frames découpées pour [start_sec, end_sec] via OpenCV."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Impossible d'ouvrir la vidéo avec OpenCV : {video_path}")

    frames: List[np.ndarray] = []
    try:
        duration = max(0.05, float(end_sec) - float(start_sec))
        offsets = _compute_sample_offsets(duration, sample_fps)
        top_r, bot_r, left_r, right_r = crop_ratios

        for offset in offsets:
            target_ms = max(0.0, (float(start_sec) + offset) * 1000.0)
            cap.set(cv2.CAP_PROP_POS_MSEC, target_ms)
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                continue
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            frames.append(_crop_subtitle_region(frame_rgb, top_r, bot_r, left_r, right_r))
    finally:
        cap.release()

    return frames


def _extract_cropped_frames_ffmpeg(
    video_path: Path,
    start_sec: float,
    end_sec: float,
    sample_fps: float,
    crop_ratios: Tuple[float, float, float, float],
) -> List[np.ndarray]:
    """Extrait les frames découpées pour [start_sec, end_sec] via FFmpeg + Pillow."""
    duration = max(0.08, float(end_sec) - float(start_sec))
    top_r, bot_r, left_r, right_r = crop_ratios
    crop_w = max(0.05, right_r - left_r)
    crop_h = max(0.05, bot_r - top_r)

    vf_filter = (
        f"fps={max(0.5, float(sample_fps)):.3f},"
        f"crop=iw*{crop_w:.4f}:ih*{crop_h:.4f}:iw*{left_r:.4f}:ih*{top_r:.4f}"
    )

    with tempfile.TemporaryDirectory(prefix="ocr_frames_") as tmp_dir:
        out_pattern = str(Path(tmp_dir) / "frame_%04d.png")
        cmd = [
            "ffmpeg", "-y",
            "-ss", f"{max(0.0, float(start_sec)):.3f}",
            "-t", f"{duration:.3f}",
            "-i", str(video_path),
            "-vf", vf_filter,
            "-an", "-sn", "-dn",
            out_pattern,
        ]
        result = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"Erreur FFmpeg lors de l'extraction OCR :\n{result.stderr}")

        frames: List[np.ndarray] = []
        for png_path in sorted(Path(tmp_dir).glob("frame_*.png")):
            with Image.open(png_path) as img:
                frames.append(np.asarray(img.convert("RGB")))
        return frames


def _extract_cropped_frames(
    video_path: Path,
    start_sec: float,
    end_sec: float,
    sample_fps: float,
    crop_ratios: Tuple[float, float, float, float],
    prefer_cv2: bool = True,
) -> List[np.ndarray]:
    """Extrait les images de la bande sous-titre via OpenCV (ou FFmpeg en repli)."""
    if prefer_cv2:
        try:
            import cv2  # noqa: F401
            frames = _extract_cropped_frames_cv2(video_path, start_sec, end_sec, sample_fps, crop_ratios)
            if frames:
                return frames
        except ImportError:
            pass
        except Exception:
            pass

    return _extract_cropped_frames_ffmpeg(video_path, start_sec, end_sec, sample_fps, crop_ratios)


class SubtitleOCRReader:
    """
    Lecteur OCR dédié aux sous-titres incrustés dans la vidéo.
    Supporte EasyOCR (prioritaire, GPU/CPU) et Tesseract (repli optionnel).
    """

    def __init__(
        self,
        languages: Optional[Sequence[str] | str] = None,
        source_lang: str = config.SOURCE_LANGUAGE,
        device: str = config.DEVICE,
        engine: str = getattr(config, "OCR_ENGINE", "auto"),
        min_confidence: float = float(getattr(config, "OCR_MIN_CONFIDENCE", 0.35)),
        crop_ratios: Optional[Tuple[float, float, float, float]] = None,
        sample_fps: float = float(getattr(config, "OCR_SAMPLE_FPS", 2.0)),
        upscale_min_height: int = int(getattr(config, "OCR_UPSCALE_MIN_HEIGHT", 720)),
        similarity_threshold: float = float(getattr(config, "OCR_SIMILARITY_THRESHOLD", 0.85)),
    ):
        self.source_lang = source_lang
        self.languages = resolve_ocr_languages(
            source_lang=source_lang,
            explicit_langs=languages if languages is not None else getattr(config, "OCR_LANGUAGES", None),
        )
        self.device = device or "cpu"
        self.requested_engine = (engine or "auto").strip().lower()
        self.min_confidence = float(min_confidence)
        self.sample_fps = float(sample_fps)
        self.similarity_threshold = float(similarity_threshold)

        if crop_ratios is not None:
            self.crop_ratios = crop_ratios
        else:
            self.crop_ratios = (
                float(getattr(config, "OCR_CROP_TOP_RATIO", 0.70)),
                float(getattr(config, "OCR_CROP_BOTTOM_RATIO", 0.99)),
                float(getattr(config, "OCR_CROP_LEFT_RATIO", 0.03)),
                float(getattr(config, "OCR_CROP_RIGHT_RATIO", 0.97)),
            )

        crop_span = max(0.10, self.crop_ratios[1] - self.crop_ratios[0])
        self.min_crop_height = int(round(float(upscale_min_height) * crop_span))

        self.backend: Optional[str] = None
        self._easyocr_reader = None
        self._pytesseract = None
        self._tesseract_langs: str = "eng"
        self._init_backend()

    def _init_backend(self) -> None:
        if self.requested_engine in ("auto", "easyocr"):
            try:
                import easyocr
                import torch

                use_gpu = str(self.device).startswith("cuda") and torch.cuda.is_available()
                print(f"Chargement du moteur OCR EasyOCR (langues={self.languages}, gpu={use_gpu})...")
                try:
                    self._easyocr_reader = easyocr.Reader(self.languages, gpu=use_gpu)
                except Exception as exc:
                    if use_gpu:
                        print(f"⚠️ EasyOCR GPU indisponible ({exc}), bascule sur CPU...")
                        use_gpu = False
                        self._easyocr_reader = easyocr.Reader(self.languages, gpu=False)
                    elif self.languages != ["en"]:
                        print(f"⚠️ Combinaison de langues EasyOCR {self.languages} non supportée ({exc}), repli sur ['en'].")
                        self.languages = ["en"]
                        self._easyocr_reader = easyocr.Reader(["en"], gpu=False)
                    else:
                        raise
                self.backend = "easyocr"
                print("✓ EasyOCR chargé avec succès.")
                return
            except ImportError:
                if self.requested_engine == "easyocr":
                    raise ImportError(
                        "EasyOCR est introuvable. Installez-le avec : pip install easyocr opencv-python-headless"
                    )

        if self.requested_engine in ("auto", "tesseract"):
            try:
                import pytesseract

                if shutil.which("tesseract") is None:
                    raise RuntimeError("Le binaire système 'tesseract' est introuvable dans le PATH.")

                try:
                    available = set(pytesseract.get_languages(config=""))
                except Exception:
                    available = {"eng"}

                iso_langs = []
                for lang in self.languages:
                    canon = "zh-cn" if lang == "ch_sim" else lang
                    iso3 = config.get_language_info(canon).get("iso3", "eng")
                    if iso3 in available and iso3 not in iso_langs:
                        iso_langs.append(iso3)
                self._tesseract_langs = "+".join(iso_langs) if iso_langs else "eng"
                self._pytesseract = pytesseract
                self.backend = "tesseract"
                print(f"✓ Tesseract OCR prêt (langues={self._tesseract_langs}).")
                return
            except Exception as exc:
                if self.requested_engine == "tesseract":
                    raise RuntimeError(f"Impossible d'initialiser Tesseract OCR : {exc}") from exc

        raise RuntimeError(
            "Aucun moteur OCR disponible (EasyOCR ou Tesseract requis).\n"
            "Installez EasyOCR avec : pip install easyocr opencv-python-headless"
        )

    def read_frame_text(self, crop_rgb: np.ndarray) -> str:
        """Extrait le texte d'une frame découpée (zone sous-titres)."""
        if crop_rgb is None or crop_rgb.size == 0:
            return ""

        prepared = _upscale_if_small(crop_rgb, self.min_crop_height)

        if self.backend == "easyocr" and self._easyocr_reader is not None:
            detections = self._easyocr_reader.readtext(prepared, detail=1, paragraph=False)
            return _group_ocr_detections_to_text(detections, self.min_confidence)

        if self.backend == "tesseract" and self._pytesseract is not None:
            pil_gray = Image.fromarray(prepared).convert("L")
            data = self._pytesseract.image_to_data(
                pil_gray,
                lang=self._tesseract_langs,
                output_type=self._pytesseract.Output.DICT,
            )
            words: List[str] = []
            n = len(data.get("text", []))
            for i in range(n):
                txt = (data["text"][i] or "").strip()
                if not txt:
                    continue
                try:
                    conf = float(data["conf"][i])
                except (ValueError, TypeError):
                    conf = -1.0
                if conf >= self.min_confidence * 100.0:
                    words.append(txt)
            return _clean_ocr_text(" ".join(words))

        return ""

    def read_segment_phrases(
        self,
        video_path: Optional[Path],
        start_sec: float,
        end_sec: float,
        video_segment_path: Optional[str | Path] = None,
    ) -> List[str]:
        """
        Lit les phrases distinctes affichées dans les sous-titres pendant un segment vidéo.
        Privilégie `video_segment_path` s'il existe (déjà découpé), sinon lit `[start_sec, end_sec]`
        directement dans `video_path`.
        """
        seg_path = Path(video_segment_path).resolve() if video_segment_path else None
        if seg_path is not None and seg_path.is_file() and seg_path.stat().st_size > 256:
            target_video = seg_path
            read_start = 0.0
            read_end = max(0.08, float(end_sec) - float(start_sec))
            prefer_cv2 = True
        elif video_path is not None and Path(video_path).is_file():
            target_video = Path(video_path).resolve()
            read_start = float(start_sec)
            read_end = float(end_sec)
            # Sur la vidéo complète, FFmpeg -ss ... -t ... est plus précis sur les B-frames
            prefer_cv2 = False
        else:
            raise FileNotFoundError(
                "Impossible de lire les sous-titres OCR : ni `video_segment_path` ni `video_path` valide n'est disponible."
            )

        frames = _extract_cropped_frames(
            video_path=target_video,
            start_sec=read_start,
            end_sec=read_end,
            sample_fps=self.sample_fps,
            crop_ratios=self.crop_ratios,
            prefer_cv2=prefer_cv2,
        )
        if not frames:
            return []

        raw_texts: List[str] = []
        prev_frame: Optional[np.ndarray] = None
        prev_text = ""

        for frame in frames:
            if prev_frame is not None and _frames_are_similar(prev_frame, frame):
                raw_texts.append(prev_text)
                continue
            txt = self.read_frame_text(frame)
            raw_texts.append(txt)
            prev_frame = frame
            prev_text = txt

        return _merge_segment_frame_texts(raw_texts, similarity_threshold=self.similarity_threshold)


def extract_subtitles_for_segments(
    segments_data: Sequence[Dict],
    reader: SubtitleOCRReader,
    video_path: Optional[str | Path] = None,
    source_lang: str = config.SOURCE_LANGUAGE,
) -> Dict[int, Tuple[str, str]]:
    """
    Extrait les sous-titres par OCR pour tous les segments, déduplique les sous-titres
    qui restent affichés d'un segment au suivant et détermine la langue source.

    Retourne :
        { segment_index: (texte_ocr, langue_detectee) }
    """
    resolved_video = Path(video_path).resolve() if video_path else None
    ordered_segments = sorted(segments_data, key=lambda s: (float(s["start"]), int(s["index"])))
    total = len(ordered_segments)

    raw_by_index: Dict[int, str] = {}
    prev_tail_phrase = ""
    prev_end = -10.0

    print(f"\n🔎 Extraction OCR des sous-titres sur {total} segment(s)...")
    for pos, seg in enumerate(ordered_segments, start=1):
        idx = int(seg["index"])
        start = float(seg["start"])
        end = float(seg["end"])
        phrases = reader.read_segment_phrases(
            video_path=resolved_video,
            start_sec=start,
            end_sec=end,
            video_segment_path=seg.get("video_segment_path"),
        )

        last_seen = phrases[-1] if phrases else ""

        # Si le premier sous-titre de ce segment est la continuation exacte
        # de celui déjà lu à la fin du segment immédiatement précédent, on l'écarte.
        if (
            phrases
            and prev_tail_phrase
            and (start - prev_end) <= 0.60
            and _is_same_subtitle(prev_tail_phrase, phrases[0], threshold=reader.similarity_threshold)
        ):
            phrases = phrases[1:]

        text = " ".join(phrases).strip()
        raw_by_index[idx] = text

        if last_seen:
            prev_tail_phrase = last_seen
        elif not phrases:
            prev_tail_phrase = ""
        prev_end = end

        if pos % 10 == 0 or pos == total:
            print(f"\rLecture OCR sous-titres : {pos}/{total} ({pos * 100 // max(1, total)}%)", end="", flush=True)

    print()

    fixed_src = (
        None
        if not source_lang or str(source_lang).strip().lower() == "auto"
        else config.resolve_language_code(source_lang)
    )

    if fixed_src:
        return {idx: (txt, fixed_src) for idx, txt in raw_by_index.items()}

    dominant_lang = infer_dominant_language(list(raw_by_index.values()), default="en")
    results: Dict[int, Tuple[str, str]] = {}
    for idx, txt in raw_by_index.items():
        if not txt:
            results[idx] = ("", dominant_lang)
            continue
        # Sur une réplique très courte (ex: "OK.", "Jean !"), on utilise la langue dominante du film
        seg_lang = dominant_lang if len(txt) < 20 else detect_text_language(txt, default=dominant_lang)
        results[idx] = (txt, seg_lang)

    return results

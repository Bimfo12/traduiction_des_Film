"""
Configuration centrale pour la chaîne de traduction et doublage de film.
"""

from pathlib import Path
import os
import sys
import torch

# Chemins de base du projet
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_WORK_DIR = BASE_DIR / "workspace"
DEFAULT_OUTPUT_DIR = BASE_DIR / "output"

# Détection automatique de l'accélérateur GPU
USE_CUDA = torch.cuda.is_available()
DEVICE = "cuda" if USE_CUDA else "cpu"

# ---------------------------------------------------------------------------
# Étape 1 : Extraction Audio
# ---------------------------------------------------------------------------
AUDIO_EXTRACT_SAMPLE_RATE = 44100
AUDIO_EXTRACT_CHANNELS = 2  # stéréo pour préserver la qualité originale

# ---------------------------------------------------------------------------
# Étape 2 : Diarisation des locuteurs (SpeechBrain)
# ---------------------------------------------------------------------------
SPEECHBRAIN_MODEL_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"
SPEECHBRAIN_SAMPLE_RATE = 16000

# Paramètres de détection de voix
WINDOW_SECONDS = 3.00
STEP_SECONDS = 1.50
ENERGY_THRESHOLD = 0.012

# Paramètres de clustering des voix
CLUSTER_DISTANCE_THRESHOLD = 0.42  # Équilibre entre séparation et fusion des locuteurs
NUMBER_OF_SPEAKERS = None          # None pour détection automatique, ou entier si connu

# Durée max de la référence vocale par acteur (secondes)
REFERENCE_MAX_SECONDS = 20.0

# Fusion de segments proches d'un même locuteur
MERGE_GAP_SECONDS = 0.80
MIN_SEGMENT_SECONDS = 0.70

# ---------------------------------------------------------------------------
# Étape 3 : Transcription (Whisper) & Traduction Multilingue
# ---------------------------------------------------------------------------
# Langue source de la vidéo : "auto" (détection automatique via Whisper) ou code langue ("en", "fr", "mg", ...)
SOURCE_LANGUAGE = "auto"

# Langue cible par défaut : "fr" (Français), "mg" (Malgache), "en" (Anglais), "es", etc.
TARGET_LANGUAGE = "fr"

# Mode de traduction manuelle : si True, génère un fichier texte avec les répliques
# laissées vides afin que l'utilisateur puisse les compléter manuellement.
# Si False, traduit automatiquement les dialogues vers TARGET_LANGUAGE.
MANUAL_TRANSLATION = False
DIALOGUES_MALGACHE_TXT = "dialogues_malgache.txt"

# Modèle Whisper ("tiny", "base", "small", "medium", "large-v3")
WHISPER_MODEL = "medium" if USE_CUDA else "small"
WHISPER_COMPUTE_TYPE = "float16" if USE_CUDA else "int8"
WHISPER_BEAM_SIZE = 5
# Reject weak speech detections so silence and background beds do not become dialogue.
WHISPER_NO_SPEECH_THRESHOLD = 0.5
WHISPER_VAD_THRESHOLD = 0.5

# Robustesse aux voix criées / saturées : Whisper écarte volontiers ces extraits
# (no_speech_threshold / log_prob_threshold) ou renvoie du bruit. On désactive ces
# filtres internes, on retente avec un repli de températures, puis on compare
# plusieurs versions du signal (voix seule, voix filtrée, mixage original).
WHISPER_TEMPERATURES = [0.0, 0.2, 0.4, 0.6]
WHISPER_COMPRESSION_RATIO_THRESHOLD = 2.4
WHISPER_RETRY_DIFFICULT_AUDIO = True
WHISPER_RETRY_MIN_AVG_LOGPROB = -0.9   # en dessous : on teste les autres variantes audio
WHISPER_ACCEPT_MIN_AVG_LOGPROB = -1.8  # en dessous : réplique considérée comme du bruit
WHISPER_RETRY_MAX_NO_SPEECH_PROB = 0.6
WHISPER_REJECT_NO_SPEECH_PROB = 0.85   # no_speech au-dessus ET logprob < -1.0 : bruit pur, on ignore
WHISPER_LANGUAGE_RETRY_PROB = 0.5      # langue auto peu fiable -> langue dominante du film
NORMALIZE_SHOUTED_TEXT = True          # "WORTHY!" -> "Worthy !" avant traduction

# Moteur de traduction automatique :
# - "auto"   : MarianMT pour EN->FR (rapide) et NLLB-200 multilingue pour toutes les autres paires (y compris Malgache)
# - "nllb"   : force NLLB-200 (200 langues, dont Malgache plt_Latn)
# - "marian" : force MarianMT (TRANSLATION_MODEL)
TRANSLATION_ENGINE = "auto"
MULTILINGUAL_TRANSLATION_MODEL = "facebook/nllb-200-distilled-600M"
# Modèle NLLB plus précis pour le malgache (source ou cible), nettement meilleur que le 600M.
# Mettre None pour garder MULTILINGUAL_TRANSLATION_MODEL.
MALAGASY_TRANSLATION_MODEL = "facebook/nllb-200-distilled-1.3B" if USE_CUDA else None
TRANSLATION_MODEL = "Helsinki-NLP/opus-mt-en-fr"

# Pour la traduction vers le malgache depuis une autre langue que le français :
# traduit d'abord en français (langue pivot), puis du français vers le malgache.
MALAGASY_PIVOT_FRENCH = True

# Contrôle de longueur de la traduction (pour garder une longueur proche du texte original)
TRANSLATION_MATCH_LENGTH = True
TRANSLATION_LENGTH_TOLERANCE = 0.15  # Tolérance cible (±15 % par rapport au texte original)
TRANSLATION_NUM_BEAMS = 6
TRANSLATION_LENGTH_QUALITY_WEIGHT = 0.35
# Longueur attendue de la traduction par rapport au texte source (le malgache est plus long que le français).
TRANSLATION_LENGTH_RATIO = {"mg": 1.4}

# ---------------------------------------------------------------------------
# Étape 4 : Synthèse vocale & Clonage de Voix (Multilingue)
# ---------------------------------------------------------------------------
# "auto" (XTTS si la langue est supportée, facebook/mms-tts-mlg pour Malgache, sinon MMS/gTTS),
# "xtts" (clonage vocal via XTTS v2), "mms" (Meta MMS-TTS, ex: facebook/mms-tts-mlg), ou "gtts"
TTS_ENGINE = "auto"
XTTS_MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"
XTTS_LANGUAGE = "fr"
MMS_TTS_MODELS = {
    "mg": "facebook/mms-tts-mlg",
}
# Réglages VITS de MMS-TTS (malgache). Un bruit plus faible donne une voix plus stable
# et plus intelligible; speaking_rate > 1.0 accélère le débit.
MMS_NOISE_SCALE = 0.5
MMS_NOISE_SCALE_DURATION = 0.6
MMS_SPEAKING_RATE = 1.0
MMS_SENTENCE_PAUSE_SECONDS = 0.18  # pause insérée à la place de la ponctuation (ignorée par MMS)
MMS_MAX_CHARS_PER_CHUNK = 160      # VITS se dégrade sur les très longues phrases
# Conversion vocale : transfère la voix de référence de l'acteur sur l'audio MMS.
MMS_ENABLE_VOICE_CONVERSION = True
# Seed-VC runs in an isolated Python environment so its dependencies cannot
# replace the Torch/Transformers versions used by MMS and the rest of this app.
MMS_VOICE_CONVERSION_ENGINE = "seed_vc"
SEED_VC_REPO_DIR = Path(
    os.environ.get("SEED_VC_REPO_DIR", BASE_DIR / "external" / "seed-vc")
).expanduser().resolve()
SEED_VC_PYTHON = os.environ.get("SEED_VC_PYTHON", sys.executable)
SEED_VC_DIFFUSION_STEPS = 30
SEED_VC_INFERENCE_CFG_RATE = 0.7
SEED_VC_FP16 = USE_CUDA
VOICE_CONVERSION_MODEL_NAME = "voice_conversion_models/multilingual/vctk/freevc24"
TTS_SAMPLE_RATE = 24000
# Paramètres de génération XTTS (stabilité / absence d'hallucination)
XTTS_REPETITION_PENALTY = 10.0  # valeurs par défaut de XTTS v2, ajustables
XTTS_TOP_K = 50
XTTS_TOP_P = 0.85
XTTS_MAX_ATTEMPTS = 3          # régénère si XTTS bavarde ou s'arrête trop tôt
XTTS_MAX_DURATION_RATIO = 2.2  # durée générée / durée attendue au-delà de laquelle on retente
XTTS_MIN_DURATION_RATIO = 0.35
# Aligne le volume de la voix doublée sur celui de la réplique originale (cris, chuchotements)
MATCH_ORIGINAL_LOUDNESS = True
LOUDNESS_MAX_GAIN_DB = 9.0
LOUDNESS_MIN_GAIN_DB = -9.0
TTS_MIN_SPEED = 0.95
TTS_MAX_SPEED = 1.12
REUSE_TTS_CACHE = False

# ---------------------------------------------------------------------------
# Registre Multilingue (Langues cibles & codes NLLB-200 / XTTS / gTTS / MMS)
# ---------------------------------------------------------------------------
SUPPORTED_LANGUAGES = {
    "fr": {
        "name": "Français",
        "flag": "🇫🇷",
        "nllb_code": "fra_Latn",
        "iso3": "fra",
        "xtts_code": "fr",
        "gtts_code": "fr",
        "mms_model": "facebook/mms-tts-fra",
        "aliases": ["fr", "fra", "fre", "francais", "français", "french", "vf", "fra_latn"],
    },
    "mg": {
        "name": "Malgache (Malagasy)",
        "flag": "🇲🇬",
        "nllb_code": "plt_Latn",
        "iso3": "mlg",
        "xtts_code": None,
        "gtts_code": None,
        "mms_model": "facebook/mms-tts-mlg",
        "aliases": ["mg", "mlg", "malgache", "malagasy", "plt", "plt_latn"],
    },
    "en": {
        "name": "Anglais",
        "flag": "🇬🇧",
        "nllb_code": "eng_Latn",
        "iso3": "eng",
        "xtts_code": "en",
        "gtts_code": "en",
        "mms_model": "facebook/mms-tts-eng",
        "aliases": ["en", "eng", "anglais", "english", "vo", "eng_latn"],
    },
    "es": {
        "name": "Espagnol",
        "flag": "🇪🇸",
        "nllb_code": "spa_Latn",
        "iso3": "spa",
        "xtts_code": "es",
        "gtts_code": "es",
        "mms_model": "facebook/mms-tts-spa",
        "aliases": ["es", "spa", "espagnol", "spanish", "espanol", "español", "spa_latn"],
    },
    "de": {
        "name": "Allemand",
        "flag": "🇩🇪",
        "nllb_code": "deu_Latn",
        "iso3": "deu",
        "xtts_code": "de",
        "gtts_code": "de",
        "mms_model": "facebook/mms-tts-deu",
        "aliases": ["de", "deu", "ger", "allemand", "german", "deutsch", "deu_latn"],
    },
    "it": {
        "name": "Italien",
        "flag": "🇮🇹",
        "nllb_code": "ita_Latn",
        "iso3": "ita",
        "xtts_code": "it",
        "gtts_code": "it",
        "mms_model": None,
        "aliases": ["it", "ita", "italien", "italian", "italiano", "ita_latn"],
    },
    "pt": {
        "name": "Portugais",
        "flag": "🇵🇹",
        "nllb_code": "por_Latn",
        "iso3": "por",
        "xtts_code": "pt",
        "gtts_code": "pt",
        "mms_model": "facebook/mms-tts-por",
        "aliases": ["pt", "por", "portugais", "portuguese", "portugues", "português", "por_latn"],
    },
    "nl": {
        "name": "Néerlandais",
        "flag": "🇳🇱",
        "nllb_code": "nld_Latn",
        "iso3": "nld",
        "xtts_code": "nl",
        "gtts_code": "nl",
        "mms_model": "facebook/mms-tts-nld",
        "aliases": ["nl", "nld", "dut", "neerlandais", "néerlandais", "dutch", "nld_latn"],
    },
    "ru": {
        "name": "Russe",
        "flag": "🇷🇺",
        "nllb_code": "rus_Cyrl",
        "iso3": "rus",
        "xtts_code": "ru",
        "gtts_code": "ru",
        "mms_model": "facebook/mms-tts-rus",
        "aliases": ["ru", "rus", "russe", "russian", "rus_cyrl"],
    },
    "ar": {
        "name": "Arabe",
        "flag": "🇸🇦",
        "nllb_code": "arb_Arab",
        "iso3": "ara",
        "xtts_code": "ar",
        "gtts_code": "ar",
        "mms_model": "facebook/mms-tts-ara",
        "aliases": ["ar", "ara", "arb", "arabe", "arabic", "arb_arab"],
    },
    "zh-cn": {
        "name": "Chinois (simplifié)",
        "flag": "🇨🇳",
        "nllb_code": "zho_Hans",
        "iso3": "zho",
        "xtts_code": "zh-cn",
        "gtts_code": "zh-CN",
        "mms_model": None,
        "aliases": ["zh", "zh-cn", "zh_cn", "zho", "chi", "chinois", "chinese", "mandarin", "zho_hans"],
    },
    "ja": {
        "name": "Japonais",
        "flag": "🇯🇵",
        "nllb_code": "jpn_Jpan",
        "iso3": "jpn",
        "xtts_code": "ja",
        "gtts_code": "ja",
        "mms_model": None,
        "aliases": ["ja", "jpn", "jp", "japonais", "japanese", "jpn_jpan"],
    },
    "ko": {
        "name": "Coréen",
        "flag": "🇰🇷",
        "nllb_code": "kor_Hang",
        "iso3": "kor",
        "xtts_code": "ko",
        "gtts_code": "ko",
        "mms_model": "facebook/mms-tts-kor",
        "aliases": ["ko", "kor", "kr", "coreen", "coréen", "korean", "kor_hang"],
    },
    "hi": {
        "name": "Hindi",
        "flag": "🇮🇳",
        "nllb_code": "hin_Deva",
        "iso3": "hin",
        "xtts_code": "hi",
        "gtts_code": "hi",
        "mms_model": "facebook/mms-tts-hin",
        "aliases": ["hi", "hin", "hindi", "hin_deva"],
    },
    "pl": {
        "name": "Polonais",
        "flag": "🇵🇱",
        "nllb_code": "pol_Latn",
        "iso3": "pol",
        "xtts_code": "pl",
        "gtts_code": "pl",
        "mms_model": "facebook/mms-tts-pol",
        "aliases": ["pl", "pol", "polonais", "polish", "pol_latn"],
    },
    "tr": {
        "name": "Turc",
        "flag": "🇹🇷",
        "nllb_code": "tur_Latn",
        "iso3": "tur",
        "xtts_code": "tr",
        "gtts_code": "tr",
        "mms_model": "facebook/mms-tts-tur",
        "aliases": ["tr", "tur", "turc", "turkish", "tur_latn"],
    },
    "cs": {
        "name": "Tchèque",
        "flag": "🇨🇿",
        "nllb_code": "ces_Latn",
        "iso3": "ces",
        "xtts_code": "cs",
        "gtts_code": "cs",
        "mms_model": None,
        "aliases": ["cs", "ces", "cze", "tcheque", "tchèque", "czech", "ces_latn"],
    },
    "hu": {
        "name": "Hongrois",
        "flag": "🇭🇺",
        "nllb_code": "hun_Latn",
        "iso3": "hun",
        "xtts_code": "hu",
        "gtts_code": "hu",
        "mms_model": "facebook/mms-tts-hun",
        "aliases": ["hu", "hun", "hongrois", "hungarian", "hun_latn"],
    },
    "sw": {
        "name": "Swahili",
        "flag": "🇰🇪",
        "nllb_code": "swh_Latn",
        "iso3": "swh",
        "xtts_code": None,
        "gtts_code": "sw",
        "mms_model": "facebook/mms-tts-swh",
        "aliases": ["sw", "swa", "swh", "swahili", "swh_latn"],
    },
    "vi": {
        "name": "Vietnamien",
        "flag": "🇻🇳",
        "nllb_code": "vie_Latn",
        "iso3": "vie",
        "xtts_code": None,
        "gtts_code": "vi",
        "mms_model": "facebook/mms-tts-vie",
        "aliases": ["vi", "vie", "vietnamien", "vietnamese", "vie_latn"],
    },
    "id": {
        "name": "Indonésien",
        "flag": "🇮🇩",
        "nllb_code": "ind_Latn",
        "iso3": "ind",
        "xtts_code": None,
        "gtts_code": "id",
        "mms_model": "facebook/mms-tts-ind",
        "aliases": ["id", "ind", "indonesien", "indonésien", "indonesian", "ind_latn"],
    },
    "ro": {
        "name": "Roumain",
        "flag": "🇷🇴",
        "nllb_code": "ron_Latn",
        "iso3": "ron",
        "xtts_code": None,
        "gtts_code": "ro",
        "mms_model": "facebook/mms-tts-ron",
        "aliases": ["ro", "ron", "rum", "roumain", "romanian", "ron_latn"],
    },
    "uk": {
        "name": "Ukrainien",
        "flag": "🇺🇦",
        "nllb_code": "ukr_Cyrl",
        "iso3": "ukr",
        "xtts_code": None,
        "gtts_code": "uk",
        "mms_model": "facebook/mms-tts-ukr",
        "aliases": ["uk", "ukr", "ukrainien", "ukrainian", "ukr_cyrl"],
    },
}

# Table complémentaire pour les codes langue détectés par Whisper hors registre principal
EXTRA_WHISPER_TO_NLLB = {
    "af": "afr_Latn",
    "am": "amh_Ethi",
    "az": "azj_Latn",
    "be": "bel_Cyrl",
    "bg": "bul_Cyrl",
    "bn": "ben_Beng",
    "ca": "cat_Latn",
    "da": "dan_Latn",
    "el": "ell_Grek",
    "et": "est_Latn",
    "fa": "pes_Arab",
    "fi": "fin_Latn",
    "he": "heb_Hebr",
    "hr": "hrv_Latn",
    "hy": "hye_Armn",
    "ka": "kat_Geor",
    "km": "khm_Khmr",
    "kn": "kan_Knda",
    "la": "lat_Latn",
    "lt": "lit_Latn",
    "lv": "lvs_Latn",
    "mk": "mkd_Cyrl",
    "ml": "mal_Mlym",
    "mr": "mar_Deva",
    "ms": "zsm_Latn",
    "my": "mya_Mymr",
    "ne": "npi_Deva",
    "no": "nob_Latn",
    "pa": "pan_Guru",
    "sk": "slk_Latn",
    "sl": "slv_Latn",
    "sq": "als_Latn",
    "sr": "srp_Cyrl",
    "sv": "swe_Latn",
    "ta": "tam_Taml",
    "te": "tel_Telu",
    "th": "tha_Thai",
    "tl": "tgl_Latn",
    "ur": "urd_Arab",
    "zh": "zho_Hans",
}


def resolve_language_code(lang_input: str | None, default: str = "fr") -> str:
    """Normalise un nom ou code de langue utilisateur (ex: 'malagasy' -> 'mg', 'français' -> 'fr')."""
    if not lang_input or not str(lang_input).strip():
        return default

    raw = str(lang_input).strip()
    cleaned = raw.lower().replace("_", "-")
    if cleaned == "auto":
        return "auto"

    if cleaned in SUPPORTED_LANGUAGES:
        return cleaned

    raw_lower = raw.lower()
    for code, info in SUPPORTED_LANGUAGES.items():
        if raw_lower in info["aliases"] or cleaned in info["aliases"] or raw_lower == info["name"].lower():
            return code

    # Autorise un code NLLB direct (ex: "fra_Latn", "plt_Latn") ou un code ISO inconnu
    return raw if "_" in raw else cleaned


def get_language_info(lang_code: str) -> dict:
    """Retourne les métadonnées d'une langue cible (avec repli générique si code personnalisé)."""
    code = resolve_language_code(lang_code)
    if code in SUPPORTED_LANGUAGES:
        return {"code": code, **SUPPORTED_LANGUAGES[code]}

    nllb_code = code if "_" in code else EXTRA_WHISPER_TO_NLLB.get(code.lower(), f"{code}_Latn")
    return {
        "code": code,
        "name": code.upper(),
        "flag": "🌐",
        "nllb_code": nllb_code,
        "iso3": code[:3] if len(code) >= 3 else code,
        "xtts_code": None,
        "gtts_code": code,
        "mms_model": MMS_TTS_MODELS.get(code),
        "aliases": [code],
    }


def get_nllb_code(lang_code: str, fallback: str = "eng_Latn") -> str:
    """Convertit un code Whisper ou canonique en code langue NLLB-200."""
    if not lang_code:
        return fallback
    raw = str(lang_code).strip()
    if "_" in raw and len(raw.split("_", 1)[1]) == 4:
        return raw
    canonical = resolve_language_code(raw, default="")
    if canonical in SUPPORTED_LANGUAGES:
        return SUPPORTED_LANGUAGES[canonical]["nllb_code"]
    return EXTRA_WHISPER_TO_NLLB.get(raw.lower(), fallback)


def get_mms_model_for_language(lang_code: str) -> str | None:
    """Retourne le modèle HuggingFace facebook/mms-tts-* associé à une langue."""
    code = resolve_language_code(lang_code)
    if code in MMS_TTS_MODELS:
        return MMS_TTS_MODELS[code]
    info = get_language_info(code)
    if info.get("mms_model"):
        return info["mms_model"]
    iso3 = info.get("iso3")
    if iso3 and len(iso3) == 3:
        return f"facebook/mms-tts-{iso3}"
    return None


def resolve_tts_engine_for_language(requested_engine: str | None, target_lang: str) -> str:
    """
    Détermine le moteur TTS effectif pour la langue cible.
    Règle explicite : pour le malgache ('mg'), on utilise toujours facebook/mms-tts-mlg ('mms').
    """
    code = resolve_language_code(target_lang)
    req = (requested_engine or TTS_ENGINE or "auto").strip().lower()

    if code == "mg":
        return "mms"

    info = get_language_info(code)
    if req == "auto":
        if info.get("xtts_code"):
            return "xtts"
        if info.get("mms_model"):
            return "mms"
        return "gtts"

    if req == "xtts" and not info.get("xtts_code"):
        if info.get("mms_model"):
            return "mms"
        return "gtts"

    return req


def get_voice_conversion_label() -> str:
    """Returns the configured voice converter label for logs and language menus."""
    engine = str(globals().get("MMS_VOICE_CONVERSION_ENGINE", "freevc")).lower()
    return {"seed_vc": "Seed-VC", "freevc": "FreeVC24"}.get(engine, engine.upper())


def format_supported_languages_table() -> str:
    """Retourne une liste formatée des langues supportées pour l'affichage CLI/menu."""
    lines = []
    for code, info in SUPPORTED_LANGUAGES.items():
        if code == "mg":
            tts_label = (
                f"facebook/mms-tts-mlg + {get_voice_conversion_label()} (clonage vocal)"
                if MMS_ENABLE_VOICE_CONVERSION
                else "facebook/mms-tts-mlg"
            )
        elif info.get("xtts_code"):
            tts_label = "XTTS v2 (clonage vocal)"
        elif info.get("mms_model"):
            tts_label = info["mms_model"]
        else:
            tts_label = "gTTS"
        lines.append(f"  - {code:<6} : {info['flag']} {info['name']:<22} [TTS: {tts_label}]")
    return "\n".join(lines)

# ---------------------------------------------------------------------------
# Étape 5 : Fusion Vidéo + Audio (FFmpeg)
# ---------------------------------------------------------------------------
AUDIO_BITRATE = "192k"

# ---------------------------------------------------------------------------
# Robustesse : Diarisation & Références vocales
# ---------------------------------------------------------------------------
SEGMENT_GUARD_SECONDS = 0.05
REFERENCE_MIN_SECONDS = 3.0
REFERENCE_TARGET_SECONDS = 7.0
REFERENCE_SILENCE_SECONDS = 0.15

# ---------------------------------------------------------------------------
# Robustesse : Doublage & Assemblage
# ---------------------------------------------------------------------------
DUBBING_GUARD_SECONDS = 0.08
DUBBING_GUARD_MS = int(DUBBING_GUARD_SECONDS * 1000)

# ---------------------------------------------------------------------------
# Robustesse : TTS
# ---------------------------------------------------------------------------
TTS_CHARS_PER_SEC = 14.0

# ---------------------------------------------------------------------------
# Robustesse : Séparation audio
# ---------------------------------------------------------------------------
DEMUCS_MODEL = "htdemucs_ft"
USE_DUCKING = True

# ---------------------------------------------------------------------------
# Diarisation : fusion des clusters de locuteurs trop proches
# ---------------------------------------------------------------------------
# Nombre maximal de locuteurs en détection automatique. Les voix criées ont une
# empreinte différente de la voix normale: sans plafond, chaque fenêtre devient
# un "acteur" (ex: 111 acteurs pour 169 fenêtres). Les petits clusters sont
# rattachés au locuteur le plus proche.
MAX_AUTO_SPEAKERS = 8
MIN_CLUSTER_WINDOWS = 2

# Fusionne après clustering les clusters dont la distance cosine est inférieure
# à ce seuil. 0.25 est un bon compromis (0.0 = désactivé).
SPEAKER_MERGE_DISTANCE_THRESHOLD = 0.25

# ---------------------------------------------------------------------------
# TTS : température XTTS pour stabiliser le timbre vocal par acteur
# ---------------------------------------------------------------------------
# 0.30 donne un timbre cohérent entre les répliques. 0.0 = désactivé.
XTTS_TEMPERATURE = 0.30

# ---------------------------------------------------------------------------
# Étape 5 : mode de synchronisation vidéo/audio
# ---------------------------------------------------------------------------
# "stretch_media" (nouveau mode par défaut) : fractionne vidéo + musique par
# réplique, garde la voix XTTS à vitesse normale (1.0x), étire l'image et la
# musique uniquement si la traduction est plus longue, puis concatène le tout.
# "lock_video" : ancien mode global sans étirement segment par segment.
SEGMENT_SYNC_MODE = "stretch_media"
VIDEO_SYNC_MODE = "lock_video"
VIDEO_SEGMENT_PRESET = "fast"
VIDEO_SEGMENT_CRF = 18
MIN_GAP_SEGMENT_SECONDS = 0.04

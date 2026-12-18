"""
Modules du pipeline de traduction de film.
"""

from .step1_extract_audio import extraire_audio
from .audio_separator import separer_voix_musique, mixer_musique_et_voix
from .step2_diarization import separer_acteurs
from .segment_sync import fractionner_video_et_musique, assembler_segment_video_musique_voix
from .step3_translation import transcrire_et_traduire
from .ocr_subtitles import SubtitleOCRReader, extract_subtitles_for_segments
from .step4_voice_cloning import VoiceManager, generer_doublage, generer_doublage_par_segments
from .step5_merge_video import fusionner_video_audio, concatener_segments_video

__all__ = [
    "extraire_audio",
    "separer_voix_musique",
    "mixer_musique_et_voix",
    "separer_acteurs",
    "fractionner_video_et_musique",
    "assembler_segment_video_musique_voix",
    "transcrire_et_traduire",
    "SubtitleOCRReader",
    "extract_subtitles_for_segments",
    "VoiceManager",
    "generer_doublage",
    "generer_doublage_par_segments",
    "fusionner_video_audio",
    "concatener_segments_video",
]

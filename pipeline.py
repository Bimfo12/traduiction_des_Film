"""
Orchestrateur global du pipeline de traduction et doublage de film entier (Multilingue).

Enchaîne les étapes :
1. Extraction de l'audio du film (step1_extract_audio)
1b. Séparation voix / musique de fond avec Demucs pour préserver l'ambiance et la musique (audio_separator)
2. Diarisation des acteurs et extraction des voix de référence (step2_diarization)
3. Transcription Whisper et Traduction Multilingue NLLB-200 / MarianMT (step3_translation)
4. Synthèse vocale XTTS v2 / Meta MMS-TTS (ex: facebook/mms-tts-mlg pour Malgache) / gTTS (step4_voice_cloning)
4b. Mixage de la musique de fond originale avec les nouvelles voix doublées (audio_separator)
5. Fusion de la vidéo avec la bande-son finale mixée (step5_merge_video)
"""

import argparse
import json
import sys
import time
from pathlib import Path

import config
from modules import (
    extraire_audio,
    separer_voix_musique,
    mixer_musique_et_voix,
    separer_acteurs,
    fractionner_video_et_musique,
    transcrire_et_traduire,
    generer_doublage,
    generer_doublage_par_segments,
    fusionner_video_audio,
    concatener_segments_video,
)


class FilmTranslationPipeline:
    """Pipeline complet multilingue de traduction et doublage de film entier."""

    def __init__(
        self,
        video_path: str | Path,
        output_video_path: str | Path | None = None,
        work_dir: str | Path | None = None,
        num_speakers: int | None = None,
        whisper_model: str | None = None,
        device: str | None = None,
        tts_engine: str | None = None,
        preserve_music: bool = True,
        source_lang: str | None = None,
        target_lang: str | None = None,
        translation_engine: str | None = None,
        manual_translation: bool | None = None,
        transcription_method: str | None = None,
        ocr_languages: list[str] | str | None = None,
        ocr_engine: str | None = None,
    ):
        self.video_path = Path(video_path).resolve()
        if not self.video_path.is_file():
            raise FileNotFoundError(f"Fichier vidéo introuvable : {self.video_path}")

        self.source_lang = (
            "auto"
            if not (source_lang or config.SOURCE_LANGUAGE)
            or str(source_lang or config.SOURCE_LANGUAGE).strip().lower() == "auto"
            else config.resolve_language_code(source_lang or config.SOURCE_LANGUAGE)
        )
        self.target_lang = config.resolve_language_code(target_lang or config.TARGET_LANGUAGE)
        self.target_lang_info = config.get_language_info(self.target_lang)

        film_id = self.video_path.stem
        if work_dir is None:
            self.work_dir = config.DEFAULT_WORK_DIR / film_id
        else:
            self.work_dir = Path(work_dir).resolve() / film_id

        self.work_dir.mkdir(parents=True, exist_ok=True)

        if output_video_path is None:
            output_dir = config.DEFAULT_OUTPUT_DIR
            output_dir.mkdir(parents=True, exist_ok=True)
            lang_suffix = self.target_lang.upper().replace("-", "_")
            self.output_video_path = output_dir / f"{film_id}_{lang_suffix}.mp4"
        else:
            self.output_video_path = Path(output_video_path).resolve()
            self.output_video_path.parent.mkdir(parents=True, exist_ok=True)

        self.num_speakers = num_speakers if num_speakers is not None else config.NUMBER_OF_SPEAKERS
        self.whisper_model = whisper_model or config.WHISPER_MODEL
        self.device = device or config.DEVICE
        self.requested_tts_engine = (tts_engine or config.TTS_ENGINE or "auto").lower()
        self.tts_engine = config.resolve_tts_engine_for_language(self.requested_tts_engine, self.target_lang)
        self.preserve_music = preserve_music
        self.translation_engine = (translation_engine or getattr(config, "TRANSLATION_ENGINE", "auto")).lower()
        self.manual_translation = (
            getattr(config, "MANUAL_TRANSLATION", False)
            if manual_translation is None
            else bool(manual_translation)
        )
        self.transcription_method = config.resolve_transcription_method(
            transcription_method
            if transcription_method is not None
            else getattr(config, "TRANSCRIPTION_METHOD", "whisper")
        )
        self.ocr_languages = ocr_languages if ocr_languages is not None else getattr(config, "OCR_LANGUAGES", None)
        self.ocr_engine = ocr_engine if ocr_engine is not None else getattr(config, "OCR_ENGINE", "auto")

        # Fichiers intermédiaires clés
        self.extracted_audio = self.work_dir / "audio_original.wav"
        self.vocals_audio = self.work_dir / "vocals.wav"
        self.instrumental_audio = self.work_dir / "no_vocals.wav"
        self.segments_json = self.work_dir / "segments_info.json"
        self.speakers_json = self.work_dir / "speakers_info.json"
        self.dialogues_json = self.work_dir / "dialogues_traduits.json"
        self.timeline_manifest = self.work_dir / "timeline_manifest.json"
        self.assembled_manifest = self.work_dir / "assembled_manifest.json"
        self.french_voices_only = self.work_dir / f"voices_{self.target_lang}.wav"
        self.dubbed_audio = self.work_dir / f"film_{self.target_lang}.wav"

    def get_cached_target_language(self) -> str | None:
        """Retourne la langue cible stockée dans dialogues_traduits.json si disponible."""
        if not self.dialogues_json.is_file():
            return None
        try:
            with open(self.dialogues_json, "r", encoding="utf-8") as f:
                data = json.load(f)
            for item in data:
                if item.get("target_language"):
                    return config.resolve_language_code(item["target_language"])
            # Anciens caches sans target_language explicite
            return "fr" if data else None
        except Exception:
            return None

    def get_cached_transcription_method(self) -> str | None:
        """Retourne la méthode de transcription stockée dans dialogues_traduits.json si disponible."""
        if not self.dialogues_json.is_file():
            return None
        try:
            with open(self.dialogues_json, "r", encoding="utf-8") as f:
                data = json.load(f)
            for item in data:
                if item.get("transcription_method"):
                    return config.resolve_transcription_method(item["transcription_method"])
            # Anciens caches sans transcription_method explicite -> Whisper
            return "whisper" if data else None
        except Exception:
            return None

    def get_cached_assembled_language(self) -> str | None:
        """Retourne la langue cible stockée dans assembled_manifest.json si disponible."""
        if not self.assembled_manifest.is_file():
            return None
        try:
            with open(self.assembled_manifest, "r", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("target_language"):
                return config.resolve_language_code(data["target_language"])
            return None
        except Exception:
            return None

    def run_all(self, start_step: int = 1) -> Path:
        start_time = time.time()
        print("\n" + "=" * 80)
        print("🚀 DÉMARRAGE DU PIPELINE MULTILINGUE DE TRADUCTION ET DOUBLAGE DE FILM")
        print("=" * 80)
        sync_mode = getattr(config, "SEGMENT_SYNC_MODE", "stretch_media")
        tts_desc = self.tts_engine.upper()
        if self.tts_engine == "mms":
            mms_model = config.get_mms_model_for_language(self.target_lang)
            if mms_model:
                tts_desc = f"MMS ({mms_model})"

        print(f"🎬 Vidéo source         : {self.video_path}")
        print(f"📁 Dossier de travail   : {self.work_dir}")
        print(f"🎯 Vidéo de sortie      : {self.output_video_path}")
        print(f"🌍 Langue source        : {self.source_lang}")
        print(f"🗣️ Langue cible         : {self.target_lang_info['flag']} {self.target_lang_info['name']} ({self.target_lang})")
        trans_desc = (
            "OCR (sous-titres intégrés vidéo)"
            if self.transcription_method == "ocr"
            else f"WHISPER ({self.whisper_model})"
        )
        print(f"📝 Transcription        : {trans_desc}")
        print(f"⚙️ Périphérique         : {self.device}")
        print(f"🎙️ Moteur TTS           : {tts_desc}")
        print(f"🎵 Conserver la musique : {'OUI (Demucs)' if self.preserve_music else 'NON'}")
        print(f"🧩 Synchronisation      : {sync_mode}")
        print(f"Étape de départ         : Étape {start_step}")
        print("=" * 80 + "\n")

        # ----------------------------------------------------
        # Étape 1 : Extraction Audio du film
        # ----------------------------------------------------
        if start_step <= 1 or not self.extracted_audio.exists():
            print("\n>>> LANCEMENT ÉTAPE 1/5...")
            extraire_audio(
                video_path=self.video_path,
                audio_path=self.extracted_audio,
                sample_rate=config.AUDIO_EXTRACT_SAMPLE_RATE,
                channels=config.AUDIO_EXTRACT_CHANNELS
            )
        else:
            print(f"\n⏩ Étape 1 ignorée (fichier existant: {self.extracted_audio})")

        # ----------------------------------------------------
        # Étape 1b : Séparation Voix et Musique de fond (Demucs)
        # ----------------------------------------------------
        audio_for_diarization = self.extracted_audio
        if self.preserve_music:
            if not self.vocals_audio.exists() or not self.instrumental_audio.exists():
                print("\n>>> SÉPARATION VOIX / MUSIQUE DE FOND (Demucs)...")
                try:
                    separer_voix_musique(
                        audio_path=self.extracted_audio,
                        output_dir=self.work_dir,
                        device=self.device
                    )
                except Exception as e:
                    print(f"⚠️ Erreur lors de la séparation Demucs ({e}). Poursuite sur l'audio complet.")
            if self.vocals_audio.exists():
                audio_for_diarization = self.vocals_audio

        # ----------------------------------------------------
        # Étape 2 : Diarisation & Voix de Référence
        # ----------------------------------------------------
        if start_step <= 2 or not self.segments_json.exists():
            print("\n>>> LANCEMENT ÉTAPE 2/5...")
            segments_data, speaker_references = separer_acteurs(
                audio_path=audio_for_diarization,
                output_dir=self.work_dir,
                device=self.device,
                number_of_speakers=self.num_speakers
            )
        else:
            print(f"\n⏩ Étape 2 ignorée (fichiers existants dans {self.work_dir})")
            with open(self.segments_json, "r", encoding="utf-8") as f:
                segments_data = json.load(f)
            with open(self.speakers_json, "r", encoding="utf-8") as f:
                speaker_references = json.load(f)["references"]

        # ----------------------------------------------------
        # Étape 2b : Fractionnement Vidéo (image) & Musique par segment
        # ----------------------------------------------------
        if sync_mode == "stretch_media":
            if start_step <= 2 or not self.timeline_manifest.exists():
                print("\n>>> FRACTIONNEMENT VIDÉO & MUSIQUE PAR SEGMENT...")
                instr_source = self.instrumental_audio if (self.preserve_music and self.instrumental_audio.exists()) else None
                fractionner_video_et_musique(
                    video_path=self.video_path,
                    segments_data=segments_data,
                    output_dir=self.work_dir,
                    instrumental_audio_path=instr_source,
                    force=(start_step <= 2),
                )
            else:
                print(f"\n⏩ Fractionnement vidéo/musique ignoré (manifeste existant: {self.timeline_manifest})")

        # ----------------------------------------------------
        # Étape 3 : Transcription & Traduction (+ 1 fichier texte par segment)
        # ----------------------------------------------------
        cached_lang = self.get_cached_target_language()
        lang_mismatch = cached_lang is not None and cached_lang != self.target_lang
        if lang_mismatch:
            print(
                f"\n🔄 Changement de langue détecté ({cached_lang.upper()} → {self.target_lang.upper()}) : "
                "recalcul de la traduction et du doublage."
            )

        cached_method = self.get_cached_transcription_method()
        method_mismatch = cached_method is not None and cached_method != self.transcription_method
        if method_mismatch:
            print(
                f"\n🔄 Changement de méthode de transcription détecté "
                f"({cached_method.upper()} → {self.transcription_method.upper()}) : "
                "recalcul de l'étape 3 et du doublage."
            )

        need_step3 = start_step <= 3 or not self.dialogues_json.exists() or lang_mismatch or method_mismatch
        if need_step3:
            print("\n>>> LANCEMENT ÉTAPE 3/5...")
            dialogues = transcrire_et_traduire(
                segments_data=segments_data,
                output_dir=self.work_dir,
                device=self.device,
                whisper_model_size=self.whisper_model,
                source_lang=self.source_lang,
                target_lang=self.target_lang,
                translation_engine=self.translation_engine,
                manual_mode=self.manual_translation,
                transcription_method=self.transcription_method,
                video_path=self.video_path,
                ocr_languages=self.ocr_languages,
                ocr_engine=self.ocr_engine,
            )
        else:
            print(f"\n⏩ Étape 3 ignorée (fichier existant pour {self.target_lang.upper()}: {self.dialogues_json})")
            with open(self.dialogues_json, "r", encoding="utf-8") as f:
                dialogues = json.load(f)

        if sync_mode == "stretch_media":
            # ------------------------------------------------
            # Étape 4 : Synthèse vocale & fusion par segment
            # ------------------------------------------------
            assembled_lang = self.get_cached_assembled_language()
            need_step4 = (
                start_step <= 4
                or need_step3
                or not self.assembled_manifest.exists()
                or (assembled_lang is not None and assembled_lang != self.target_lang)
            )
            if need_step4:
                print("\n>>> LANCEMENT ÉTAPE 4/5 (PAR SEGMENT)...")
                generer_doublage_par_segments(
                    dialogues=dialogues,
                    speaker_references=speaker_references,
                    output_dir=self.work_dir,
                    engine=self.tts_engine,
                    target_lang=self.target_lang,
                )
            else:
                print(f"\n⏩ Étape 4 ignorée (manifeste existant: {self.assembled_manifest})")

            # ------------------------------------------------
            # Étape 5 : Assemblage ordonné des petites vidéos
            # ------------------------------------------------
            print("\n>>> LANCEMENT ÉTAPE 5/5 (CONCATÉNATION ORDONNÉE)...")
            final_video = concatener_segments_video(
                manifest_or_clips=self.assembled_manifest,
                output_path=self.output_video_path,
            )
        else:
            # ------------------------------------------------
            # Mode historique : piste audio globale
            # ------------------------------------------------
            voice_track_target = self.french_voices_only if self.instrumental_audio.exists() else self.dubbed_audio
            if start_step <= 4 or need_step3 or not voice_track_target.exists():
                print("\n>>> LANCEMENT ÉTAPE 4/5...")
                generer_doublage(
                    dialogues=dialogues,
                    speaker_references=speaker_references,
                    original_audio_path=self.extracted_audio,
                    output_dir=self.work_dir,
                    final_audio_path=voice_track_target,
                    engine=self.tts_engine,
                    target_lang=self.target_lang,
                )
            else:
                print(f"\n⏩ Étape 4 ignorée (fichier existant: {voice_track_target})")

            if self.preserve_music and self.instrumental_audio.exists():
                print(f"\n>>> MIXAGE DE LA MUSIQUE ORIGINALE AVEC LA PISTE {self.target_lang.upper()}...")
                mixer_musique_et_voix(
                    instrumental_file=self.instrumental_audio,
                    voice_file=self.french_voices_only,
                    output_file=self.dubbed_audio,
                    original_audio_file=self.extracted_audio,
                )

            print("\n>>> LANCEMENT ÉTAPE 5/5...")
            final_video = fusionner_video_audio(
                video_path=self.video_path,
                audio_path=self.dubbed_audio,
                output_path=self.output_video_path
            )

        total_time = time.time() - start_time
        print("\n" + "=" * 80)
        print("🏆 PIPELINE TERMINÉ AVEC SUCCÈS !")
        print("=" * 80)
        print(f"⏱️ Durée totale de traitement : {total_time / 60:.2f} minutes")
        print(f"🎬 Vidéo finale ({self.target_lang_info['name']}) : {final_video}")
        print("=" * 80 + "\n")
        return final_video


def parse_args():
    parser = argparse.ArgumentParser(
        description="Pipeline multilingue automatisé de traduction de film avec clonage vocal et préservation de la musique de fond."
    )
    parser.add_argument(
        "video",
        nargs="?",
        type=str,
        default=str(config.BASE_DIR / "video3.mp4"),
        help="Chemin du fichier vidéo à traduire (défaut: video3.mp4)"
    )
    parser.add_argument(
        "-s", "--source-lang",
        type=str,
        default=config.SOURCE_LANGUAGE,
        help="Langue source de la vidéo ('auto' pour détection automatique, ou 'en', 'fr', 'es', ...)"
    )
    parser.add_argument(
        "-t", "--target-lang",
        type=str,
        default=config.TARGET_LANGUAGE,
        help="Langue cible de traduction (ex: 'fr', 'mg'/'malagasy', 'en', 'es', 'de', 'it', 'pt', ...)"
    )
    parser.add_argument(
        "-o", "--output",
        type=str,
        default=None,
        help="Chemin de la vidéo finale de sortie (ex: output/film_MG.mp4)"
    )
    parser.add_argument(
        "-w", "--work-dir",
        type=str,
        default=None,
        help="Dossier de travail pour stocker les fichiers temporaires"
    )
    parser.add_argument(
        "--step",
        type=int,
        default=1,
        choices=[1, 2, 3, 4, 5],
        help="Étape de démarrage (1=tout, 2=diarisation, 3=traduction, 4=doublage, 5=fusion)"
    )
    parser.add_argument(
        "--speakers",
        type=int,
        default=None,
        help="Nombre connu d'acteurs (si None, détection automatique par clustering)"
    )
    parser.add_argument(
        "-m", "--transcription-method", "--transcription",
        dest="transcription_method",
        type=str,
        default=getattr(config, "TRANSCRIPTION_METHOD", "whisper"),
        choices=["whisper", "ocr", "audio", "classique", "sous-titres"],
        help="Méthode de transcription : 'whisper' (audio classique, défaut) ou 'ocr' (sous-titres intégrés vidéo)"
    )
    parser.add_argument(
        "--ocr",
        action="store_true",
        help="Raccourci pour activer la transcription par OCR des sous-titres intégrés (--transcription-method ocr)"
    )
    parser.add_argument(
        "--ocr-langs",
        type=str,
        default=None,
        help="Langues OCR séparées par des virgules (ex: 'en,fr' ou 'ch_sim,en'; défaut: auto selon la langue source)"
    )
    parser.add_argument(
        "--ocr-engine",
        type=str,
        default=getattr(config, "OCR_ENGINE", "auto"),
        choices=["auto", "easyocr", "tesseract"],
        help="Moteur OCR à utiliser lorsque la méthode OCR est choisie ('auto', 'easyocr', 'tesseract')"
    )
    parser.add_argument(
        "--whisper-model",
        type=str,
        default=config.WHISPER_MODEL,
        help="Modèle Faster-Whisper à utiliser (tiny, base, small, medium, large-v3)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default=config.DEVICE,
        help="Périphérique d'exécution ('cuda' ou 'cpu')"
    )
    parser.add_argument(
        "--tts",
        type=str,
        default=config.TTS_ENGINE,
        choices=["auto", "xtts", "mms", "gtts"],
        help="Moteur TTS : 'auto' (XTTS ou facebook/mms-tts-mlg pour Malgache), 'xtts', 'mms', 'gtts'"
    )
    parser.add_argument(
        "--translation-engine",
        type=str,
        default=getattr(config, "TRANSLATION_ENGINE", "auto"),
        choices=["auto", "nllb", "marian"],
        help="Moteur de traduction : 'auto', 'nllb' (200 langues dont Malgache), 'marian'"
    )
    parser.add_argument(
        "--manual",
        action="store_true",
        help="Activer le mode de traduction manuelle via fichier texte"
    )
    parser.add_argument(
        "--no-music",
        action="store_true",
        help="Désactiver la séparation et conservation de la musique de fond"
    )
    parser.add_argument(
        "--list-languages",
        action="store_true",
        help="Afficher la liste des langues cibles supportées et quitter"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.list_languages:
        print("🌍 Langues cibles supportées :")
        print(config.format_supported_languages_table())
        sys.exit(0)

    selected_method = "ocr" if args.ocr else args.transcription_method

    pipeline = FilmTranslationPipeline(
        video_path=args.video,
        output_video_path=args.output,
        work_dir=args.work_dir,
        num_speakers=args.speakers,
        whisper_model=args.whisper_model,
        device=args.device,
        tts_engine=args.tts,
        preserve_music=not args.no_music,
        source_lang=args.source_lang,
        target_lang=args.target_lang,
        translation_engine=args.translation_engine,
        manual_translation=True if args.manual else None,
        transcription_method=selected_method,
        ocr_languages=args.ocr_langs,
        ocr_engine=args.ocr_engine,
    )
    pipeline.run_all(start_step=args.step)

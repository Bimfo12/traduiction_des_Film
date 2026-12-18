#!/usr/bin/env python3
"""
Point d'entrée principal pour la traduction et le doublage multilingue de film entier.

Exemples d'utilisation :
    python main.py
    python main.py video3.mp4 --target-lang mg
    python main.py video3.mp4 --target-lang fr --output output/video3_FR.mp4
    python main.py --list-languages
    python main.py --help
"""

import sys
from pathlib import Path

import config
from pipeline import FilmTranslationPipeline, parse_args

DEFAULT_VIDEO_PATH = Path(__file__).resolve().parent / "video3.mp4"

INTERACTIVE_LANGUAGE_CHOICES = [
    ("1", "fr"),
    ("2", "mg"),
    ("3", "en"),
    ("4", "es"),
    ("5", "de"),
    ("6", "it"),
    ("7", "pt"),
    ("8", "ar"),
]


def _prompt_target_language() -> str:
    """Invite l'utilisateur à choisir la langue cible de traduction."""
    print("\n🌍 Choisissez la langue cible de traduction :")
    for num, code in INTERACTIVE_LANGUAGE_CHOICES:
        info = config.get_language_info(code)
        extra = " [TTS: facebook/mms-tts-mlg]" if code == "mg" else ""
        print(f"  [{num}] {info['flag']} {info['name']} ({code}){extra}")
    print("  [9] Autre langue (tapez le code ou le nom, ex: ru, ja, zh-cn, nl, sw, ...)")

    default_code = config.resolve_language_code(config.TARGET_LANGUAGE)
    choice = input(f"Votre choix (numéro, code ou nom, défaut: {default_code}) : ").strip()
    if not choice:
        return default_code

    choice_map = dict(INTERACTIVE_LANGUAGE_CHOICES)
    if choice in choice_map:
        return choice_map[choice]

    if choice == "9":
        print("\nLangues prédéfinies disponibles :")
        print(config.format_supported_languages_table())
        custom = input("Entrez le code ou le nom de la langue cible : ").strip()
        return config.resolve_language_code(custom or default_code)

    return config.resolve_language_code(choice, default=default_code)


def _prompt_source_language() -> str:
    """Invite l'utilisateur à indiquer la langue source (ou 'auto' par défaut)."""
    src = input("Langue source de la vidéo ('auto' pour détection auto, ou fr/en/es/..., défaut: auto) : ").strip()
    if not src or src.lower() == "auto":
        return "auto"
    return config.resolve_language_code(src, default="auto")


def _prompt_transcription_method() -> str:
    """Invite l'utilisateur à choisir entre la transcription audio classique et l'OCR vidéo."""
    default_method = config.resolve_transcription_method(getattr(config, "TRANSCRIPTION_METHOD", "whisper"))
    print("\n📝 Choisissez la méthode de transcription :")
    print("  [1] Transcription audio classique (Faster-Whisper)")
    print("  [2] OCR des sous-titres intégrés dans la vidéo")
    default_num = "2" if default_method == "ocr" else "1"
    choice = input(f"Votre choix (1/whisper ou 2/ocr, défaut: {default_num}) : ").strip()
    if not choice:
        return default_method
    try:
        return config.resolve_transcription_method(choice, default=default_method)
    except ValueError as exc:
        print(f"⚠️ {exc} Utilisation du mode par défaut ({default_method}).")
        return default_method


def main():
    # Si aucun argument n'est fourni, inviter l'utilisateur de manière interactive
    if len(sys.argv) == 1:
        print("=" * 70)
        print("🎬 SYSTÈME MULTILINGUE DE TRADUCTION ET DOUBLAGE VOCAL DE FILMS")
        print("=" * 70)
        video_input = input(
            f"Entrez le chemin du fichier vidéo à traduire (défaut: {DEFAULT_VIDEO_PATH.name}) : "
        ).strip()
        video_path = Path(video_input) if video_input else DEFAULT_VIDEO_PATH
        if not video_path.is_file():
            print(f"❌ Fichier vidéo introuvable : {video_path}")
            sys.exit(1)

        transcription_method = _prompt_transcription_method()
        source_lang = _prompt_source_language()
        target_lang = _prompt_target_language()
        target_info = config.get_language_info(target_lang)
        method_label = "OCR (sous-titres intégrés)" if transcription_method == "ocr" else "Transcription audio classique (Whisper)"
        print(f"\n✅ Méthode sélectionnée : {method_label}")
        print(f"✅ Langue cible sélectionnée : {target_info['flag']} {target_info['name']} ({target_lang})")

        pipeline = FilmTranslationPipeline(
            video_path=video_path,
            source_lang=source_lang,
            target_lang=target_lang,
            transcription_method=transcription_method,
        )

        start_step = 1
        cached_lang = pipeline.get_cached_target_language()
        cached_method = pipeline.get_cached_transcription_method()
        if (
            pipeline.dialogues_json.exists()
            and cached_lang == pipeline.target_lang
            and cached_method == pipeline.transcription_method
        ):
            print(f"\n✨ Des répliques déjà traduites en {target_info['name']} ({transcription_method.upper()}) existent pour ce film.")
            print("Options disponibles :")
            print("  [1] Doublage vocal (Étape 4) & fusion finale (Étape 5) [Par défaut]")
            print("  [2] Tout recalculer depuis l'Étape 1 (Extraction, Diarisation, Traduction)")
            choice = input("Votre choix (1 ou 2, défaut: 1) : ").strip()
            start_step = 1 if choice == "2" else 4
        elif pipeline.segments_json.exists():
            print("\n✨ L'extraction audio et la diarisation des acteurs existent déjà pour ce film.")
            print("Options disponibles :")
            print(f"  [1] Réutiliser la diarisation et transcrire/traduire en {target_info['name']} via {transcription_method.upper()} (Étape 3) [Par défaut]")
            print("  [2] Tout recalculer depuis l'Étape 1")
            choice = input("Votre choix (1 ou 2, défaut: 1) : ").strip()
            start_step = 1 if choice == "2" else 3

        pipeline.run_all(start_step=start_step)
    else:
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


if __name__ == "__main__":
    main()


#!/usr/bin/env python3
"""
Point d'entrée principal pour la traduction et le doublage de film entier.

Exemples d'utilisation :
    python main.py
    python main.py video3.mp4
    python main.py video3.mp4 --output output/video3_VF.mp4
    python main.py --help
"""

import sys
from pathlib import Path
from pipeline import FilmTranslationPipeline, parse_args

DEFAULT_VIDEO_PATH = Path(__file__).resolve().parent / "video3.mp4"


def main():
    # Si aucun argument n'est fourni, inviter l'utilisateur (avec video3.mp4 par défaut)
    if len(sys.argv) == 1:
        print("=" * 70)
        print("🎬 SYSTÈME DE TRADUCTION ET DOUBLAGE VOCAL DE FILMS (VF)")
        print("=" * 70)
        video_input = input(
            f"Entrez le chemin du fichier vidéo à traduire (défaut: {DEFAULT_VIDEO_PATH.name}) : "
        ).strip()
        video_path = Path(video_input) if video_input else DEFAULT_VIDEO_PATH
        if not video_path.is_file():
            print(f"❌ Fichier vidéo introuvable : {video_path}")
            sys.exit(1)
        pipeline = FilmTranslationPipeline(video_path=video_path)

        start_step = 1
        if pipeline.dialogues_json.exists():
            print("\n✨ Des répliques traduites et des segments d'acteurs existent déjà pour ce film.")
            print("Options disponibles :")
            print("  [1] Doublage avec clonage vocal de chaque acteur (Étape 4) & fusion finale (Étape 5) [Par défaut]")
            print("  [2] Tout recalculer depuis l'Étape 1 (Extraction, Diarisation, Traduction)")
            choice = input("Votre choix (1 ou 2, défaut: 1) : ").strip()
            if choice == "2":
                start_step = 1
            else:
                start_step = 4

        pipeline.run_all(start_step=start_step)
    else:
        args = parse_args()
        start_step = max(args.step, 4) if getattr(args, "continuer", False) else args.step
        pipeline = FilmTranslationPipeline(
            video_path=args.video,
            output_video_path=args.output,
            work_dir=args.work_dir,
            num_speakers=args.speakers,
            whisper_model=args.whisper_model,
            device=args.device,
            tts_engine=args.tts,
            preserve_music=not args.no_music
        )
        pipeline.run_all(start_step=start_step)


if __name__ == "__main__":
    main()


"""
Étape 5 : Fusion de la vidéo originale avec la nouvelle piste audio française.
Basé sur fusionner_audio_video/fusionner_audio_video.py
"""

import json
import os
import shutil
import sys
import subprocess
from pathlib import Path
from typing import List

# Permet l'import direct de config quel que soit le dossier d'exécution
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config


def _get_media_duration(path: Path, stream_selector: str) -> float:
    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-select_streams", stream_selector,
            "-show_entries", "stream=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    for value in result.stdout.splitlines():
        try:
            duration = float(value.strip())
        except ValueError:
            continue
        if duration > 0:
            return duration
    raise RuntimeError(f"Impossible de lire la durée de {path}.")


def fusionner_video_audio(
    video_path: str | Path,
    audio_path: str | Path,
    output_path: str | Path | None = None,
    bitrate: str = config.AUDIO_BITRATE
) -> Path:
    """
    Ajuste la vitesse vidéo à la durée de la VF et conserve toute la piste audio.

    Args:
        video_path: Chemin du fichier vidéo original.
        audio_path: Chemin de la nouvelle piste audio française.
        output_path: Chemin de la vidéo finale de sortie.
        bitrate: Débit binaire audio (ex: '192k').

    Returns:
        Path vers la vidéo finale générée.
    """
    video_path = Path(video_path).resolve()
    audio_path = Path(audio_path).resolve()

    if not video_path.is_file():
        raise FileNotFoundError(f"Vidéo introuvable : {video_path}")

    if not audio_path.is_file():
        raise FileNotFoundError(f"Piste audio introuvable : {audio_path}")

    if output_path is None:
        output_path = video_path.with_name(f"{video_path.stem}_VF{video_path.suffix}")
    else:
        output_path = Path(output_path).resolve()

    output_path.parent.mkdir(parents=True, exist_ok=True)

    video_duration = _get_media_duration(video_path, "v:0")
    audio_duration = _get_media_duration(audio_path, "a:0")
    video_tempo = audio_duration / video_duration
    print(f"Durée vidéo source : {video_duration:.3f}s")
    print(f"Durée audio VF     : {audio_duration:.3f}s")
    print(f"Facteur de vitesse : {video_tempo:.5f}x")

    command = [
        "ffmpeg",
        "-i", str(video_path),
        "-i", str(audio_path),
        "-map", "0:v:0",       # Flux vidéo du fichier source
        "-map", "1:a:0",       # Flux audio doublé
        "-vf", f"setpts=PTS*{video_tempo:.10f}",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "18",
        "-c:a", "aac",         # Encodage audio haute fidélité
        "-b:a", bitrate,
        "-t", f"{audio_duration:.6f}",
        "-y",
        str(output_path)
    ]

    print("=" * 60)
    print("🎞️ ÉTAPE 5 : FUSION VIDÉO + NOUVELLE PISTE AUDIO DOUBLÉE")
    print("=" * 60)
    print(f"Vidéo originale  : {video_path}")
    print(f"Bande-son FR     : {audio_path}")
    print(f"Vidéo finale VF  : {output_path}")
    print("⏳ Fusion en cours avec FFmpeg...")

    try:
        subprocess.run(
            command,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True
        )

        print()
        print(f"🎉 SUCCÈS ! Film entièrement traduit et doublé disponible ici :")
        print(f"👉 {output_path}")
        return output_path

    except subprocess.CalledProcessError as e:
        print("❌ Erreur FFmpeg lors de la fusion :")
        print(e.stderr)
        raise RuntimeError(f"Échec de la fusion FFmpeg : {e.stderr}") from e

    except FileNotFoundError as e:
        print("❌ FFmpeg introuvable dans le PATH.")
        raise FileNotFoundError("FFmpeg introuvable dans le PATH.") from e


def _concat_batch_ffmpeg(
    clip_paths: List[Path],
    output_path: Path,
    fps_str: str = "25/1",
    preset: str = "medium",
    crf: int = 18,
    bitrate: str = "192k",
) -> None:
    """Concatène un lot de clips MP4 via le filtre FFmpeg `concat` (synchronisation A/V exacte)."""
    cmd: List[str] = ["ffmpeg", "-y"]
    filter_inputs: List[str] = []
    for idx, clip in enumerate(clip_paths):
        cmd.extend(["-i", str(clip)])
        filter_inputs.append(f"[{idx}:v:0][{idx}:a:0]")

    filter_complex = "".join(filter_inputs) + f"concat=n={len(clip_paths)}:v=1:a=1[v][a]"
    cmd.extend([
        "-filter_complex", filter_complex,
        "-map", "[v]",
        "-map", "[a]",
        "-c:v", "libx264",
        "-preset", preset,
        "-crf", str(crf),
        "-pix_fmt", "yuv420p",
        "-r", fps_str,
        "-c:a", "aac",
        "-b:a", bitrate,
        "-ar", "44100",
        "-ac", "2",
        "-movflags", "+faststart",
        str(output_path),
    ])

    result = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Échec de la concaténation FFmpeg :\n{result.stderr}")


def concatener_segments_video(
    manifest_or_clips: str | Path | List[str | Path],
    output_path: str | Path,
    bitrate: str = config.AUDIO_BITRATE,
    batch_size: int = 30,
) -> Path:
    """
    Assemble dans l'ordre chronologique tous les petits clips vidéo générés à l'étape 4
    pour produire le film final doublé en français (avec parole XTTS à vitesse normale).
    """
    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fps_str = "25/1"
    orig_total = 0.0
    expected_total = 0.0

    if isinstance(manifest_or_clips, (str, Path)):
        manifest_path = Path(manifest_or_clips).resolve()
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Manifeste d'assemblage introuvable : {manifest_path}")
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        video_info = manifest.get("video_info") or {}
        fps_str = str(video_info.get("fps_str") or "25/1")
        entries = sorted(manifest.get("clips") or [], key=lambda c: int(c["order"]))
        clip_paths = [Path(c["clip_path"]).resolve() for c in entries]
        orig_total = sum(float(c.get("orig_duration", 0.0)) for c in entries)
        expected_total = sum(float(c.get("final_duration", 0.0)) for c in entries)
    else:
        clip_paths = [Path(p).resolve() for p in manifest_or_clips]

    if not clip_paths:
        raise RuntimeError("Aucun clip vidéo à assembler.")

    for clip in clip_paths:
        if not clip.is_file():
            raise FileNotFoundError(f"Clip manquant pour l'assemblage final : {clip}")

    print("=" * 60)
    print("🎞️ ÉTAPE 5 : ASSEMBLAGE ORDONNÉ DES PETITES VIDÉOS EN FILM FINAL")
    print("=" * 60)
    print(f"Nombre de clips à assembler : {len(clip_paths)}")
    if orig_total > 0 and expected_total > 0:
        print(f"Durée originale totale      : {orig_total:.2f}s")
        print(f"Durée finale attendue       : {expected_total:.2f}s ({expected_total - orig_total:+.2f}s)")
    print(f"Vidéo finale VF             : {output_path}")
    print("⏳ Assemblage en cours avec FFmpeg...")

    if len(clip_paths) == 1:
        shutil.copy2(clip_paths[0], output_path)
    elif len(clip_paths) <= batch_size:
        _concat_batch_ffmpeg(
            clip_paths=clip_paths,
            output_path=output_path,
            fps_str=fps_str,
            preset="medium",
            crf=int(getattr(config, "VIDEO_SEGMENT_CRF", 18)),
            bitrate=bitrate,
        )
    else:
        tmp_dir = output_path.parent / f"._{output_path.stem}_concat_tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        try:
            current_level = clip_paths
            level_idx = 0
            while len(current_level) > batch_size:
                level_idx += 1
                next_level: List[Path] = []
                for start_i in range(0, len(current_level), batch_size):
                    batch = current_level[start_i:start_i + batch_size]
                    if len(batch) == 1:
                        next_level.append(batch[0])
                        continue
                    batch_out = tmp_dir / f"batch_L{level_idx}_{start_i // batch_size:04d}.mp4"
                    _concat_batch_ffmpeg(
                        clip_paths=batch,
                        output_path=batch_out,
                        fps_str=fps_str,
                        preset=str(getattr(config, "VIDEO_SEGMENT_PRESET", "fast")),
                        crf=int(getattr(config, "VIDEO_SEGMENT_CRF", 18)),
                        bitrate=bitrate,
                    )
                    next_level.append(batch_out)
                current_level = next_level

            _concat_batch_ffmpeg(
                clip_paths=current_level,
                output_path=output_path,
                fps_str=fps_str,
                preset="medium",
                crf=int(getattr(config, "VIDEO_SEGMENT_CRF", 18)),
                bitrate=bitrate,
            )
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    final_duration = _get_media_duration(output_path, "v:0")
    print(f"\n🎉 SUCCÈS ! Film assemblé ({final_duration:.2f}s) disponible ici :")
    print(f"👉 {output_path}")
    return output_path


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python step5_merge_video.py <video.mp4> <audio.wav> [film_vf.mp4]")
        sys.exit(1)

    v_in = sys.argv[1]
    a_in = sys.argv[2]
    v_out = sys.argv[3] if len(sys.argv) >= 4 else None
    fusionner_video_audio(v_in, a_in, v_out)

"""
Gestion du fractionnement et de la synchronisation segment par segment :
- Fractionne la vidéo (image seule, sans audio) et la musique de fond (no_vocals.wav)
  au même découpage que les segments de parole issus de la diarisation.
- Conserve les intervalles hors-dialogue (intro, silences, musique seule, fin) en clips.
- Lors de l'assemblage de chaque réplique :
  * La voix XTTS garde toujours sa vitesse normale (1.0x, sans accélération ni ralentissement).
  * Si la voix XTTS est plus longue que le segment original, on étire sa vidéo (image)
    et sa musique de fond pour correspondre exactement à la durée de la voix traduite.
  * Si la voix XTTS est plus courte ou égale, on garde la durée normale du segment.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


def _run_ffmpeg(command: List[str], context: str) -> None:
    """Exécute une commande FFmpeg en remontant une erreur explicite en cas d'échec."""
    result = subprocess.run(
        command,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"Erreur FFmpeg ({context}) :\n{result.stderr}")


def _parse_fps(fps_str: str) -> float:
    """Convertit une fraction FFmpeg (ex: '25/1', '30000/1001') en float."""
    if not fps_str:
        return 25.0
    if "/" in fps_str:
        num_s, den_s = fps_str.split("/", 1)
        try:
            num, den = float(num_s), float(den_s)
            if num > 0 and den > 0:
                return num / den
        except ValueError:
            return 25.0
    try:
        val = float(fps_str)
        return val if val > 0 else 25.0
    except ValueError:
        return 25.0


def probe_video_info(video_path: str | Path) -> Dict:
    """Lit les métadonnées vidéo principales (durée, fps, dimensions) via ffprobe."""
    video_path = Path(video_path).resolve()
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate,avg_frame_rate,duration:format=duration",
            "-of", "json",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(probe.stdout)
    streams = data.get("streams") or []
    fmt = data.get("format") or {}
    if not streams:
        raise RuntimeError(f"Aucun flux vidéo trouvé dans {video_path}")

    st = streams[0]
    fps_str = st.get("avg_frame_rate") or st.get("r_frame_rate") or "25/1"
    if fps_str == "0/0":
        fps_str = st.get("r_frame_rate") or "25/1"
    if fps_str == "0/0":
        fps_str = "25/1"

    fps_float = _parse_fps(fps_str)
    duration = float(fmt.get("duration") or st.get("duration") or 0.0)
    if duration <= 0:
        raise RuntimeError(f"Durée vidéo invalide pour {video_path}")

    return {
        "width": int(st.get("width") or 1280),
        "height": int(st.get("height") or 720),
        "fps_str": fps_str,
        "fps": fps_float,
        "duration": duration,
    }


def get_media_duration(media_path: str | Path) -> float:
    """Retourne la durée d'un fichier média via ffprobe."""
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(media_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    try:
        return float(probe.stdout.strip())
    except (ValueError, TypeError):
        return 0.0


def build_atempo_filter(speed: float) -> str:
    """
    Construit une chaîne de filtres FFmpeg `atempo` valide pour tout facteur positif
    (FFmpeg impose 0.5 <= atempo <= 100.0 par maillon, et on évite les extrêmes).
    """
    if speed <= 0:
        raise ValueError(f"Facteur atempo invalide : {speed}")
    if abs(speed - 1.0) < 1e-4:
        return "anull"

    filters: List[str] = []
    remaining = float(speed)
    while remaining < 0.5:
        filters.append("atempo=0.5")
        remaining /= 0.5
    while remaining > 2.0:
        filters.append("atempo=2.0")
        remaining /= 2.0
    filters.append(f"atempo={remaining:.6f}")
    return ",".join(filters)


def build_timeline_entries(
    segments_data: List[Dict],
    video_duration: float,
    min_gap: float = 0.04,
) -> List[Dict]:
    """
    Partitionne chronologiquement toute la durée du film [0, video_duration]
    en intervalles hors-dialogue (`gap`) et segments de réplique (`dialogue`).
    """
    ordered = sorted(segments_data, key=lambda s: (float(s["start"]), int(s["index"])))
    entries: List[Dict] = []
    cursor = 0.0
    order = 0

    for seg in ordered:
        seg_start = max(cursor, float(seg["start"]))
        seg_end = min(video_duration, float(seg["end"]))
        if seg_end - seg_start <= 0.01:
            continue

        if seg_start - cursor >= min_gap:
            order += 1
            entries.append({
                "order": order,
                "kind": "gap",
                "start": round(cursor, 6),
                "end": round(seg_start, 6),
                "duration": round(seg_start - cursor, 6),
            })

        order += 1
        entries.append({
            "order": order,
            "kind": "dialogue",
            "index": int(seg["index"]),
            "speaker": seg["speaker"],
            "start": round(seg_start, 6),
            "end": round(seg_end, 6),
            "duration": round(seg_end - seg_start, 6),
            "audio_path": seg.get("audio_path"),
        })
        cursor = seg_end

    if video_duration - cursor >= min_gap:
        order += 1
        entries.append({
            "order": order,
            "kind": "gap",
            "start": round(cursor, 6),
            "end": round(video_duration, 6),
            "duration": round(video_duration - cursor, 6),
        })

    return entries


def _extract_audio_slice_wav(
    source_wav: Optional[Path],
    start_sec: float,
    duration_sec: float,
    output_wav: Path,
    sample_rate: int = 44100,
    channels: int = 2,
) -> None:
    """Extrait une tranche audio exacte (ou du silence si source absente) en WAV PCM 16-bit."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    target_frames = max(1, int(round(duration_sec * sample_rate)))

    if source_wav is not None and source_wav.is_file():
        info = sf.info(str(source_wav))
        src_sr = int(info.samplerate)
        start_frame = max(0, int(round(start_sec * src_sr)))
        frames_to_read = max(1, int(round(duration_sec * src_sr)))

        if start_frame < info.frames:
            available = min(frames_to_read, info.frames - start_frame)
            data, _ = sf.read(
                str(source_wav),
                start=start_frame,
                frames=available,
                dtype="float32",
                always_2d=True,
            )
        else:
            data = np.zeros((0, info.channels), dtype="float32")

        # Si le taux d'échantillonnage diffère, rééchantillonnage propre via FFmpeg
        if src_sr != sample_rate or data.shape[1] != channels:
            tmp_raw = output_wav.with_name(output_wav.stem + "_raw.wav")
            if data.shape[0] == 0:
                data = np.zeros((1, max(1, info.channels)), dtype="float32")
            sf.write(str(tmp_raw), np.clip(data, -1.0, 1.0), src_sr, subtype="PCM_16")
            try:
                _run_ffmpeg(
                    [
                        "ffmpeg", "-y", "-i", str(tmp_raw),
                        "-af", f"aresample={sample_rate},apad,atrim=duration={duration_sec:.6f}",
                        "-ar", str(sample_rate), "-ac", str(channels),
                        "-c:a", "pcm_s16le",
                        str(output_wav),
                    ],
                    f"slice audio {output_wav.name}",
                )
            finally:
                tmp_raw.unlink(missing_ok=True)
            return

        if data.shape[0] < target_frames:
            pad = np.zeros((target_frames - data.shape[0], channels), dtype="float32")
            data = np.vstack([data, pad]) if data.shape[0] > 0 else pad
        elif data.shape[0] > target_frames:
            data = data[:target_frames]

        sf.write(str(output_wav), np.clip(data, -1.0, 1.0), sample_rate, subtype="PCM_16")
        return

    silent = np.zeros((target_frames, channels), dtype="float32")
    sf.write(str(output_wav), silent, sample_rate, subtype="PCM_16")


def _extract_video_only_clip(
    video_path: Path,
    start_sec: float,
    duration_sec: float,
    output_path: Path,
    fps_str: str,
    preset: str = "fast",
    crf: int = 18,
) -> None:
    """Extrait un segment vidéo image seule (sans audio) normalisé et fidèle à la durée."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _run_ffmpeg(
        [
            "ffmpeg", "-y",
            "-ss", f"{start_sec:.6f}",
            "-t", f"{duration_sec:.6f}",
            "-i", str(video_path),
            "-map", "0:v:0",
            "-an",
            "-vf", f"tpad=stop_mode=clone:stop_duration=0.25,trim=duration={duration_sec:.6f},setpts=PTS-STARTPTS",
            "-c:v", "libx264",
            "-preset", preset,
            "-crf", str(crf),
            "-pix_fmt", "yuv420p",
            "-r", fps_str,
            str(output_path),
        ],
        f"extraction vidéo {output_path.name}",
    )


def _build_gap_clip(
    video_path: Path,
    instrumental_audio_path: Optional[Path],
    start_sec: float,
    duration_sec: float,
    output_clip_path: Path,
    fps_str: str,
    preset: str = "fast",
    crf: int = 18,
    music_volume: float = 0.70,
    bitrate: str = "192k",
) -> None:
    """Construit un clip MP4 complet (image + musique originale) pour un intervalle hors-dialogue."""
    output_clip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_music = output_clip_path.with_name(output_clip_path.stem + "_music.wav")
    try:
        _extract_audio_slice_wav(instrumental_audio_path, start_sec, duration_sec, tmp_music)
        _run_ffmpeg(
            [
                "ffmpeg", "-y",
                "-ss", f"{start_sec:.6f}",
                "-t", f"{duration_sec:.6f}",
                "-i", str(video_path),
                "-i", str(tmp_music),
                "-filter_complex",
                (
                    f"[0:v:0]tpad=stop_mode=clone:stop_duration=0.25,"
                    f"trim=duration={duration_sec:.6f},setpts=PTS-STARTPTS[v];"
                    f"[1:a]volume={music_volume:.3f},aformat=sample_rates=44100:channel_layouts=stereo,apad,"
                    f"atrim=duration={duration_sec:.6f},asetpts=PTS-STARTPTS[a]"
                ),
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
                str(output_clip_path),
            ],
            f"clip hors-dialogue {output_clip_path.name}",
        )
    finally:
        tmp_music.unlink(missing_ok=True)


def _is_valid_media(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 256


def fractionner_video_et_musique(
    video_path: str | Path,
    segments_data: List[Dict],
    output_dir: str | Path,
    instrumental_audio_path: str | Path | None = None,
    force: bool = False,
) -> Dict:
    """
    Fractionne la vidéo (image seule) et la musique de fond au même découpage que
    les segments de parole, et prépare les clips hors-dialogue + `timeline_manifest.json`.
    """
    video_path = Path(video_path).resolve()
    output_dir = Path(output_dir).resolve()
    instr_path = Path(instrumental_audio_path).resolve() if instrumental_audio_path else None
    if instr_path is not None and not instr_path.is_file():
        instr_path = None

    video_seg_dir = output_dir / "video_segments"
    music_seg_dir = output_dir / "music_segments"
    gap_seg_dir = output_dir / "gap_segments"
    video_seg_dir.mkdir(parents=True, exist_ok=True)
    music_seg_dir.mkdir(parents=True, exist_ok=True)
    gap_seg_dir.mkdir(parents=True, exist_ok=True)

    if force:
        for old_f in video_seg_dir.glob("video_*.mp4"):
            old_f.unlink(missing_ok=True)
        for old_f in music_seg_dir.glob("music_*.wav"):
            old_f.unlink(missing_ok=True)
        for old_f in gap_seg_dir.glob("gap_*.mp4"):
            old_f.unlink(missing_ok=True)

    video_info = probe_video_info(video_path)
    preset = str(getattr(config, "VIDEO_SEGMENT_PRESET", "fast"))
    crf = int(getattr(config, "VIDEO_SEGMENT_CRF", 18))
    bitrate = str(getattr(config, "AUDIO_BITRATE", "192k"))
    min_gap = max(
        float(getattr(config, "MIN_GAP_SEGMENT_SECONDS", 0.04)),
        1.0 / max(video_info["fps"], 1.0),
    )

    entries = build_timeline_entries(segments_data, video_info["duration"], min_gap=min_gap)

    print("\n" + "=" * 60)
    print("🎞️ FRACTIONNEMENT VIDÉO (IMAGE SEULE) & MUSIQUE PAR SEGMENT")
    print("=" * 60)
    print(f"Vidéo source   : {video_path} ({video_info['duration']:.2f}s @ {video_info['fps']:.2f} fps)")
    print(f"Musique source : {instr_path if instr_path else 'Aucune (piste musicale silencieuse)'}")
    print(f"Répliques      : {len(segments_data)}")

    seg_paths_by_index: Dict[int, Tuple[str, str]] = {}
    dialogue_entries = [e for e in entries if e["kind"] == "dialogue"]
    gap_entries = [e for e in entries if e["kind"] == "gap"]
    print(f"Intervalles hors-dialogue : {len(gap_entries)}")

    for pos, entry in enumerate(entries, start=1):
        start_sec = float(entry["start"])
        duration_sec = float(entry["duration"])

        if entry["kind"] == "dialogue":
            idx = int(entry["index"])
            speaker = entry["speaker"]
            v_clip = video_seg_dir / f"video_{idx:05d}_{speaker}.mp4"
            m_clip = music_seg_dir / f"music_{idx:05d}_{speaker}.wav"

            if force or not _is_valid_media(v_clip):
                _extract_video_only_clip(
                    video_path=video_path,
                    start_sec=start_sec,
                    duration_sec=duration_sec,
                    output_path=v_clip,
                    fps_str=video_info["fps_str"],
                    preset=preset,
                    crf=crf,
                )

            if force or not _is_valid_media(m_clip):
                _extract_audio_slice_wav(
                    source_wav=instr_path,
                    start_sec=start_sec,
                    duration_sec=duration_sec,
                    output_wav=m_clip,
                )

            entry["video_segment_path"] = str(v_clip)
            entry["music_segment_path"] = str(m_clip)
            seg_paths_by_index[idx] = (str(v_clip), str(m_clip))
        else:
            order = int(entry["order"])
            g_clip = gap_seg_dir / f"gap_{order:05d}.mp4"
            if force or not _is_valid_media(g_clip):
                _build_gap_clip(
                    video_path=video_path,
                    instrumental_audio_path=instr_path,
                    start_sec=start_sec,
                    duration_sec=duration_sec,
                    output_clip_path=g_clip,
                    fps_str=video_info["fps_str"],
                    preset=preset,
                    crf=crf,
                    bitrate=bitrate,
                )
            entry["clip_path"] = str(g_clip)

        if pos % 20 == 0 or pos == len(entries):
            print(f"\rDécoupage timeline : {pos}/{len(entries)}", end="", flush=True)

    print()

    # Met à jour segments_data et segments_info.json avec les chemins vidéo/musique
    for seg in segments_data:
        idx = int(seg["index"])
        if idx in seg_paths_by_index:
            v_path, m_path = seg_paths_by_index[idx]
            seg["video_segment_path"] = v_path
            seg["music_segment_path"] = m_path

    segments_info_file = output_dir / "segments_info.json"
    if segments_info_file.is_file():
        with open(segments_info_file, "w", encoding="utf-8") as f:
            json.dump(segments_data, f, ensure_ascii=False, indent=2)

    manifest = {
        "video_path": str(video_path),
        "instrumental_audio_path": str(instr_path) if instr_path else None,
        "video_info": video_info,
        "dialogue_count": len(dialogue_entries),
        "gap_count": len(gap_entries),
        "entries": entries,
    }
    manifest_path = output_dir / "timeline_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"✅ Fractionnement terminé : {len(dialogue_entries)} vidéos + {len(dialogue_entries)} musiques + {len(gap_entries)} intervalles.")
    print(f"📄 Manifeste timeline : {manifest_path}")
    return manifest


def assembler_segment_video_musique_voix(
    video_segment_path: str | Path,
    music_segment_path: str | Path,
    voice_wav_path: str | Path | None,
    orig_duration: float,
    output_clip_path: str | Path,
    fps_str: str = "25/1",
    music_volume: float = 0.70,
    voice_volume: float = 1.00,
    use_ducking: bool = True,
    preset: str = "fast",
    crf: int = 18,
    bitrate: str = "192k",
) -> Tuple[Path, float, float]:
    """
    Assemble un segment vidéo (image) + sa musique + sa voix traduite XTTS :
    - La voix traduite n'est JAMAIS accélérée ni ralentie (vitesse 1.0x).
    - Si `voice_duration > orig_duration`, étire la vidéo (image) et la musique à `voice_duration`.
    - Si `voice_duration <= orig_duration` (ou si aucune voix), garde la durée normale `orig_duration`.

    Retourne : (output_clip_path, orig_duration, final_duration)
    """
    video_segment_path = Path(video_segment_path).resolve()
    music_segment_path = Path(music_segment_path).resolve()
    output_clip_path = Path(output_clip_path).resolve()
    output_clip_path.parent.mkdir(parents=True, exist_ok=True)

    orig_duration = max(0.04, float(orig_duration))

    voice_path = Path(voice_wav_path).resolve() if voice_wav_path else None
    has_voice = voice_path is not None and voice_path.is_file() and voice_path.stat().st_size > 100

    if not has_voice:
        _run_ffmpeg(
            [
                "ffmpeg", "-y",
                "-i", str(video_segment_path),
                "-i", str(music_segment_path),
                "-filter_complex",
                (
                    f"[0:v:0]tpad=stop_mode=clone:stop_duration=0.25,"
                    f"trim=duration={orig_duration:.6f},setpts=PTS-STARTPTS[v];"
                    f"[1:a]volume={music_volume:.3f},aformat=sample_rates=44100:channel_layouts=stereo,apad,"
                    f"atrim=duration={orig_duration:.6f},asetpts=PTS-STARTPTS[a]"
                ),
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
                str(output_clip_path),
            ],
            f"assemblage sans voix {output_clip_path.name}",
        )
        return output_clip_path, orig_duration, orig_duration

    voice_duration = get_media_duration(voice_path)
    if voice_duration <= 0:
        raise RuntimeError(f"Durée audio invalide pour la voix traduite : {voice_path}")

    # Si la traduction est plus longue, on étire l'image et la musique.
    # Sinon (plus courte ou égale), on garde la durée normale du segment.
    if voice_duration > orig_duration + 0.02:
        clip_duration = voice_duration
        video_stretch = clip_duration / orig_duration
        music_tempo = orig_duration / clip_duration
        video_filter = (
            f"[0:v:0]setpts=PTS*{video_stretch:.10f},"
            f"tpad=stop_mode=clone:stop_duration=0.25,"
            f"trim=duration={clip_duration:.6f},setpts=PTS-STARTPTS[v];"
        )
        music_tempo_filter = build_atempo_filter(music_tempo)
        music_base = (
            f"[1:a]{music_tempo_filter},volume={music_volume:.3f},"
            f"aformat=sample_rates=44100:channel_layouts=stereo,apad,atrim=duration={clip_duration:.6f},asetpts=PTS-STARTPTS"
        )
    else:
        clip_duration = orig_duration
        video_filter = (
            f"[0:v:0]tpad=stop_mode=clone:stop_duration=0.25,"
            f"trim=duration={clip_duration:.6f},setpts=PTS-STARTPTS[v];"
        )
        music_base = (
            f"[1:a]volume={music_volume:.3f},"
            f"aformat=sample_rates=44100:channel_layouts=stereo,apad,atrim=duration={clip_duration:.6f},asetpts=PTS-STARTPTS"
        )

    if use_ducking:
        audio_filter = (
            f"{music_base}[music_raw];"
            f"[2:a]volume={voice_volume:.3f},aformat=sample_rates=44100:channel_layouts=stereo,apad,"
            f"atrim=duration={clip_duration:.6f},asetpts=PTS-STARTPTS,"
            f"asplit=2[voice_mix][voice_sc];"
            f"[music_raw][voice_sc]sidechaincompress=threshold=0.03:ratio=6:attack=20:release=250[music_ducked];"
            f"[music_ducked][voice_mix]amix=inputs=2:duration=longest:dropout_transition=0:normalize=0,"
            f"alimiter=limit=0.90:level=disabled,atrim=duration={clip_duration:.6f},asetpts=PTS-STARTPTS[a]"
        )
    else:
        audio_filter = (
            f"{music_base}[music];"
            f"[2:a]volume={voice_volume:.3f},aformat=sample_rates=44100:channel_layouts=stereo,apad,"
            f"atrim=duration={clip_duration:.6f},asetpts=PTS-STARTPTS[voice];"
            f"[music][voice]amix=inputs=2:duration=longest:dropout_transition=0:normalize=0,"
            f"alimiter=limit=0.90:level=disabled,atrim=duration={clip_duration:.6f},asetpts=PTS-STARTPTS[a]"
        )

    _run_ffmpeg(
        [
            "ffmpeg", "-y",
            "-i", str(video_segment_path),
            "-i", str(music_segment_path),
            "-i", str(voice_path),
            "-filter_complex", video_filter + audio_filter,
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
            str(output_clip_path),
        ],
        f"assemblage segment {output_clip_path.name}",
    )
    return output_clip_path, orig_duration, clip_duration

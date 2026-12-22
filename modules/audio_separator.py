"""
Séparation de la voix et de la musique de fond avec Demucs,
et mixage final de la musique de fond avec la nouvelle voix française.
Basé exactement sur la logique de main_via_gpt.py.
"""

import os
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Tuple

import numpy as np
import soundfile as sf

# Permet l'import direct de config quel que soit le dossier d'exécution
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

# Demucs charge tout le fichier en RAM puis garde plusieurs copies (shifts, modèles du bag
# htdemucs_ft, stems). Sur un film entier, Colab (~12 Go de RAM) tue le processus (SIGKILL).
# On traite donc des tranches successives, chacune dans un sous-processus qui libère sa
# mémoire, avec les mêmes paramètres de qualité (shifts/overlap) que sur le fichier complet.
DEMUCS_CHUNK_SECONDS_STEPS = (600.0, 300.0, 120.0)
DEMUCS_CHUNK_OVERLAP_SECONDS = 5.0
DEMUCS_STEMS = ("vocals", "no_vocals")


class _DemucsKilledError(RuntimeError):
    """Demucs a été tué par l'OS (SIGKILL), typiquement par manque de RAM."""


def get_audio_duration(audio_file: str | Path) -> float:
    """Retourne la durée d'un fichier audio en secondes."""
    probe = subprocess.run(
        [
            "ffprobe",
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(audio_file),
        ],
        capture_output=True,
        text=True,
        check=True
    )
    try:
        return float(probe.stdout.strip())
    except (ValueError, TypeError):
        return 0.0


def _planifier_tranches(total_frames: int, chunk_frames: int, overlap_frames: int) -> List[Tuple[int, int]]:
    """Retourne les (début, fin) des tranches ; chaque tranche déborde de `overlap_frames` sur la suivante."""
    starts = list(range(0, total_frames, chunk_frames))
    # Une dernière tranche trop courte ne pourrait pas porter deux raccords : on la fusionne.
    if len(starts) > 1 and total_frames - starts[-1] < 3 * overlap_frames:
        starts.pop()
    ranges = []
    for i, start in enumerate(starts):
        end = starts[i + 1] + overlap_frames if i + 1 < len(starts) else total_frames
        ranges.append((start, end))
    return ranges


def _lancer_demucs(
    python_cmd: str, audio_file: Path, out_dir: Path, model_name: str, device: str
) -> Path:
    """Exécute Demucs sur un fichier et retourne le dossier contenant les stems."""
    # --clip-mode none + --float32 : pas de renormalisation propre à chaque tranche, sinon le
    # gain varierait d'une tranche à l'autre. La renormalisation anti-clipping est appliquée
    # une seule fois sur la piste complète (voir _finaliser_piste).
    cmd = [
        python_cmd, "-m", "demucs.separate",
        "--two-stems=vocals",
        "-n", model_name,
        "-d", device,
        "--shifts", "2",
        "--overlap", "0.25",
        "--clip-mode", "none",
        "--float32",
        "-o", str(out_dir),
        str(audio_file),
    ]
    result = subprocess.run(cmd)
    if result.returncode == -signal.SIGKILL:
        raise _DemucsKilledError("Demucs a été tué par le système (SIGKILL, manque de RAM).")
    if result.returncode != 0:
        raise subprocess.CalledProcessError(result.returncode, cmd)
    stems_dir = out_dir / model_name / audio_file.stem
    for stem in DEMUCS_STEMS:
        if not (stems_dir / f"{stem}.wav").exists():
            raise FileNotFoundError(f"Demucs n'a pas produit {stem}.wav dans {stems_dir}")
    return stems_dir


def _raccorder_tranches(chunk_files: List[Path], overlap_seconds: float, dest_float: Path) -> float:
    """
    Concatène les tranches d'un stem avec un fondu enchaîné sur la zone de recouvrement
    (les bords d'une tranche sont moins fiables : Demucs n'y a pas de contexte).
    Retourne le pic absolu de la piste assemblée.
    """
    info = sf.info(str(chunk_files[0]))
    overlap = int(round(overlap_seconds * info.samplerate))
    fade = np.linspace(0.0, 1.0, overlap, dtype=np.float32)[:, None]
    peak = 0.0
    carry = None
    last = len(chunk_files) - 1

    with sf.SoundFile(str(dest_float), "w", samplerate=info.samplerate,
                      channels=info.channels, subtype="FLOAT") as out:
        def write(block: np.ndarray) -> None:
            nonlocal peak
            if block.size:
                peak = max(peak, float(np.abs(block).max()))
                out.write(block)

        for i, chunk_file in enumerate(chunk_files):
            data, _ = sf.read(str(chunk_file), dtype="float32", always_2d=True)
            begin = 0
            if carry is not None:
                write(carry * (1.0 - fade) + data[:overlap] * fade)
                begin = overlap
            if i < last:
                write(data[begin:-overlap])
                carry = data[-overlap:].copy()
            else:
                write(data[begin:])
    return peak


def _finaliser_piste(src_float: Path, dest: Path, peak: float) -> None:
    """Écrit la piste en PCM 16 bits, avec la même règle anti-clipping que Demucs ('rescale')."""
    scale = 1.0 / max(1.01 * peak, 1.0)
    with sf.SoundFile(str(src_float)) as src, sf.SoundFile(
        str(dest), "w", samplerate=src.samplerate, channels=src.channels, subtype="PCM_16"
    ) as dst:
        for block in src.blocks(blocksize=src.samplerate * 30, dtype="float32", always_2d=True):
            dst.write(block * scale)


def _separer_par_tranches(
    audio_path: Path,
    target_vocals: Path,
    target_instrumental: Path,
    model_name: str,
    device: str,
    python_cmd: str,
    chunk_seconds: float,
) -> None:
    info = sf.info(str(audio_path))
    ranges = _planifier_tranches(
        info.frames,
        int(chunk_seconds * info.samplerate),
        int(DEMUCS_CHUNK_OVERLAP_SECONDS * info.samplerate),
    )
    print(f"✂️ Tranches de {chunk_seconds:.0f}s : {len(ranges)} tranche(s) à séparer")

    with tempfile.TemporaryDirectory(dir=str(target_vocals.parent), prefix=".demucs_tmp_") as tmp_name:
        tmp = Path(tmp_name)
        stem_chunks = {stem: [] for stem in DEMUCS_STEMS}

        for idx, (start, end) in enumerate(ranges, start=1):
            print(f"🎵 Tranche {idx}/{len(ranges)}...")
            if len(ranges) == 1:
                chunk_file = audio_path
            else:
                chunk_file = tmp / f"chunk_{idx:04d}.wav"
                data, _ = sf.read(str(audio_path), start=start, stop=end, dtype="float32", always_2d=True)
                sf.write(str(chunk_file), data, info.samplerate, subtype="FLOAT")
                del data
            stems_dir = _lancer_demucs(python_cmd, chunk_file, tmp / "out", model_name, device)
            for stem in DEMUCS_STEMS:
                stem_chunks[stem].append(stems_dir / f"{stem}.wav")
            if chunk_file != audio_path:
                chunk_file.unlink()

        for stem, target in (("vocals", target_vocals), ("no_vocals", target_instrumental)):
            assembled = tmp / f"{stem}_full.wav"
            peak = _raccorder_tranches(stem_chunks[stem], DEMUCS_CHUNK_OVERLAP_SECONDS, assembled)
            _finaliser_piste(assembled, target, peak)
            assembled.unlink()


def separer_voix_musique(
    audio_path: str | Path,
    output_dir: str | Path,
    model_name: str | None = None,
    device: str = config.DEVICE
) -> Tuple[Path, Path]:
    """
    Sépare l'audio en deux pistes :
    - vocals.wav : la voix parlée originale (sans musique)
    - no_vocals.wav : la musique de fond et effets sonores (sans voix)

    Args:
        audio_path: Fichier audio original complet du film.
        output_dir: Dossier où stocker les pistes séparées.

    Returns:
        Tuple (vocals_path, instrumental_path)
    """
    if model_name is None:
        model_name = getattr(config, "DEMUCS_MODEL", "htdemucs_ft")

    audio_path = Path(audio_path).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not audio_path.exists():
        raise FileNotFoundError(f"Fichier audio introuvable : {audio_path}")

    # Vérification des fichiers déjà extraits avec le bon modèle
    target_vocals = output_dir / "vocals.wav"
    target_instrumental = output_dir / "no_vocals.wav"
    marker = output_dir / f".demucs_{model_name}.done"

    if target_vocals.exists() and target_instrumental.exists() and marker.exists():
        print("✓ Pistes voix et musique de fond déjà séparées avec le bon modèle :")
        print(f"  • Voix     : {target_vocals}")
        print(f"  • Musique  : {target_instrumental}")
        return target_vocals, target_instrumental

    print("\n" + "=" * 60)
    print("🎵 SÉPARATION VOIX / MUSIQUE DE FOND (DEMUCS)")
    print("=" * 60)
    print(f"Fichier audio : {audio_path}")
    print(f"Modèle Demucs : {model_name}")
    print(f"Périphérique  : {device}")
    print("⏳ Séparation en cours avec Demucs...")

    # Utilise le python de l'environnement virtuel pour lancer demucs
    venv_python = config.BASE_DIR / "venv" / "bin" / "python"
    python_cmd = str(venv_python) if venv_python.exists() else sys.executable

    last_error: Exception | None = None
    for chunk_seconds in DEMUCS_CHUNK_SECONDS_STEPS:
        try:
            _separer_par_tranches(
                audio_path, target_vocals, target_instrumental,
                model_name, device, python_cmd, chunk_seconds,
            )
            last_error = None
            break
        except _DemucsKilledError as e:
            # SIGKILL = manque de RAM : on réessaie avec des tranches plus courtes.
            last_error = e
            print(f"⚠️ {e} Nouvelle tentative avec des tranches plus courtes...")
    if last_error is not None:
        raise RuntimeError(
            "Demucs est tué par manque de mémoire même avec des tranches de "
            f"{DEMUCS_CHUNK_SECONDS_STEPS[-1]:.0f}s. Redémarrez le runtime Colab pour libérer la RAM "
            "(les autres modèles chargés l'occupent), puis relancez."
        ) from last_error

    # Écrire le marqueur pour indiquer le modèle utilisé
    marker.write_text(model_name, encoding="utf-8")

    print(f"\n✅ Séparation terminée avec succès !")
    print(f"  • Voix originale   : {target_vocals}")
    print(f"  • Musique de fond  : {target_instrumental}")
    return target_vocals, target_instrumental


def mixer_musique_et_voix(
    instrumental_file: str | Path,
    voice_file: str | Path,
    output_file: str | Path,
    original_audio_file: str | Path | None = None,
    music_volume: float = 0.70,
    voice_volume: float = 1.00,
) -> Path:
    """
    Mélange la piste sans voix de Demucs avec la nouvelle voix française.

    La durée finale doit idéalement être celle de l'audio original du film.
    """

    instrumental_file = Path(instrumental_file).resolve()
    voice_file = Path(voice_file).resolve()
    output_file = Path(output_file).resolve()

    output_file.parent.mkdir(parents=True, exist_ok=True)

    if not instrumental_file.is_file():
        raise FileNotFoundError(
            f"Piste instrumentale introuvable : {instrumental_file}"
        )

    if not voice_file.is_file():
        raise FileNotFoundError(
            f"Piste vocale introuvable : {voice_file}"
        )

    # ---------------------------------------------------------
    # Durée de référence
    # ---------------------------------------------------------
    if original_audio_file is not None:
        original_audio_file = Path(original_audio_file).resolve()

        if not original_audio_file.is_file():
            raise FileNotFoundError(
                f"Audio original introuvable : {original_audio_file}"
            )

        original_duration = get_audio_duration(original_audio_file)

    else:
        # Fallback : prendre la plus longue des deux pistes
        instrumental_duration = get_audio_duration(
            instrumental_file
        )

        voice_duration = get_audio_duration(
            voice_file
        )

        original_duration = 0.0
        duration = max(
            instrumental_duration,
            voice_duration
        )

    duration = max(
        original_duration,
        get_audio_duration(instrumental_file),
        get_audio_duration(voice_file),
    )

    if duration <= 0:
        raise RuntimeError(
            "Impossible de déterminer la durée finale."
        )

    print("\n" + "=" * 60)
    print("🎚️ MIXAGE FINAL : MUSIQUE + VOIX VF")
    print("=" * 60)

    print(f"Musique / ambiance : {instrumental_file}")
    print(f"Voix française     : {voice_file}")
    print(f"Audio original     : {original_audio_file}")
    print(f"Durée finale       : {duration:.2f}s")
    print(f"Volume musique     : {music_volume:.2f}")
    print(f"Volume voix        : {voice_volume:.2f}")

    # ---------------------------------------------------------
    # Construction du filtre avec ducking optionnel
    # ---------------------------------------------------------
    use_ducking = bool(getattr(config, "USE_DUCKING", True))

    if use_ducking:
        filter_complex = (
            f"[0:a]"
            f"volume={music_volume:.3f},"
            f"aresample=44100,"
            f"asetpts=PTS-STARTPTS"
            f"[music_raw];"

            f"[1:a]"
            f"volume={voice_volume:.3f},"
            f"aresample=44100,"
            f"asetpts=PTS-STARTPTS,"
            f"asplit=2[voice_mix][voice_sc];"

            f"[music_raw][voice_sc]"
            f"sidechaincompress=threshold=0.03:ratio=6:attack=20:release=250"
            f"[music_ducked];"

            f"[music_ducked][voice_mix]"
            f"amix=inputs=2:duration=longest:dropout_transition=0:normalize=0,"
            f"alimiter=limit=0.90:level=disabled,"
            f"atrim=duration={duration:.6f},"
            f"asetpts=PTS-STARTPTS"
            f"[out]"
        )
    else:
        filter_complex = (
            f"[0:a]"
            f"volume={music_volume:.3f},"
            f"aresample=44100,"
            f"asetpts=PTS-STARTPTS"
            f"[music];"

            f"[1:a]"
            f"volume={voice_volume:.3f},"
            f"aresample=44100,"
            f"asetpts=PTS-STARTPTS"
            f"[voice];"

            f"[music][voice]"
            f"amix=inputs=2:duration=longest:dropout_transition=0:normalize=0,"
            f"alimiter=limit=0.90:level=disabled,"
            f"atrim=duration={duration:.6f},"
            f"asetpts=PTS-STARTPTS"
            f"[out]"
        )

    command = [
        "ffmpeg",
        "-y",

        "-i", str(instrumental_file),
        "-i", str(voice_file),

        "-filter_complex",
        filter_complex,

        "-map", "[out]",

        "-ar", "44100",
        "-ac", "2",

        "-c:a", "pcm_s16le",

        "-t", f"{duration:.6f}",

        str(output_file),
    ]

    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    if result.returncode != 0:
        print(result.stderr)
        raise RuntimeError(
            "Erreur FFmpeg pendant le mixage."
        )

    final_duration = get_audio_duration(output_file)

    print(
        f"\n✅ Mixage terminé : {output_file}"
    )
    print(
        f"✅ Durée finale réelle : {final_duration:.2f}s"
    )

    return output_file

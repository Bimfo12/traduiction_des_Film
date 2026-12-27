"""Lecture des sous-titres WebVTT et découpage audio correspondant."""

import re
from html.parser import HTMLParser
from pathlib import Path

import soundfile as sf


_TIMING = re.compile(
    r"^((?:\d{2,}:)?\d{2}:\d{2}\.\d{3})\s+-->\s+"
    r"((?:\d{2,}:)?\d{2}:\d{2}\.\d{3})(?:\s+.*)?$"
)


class _TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []

    def handle_data(self, data):
        self.parts.append(data)


def _seconds(timestamp):
    parts = timestamp.split(":")
    minutes = int(parts[-2])
    seconds = float(parts[-1])
    if minutes >= 60 or seconds >= 60:
        raise ValueError(f"Horodatage VTT invalide : {timestamp}")
    hours = int(parts[0]) if len(parts) == 3 else 0
    return hours * 3600 + minutes * 60 + seconds


def lire_vtt(path):
    path = Path(path)
    content = path.read_text(encoding="utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    blocks = re.split(r"\n[ \t]*\n", content.strip())
    if not blocks or not re.match(r"^WEBVTT(?:[ \t].*)?(?:\n|$)", blocks[0]):
        raise ValueError(f"En-tête WEBVTT invalide : {path}")

    cues = []
    for block in blocks[1:]:
        lines = block.splitlines()
        if re.match(r"^(NOTE(?:[ \t]|$)|STYLE$|REGION$)", lines[0]):
            continue
        timing_index = 0 if "-->" in lines[0] else 1
        if timing_index >= len(lines):
            raise ValueError(f"Bloc VTT invalide dans {path} : {lines[0]}")
        match = _TIMING.fullmatch(lines[timing_index].strip())
        if not match:
            raise ValueError(f"Horodatage VTT invalide dans {path} : {lines[timing_index]}")
        start, end = (_seconds(value) for value in match.groups())
        if end - start <= 0.01:
            raise ValueError(f"Durée de sous-titre invalide dans {path} : {lines[timing_index]}")
        if cues and start < cues[-1]["end"]:
            raise ValueError(f"Sous-titres chevauchants ou désordonnés dans {path} : {lines[timing_index]}")
        parser = _TextExtractor()
        parser.feed(" ".join(lines[timing_index + 1:]))
        text = " ".join("".join(parser.parts).split())
        if not text:
            raise ValueError(f"Sous-titre sans texte dans {path} : {lines[timing_index]}")
        cues.append({"start": start, "end": end, "original_text": text})
    if not cues:
        raise ValueError(f"Aucun sous-titre trouvé dans {path}")
    return cues


def decouper_selon_vtt(cues, diarization, audio_path, output_dir, video_duration):
    """Associe chaque cue au locuteur le plus proche et extrait son audio."""
    if not diarization:
        raise ValueError("La diarisation ne contient aucun locuteur à associer aux sous-titres.")
    audio_path = Path(audio_path)
    info = sf.info(str(audio_path))
    audio_duration = info.frames / info.samplerate
    segments_dir = Path(output_dir) / "segments"
    segments_dir.mkdir(parents=True, exist_ok=True)
    segments = []
    for index, cue in enumerate(cues, 1):
        start, end = cue["start"], cue["end"]
        if end > min(audio_duration, video_duration):
            raise ValueError(f"Le sous-titre {index} dépasse la durée de la vidéo ou de l'audio.")

        def rank(segment):
            overlap = max(0.0, min(end, segment["end"]) - max(start, segment["start"]))
            distance = max(segment["start"] - end, start - segment["end"], 0.0)
            return overlap, -distance

        speaker = max(diarization, key=rank)["speaker"]
        segment_file = segments_dir / f"segment_{index:05d}_{speaker}.wav"
        start_frame = round(start * info.samplerate)
        frames = round(end * info.samplerate) - start_frame
        data, sample_rate = sf.read(str(audio_path), start=start_frame, frames=frames, dtype="float32", always_2d=True)
        if len(data) != frames or not frames:
            raise ValueError(f"Impossible d'extraire l'audio du sous-titre {index}.")
        sf.write(str(segment_file), data, sample_rate, subtype="PCM_16")
        segments.append({
            "index": index,
            "speaker": speaker,
            "start": start,
            "end": end,
            "duration": round(end - start, 3),
            "audio_path": str(segment_file.resolve()),
            "original_text": cue["original_text"],
        })
    return segments

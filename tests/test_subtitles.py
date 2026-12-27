import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

import config
import pipeline
from modules import step3_translation
from modules.segment_sync import build_timeline_entries, fractionner_video_et_musique, get_media_duration
from modules.subtitles import decouper_selon_vtt, lire_vtt


VTT = """WEBVTT

NOTE metadata
ignored

first
00:00:00.500 --> 00:00:01.250 align:start
<v Alice>Hello &amp;
welcome</v>

00:00:01.250 --> 00:00:02.000
Second line
"""


class SubtitleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.vtt = self.root / "film.vtt"
        self.vtt.write_text(VTT, encoding="utf-8")

    def test_parse_and_slice_audio_and_timeline(self):
        cues = lire_vtt(self.vtt)
        self.assertEqual([c["original_text"] for c in cues], ["Hello & welcome", "Second line"])
        audio = self.root / "audio.wav"
        sf.write(audio, np.linspace(-0.5, 0.5, 3000), 1000)
        diarization = [
            {"start": 0.4, "end": 1.2, "speaker": "V1"},
            {"start": 1.2, "end": 2.1, "speaker": "V2"},
        ]
        segments = decouper_selon_vtt(cues, diarization, audio, self.root, 3.0)
        self.assertEqual([s["speaker"] for s in segments], ["V1", "V2"])
        self.assertEqual([sf.info(s["audio_path"]).frames for s in segments], [750, 750])
        entries = build_timeline_entries(segments, 3.0)
        self.assertEqual([(e["kind"], e["start"], e["end"]) for e in entries], [
            ("gap", 0.0, 0.5), ("dialogue", 0.5, 1.25),
            ("dialogue", 1.25, 2.0), ("gap", 2.0, 3.0),
        ])

    def test_invalid_or_overlapping_cues_fail(self):
        for content in (
            VTT.replace("00:00:01.250 --> 00:00:02.000", "00:00:01.000 --> 00:00:02.000"),
            VTT.replace("00:00:02.000", "00:99:02.000"),
            "WEBVTT\n\n",
        ):
            with self.subTest(content=content):
                self.vtt.write_text(content, encoding="utf-8")
                with self.assertRaises(ValueError):
                    lire_vtt(self.vtt)

    def test_subtitles_skip_whisper_and_keep_original_text(self):
        segment = {
            "index": 1, "speaker": "V1", "start": 0.5, "end": 1.25,
            "duration": 0.75, "audio_path": "unused.wav", "original_text": "Hello!",
        }
        with patch.object(step3_translation, "WhisperModel") as whisper:
            dialogues = step3_translation.transcrire_et_traduire(
                [segment], self.root, device="cpu", source_lang="en",
                target_lang="fr", manual_mode=True,
            )
        whisper.assert_not_called()
        self.assertEqual(dialogues[0]["original_text"], "Hello!")
        self.assertEqual(dialogues[0]["original_language"], "en")
        self.assertIn("--source-lang en", (self.root / "dialogues_fr.txt").read_text(encoding="utf-8"))
        with self.assertRaisesRegex(ValueError, "source-lang"):
            step3_translation.transcrire_et_traduire(
                [segment], self.root, device="cpu", source_lang="auto", manual_mode=True,
            )

    def test_subtitle_text_is_translated_without_transcription(self):
        segment = {
            "index": 1, "speaker": "V1", "start": 0.5, "end": 1.25,
            "duration": 0.75, "audio_path": "unused.wav", "original_text": "Hello!",
        }
        with patch.object(step3_translation, "TranscripteurTraducteur") as engine:
            engine.return_value.traduire_avec_pivot.return_value = ("Bonjour !", None)
            dialogues = step3_translation.transcrire_et_traduire(
                [segment], self.root, device="cpu", source_lang="en", target_lang="fr",
            )
        self.assertFalse(engine.call_args.kwargs["load_whisper"])
        engine.return_value.transcrire_audio.assert_not_called()
        engine.return_value.traduire_avec_pivot.assert_called_once_with("Hello!", detected_source_lang="en")
        self.assertEqual(dialogues[0]["target_text"], "Bonjour !")

    def test_normal_path_still_transcribes(self):
        segment = {
            "index": 1, "speaker": "V1", "start": 0.5, "end": 1.25,
            "duration": 0.75, "audio_path": "unused.wav",
        }
        with patch.object(step3_translation, "TranscripteurTraducteur") as engine:
            engine.return_value.transcrire_audio.return_value = ("Hello!", "en")
            dialogues = step3_translation.transcrire_et_traduire(
                [segment], self.root, device="cpu", source_lang="auto",
                target_lang="fr", manual_mode=True,
            )
        engine.return_value.transcrire_audio.assert_called_once()
        self.assertTrue(engine.call_args.kwargs["load_whisper"])
        self.assertEqual(dialogues[0]["original_text"], "Hello!")

    def test_real_video_and_music_slices_follow_cues(self):
        video = self.root / "sample.mp4"
        subprocess.run([
            "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=64x64:r=25:d=3",
            "-c:v", "libx264", "-threads", "1", "-pix_fmt", "yuv420p", "-y", str(video),
        ], check=True)
        audio = self.root / "music.wav"
        sf.write(audio, np.ones(3000) * 0.1, 1000)
        segments = decouper_selon_vtt(
            lire_vtt(self.vtt), [{"start": 0, "end": 3, "speaker": "V1"}],
            audio, self.root, 3.0,
        )
        manifest = fractionner_video_et_musique(video, segments, self.root, audio, force=True)
        dialogue_entries = [entry for entry in manifest["entries"] if entry["kind"] == "dialogue"]
        self.assertEqual(len(dialogue_entries), 2)
        for entry in dialogue_entries:
            self.assertAlmostEqual(get_media_duration(entry["video_segment_path"]), 0.75, delta=0.05)
            self.assertAlmostEqual(sf.info(entry["music_segment_path"]).duration, 0.75, delta=0.001)

    def test_pipeline_cache_tracks_subtitle_changes_and_removal(self):
        video = self.root / "film.ts"
        video.touch()
        runner = pipeline.FilmTranslationPipeline(
            video, work_dir=self.root, device="cpu", source_lang="en",
            preserve_music=False, manual_translation=True,
        )
        calls = []

        def extract(**kwargs):
            sf.write(kwargs["audio_path"], np.zeros(3000), 1000)

        def diarize(**kwargs):
            segments = [{"index": 1, "start": 0.1, "end": 2.5, "duration": 2.4,
                         "speaker": "V1", "audio_path": "original.wav"}]
            runner.segments_json.write_text(json.dumps(segments), encoding="utf-8")
            runner.speakers_json.write_text(json.dumps({"references": {"V1": "ref.wav"}}), encoding="utf-8")
            return segments, {"V1": "ref.wav"}

        def split(**kwargs):
            runner.timeline_manifest.write_text("{}", encoding="utf-8")

        def translate(**kwargs):
            calls.append([s.get("original_text") for s in kwargs["segments_data"]])
            dialogues = [{"target_language": "fr"}]
            runner.dialogues_json.write_text(json.dumps(dialogues), encoding="utf-8")
            return dialogues

        def dub(**kwargs):
            runner.assembled_manifest.write_text(json.dumps({"target_language": "fr"}), encoding="utf-8")

        with patch.object(config, "SEGMENT_SYNC_MODE", "stretch_media"), \
             patch.object(pipeline, "extraire_audio", side_effect=extract), \
             patch.object(pipeline, "separer_acteurs", side_effect=diarize) as diarization, \
             patch.object(pipeline, "probe_video_info", return_value={"duration": 3.0}), \
             patch.object(pipeline, "fractionner_video_et_musique", side_effect=split), \
             patch.object(pipeline, "transcrire_et_traduire", side_effect=translate), \
             patch.object(pipeline, "generer_doublage_par_segments", side_effect=dub), \
             patch.object(pipeline, "concatener_segments_video", return_value=video):
            runner.run_all(start_step=4)
            runner.run_all(start_step=4)
            self.assertEqual(len(calls), 1)
            self.vtt.write_text(VTT.replace("Second line", "Changed"), encoding="utf-8")
            runner.run_all(start_step=4)
            self.vtt.unlink()
            runner.run_all(start_step=4)
            self.assertEqual(diarization.call_count, 3)
            self.assertEqual(calls, [["Hello & welcome", "Second line"],
                                     ["Hello & welcome", "Changed"], [None]])


if __name__ == "__main__":
    unittest.main()

"""Проверка парного эксперимента без загрузки Silero и без реализации фильтра #1."""

import csv
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from scripts import issue3_experiment as experiment
from scripts import score_issue3 as score
from speech_denoise.io import TARGET_SR
from speech_denoise.spectral import NoUsableWindowsError
from speech_denoise.vad import Segment


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


class ExperimentTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.clean = root / "clean"
        self.clean.mkdir()
        self.traffic = root / "ch01.wav"
        self.output = root / "results"
        rng = np.random.default_rng(42)
        sf.write(self.clean / "a.wav", rng.uniform(-0.7, 0.7, TARGET_SR), TARGET_SR)
        sf.write(self.traffic, rng.uniform(-0.5, 0.5, 3 * TARGET_SR), TARGET_SR)

    def test_shared_input_and_default_grid(self):
        calls = []

        def filter_in_place(audio, sr, intervals, **kwargs):
            calls.append((audio.copy(), sr, intervals, kwargs))
            audio *= 0.25
            return audio

        args = ["issue3", str(self.clean), str(self.output), "--demand-wav", str(self.traffic)]
        pauses = [Segment(8000, 16000)]
        with (
            patch.object(sys, "argv", args),
            patch.object(experiment, "noise_pauses", return_value=pauses),
            patch.object(experiment, "spectral_subtraction", side_effect=filter_in_place),
            patch.object(experiment, "quality_scores", return_value=(2.0, 0.6)),
        ):
            experiment.main()

        rows = read_csv(self.output / "metrics.csv")
        self.assertEqual(len(rows), 18)
        self.assertEqual(len(calls), 18)
        self.assertEqual(
            {(r["noise_type"], r["snr_db_requested"]) for r in rows},
            {(kind, snr) for kind in ("white", "pink", "straffic") for snr in ("0", "5", "10")},
        )
        for i in range(0, len(rows), 2):
            first, vad = calls[i:i + 2]
            np.testing.assert_array_equal(first[0], vad[0])
            self.assertEqual((first[1], first[3]), (vad[1], vad[3]))
            self.assertEqual(first[2], [Segment(0, 8000)])
            self.assertEqual(vad[2], pauses)
            for row in rows[i:i + 2]:
                self.assertEqual(float(row["input_snr_db_measured"]), int(row["snr_db_requested"]))

        street = [r for r in rows if r["noise_type"] == "straffic"]
        self.assertEqual({r["noise_file"] for r in street}, {"ch01.wav"})
        self.assertEqual(len({r["noise_start_sample"] for r in street}), 1)
        self.assertEqual({r["noise_length_samples"] for r in street}, {str(TARGET_SR)})

    def test_contiguous_street_segment_does_not_depend_on_snr_order(self):
        traffic = experiment.load_straffic(self.traffic)
        starts = set()
        for levels in ([0, 10], [10, 0]):
            cases = list(experiment.noise_conditions("a", TARGET_SR, levels, traffic))
            for kind, _, noise, offset in cases:
                if kind == "straffic":
                    starts.add(offset)
                    np.testing.assert_array_equal(noise, traffic[offset:offset + TARGET_SR])
        self.assertEqual(len(starts), 1)

    def test_missing_pause_keeps_baseline_and_counts_each_failure_once(self):
        with (
            patch("speech_denoise.vad.speech_segments", return_value=[Segment(0, TARGET_SR)]),
            patch.object(experiment, "spectral_subtraction", side_effect=lambda x, sr, p: x),
            patch.object(experiment, "quality_scores", return_value=(2.0, 0.6)),
        ):
            experiment.run_experiment([self.clean / "a.wav"], self.output, [0], self.traffic)

        rows = read_csv(self.output / "metrics.csv")
        failed = [r for r in rows if r["status"] == "no_usable_vad_pause"]
        self.assertEqual(len(failed), 3)
        self.assertTrue(all(r["method"] == "vad_pauses" and r["notes"] for r in failed))
        self.assertEqual(len(list(self.output.glob("processed/*/first_0p5s/*.wav"))), 3)
        self.assertFalse(list(self.output.glob("processed/*/vad_pauses/*.wav")))
        summary = read_csv(self.output / "vad_summary.csv")
        self.assertEqual(len(summary), 3)
        self.assertTrue(all(r["no_usable_vad_pause"] == "1" and r["ok"] == "0" for r in summary))

    def test_unusable_vad_windows_do_not_hide_baseline_errors(self):
        audio = np.ones(TARGET_SR)
        with (
            patch.object(experiment, "noise_pauses", return_value=[Segment(0, 1)]),
            patch.object(experiment, "spectral_subtraction", side_effect=[
                audio, NoUsableWindowsError("VAD"), NoUsableWindowsError("first"),
            ]),
        ):
            first, vad, _, note = experiment.filter_pair(audio, TARGET_SR)
            self.assertIs(first, audio)
            self.assertIsNone(vad)
            self.assertEqual(note, "VAD")
            with self.assertRaisesRegex(NoUsableWindowsError, "first"):
                experiment.filter_pair(audio, TARGET_SR)

    def test_invalid_or_short_channel_is_not_replaced_with_synthetic_noise(self):
        for rate, channels in [(8000, 1), (TARGET_SR, 2)]:
            sf.write(self.traffic, np.zeros((100, channels)), rate)
            with self.assertRaisesRegex(ValueError, "16 кГц"):
                experiment.load_straffic(self.traffic)
        with self.assertRaisesRegex(ValueError, "короче"):
            list(experiment.noise_conditions("a", 100, [0], np.ones(99)))

    def test_synthetic_only_still_works(self):
        cases = list(experiment.noise_conditions("a", 100, [5, 10], None))
        self.assertEqual([kind for kind, *_ in cases], ["white", "white", "pink", "pink"])


class ScoringTest(unittest.TestCase):
    def setUp(self):
        self.index, self.counts, self.metrics = {}, {}, {}
        for sample, words, errors, pesq in [("a", 2, 1, "2"), ("b", 8, 0, "3")]:
            for variant in score.VARIANTS:
                key = (sample, "straffic", "0", variant)
                if variant == "clean":
                    key = (sample, "", "", variant)
                self.index[key] = {"wav": f"{variant}/{sample}.wav"}
                self.counts[key] = (errors if variant == "vad_pauses" else 0, words)
                if variant in ("first_0p5s", "vad_pauses"):
                    self.metrics[key] = {
                        "status": "ok", "noise_start_sample": "10", "input_snr_db_measured": "0",
                        "pesq_noisy": "1.5", "stoi_noisy": "0.4",
                        "pesq_output": pesq, "stoi_output": "0.7",
                    }
        self.vad = ("a", "straffic", "0", "vad_pauses")

    def test_weighted_wer_and_mean_quality_use_the_same_samples(self):
        rows, candidates = score.matched_samples(self.index, self.counts, self.metrics)
        summary = {r["variant"]: r for r in score.summarize(rows)}
        self.assertEqual(len(rows), 8)
        self.assertEqual(len(candidates), 4)
        self.assertEqual({r["samples"] for r in summary.values()}, {2})
        self.assertEqual(summary["vad_pauses"]["wer"], 0.1)
        self.assertEqual(summary["vad_pauses"]["pesq"], 2.5)
        self.assertEqual(summary["noisy"]["stoi"], 0.4)
        self.assertEqual(summary["clean"]["pesq"], "")

    def test_incomplete_or_mismatched_pair_is_excluded_from_every_comparison(self):
        for field, value in (
            ("status", "no_usable_vad_pause"), ("pesq_output", ""), ("stoi_output", "nan"),
            ("pesq_noisy", "2.0"), ("noise_start_sample", "11"), ("input_snr_db_measured", "5"),
        ):
            with self.subTest(field=field), patch.dict(self.metrics[self.vad], {field: value}):
                rows, candidates = score.matched_samples(self.index, self.counts, self.metrics)
                self.assertEqual({r["sample_id"] for r in rows}, {"b"})
                self.assertEqual({r["sample_id"] for r in candidates}, {"b"})
                self.assertEqual({r["samples"] for r in score.summarize(rows)}, {1})

    def test_missing_wer_excludes_its_entire_pair(self):
        del self.counts[self.vad]
        rows, _ = score.matched_samples(self.index, self.counts, self.metrics)
        self.assertEqual({r["sample_id"] for r in rows}, {"b"})

    def test_wer_only_run_does_not_invent_quality_scores(self):
        rows, _ = score.matched_samples(self.index, self.counts, {})
        self.assertEqual(len(rows), 8)
        self.assertTrue(all(r["pesq"] == r["stoi"] == "" for r in score.summarize(rows)))

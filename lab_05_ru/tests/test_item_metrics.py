import json
import tempfile
import unittest
from pathlib import Path

from benchmark.item_metrics import (
    calculate_item_metrics,
    save_item_metrics
)
from benchmark.schema import PredictionRecord


class ItemMetricsTests(unittest.TestCase):

    def make_record(self, reference, hypothesis):
        return PredictionRecord(
            item_id="sample_001",
            language="ru",
            reference=reference,
            hypothesis=hypothesis,
            raw_hypothesis=hypothesis,
            audio_seconds=3.0,
            inference_seconds=0.5
        )

    def test_correct_prediction(self):
        record = self.make_record(
            "Сегодня хорошая погода",
            "Сегодня хорошая погода"
        )

        result = calculate_item_metrics(record)
        self.assertEqual(result["wer"], 0.0)

    def test_one_substitution(self):
        record = self.make_record(
            "Сегодня хорошая погода",
            "Сегодня плохая погода"
        )

        result = calculate_item_metrics(record)
        self.assertAlmostEqual(result["wer"], 1 / 3)

    def test_empty_prediction(self):
        record = self.make_record(
            "Сегодня хорошая погода",
            ""
        )

        result = calculate_item_metrics(record)
        self.assertEqual(result["wer"], 1.0)

    def test_normalization(self):
        record = self.make_record(
            "Сегодня хорошая погода.",
            "СЕГОДНЯ хорошая погода!"
        )

        result = calculate_item_metrics(record)
        self.assertEqual(result["wer"], 0.0)

    def test_save_item_metrics(self):
        record = self.make_record(
            "Сегодня хорошая погода",
            "Сегодня плохая погода"
        )

        with tempfile.TemporaryDirectory() as directory:
            path = save_item_metrics(
                [record],
                Path(directory)
            )

            self.assertTrue(path.exists())

            result = json.loads(
                path.read_text(encoding="utf-8")
            )

            self.assertEqual(result["item_id"], "sample_001")
            self.assertAlmostEqual(result["wer"], 1 / 3)
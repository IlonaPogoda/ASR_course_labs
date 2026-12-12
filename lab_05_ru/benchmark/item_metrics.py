"""Вычисление метрик для отдельных произнесений."""

import json
from pathlib import Path

from benchmark.normalize import score
from benchmark.schema import PredictionRecord


def calculate_item_metrics(record: PredictionRecord) -> dict:
    """Вычисляет WER для отдельного произнесения."""

    metrics = score(
        [record.reference],
        [record.hypothesis],
        record.language
    )

    result = record.to_dict()
    result["wer"] = metrics.wer
    result["word_errors"] = metrics.word_errors
    result["word_reference_length"] = metrics.word_reference_length

    return result


def save_item_metrics(
    predictions: list[PredictionRecord],
    output_dir: Path
) -> Path:
    """Сохраняет индивидуальные метрики в JSONL."""

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "predictions_metrics.jsonl"

    with output_path.open("w", encoding="utf-8") as handle:
        for record in predictions:
            result = calculate_item_metrics(record)

            handle.write(
                json.dumps(result, ensure_ascii=False) + "\n"
            )

    return output_path
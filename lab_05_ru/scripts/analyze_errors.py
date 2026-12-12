import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.normalize import normalize_for_scoring

MODELS = ["whisper", "gigaam", "nemotron"]
LANGUAGES = ["ru", "en"]
BASE_MODEL = "whisper"
TOP_K = 5

OUTPUT_DIR = ROOT / "outputs" / "error_analysis"


def load_predictions(model, language):
    """Загружает предсказания с индивидуальным WER."""

    path = (
        ROOT / "outputs"
        / f"{model}_{language}"
        / "predictions_metrics.jsonl"
    )

    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def only_deletions(record):
    """Проверяет, состоят ли ошибки только из пропусков."""

    language = record["language"]

    reference = normalize_for_scoring(
        record["reference"], language
    ).split()

    hypothesis = normalize_for_scoring(
        record["hypothesis"], language
    ).split()

    if len(hypothesis) >= len(reference):
        return False

    position = 0

    for word in reference:
        if (
            position < len(hypothesis)
            and word == hypothesis[position]
        ):
            position += 1

    return position == len(hypothesis)


def metadata(record):
    """Возвращает метаданные для сопоставления записей."""

    return (
        record["item_id"],
        record["reference"],
        round(record["audio_seconds"], 4)
    )


def analyze_language(language):
    """Выбирает пять сложных примеров для языка."""

    predictions = {
        model: load_predictions(model, language)
        for model in MODELS
    }

    base = predictions[BASE_MODEL]

    # Проверяем соответствие записей разных моделей.
    for model in MODELS:
        assert len(predictions[model]) == len(base)

        for index, record in enumerate(base):
            assert metadata(record) == metadata(
                predictions[model][index]
            )

    # Исключаем правильные ответы и одни лишь пропуски.
    candidates = [
        index
        for index, record in enumerate(base)
        if record["wer"] > 0
        and record["status"] == "completed"
        and not only_deletions(record)
    ]

    # Сортируем по убыванию WER.
    candidates.sort(
        key=lambda index: base[index]["wer"],
        reverse=True
    )

    selected = candidates[:TOP_K]

    results = []

    for rank, index in enumerate(selected, start=1):
        record = base[index]

        result = {
            "rank": rank,
            "dataset_index": index,
            "item_id": record["item_id"],
            "language": language,
            "reference": record["reference"],
            "audio_seconds": record["audio_seconds"],
            "models": {}
        }

        for model in MODELS:
            prediction = predictions[model][index]

            result["models"][model] = {
                "hypothesis": prediction["hypothesis"],
                "wer": prediction["wer"],
                "word_errors": prediction["word_errors"]
            }

        results.append(result)

    return results


def save_results(language, results):
    """Сохраняет результаты анализа в JSON и Markdown."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    json_path = OUTPUT_DIR / f"top5_{language}.json"

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(
            results, f,
            ensure_ascii=False,
            indent=2
        )

    md_path = OUTPUT_DIR / f"top5_{language}.md"

    with md_path.open("w", encoding="utf-8") as f:
        f.write(f"# Анализ ошибок: {language}\n\n")

        for result in results:
            f.write(
                f"## Пример {result['rank']}\n\n"
            )

            f.write(
                f"ID: {result['item_id']}\n\n"
                f"Индекс: {result['dataset_index']}\n\n"
                f"Длительность: "
                f"{result['audio_seconds']:.2f} с\n\n"
            )

            f.write(
                f"**Эталон:** "
                f"{result['reference']}\n\n"
            )

            for model, prediction in result["models"].items():
                f.write(
                    f"**{model} "
                    f"(WER = {prediction['wer']:.2%}):**\n\n"
                    f"{prediction['hypothesis']}\n\n"
                )

            f.write(
                "**Анализ причин ошибок:**\n\n"
                "Заполняется после прослушивания.\n\n"
                "---\n\n"
            )

    print(f"Saved: {json_path}")
    print(f"Saved: {md_path}")


def main():
    for language in LANGUAGES:
        results = analyze_language(language)
        save_results(language, results)

        print(f"\nLanguage: {language}")

        for result in results:
            print(
                f"Rank: {result['rank']}, "
                f"ID: {result['item_id']}, "
                f"Index: {result['dataset_index']}, "
                f"WER: "
                f"{result['models'][BASE_MODEL]['wer']:.2%}"
            )


if __name__ == "__main__":
    main()
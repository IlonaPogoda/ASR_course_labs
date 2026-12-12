import json
import sys
from pathlib import Path

import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.dataset import load_fleurs_test, decode_audio

OUTPUT_DIR = ROOT / "outputs" / "error_analysis"
AUDIO_DIR = OUTPUT_DIR / "audio"

AUDIO_DIR.mkdir(parents=True, exist_ok=True)

for language in ["ru", "en"]:

    with (OUTPUT_DIR / f"top5_{language}.json").open(
        encoding="utf-8"
    ) as f:
        results = json.load(f)

    selected = {
        result["dataset_index"]: result
        for result in results
    }

    dataset = load_fleurs_test(language)

    saved = 0

    for index, row in enumerate(dataset):

        if index not in selected:
            continue

        result = selected[index]

        audio, sample_rate = decode_audio(row["audio"])

        item_id = str(
            row.get("id", row.get("path", index))
        )

        # Проверяем, что выбрана нужная аудиозапись.
        assert item_id == result["item_id"]
        assert row["transcription"] == result["reference"]

        duration = len(audio) / sample_rate

        assert abs(
            duration - result["audio_seconds"]
        ) < 0.001

        filename = (
            f"{language}_top{result['rank']}"
            f"_id{item_id}_idx{index}.wav"
        )

        path = AUDIO_DIR / filename

        sf.write(path, audio, sample_rate)

        print(f"Saved: {path}")

        saved += 1

        if saved == len(selected):
            break

    print(f"{language}: saved {saved} audio files")

    assert saved == len(selected)
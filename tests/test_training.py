"""Dataset download, TTS, baseline training, and CNN ensemble."""

from types import SimpleNamespace
import json
import sys

import pytest
import joblib
import pandas as pd
import numpy as np

from scripts.download_balalaika import REPO_ID, download_dataset
from DZ_03.model_pre import DOMAIN_LABELS
from DZ_03.compare_experiments import compare, select_candidate
from DZ_03.train_classifier import augmented_train, load_splits
from scripts.tts_synth import select_phrases
from DZ_03.train_ensemble import probability_metrics, select_weight, train
from DZ_03.train_classifier import train_and_export
from app.classifier import classify_text
from scripts.tts_synth import synthesize
from scripts.tts_windows import voice_language

def dataset_api():
    entries = [SimpleNamespace(rfilename=f"{domain}_balalaika.parquet", size=100)
               for domain in DOMAIN_LABELS]
    # Archives and unrelated annotations must never be downloaded.
    entries += [SimpleNamespace(rfilename="public_speech.tar.gz", size=999999),
                SimpleNamespace(rfilename="radio_2_balalaika.parquet", size=100)]
    return SimpleNamespace(dataset_info=lambda *args, **kwargs:
                           SimpleNamespace(sha="fixed-commit", siblings=entries))


def test_annotation_download_pins_revision_and_skips_audio(tmp_path):
    calls = []
    manifest = download_dataset(tmp_path, api=dataset_api(),
                                download_file=lambda **kwargs: calls.append(kwargs))
    assert len(calls) == len(DOMAIN_LABELS)
    assert all(call["revision"] == "fixed-commit" and call["repo_id"] == REPO_ID for call in calls)
    assert {call["filename"] for call in calls} == {item["name"] for item in manifest["files"]}
    assert (tmp_path / "download_manifest.json").is_file()


def test_dry_run_does_not_create_download_directory(tmp_path):
    output = tmp_path / "not-created"
    result = download_dataset(output, dry_run=True, api=dataset_api())
    assert len(result["files"]) == len(DOMAIN_LABELS)
    assert not output.exists()


def test_incomplete_download_does_not_mark_success(tmp_path):
    def fail(**kwargs):
        raise OSError("interrupted")
    with pytest.raises(OSError):
        download_dataset(tmp_path, api=dataset_api(), download_file=fail)
    assert not (tmp_path / "download_manifest.json").exists()


def test_unrelated_local_dataset_is_preserved(tmp_path):
    unrelated = tmp_path / "private.parquet"
    unrelated.write_bytes(b"local data")
    with pytest.raises(ValueError, match="отдельный каталог"):
        download_dataset(tmp_path, api=dataset_api(), download_file=lambda **kwargs: pytest.fail())
    assert unrelated.read_bytes() == b"local data"


def experiment_data(tmp_path):
    train = pd.DataFrame([
        {"text": f"{prefix} {suffix}", "label": label, "group_id": f"train-{label}-{i}"}
        for label, prefix in [(0, "привет друг давай гулять"), (1, "уважаемые коллеги прошу направить отчёт")]
        for i, suffix in enumerate(["сегодня", "завтра", "утром", "вечером"])
    ])
    held_out = {
        "val": ["привет дружище пойдём гулять в парк", "уважаемые коллеги направьте официальный документ"],
        "test": ["эй друг давай прогуляемся после школы", "коллеги прошу подготовить письменный официальный ответ"],
    }
    train.to_parquet(tmp_path / "train.parquet", index=False)
    for name, texts in held_out.items():
        pd.DataFrame({"text": texts, "label": [0, 1], "group_id": [f"{name}-0", f"{name}-1"]}).to_parquet(
            tmp_path / f"{name}.parquet", index=False)
    synthetic = train.iloc[[0, 4]].copy()
    synthetic["asr_text"] = ["привет друг пойдём гулять сегодня", "уважаемые коллеги направьте отчёт сегодня"]
    manifest = tmp_path / "manifest.csv"
    synthetic.to_csv(manifest, index=False)
    return manifest


def test_comparison_preserves_splits_and_exports_deployable_candidate(tmp_path):
    manifest = experiment_data(tmp_path)
    before = {name: (tmp_path / f"{name}.parquet").read_bytes() for name in ("train", "val", "test")}
    runtime = tmp_path / "runtime/style.joblib"
    result = compare(tmp_path, manifest, tmp_path / "experiments", runtime)
    assert result["selection_metric"] == "validation_macro_f1"
    assert result["metadata"]["real_plus_tts"]["synthetic_rows"] == 2
    assert result["metadata"]["real_only"]["synthetic_rows"] == 0
    assert result["metadata"]["real_only"]["split_fingerprints"] == result["metadata"]["real_plus_tts"]["split_fingerprints"]
    for name, contents in before.items():
        assert (tmp_path / f"{name}.parquet").read_bytes() == contents
    for name in ("val", "test"):
        assert result["metrics"]["real_only"][name]["baseline"] == result["metrics"]["real_plus_tts"][name]["baseline"]
    assert joblib.load(runtime)["metadata"]["experiment"] == result["selected"]
    assert json.loads(runtime.with_suffix(".metrics.json").read_text()) == result["metrics"][result["selected"]]
    assert (tmp_path / "experiments/comparison.md").is_file()


def test_selection_ignores_test_and_prefers_real_only_on_tie():
    def metric(value):
        return {"model": {"macro_f1": value}}
    experiments = {"real_only": {"val": metric(.8), "test": metric(.1)},
                   "real_plus_tts": {"val": metric(.7), "test": metric(.99)}}
    assert select_candidate(experiments) == "real_only"
    experiments["real_plus_tts"]["val"] = metric(.8)
    assert select_candidate(experiments) == "real_only"
    experiments["real_plus_tts"]["val"] = metric(.9)
    assert select_candidate(experiments) == "real_plus_tts"


@pytest.mark.parametrize("violation", ["source", "label", "asr", "group", "empty_asr"])
def test_tts_invalid_or_held_out_rows_are_rejected(tmp_path, violation):
    manifest = experiment_data(tmp_path)
    splits = load_splits(tmp_path)
    synthetic = pd.read_csv(manifest)
    if violation == "source":
        synthetic.loc[0, "text"] = splits["test"].iloc[0].text
    elif violation == "label":
        synthetic.loc[0, "label"] = 1
    elif violation == "asr":
        synthetic.loc[0, "asr_text"] = splits["val"].iloc[0].text
    elif violation == "group":
        synthetic.loc[0, "group_id"] = "another-recording"
    else:
        synthetic.loc[0, "asr_text"] = "123 ..."
    synthetic.to_csv(manifest, index=False)
    with pytest.raises(ValueError):
        augmented_train(splits, manifest)


def test_tts_sampling_is_repeatable_and_includes_both_classes(tmp_path):
    experiment_data(tmp_path)
    train = load_splits(tmp_path)["train"]
    selected = select_phrases(train, max_per_class=2)
    assert selected.label.value_counts().to_dict() == {0: 2, 1: 2}
    assert selected.equals(select_phrases(train, max_per_class=2))
    assert set(selected.group_id).issubset(train.group_id)


def test_weight_selection_can_choose_mixture_and_prefers_lr_on_tie():
    labels = np.array([0, 1])
    lr = np.array([[0.45, 0.55], [0.01, 0.99]])
    cnn = np.array([[0.99, 0.01], [0.55, 0.45]])
    weight, grid = select_weight(labels, lr, cnn)
    assert 0 < weight < 1
    assert max(row["macro_f1"] for row in grid) == 1.0
    assert select_weight(labels, lr, lr)[0] == 1.0


def test_ranking_metrics_use_probabilities():
    labels = np.array([0, 0, 1, 1])
    probabilities = np.array([[0.9, 0.1], [0.8, 0.2], [0.7, 0.3], [0.6, 0.4]])
    scores = probability_metrics(labels, probabilities)
    assert scores["accuracy"] == 0.5
    assert scores["roc_auc"] == scores["average_precision"] == scores["pr_auc"] == 1.0


def test_training_and_export_preserve_baseline_and_splits(tmp_path):
    torch = pytest.importorskip("torch")
    for name, suffixes in {"train": ["сегодня", "завтра", "утром", "вечером"],
                           "val": ["в понедельник"], "test": ["во вторник"]}.items():
        pd.DataFrame([{"text": f"{prefix} {suffix}", "label": label,
                       "group_id": f"{name}-{label}-{index}"}
                      for label, prefix in [(0, "привет друг пойдём гулять"),
                                            (1, "уважаемые коллеги направьте официальный отчёт")]
                      for index, suffix in enumerate(suffixes)]).to_parquet(tmp_path / f"{name}.parquet")
    baseline = tmp_path / "baseline.joblib"
    train_and_export(tmp_path, baseline)
    before = {path: path.read_bytes() for path in [baseline, *tmp_path.glob("*.parquet")]}
    result = train(tmp_path, baseline, tmp_path / "ensemble", epochs=2, batch_size=4, device="cpu")
    assert result["metadata"]["best_epoch"] in [1, 2]
    assert len(result["weight_grid"]) == 21
    assert set(result["metrics"]["test"]) == {"logistic", "cnn", "ensemble"}
    for path, content in before.items():
        assert path.read_bytes() == content
    artifact = tmp_path / "ensemble/style_ensemble.joblib"
    prediction = classify_text("уважаемые коллеги направьте отчёт", artifact)
    assert prediction["model"] == "tfidf-lr-cnn-ensemble"
    assert prediction["label"] in [0, 1]
    pipeline = joblib.load(artifact)["pipeline"]
    # Force CNN inference even if LR wins validation on the tiny fixture.
    pipeline.lr_weight = 0.5
    probabilities = pipeline.predict_proba(["привет друг пойдём гулять"])
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-6)
    assert pipeline._network is not None
    joblib.dump(pipeline, tmp_path / "reload.joblib")
    restored = joblib.load(tmp_path / "reload.joblib")
    assert restored._network is None
    np.testing.assert_allclose(restored.predict_proba(["привет друг пойдём гулять"]), probabilities)
    assert json.loads((tmp_path / "ensemble/comparison.json").read_text(encoding="utf-8"))["model_sha256"]


def test_cnn_ignores_padding_windows():
    torch = pytest.importorskip("torch")
    from app.text_cnn import TextCNN
    torch.manual_seed(42)
    cnn = TextCNN(10).eval()
    with torch.inference_mode():
        short = cnn(torch.tensor([[2, 3, 4, 0]]))
        long = cnn(torch.tensor([[2, 3, 4, 0, 0, 0, 0, 0]]))
    torch.testing.assert_close(short, long)


def test_local_tts_manifest_preserves_labels_and_asr(tmp_path):
    engine = tmp_path / "fixture_engine.py"
    engine.write_text(
        "import sys,wave\n"
        "text=sys.stdin.read()\n"
        "assert text\n"
        "with wave.open(sys.argv[1], 'wb') as f:\n"
        " f.setnchannels(1); f.setsampwidth(2); f.setframerate(16000); f.writeframes(bytes(3200))\n"
        "print('{\"tts_engine\": \"fixture\", \"tts_voice\": \"test-only\"}')\n",
        encoding="utf-8",
    )
    phrases = pd.DataFrame({"text": ["привет как дела", "уважаемые коллеги прошу внимания"],
                            "label": [0, 1], "group_id": ["train-a", "train-b"]})
    manifest = synthesize(phrases, tmp_path / "audio", [sys.executable, str(engine), "{output}"],
                          transcriber=lambda path: "локальная расшифровка")
    result = pd.read_csv(manifest)
    assert result.label.tolist() == [0, 1]
    assert result.group_id.tolist() == ["train-a", "train-b"]
    assert result.is_synthetic.all()
    assert result.asr_text.tolist() == ["локальная расшифровка"] * 2
    assert result.tts_voice.tolist() == ["test-only"] * 2
    assert result.tts_engine.tolist() == ["fixture"] * 2
    assert (manifest.parent / "synthesis.json").is_file()
    with pytest.raises(FileExistsError):
        synthesize(phrases, tmp_path / "audio", [sys.executable, str(engine), "{output}"])


def test_windows_voice_language_uses_sapi_hex_identifier():
    from types import SimpleNamespace
    assert voice_language(SimpleNamespace(GetAttribute=lambda name: "419")) == "ru_RU"
    assert voice_language(SimpleNamespace(GetAttribute=lambda name: "409")) == "en_US"


def test_tts_engine_error_explains_cause_and_leaves_no_manifest(tmp_path):
    phrases = pd.DataFrame({"text": ["привет как дела"], "label": [0]})
    with pytest.raises(RuntimeError, match="no Russian voice"):
        synthesize(phrases, tmp_path / "audio",
                   ["{python}", "-c", "import sys; sys.stderr.write('no Russian voice'); sys.exit(1)", "{output}"])
    assert not (tmp_path / "audio/manifest.csv").exists()

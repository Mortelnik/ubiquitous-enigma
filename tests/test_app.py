"""API, preprocessing, classification, and application integration."""

import os
import sys
from pathlib import Path
import json
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("ENABLE_DIARIZATION", "false")
os.environ.setdefault("WHISPER_MODEL", "base")

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app import main, worker
from app.classifier import classify_text, strip_transcript_markup
from DZ_03.model_pre import assert_disjoint, prepare_rows, split_dataset
from DZ_03.train_classifier import train_and_export


def test_config_loads():
    from app.config import settings

    assert settings.UPLOAD_DIR.name == "uploads" or settings.UPLOAD_DIR.is_absolute()
    assert settings.WHISPER_MODEL
    assert settings.OLLAMA_HOST.startswith("http")
    assert isinstance(settings.CORS_ORIGINS, list)


def test_prompts_present_and_render():
    from app.prompts import PROMPTS, render_prompt, get_prompt

    # Все 5 ролевых промптов на месте.
    assert set(PROMPTS) == {"style_classifier", *(f"prompt_{i}" for i in range(1, 6))}
    for key in PROMPTS:
        assert "name" in PROMPTS[key] and "text" in PROMPTS[key]

    # Обычный промпт подставляет транскрипт.
    rendered = render_prompt("prompt_1", "Привет, это тест.")
    assert "Привет, это тест." in rendered

    # Real-time промпт (prompt_5) НЕ падает из-за {current_summary}.
    rt = render_prompt("prompt_5", "Новый фрагмент", current_summary="Старое summary")
    assert "Новый фрагмент" in rt and "Старое summary" in rt

    # Без current_summary тоже не падает.
    rt2 = render_prompt("prompt_5", "Только фрагмент")
    assert "Только фрагмент" in rt2

    # Неизвестный промпт даёт понятную ошибку.
    try:
        get_prompt("does_not_exist")
        assert False, "ожидалась KeyError"
    except KeyError:
        pass


def test_obsidian_build_md(tmp_path, monkeypatch):
    from app import config, obsidian

    monkeypatch.setattr(config.settings, "OBSIDIAN_VAULT", tmp_path)

    metrics = {
        "duration_min": 12.5,
        "segments_count": 8,
        "speakers_count": 2,
        "silhouette": 0.65,
        "unknown_speaker_pct": 0.0,
        "avg_logprob": -0.25,
        "avg_no_speech_prob": 0.05,
        "avg_compression_ratio": 2.3,
        "hallucinations_removed": 0,
        "language_probability": 0.98,
        "whisper_model": "base",
        "device": "cpu",
    }
    aligned = [
        {"speaker": "Спикер_1", "timestamp": "00:00", "text": "Здравствуйте."},
        {"speaker": "Спикер_2", "timestamp": "00:05", "text": "Добрый день."},
    ]
    md = obsidian.build_transcript_md(aligned, "встреча", metrics)
    assert "Транскрипт — встреча" in md and "🟢" in md

    summary_md = obsidian.build_summary_md("Краткое резюме.", "встреча", "👔 Для руководителя")
    assert "Саммари — встреча" in summary_md and "Краткое резюме." in summary_md

    out = obsidian.save_to_obsidian("встреча", md, "_транскрипт", folder="Встречи")
    assert out.exists()

    unsafe_out = obsidian.save_to_obsidian("Эфир | 12:30?", md, "_транскрипт", folder="Встречи")
    assert unsafe_out.exists() and "|" not in unsafe_out.name and ":" not in unsafe_out.name

    log = obsidian.append_metrics("встреча", metrics, "👔 Для руководителя")
    assert log.exists()
    log = obsidian.append_metrics("Эфир | 12:30", metrics, "Роль | тест")
    assert "Эфир / 12:30" in log.read_text(encoding="utf-8")


def test_worker_imports_and_helpers():
    """worker импортируется без torch/nemo (ленивые импорты) и чистые функции работают."""
    from app import worker

    assert worker.app is not None  # Celery app

    # remove_hallucination_loops: убирает зацикленные повторы (> max_repeat).
    segs = [{"text": "ага", "start": 0, "end": 1} for _ in range(5)]
    segs += [{"text": "нормально", "start": 5, "end": 7}]
    cleaned = worker.remove_hallucination_loops(segs, max_repeat=3)
    assert all(s["text"] != "ага" for s in cleaned)
    assert any(s["text"] == "нормально" for s in cleaned)

    # _single_speaker_align: фолбэк без диаризации.
    aligned = worker._single_speaker_align(
        [{"text": " тест ", "start": 0, "end": 2}]
    )
    assert aligned[0]["speaker"] == "Спикер_1" and aligned[0]["text"] == "тест"


def test_fastapi_endpoints(monkeypatch):
    """Проверяем /health и /prompts через TestClient (без Redis/ML)."""
    from fastapi.testclient import TestClient
    from app.main import app

    client = TestClient(app)

    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and "whisper_model" in body

    r = client.get("/prompts")
    assert r.status_code == 200
    keys = {p["key"] for p in r.json()["prompts"]}
    assert "prompt_1" in keys

    r = client.get("/report/summary")
    assert r.status_code == 200
    assert "task_success_rate_pct" in r.json()

    r = client.get("/report/export.csv")
    assert r.status_code == 200
    assert "processing_time_sec" in r.text


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main.settings, "API_TOKEN", "")
    monkeypatch.setattr(main.settings, "CORS_ORIGINS", [])
    return TestClient(main.app)


def test_repeated_uploads_are_isolated(client, tmp_path, monkeypatch, job_store):
    monkeypatch.setattr(main.settings, "UPLOAD_DIR", tmp_path)
    queued = []
    for payload in (b"first recording", b"second recording"):
        response = client.post("/upload", files={"file": ("voice.ogg", payload)}, data={"prompt": "prompt_1"})
        assert response.status_code == 200
        queued.append(response.json()["task_id"])
    first, second = [Path(job_store.get(task_id)["payload"]) for task_id in queued]
    assert first.parent != second.parent
    assert first.read_bytes() == b"first recording"
    assert second.read_bytes() == b"second recording"
    assert first.parent.name == queued[0]


def test_upload_errors_do_not_leave_partial_files(client, tmp_path, monkeypatch):
    monkeypatch.setattr(main.settings, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(main.settings, "MAX_UPLOAD_BYTES", 3)
    response = client.post("/upload", files={"file": ("voice.ogg", b"large")}, data={"prompt": "prompt_1"})
    assert response.status_code == 413
    assert not list(tmp_path.iterdir())
    response = client.post("/upload", files={"file": ("voice.ogg", b"x")}, data={"prompt": "invalid"})
    assert response.status_code == 422
    assert not list(tmp_path.iterdir())


def test_style_classification_can_run_without_summary(monkeypatch):
    from app import worker

    classification = {"label": 1, "style": "официальный", "confidence": 0.83, "model": "rubert-tiny2"}
    monkeypatch.setattr(worker.settings, "STYLE_SUMMARY_ENABLED", False)
    monkeypatch.setattr(worker, "classify_text", lambda text: classification)
    monkeypatch.setattr(worker, "generate_summary", lambda *args: pytest.fail("Ollama should be skipped"))

    note, result, summary_prompt = worker.analyze_transcript("Отчёт представлен комиссии.", "style_classifier")

    assert result == classification
    assert summary_prompt is None
    assert "rubert-tiny2" in note


def test_missing_classifier_is_explicit(client, tmp_path, monkeypatch):
    monkeypatch.setattr(main.settings, "CLASSIFIER_MODEL", tmp_path / "missing.joblib")
    response = client.post("/upload", files={"file": ("voice.ogg", b"audio")}, data={"prompt": "style_classifier"})
    assert response.status_code == 503
    health = client.get("/health").json()
    assert health["classifier_ready"] is False and health["classifier_model"] is None


def test_speaker_markup_does_not_bypass_russian_speech_check(tmp_path):
    assert strip_transcript_markup("[Спикер_1] 00:00 hello world\n[Спикер_2] 01:05:12 test") == "hello world\ntest"
    with pytest.raises(ValueError, match="русскоязычной речи"):
        classify_text("[Спикер_1] 00:00 hello world", tmp_path / "unused.joblib")


@pytest.mark.parametrize("route,method", [("/health", "get"), ("/report/runs", "get"),
                                         ("/report/export.csv", "get"), ("/status/example", "get"),
                                         ("/cancel/example", "post"), ("/upload", "post")])
def test_api_token_protects_all_operations(client, monkeypatch, route, method):
    monkeypatch.setattr(main.settings, "API_TOKEN", "review-token")
    assert getattr(client, method)(route).status_code == 401
    assert getattr(client, method)(route, headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/health", headers={"Authorization": "Bearer review-token"}).status_code == 200
    assert client.get("/").status_code == 200


def test_remote_access_and_cross_origin_rejected(client):
    assert client.post("/upload", headers={"Origin": "https://untrusted.example"}).status_code == 403
    remote = TestClient(main.app, client=("192.0.2.1", 4321))
    assert remote.get("/report/runs").status_code == 403
    assert client.get("/report/runs", headers={"Host": "untrusted.example"}).status_code == 403


def test_explicit_cross_origin_preflight(client, monkeypatch):
    monkeypatch.setattr(main.settings, "API_TOKEN", "review-token")
    # CORSMiddleware holds its configured origins, so same-origin preflight
    # is not needed; unauthorized cross-origin requests must still be denied.
    response = client.options("/upload", headers={"Origin": "https://untrusted.example",
                                                  "Access-Control-Request-Method": "POST"})
    assert response.status_code == 403


def test_filename_cannot_escape_upload_directory():
    assert main._safe_name("../../secret.wav") == "secret.wav"
    assert main._safe_name(r"C:\temp\secret.wav") == "secret.wav"
    assert main._safe_name("..") == "upload"


def test_whisper_cache_tracks_audio_content(tmp_path, monkeypatch):
    audio, cache = tmp_path / "audio.wav", tmp_path / "cache.json"
    audio.write_bytes(b"old audio")
    cache.write_text(json.dumps({"segments": [{"text": "stale"}]}))
    # CPU transcription and caching must work in the audio extra without PyTorch.
    monkeypatch.setitem(sys.modules, "torch", None)
    calls = []

    def transcribe(*args, **kwargs):
        assert args[1] == "cpu"
        calls.append(audio.read_bytes())
        return [{"text": audio.read_bytes().decode()}], {}

    monkeypatch.setattr(worker, "_run_whisper_once", transcribe)
    assert worker.run_whisper(audio, cache)[0][0]["text"] == "old audio"
    worker.run_whisper(audio, cache)
    assert len(calls) == 1
    audio.write_bytes(b"new audio")
    assert worker.run_whisper(audio, cache)[0][0]["text"] == "new audio"
    assert len(calls) == 2


def test_same_filename_does_not_overwrite_obsidian_notes(tmp_path, monkeypatch):
    monkeypatch.setattr(worker.settings, "ENABLE_DIARIZATION", False)
    monkeypatch.setattr(worker.settings, "OBSIDIAN_VAULT", tmp_path / "vault")
    monkeypatch.setattr(worker, "convert_to_wav", lambda path: path)
    monkeypatch.setattr(worker, "check_audio_duration", lambda path: 6)
    monkeypatch.setattr(worker, "run_whisper", lambda *args: (
        [{"text": "тестовая реплика", "start": 0, "end": 6}], "cpu", {}))
    monkeypatch.setattr(worker, "torch_cuda_report", lambda: {})
    monkeypatch.setattr(worker, "generate_summary", lambda *args: "саммари")
    monkeypatch.setattr(worker, "append_run", lambda record: record)
    context = SimpleNamespace(request=SimpleNamespace(id=None), update_state=lambda **kwargs: None)
    for directory in ("first", "second"):
        audio = tmp_path / directory / "voice.ogg"
        audio.parent.mkdir()
        audio.write_bytes(b"audio")
        result = worker._process_audio(context, str(audio), "prompt_1")
        assert result["metrics"]["processing_time_sec"] >= 0
    notes = list((tmp_path / "vault").rglob("voice_*_*.md"))
    assert len(notes) == 4


def _dataset():
    rows = []
    alphabet = "абвгдежзиклмнопрстуфхцчшэюя"
    for i in range(60):
        suffix = alphabet[i // len(alphabet)] + alphabet[i % len(alphabet)]
        for label, prefix in [(0, "привет друг давай гулять"), (1, "уважаемые коллеги прошу направить отчёт")]:
            rows.append({"text": f"{prefix} слово{suffix}", "label": label,
                         "source_id": f"recording-{i}", "filepath": f"audio/{i}-{label}.wav"})
    return pd.DataFrame(rows)


def test_split_preserves_groups_and_is_reproducible():
    frame = prepare_rows(_dataset())
    first, second = split_dataset(frame), split_dataset(frame)
    assert_disjoint(first)
    assert sum(len(data) for data in first.values()) == len(frame)
    for name, data in first.items():
        assert set(data.source_id) == set(second[name].source_id)
        assert data.label.nunique() == 2


def test_old_overlapping_splits_are_rejected():
    frame = _dataset()
    with pytest.raises(ValueError, match="Пересечение"):
        assert_disjoint({"train": frame, "test": frame.copy()})


def test_conflicting_labels_rejected():
    frame = pd.DataFrame({"text": ["привет как дела", "Привет, как дела?"], "label": [0, 1]})
    with pytest.raises(ValueError, match="противоречащие"):
        prepare_rows(frame)


def test_training_export_inference_and_worker_routing(tmp_path, monkeypatch):
    splits = split_dataset(prepare_rows(_dataset()))
    for name, data in splits.items():
        data.to_parquet(tmp_path / f"{name}.parquet", index=False)
    model = tmp_path / "style.joblib"
    metrics = train_and_export(tmp_path, model)
    assert "macro_f1" in metrics["test"]["model"]
    assert "baseline" in metrics["test"]
    monkeypatch.setattr(main.settings, "CLASSIFIER_MODEL", model)
    monkeypatch.setattr(worker, "generate_summary", lambda text, key: f"summary with {key}")
    for text, expected in [("привет друг давай гулять", 0), ("уважаемые коллеги прошу направить отчёт", 1)]:
        result = classify_text(text)
        assert result["label"] == expected
        assert 0.5 <= result["confidence"] <= 1
        summary, classification, prompt = worker.analyze_transcript(text, "style_classifier")
        assert classification["label"] == expected
        assert prompt == ("prompt_1" if expected else "prompt_2")
        assert "КЛАСС:" in summary
    with pytest.raises(ValueError):
        classify_text("123 ...")

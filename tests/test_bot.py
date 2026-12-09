"""Telegram formatting, network handling, and job admission."""

import os
import asyncio
import time
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("ENABLE_DIARIZATION", "false")

import pytest
from aiogram.exceptions import TelegramNetworkError
from aiogram.methods import GetMe, SendMessage
from starlette.datastructures import Headers
from starlette.formparsers import MultiPartParser

from app.prompts import PROMPTS, get_prompt, render_prompt
from bot import main
from bot.config import BotSettings
from bot import api_client, main


def test_audio_upload_preserves_unicode_filename(monkeypatch):
    async def verify():
        filename = "🎧 ИИ защищают друг друга l ЪFM.mp3"
        request = AsyncMock(return_value={"task_id": "job"})
        monkeypatch.setattr(api_client, "_request", request)
        await api_client.upload_audio(b"sample", filename, "style_classifier", "job")
        payload = request.call_args.kwargs["data"]()
        chunks = []

        async def write(chunk):
            chunks.append(bytes(chunk))

        await payload.write(SimpleNamespace(write=write))

        async def stream():
            yield b"".join(chunks)

        form = await MultiPartParser(Headers(dict(payload.headers)), stream()).parse()
        try:
            assert form["file"].filename == filename
        finally:
            await form.close()

    asyncio.run(verify())

def test_style_classifier_prompt_exists():
    assert "style_classifier" in PROMPTS
    info = PROMPTS["style_classifier"]
    assert info["needs_summary"] is False
    assert "КЛАСС:" in info["text"]


def test_style_classifier_render():
    text = render_prompt("style_classifier", "Привет, как дела?")
    assert "Привет, как дела?" in text
    # плейсхолдеров не осталось
    assert "{" not in text.replace("{transcript}", "")


def test_unknown_prompt_raises():
    try:
        get_prompt("no_such_prompt")
    except KeyError as exc:
        assert "style_classifier" in str(exc)
    else:
        raise AssertionError("ожидался KeyError")


def test_bot_config_defaults():
    from bot.config import BotSettings

    s = BotSettings()
    assert s.DEFAULT_PROMPT == "style_classifier"
    assert s.POLL_INTERVAL_SEC > 0
    assert s.MAX_FILE_SIZE_MB == 20.0
    # без токена validate() должен бросить понятную ошибку
    try:
        s.validate()
    except RuntimeError as exc:
        assert "TELEGRAM_BOT_TOKEN" in str(exc)
    else:
        if not s.TELEGRAM_BOT_TOKEN:
            raise AssertionError("ожидалась RuntimeError без токена")


def test_bot_format_result():
    from bot.main import _format_result

    result = {
        "transcript_preview": "Привет, как дела?",
        "summary_preview": "КЛАСС: бытовое/разговорное",
        "metrics": {"processing_time_sec": 3.2, "processing_ratio": 4.1},
    }
    text = _format_result(result, "style_classifier")
    assert "Привет" in text and "КЛАСС" in text and "3.2" in text


def test_bot_class_and_metrics_survive_long_previews():
    from bot.main import _format_result, MAX_REPLY_LEN

    text = _format_result({
        "classification": {"style": "официальный", "confidence": 0.83, "model": "rubert-tiny2"},
        "metrics": {"duration_min": 8.8, "segments_count": 106,
                    "speakers_count": 1, "diarization_enabled": False,
                    "avg_logprob": -0.433, "whisper_model": "base",
                    "whisper_device": "cuda", "whisper_compute_type": "float16"},
        "transcript_preview": "🎙" * 10000, "summary_preview": "x" * 10000,
        "saved_notes": {"summary": "Встречи/саммари.md"},
    }, "style_classifier")
    assert "официальный" in text and "83.0%" in text
    assert "Модель классификации — RuBERT-tiny2" in text
    assert "Модель распознавания речи — Faster-Whisper base (GPU)" in text
    assert "-0.433" not in text
    assert "Встречи/саммари.md" in text
    assert len(text.encode("utf-16-le")) <= MAX_REPLY_LEN * 2


def test_empty_bot_allowlist_denies_access(monkeypatch):
    from bot import main

    monkeypatch.setattr(main.bot_settings, "ALLOWED_USER_IDS", set())
    assert not main._is_allowed(123)
    monkeypatch.setattr(main.bot_settings, "TELEGRAM_BOT_TOKEN", "test")
    with pytest.raises(RuntimeError, match="BOT_ALLOWED_USER_IDS"):
        main.bot_settings.validate()


@pytest.mark.parametrize("send_results", [False, True])
def test_bot_returns_content_only_when_enabled(tmp_path, monkeypatch, send_results):
    from bot import main

    monkeypatch.setattr(main.bot_settings, "ALLOWED_USER_IDS", {123})
    monkeypatch.setattr(main.bot_settings, "SEND_RESULTS", send_results)
    status = SimpleNamespace(edit_text=AsyncMock())
    message = SimpleNamespace(
        from_user=SimpleNamespace(id=123), chat=SimpleNamespace(id=123),
        message_id=1,
        voice=SimpleNamespace(file_id="voice-id", file_size=10),
        video_note=None, audio=None, video=None, document=None,
        reply=AsyncMock(return_value=status),
    )

    async def download(path, *, destination, **kwargs):
        Path(destination).write_bytes(b"audio")

    bot = SimpleNamespace(get_file=AsyncMock(return_value=SimpleNamespace(file_path="remote.ogg")),
                          download_file=AsyncMock(side_effect=download))
    monkeypatch.setattr(main.api_client, "upload_audio", AsyncMock(return_value="task"))
    monkeypatch.setattr(main.api_client, "reserve_job", AsyncMock(return_value={"job": {
        "id": "task", "state": "RESERVED", "prompt": "style_classifier", "deadline": time.time()+60}}))
    monkeypatch.setattr(main.api_client, "wait_for_task", AsyncMock(return_value={
        "transcript_preview": "secret transcript", "summary_preview": "secret summary"}))
    async def exercise():
        await main.handle_media(message, bot)
        await asyncio.gather(*list(main._background.values()))
    asyncio.run(exercise())
    reply = status.edit_text.call_args.args[0]
    assert ("secret transcript" in reply) is send_results
    assert ("secret summary" in reply) is send_results


def test_startup_retries_get_me_without_logging_request_credentials(monkeypatch, caplog):
    method = GetMe()
    error = TelegramNetworkError(method=method, message="private-token-and-proxy-password")
    expected = object()
    request = AsyncMock(side_effect=[error, error, expected])
    delays = []
    async def sleep(delay):
        delays.append(delay)
    monkeypatch.setattr(main.asyncio, "sleep", sleep)
    monkeypatch.setattr(main.random, "uniform", lambda *args: 1)
    assert asyncio.run(main.retry_telegram(request, object(), method)) is expected
    assert request.await_count == 3
    assert delays == [2, 4]
    assert "private-token-and-proxy-password" not in caplog.text


def test_uncertain_send_is_not_automatically_repeated():
    method = SendMessage(chat_id=1, text="once")
    request = AsyncMock(side_effect=TelegramNetworkError(method=method, message="connection lost"))
    with pytest.raises(TelegramNetworkError):
        asyncio.run(main.retry_telegram(request, object(), method))
    assert request.await_count == 1


def test_retry_wait_can_be_cancelled(monkeypatch):
    method = GetMe()
    request = AsyncMock(side_effect=TelegramNetworkError(method=method, message="offline"))
    async def stop(delay):
        raise asyncio.CancelledError
    monkeypatch.setattr(main.asyncio, "sleep", stop)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(main.retry_telegram(request, object(), method))
    assert request.await_count == 1


@pytest.mark.parametrize("proxy", ["http://host.docker.internal:7890", "socks5://user:pass@host.docker.internal:1080", ""])
def test_proxy_settings_accept_supported_addresses(proxy):
    settings = BotSettings()
    settings.TELEGRAM_BOT_TOKEN = "test-token"
    settings.ALLOWED_USER_IDS = {1}
    settings.API_TOKEN = "test-key"
    settings.TELEGRAM_PROXY_URL = proxy
    settings.validate()


def test_invalid_proxy_error_does_not_expose_credentials():
    settings = BotSettings()
    settings.TELEGRAM_BOT_TOKEN = "test-token"
    settings.ALLOWED_USER_IDS = {1}
    settings.API_TOKEN = "test-key"
    settings.TELEGRAM_PROXY_URL = "https://user:private-password@example.com:not-a-port"
    with pytest.raises(RuntimeError) as error:
        settings.validate()
    assert "private-password" not in str(error.value)


def test_parallel_downloads_keep_admission_order_and_prompt_snapshot(job_store, monkeypatch):
    monkeypatch.setattr(main.bot_settings, "ALLOWED_USER_IDS", {123})
    monkeypatch.setattr(main.bot_settings, "SEND_RESULTS", False)
    monkeypatch.setattr(main, "chat_prompts", {})

    async def exercise():
        release_first, second_uploaded = asyncio.Event(), asyncio.Event()
        admissions = []
        async def reserve(user, chat, message, prompt):
            result = job_store.reserve(f"tg:{user}", f"chat:{chat}", prompt, message_key=f"{chat}:{message}")
            admissions.append(result["job"])
            return result
        async def download(file_id, *, destination, **kwargs):
            if file_id == "first":
                await release_first.wait()
            Path(destination).write_bytes(file_id.encode())
        async def upload(data, filename, prompt, job_id):
            job_store.claim_upload(job_id)
            job_store.ready(job_id, filename, prompt)
            if data == b"second":
                second_uploaded.set()
            return job_id
        monkeypatch.setattr(api_client, "reserve_job", reserve)
        monkeypatch.setattr(api_client, "upload_audio", upload)
        monkeypatch.setattr(api_client, "wait_for_task", AsyncMock(return_value={}))
        bot = SimpleNamespace(
            get_file=AsyncMock(side_effect=lambda key: SimpleNamespace(file_path=key)), download_file=download)
        def message(number, file_id):
            return SimpleNamespace(from_user=SimpleNamespace(id=123), chat=SimpleNamespace(id=456),
                message_id=number, voice=SimpleNamespace(file_id=file_id, file_size=5),
                video_note=None, video=None, audio=None, document=None,
                reply=AsyncMock(return_value=SimpleNamespace(edit_text=AsyncMock())))
        main.chat_prompts[456] = "prompt_1"
        await main.handle_media(message(1, "first"), bot)
        main.chat_prompts[456] = "prompt_2"
        await main.handle_media(message(2, "second"), bot)
        tasks = list(main._background.values())
        try:
            await asyncio.wait_for(second_uploaded.wait(), timeout=3)
            assert [j["prompt"] for j in admissions] == ["prompt_1", "prompt_2"]
            assert not job_store.dispatch()
        finally:
            release_first.set()
            await asyncio.gather(*tasks)
        assert job_store.dispatch()["id"] == admissions[0]["id"]
    asyncio.run(exercise())


def test_queue_time_is_separate_from_execution_time(monkeypatch):
    clock = [0.0]
    fake_loop = SimpleNamespace(time=lambda: clock[0])
    async def sleep(seconds):
        clock[0] += seconds
    states = iter(["PENDING"]*5 + ["PROGRESS", "SUCCESS"])
    async def request(*args, **kwargs):
        return {"state": next(states), "status": "waiting"}
    monkeypatch.setattr(api_client.asyncio, "get_running_loop", lambda: fake_loop)
    monkeypatch.setattr(api_client.asyncio, "sleep", sleep)
    monkeypatch.setattr(api_client, "_request", request)
    cancel = AsyncMock()
    monkeypatch.setattr(api_client, "cancel_task", cancel)
    monkeypatch.setattr(main.bot_settings, "TASK_TIMEOUT_SEC", 2)
    monkeypatch.setattr(main.bot_settings, "QUEUE_TIMEOUT_SEC", 100)
    monkeypatch.setattr(main.bot_settings, "POLL_INTERVAL_SEC", .5)
    monkeypatch.setattr(main.bot_settings, "MAX_POLL_INTERVAL_SEC", .5)
    result = asyncio.run(api_client.wait_for_task("job"))
    assert result["state"] == "SUCCESS"
    cancel.assert_not_awaited()


def test_cancel_request_waits_for_terminal_confirmation(monkeypatch):
    clock = [0.0]
    async def sleep(seconds):
        clock[0] += seconds
    states = iter(["PROGRESS", "PROGRESS", "CANCEL_REQUESTED", "REVOKED"])
    async def request(*args, **kwargs):
        return {"state": next(states), "status": "state"}
    monkeypatch.setattr(api_client.asyncio, "get_running_loop", lambda: SimpleNamespace(time=lambda: clock[0]))
    monkeypatch.setattr(api_client.asyncio, "sleep", sleep)
    monkeypatch.setattr(api_client, "_request", request)
    cancel = AsyncMock(return_value={"state": "CANCEL_REQUESTED"})
    monkeypatch.setattr(api_client, "cancel_task", cancel)
    monkeypatch.setattr(main.bot_settings, "TASK_TIMEOUT_SEC", .5)
    monkeypatch.setattr(main.bot_settings, "POLL_INTERVAL_SEC", 1)
    monkeypatch.setattr(main.bot_settings, "MAX_POLL_INTERVAL_SEC", 1)
    with pytest.raises(api_client.VoiceFlowAPIError, match="REVOKED"):
        asyncio.run(api_client.wait_for_task("job"))
    cancel.assert_awaited_once()

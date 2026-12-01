# VoiceFlow AI

Классификация русскоязычных сообщений: **0 — разговорный, 1 — официальный**.
TF-IDF + LogisticRegression и ансамбль LR + CNN без трансформеров.
Приложение принимает аудио через веб/Telegram: FFmpeg → Faster-Whisper →
классификатор → Ollama → заметки Obsidian.

- [Короткий отчёт для сдачи](DZ_03/Отчёт.md)
- [Ноутбук](DZ_03/model.ipynb)
- [Зафиксированные результаты эксперимента](DZ_03/results.json)

## Обучение и ноутбук

Нужны uv и Python 3.12. Команды выполняются из корня репозитория.
Загрузчик получает пять файлов текстовых аннотаций Balalaika, без аудиоархивов.
Версия источника закреплена для опубликованного эксперимента.

```powershell
uv sync --locked --extra training
uv run --locked --extra training python -m scripts.download_balalaika --revision c39c8215542af39855943c7ca5c8845bd39650f0
uv run --locked --extra training python -m DZ_03.model_pre
uv run --locked --extra training python -m DZ_03.train_classifier
uv run --locked --extra ensemble python -m DZ_03.train_ensemble --epochs 8
```

Базовая модель: `models/style_classifier.joblib`; ансамбль:
`models/ensemble/style_ensemble.joblib`. Отчёт нового запуска записывается в
`models/ensemble/comparison.json` и `comparison.md`. Веса и корпус в Git не входят.

CNN использует CUDA при наличии, иначе CPU; явно выбрать устройство можно через
`--device cpu` или `--device cuda`. Эпоха CNN и вес ансамбля выбираются только по
validation macro-F1, вес LR перебирается от 0 до 1 с шагом 0,05. Test используется
для итоговой оценки. Веса разных запусков не обязаны совпадать на разных GPU;
для сравнения сохраняйте окружение, порядок строк и исходные выборки.

Для сравнения трёх ПК перенесите одни и те же `train.parquet`, `val.parquet`,
`test.parquet` из `data/processed` и `models/style_classifier.joblib`, затем выполните:

```powershell
uv run --locked --extra ensemble python -m DZ_03.train_ensemble --epochs 8 --batch-size 256 --seed 42 --device cuda
```

С каждого ПК сохраните `models/ensemble/comparison.json` и вывод `nvidia-smi`.
Сравнивайте версии одного коммита с тем же `uv.lock`; новые метрики добавляйте в отчёт после проверки.

Для ноутбука установите `uv sync --locked --extra training --extra notebook --extra ensemble`
и выберите kernel из `.venv`. Он использует тот же код обучения, строит confusion
matrix, выводит ошибки по доменам/длине и топ-признаки LR. Сохранённые результаты
от 28 ноября 2026 года находятся в `DZ_03/results.json`; новые запуски не заменяют их автоматически.

## Запуск приложения: Windows и Docker Desktop

Нужны Docker Desktop с Linux-контейнерами/WSL2; для GPU — NVIDIA-драйвер с поддержкой WSL.

```powershell
.\scripts\docker.ps1 -Action init
```

Заполните `.env.docker`:

| Поле | Назначение |
|---|---|
| `VOICEFLOW_API_TOKEN`, `VOICEFLOW_BOT_API_TOKEN` | Два разных API-ключа, создаются помощником |
| `OLLAMA_MODEL` | Имя локальной модели саммаризации |
| `TELEGRAM_BOT_TOKEN`, `BOT_ALLOWED_USER_IDS` | Токен бота и числовые ID пользователей |
| `BOT_SEND_RESULTS=true` | Показывать стиль и фрагменты результата в Telegram |
| `TELEGRAM_PROXY_URL` | Необязательный HTTP/SOCKS-прокси |

Запуск с вебом и папкой Obsidian на Windows; затем загрузка выбранной модели Ollama:

```powershell
.\scripts\docker.ps1 -Action up -LocalVault
.\scripts\docker.ps1 -Action pull-model
```

Для NVIDIA GPU и Telegram вместо первой команды:

```powershell
.\scripts\docker.ps1 -Action up -Gpu -LocalVault -Bot
```

Эквивалент без помощника:

```powershell
docker compose --env-file .env.docker -f docker-compose.yml -f docker-compose.gpu.yml -f docker-compose.storage.yml --profile bot up -d --build
```

При обновлении сохраняйте те же флаги `-Gpu`, `-LocalVault`, `-Bot` или файлы `-f`.
Действия помощника: `rebuild`, `status`, `logs`, `down`. Изменения окружения требуют
пересоздания контейнеров; обычный Restart их не применяет.

Откройте `http://127.0.0.1:8000`, введите веб-ключ и загрузите запись.
В Telegram выберите `style_classifier` через `/prompt`. При `BOT_SEND_RESULTS=false`
бот сообщает только о сохранении. В Obsidian откройте папку `obsidian_vault`.
Класс 0 выбирает `prompt_2`, класс 1 — `prompt_1`; другие роли работают без классификации.

По умолчанию приложение использует LR. Для ансамбля в `.env.docker` задайте
`CLASSIFIER_MODEL=/app/models/ensemble/style_ensemble.joblib` и
`UV_EXTRAS="audio ensemble"`, затем пересоберите worker. Ансамбль предсказывает на CPU.
Whisper на GPU использует дополнение `cuda`, которое подключает GPU Compose;
NeMo и WhisperX выключены по умолчанию.

Без Docker нужны FFmpeg, Redis и Ollama, а настройки берутся из `.env.example`.
Запустите каждый процесс в отдельном терминале:

```powershell
uv run --locked uvicorn app.main:app --host 127.0.0.1 --port 8000
uv run --locked --extra audio celery -A app.worker.app worker --loglevel=info --pool=solo --concurrency=1 --prefetch-multiplier=1
uv run --locked python -m bot.main
```

Для worker с ансамблем добавьте `--extra ensemble` и настройте `CLASSIFIER_MODEL` в `.env`.

## Эксплуатация и данные

Redis задаёт общий FIFO для веба и Telegram: до 3 задач пользователя и 20 задач сервиса,
интервал приёма 3 секунды. По умолчанию загрузка ограничена 180 секундами, ожидание —
3600, обработка — 900; аудио — 600 секундами. Все параметры находятся в `.env.example`.
`/queue` показывает задачи, `/cancel <номер>` запрашивает отмену. Статус
`CANCEL_REQUESTED` означает запрос, `REVOKED` — подтверждённую остановку.
После перезапуска бота уведомления не восстанавливаются; результаты остаются в Obsidian.

- Обработка локальная; Telegram хранит исходные сообщения у себя. Для локального ввода используйте веб.
- API опубликован на `127.0.0.1:8000`, Redis и Ollama остаются внутри Docker-сети.
- Бот требует allowlist и отдельный API-ключ; передача результатов разрешается `BOT_SEND_RESULTS`.
- Исходники/кэш завершённых задач удаляются через `UPLOAD_RETENTION_HOURS` (24 часа); заметки сохраняются.
- Загружайте только доверенные `.joblib`. Данные, веса, `.env`, медиа и рабочие отчёты исключены из Git.

Если заметки ранее хранились во внутреннем Docker volume, перед переходом на `-LocalVault`
скопируйте их в пустую папку `obsidian_vault` командой
`docker compose --env-file .env.docker cp worker:/app/obsidian_vault/. ./obsidian_vault`.
`down -v` удаляет тома с данными.

Диагностика GPU: `python -m app.gpu_check` внутри worker. Проверяйте фактическое
устройство Whisper и признак fallback в результате. При ошибках PyAV/CTranslate2
пересоберите worker из текущего Dockerfile. Если Telegram недоступен из Docker,
настройте прокси через `host.docker.internal` и порт вашего прокси.

## Необязательный TTS

TTS-аугментация не входит в опубликованные результаты. Код сохранён для отдельного
сравнения на неизменных validation/test:

```powershell
uv run --locked --extra training --extra tts-windows python -m scripts.tts_synth --help
uv run --locked --extra training python -m DZ_03.compare_experiments --synthetic data/tts/run1/manifest.csv
```

Для другого TTS-движка используйте `scripts/tts-command.windows.example.json`.

## Проверки и сдача

```powershell
uv lock --check
uv run --locked --extra ensemble pytest -q
git diff --check
git status --short
```

Тесты сгруппированы в пяти файлах: приложение, бот, аудио, обучение и очередь.
Они не требуют работающих внешних сервисов. Без дополнения `audio` пропускается
проверка настоящего декодирования; без `ensemble` — проверки PyTorch.

В коммит включаются код, тесты, конфигурации, `uv.lock`, README, короткий отчёт и один
JSON результатов. Перед коммитом проверьте `git diff --cached`.
После push в публичный репозиторий прикрепите в ЛМС ссылку на
[отчёт в main](https://github.com/Mortelnik/ubiquitous-enigma/blob/main/DZ_03/%D0%9E%D1%82%D1%87%D1%91%D1%82.md)
и проверьте её без входа в GitHub.

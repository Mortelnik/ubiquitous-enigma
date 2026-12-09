# VoiceFlow AI

Telegram-бот распознаёт русскую речь и определяет её стиль — **разговорный** или **официальный**. Для распознавания используется Faster-Whisper. Стиль определяет **RuBERT-tiny2**, выбранный по macro-F1 на валидации. Краткое содержание через Ollama можно включить отдельно.

- [Итоговый ноутбук](DZ_03/model.ipynb) содержит обучение, результаты и разбор ошибок.
- [Метрики и параметры эксперимента](DZ_03/final_results.json) сохранены в JSON.
- [Автоматическая расшифровка демоаудио](DZ_03/demo_transcript.md) открывается без бота.

## Быстрый запуск

Нужны Git, Docker с Compose v2 на x86-64, Telegram-токен и папка с обученной моделью. В Windows запустите Docker Desktop с Linux-контейнерами. На Linux или ВМ используйте Docker Engine с плагином Compose. Для первого прогона достаточно режима CPU.

```sh
git clone https://github.com/Mortelnik/ubiquitous-enigma.git
cd ubiquitous-enigma
```

Берите коммит, по которому сдаёте проект. Поместите **всю папку** RuBERT из полного запуска ноутбука в `models/final_eval/rubert_tiny2`. В ней должны быть `config.json`, `model.safetensors`, `tokenizer.json` и сопутствующие файлы токенизатора. Веса исключены из Git. Для переноса на другой компьютер скопируйте папку с рабочего компьютера или выгрузите её из Colab после обучения.

Скопируйте шаблон в `.env.docker`. В PowerShell используйте `Copy-Item .env.docker.example .env.docker`, в Bash — `cp .env.docker.example .env.docker`. Заполните четыре поля:

| Переменная | Значение |
|---|---|
| `TELEGRAM_BOT_TOKEN` | Токен бота из BotFather |
| `BOT_ALLOWED_USER_IDS` | Числовые Telegram ID участников через запятую |
| `VOICEFLOW_API_TOKEN` | Длинный случайный ключ веб-интерфейса |
| `VOICEFLOW_BOT_API_TOKEN` | Другой длинный случайный ключ для связи бота с API |

Шаблон уже выбирает RuBERT, возвращает результаты в Telegram и отключает краткое содержание в режиме классификации. Это позволяет выполнить демонстрацию без скачивания модели Ollama.

```sh
docker compose --env-file .env.docker -f docker-compose.yml -f docker-compose.storage.yml --profile bot up -d --build
docker compose --env-file .env.docker -f docker-compose.yml -f docker-compose.storage.yml --profile bot ps
docker compose --env-file .env.docker -f docker-compose.yml -f docker-compose.storage.yml --profile bot logs --tail 60 -f bot worker
```

Отправьте боту `/status`, затем короткое голосовое. Ответ должен назвать **стиль речи**, **модель классификации** и **модель распознавания**, а также показать фрагмент расшифровки. Полные заметки находятся в `obsidian_vault/Встречи`. На первом голосовом Whisper может скачивать веса. Успешный запуск проверьте заранее.

Для GPU добавьте `-f docker-compose.gpu.yml` **перед** `-f docker-compose.storage.yml` во все команды. На Windows нужен NVIDIA-драйвер с поддержкой WSL2. На Linux Docker должен видеть GPU. Faster-Whisper использует CUDA, а RuBERT выполняет классификацию на CPU.

### ВМ в Yandex Cloud

Создайте Linux-ВМ x86-64, войдите по SSH и установите Docker Engine с Compose. Дальше используйте те же команды для CPU. Скопируйте на ВМ каталог весов, заполните `.env.docker` на самой ВМ и проверьте доступ из контейнеров к Telegram и Hugging Face. Запускайте только один экземпляр бота на один токен, чтобы два процесса не конкурировали за Telegram polling. Для бота входящий веб-порт не требуется. API уже привязан к `127.0.0.1:8000`; если нужен веб-интерфейс, используйте SSH-туннель `ssh -L 8000:127.0.0.1:8000 user@vm`.

### Краткое содержание, прокси и диагностика

- **Краткое содержание.** Включите `STYLE_SUMMARY_ENABLED=true`. Если Ollama уже работает на Windows, задайте `OLLAMA_HOST=http://host.docker.internal:11434` и укажите фактически установленную `OLLAMA_MODEL`. Для Ollama внутри Compose оставьте `OLLAMA_HOST=http://ollama:11434` и скачайте выбранную модель командой `docker compose --env-file .env.docker exec ollama ollama pull ИМЯ_МОДЕЛИ`. Роли краткого содержания из `/prompt` также используют Ollama.
- **Telegram через прокси.** Параметр `TELEGRAM_PROXY_URL` принимает адрес работающего HTTP- или SOCKS-прокси. В Docker Desktop для прокси на Windows используйте `host.docker.internal` и его порт. Проверяйте отдельно доступ к Telegram из контейнера бота и загрузку модели Whisper из worker.
- **Переключение классификатора.** В `.env.docker` поменяйте `CLASSIFIER_MODEL` и `UV_EXTRAS`. Для LR используйте `/app/models/style_classifier.joblib` и `audio`, для ансамбля — `/app/models/ensemble/style_ensemble.joblib` и `"audio ensemble"`, для RuBERT — значения из шаблона.
- **Изменение окружения.** Повторите команду `up` с теми же файлами Compose, добавив `--force-recreate`. При изменении `UV_EXTRAS` требуется `--build`. Обычный рестарт не перечитывает `.env.docker`.
- **Проверка модели.** В успешном ответе бот показывает фактическую модель. Последнюю запись worker можно проверить командой ниже.

```sh
docker compose --env-file .env.docker exec -T worker python -c "from app.reporting import read_runs; rows=read_runs(1); print(rows[0].get('classification') if rows else 'Нет завершённых обработок')"
```

## Воспроизведение эксперимента

На локальном компьютере установите uv и Python 3.12. Из корня проекта выполните:

```sh
uv sync --locked --extra training --extra ensemble --extra notebook --extra rubert
uv run --locked --extra training python -m scripts.download_balalaika --revision c39c8215542af39855943c7ca5c8845bd39650f0
uv run --locked --extra training python -m DZ_03.model_pre
```

Затем откройте `DZ_03/model.ipynb` с ядром из `.venv` и выполните ячейки обучения. Для RuBERT и CNN предпочтительна CUDA. Ноутбук экспортирует веса в `models/final_eval`. В Colab подготовка данных вынесена в отдельную ячейку. Источник, версия данных, общие выборки, сравнение моделей и метрики приведены в ноутбуке.

Для проверки кода:

```sh
uv lock --check
uv run --locked --extra ensemble --extra audio pytest -q
git diff --check
```

## Перед сдачей

1. Сверьте кейс и состав в таблице команды и заполните вклад участников в разделе «Итоги» ноутбука.
2. Зафиксируйте итоговый коммит и укажите его в разделе «Итоги» рядом со ссылкой на код сервера. Базовый коммит кода обучения указан отдельно.
3. Откройте итоговый `.ipynb` в Colab, предоставьте доступ по ссылке и проверьте её без входа. Приложите исходное аудио или ссылку с доступом на просмотр. Полная автоматическая расшифровка уже есть в ноутбуке.
4. На защите покажите сравнение моделей, одну ошибку и отправку короткого голосового. Покажите расшифровку и имя RuBERT в ответе.

В Git входят исходники, шаблоны, ноутбук и результаты. Токены, наборы данных, веса, исходное аудио и рабочие заметки хранятся отдельно.

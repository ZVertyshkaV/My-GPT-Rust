# Vertyshka_AI: одна кнопка запуска обучения в Google Colab

## Запуск

1. Открой [Vertyshka_AI_Colab.ipynb в Google Colab](https://colab.research.google.com/github/ZVertyshkaV/My-GPT-Rust/blob/main/Vertyshka_AI_Colab.ipynb).
2. Выбери **Среда выполнения → Сменить тип среды выполнения → GPU**. Для FULL 100M нужен совместимый NVIDIA GPU с достаточной свободной видеопамятью.
3. Выполни единственную Code-ячейку. На экране появится панель.
4. Укажи **число новых шагов** (по умолчанию 5 000), выбери темы Wikipedia и нажми **START — подготовить и обучать**.
5. Разреши доступ к Google Drive, когда Colab его запросит.

До нажатия START ноутбук только показывает интерфейс: репозиторий не клонируется, файлы не скачиваются, Rust/CUDA не компилируются и обучение не начинается.

## Что запускает START

Последовательность выполняется автоматически в одном запуске:

1. Проверяет NVIDIA GPU, `nvidia-smi`, `nvcc`, CUDA capability и доступную VRAM. При отсутствии GPU/CUDA или недостатке памяти запуск прекращается; CPU fallback запрещён.
2. Клонирует актуальную ветку `main` и записывает исходный commit в лог.
3. Устанавливает stable Rust через rustup, только если `rustc` отсутствует, и проверяет версию компилятора. Проверяет пять основных UTF-8-корпусов: `rus_corpus.txt`, `rust_corpus.txt`, `agent_corpus.txt`, `math_corpus.txt`, `eng_corpus.txt`. Русский и Rust-корпуса при отсутствии или непригодности автоматически собираются через `prepare_data.py` из RusLit и публичных Rust-репозиториев. Для трёх небольших доменов используются проверенные файлы из Drive или репозитория.
4. Проверяет встроенный `knowledge_corpus.txt` и загружает выбранные тематические статьи русской Википедии. У каждой загруженной статьи остаётся отдельный JSON с revision, oldid, ссылкой на историю авторов, лицензией CC BY-SA и SHA256. Текст всех загруженных статей собирается в `wiki_live_generated.txt`.
5. Собирает native CUDA kernels и Rust FULL 100M trainer.
6. Создаёт или проверяет MorphBPE v6 (`tokens_v6.txt` и `vocab_v6.txt`) и fingerprint. Только совместимый checkpoint используется для продолжения. Повреждённые или несовместимые веса не перезаписываются: checkpoint и sidecar-файлы архивируются в Drive.
7. Выполняет CUDA self-test. При неуспехе обучение не запускается.
8. Запускает родной Rust/CUDA trainer с параметром `--train-steps N`. Обучение использует все пять основных доменов, встроенную Wikipedia, собранные live Wikipedia-статьи и доступную локальную память. Новые Wikipedia-статьи, загруженные в этом запуске, включаются в sampler.

Это native Rust FULL 100M pipeline. Ноутбук не использует legacy `train_torch.py` и не смешивает его v5 tokenizer с MorphBPE v6 модели.

## Число шагов и возобновление

Поле «Новых шагов» — это количество дополнительных optimizer steps, а не абсолютный global step. Например, если checkpoint сейчас на шаге 1 500 и выбрано 5 000, целью станет global step 6 500. Для Colab фиксированное число шагов соблюдается точно: validation продолжает считаться, но ранняя остановка и откат на старый best-checkpoint отключены, чтобы не уменьшать global step.

Checkpoint FULL 100M:
`MyDrive/Vertyshka_AI/brain_v7_100m.bin`

Rust trainer записывает checkpoint каждые 25 шагов прямо в Google Drive, а также при штатном завершении/остановке. После отключения Colab снова открой ноутбук, выполни ячейку, выбери число дополнительных шагов и нажми START: обучение продолжится с сохранённого global step, если fingerprint токенизатора совпадает.

## Остановка и журнал

**STOP + сохранить** создаёт stop-сигнал в папке Drive. Rust-тренер завершает текущий шаг и записывает checkpoint; остановка не должна убивать процесс посреди записи.

Журнал:
`MyDrive/Vertyshka_AI/training.log`

Кнопки **GPU** и **Checkpoint** показывают текущее состояние. Кнопка очистки убирает содержимое экранного окна логов; файл журнала на Drive не очищается.

## Что хранится на Google Drive

В `MyDrive/Vertyshka_AI/` находятся:

- пять основных `*_corpus.txt` файлов;
- `knowledge_corpus.txt`, `knowledge_sources.json`;
- `live_knowledge/<theme>/*.json` — статьи Википедии с атрибуцией;
- `wiki_live_generated.txt` — plain-text training stream для загруженных статей;
- `tokens_v6.txt`, `vocab_v6.txt` и `.tok` token cache;
- `brain_v7_100m.bin` и резервные/архивные checkpoint;
- `training.log`.

Не загружай checkpoint и большие корпуса в обычные Git blobs. Они остаются в Drive.

## Диагностика и ограничения

| Ситуация | Поведение |
|---|---|
| Не выбран GPU runtime | START останавливается с сообщением о недоступности NVIDIA GPU. |
| Не найден `nvcc` или CUDA/cuBLAS | Подготовка прекращается; незаметного CPU fallback нет. |
| Свободно менее 12 GiB VRAM | START прекращается до компиляции и обучения. |
| Нет `rus_corpus.txt` или `rust_corpus.txt` | `prepare_data.py` собирает отсутствующий/непригодный корпус из открытых источников. |
| Нет `agent_corpus.txt`, `math_corpus.txt` или `eng_corpus.txt` ни в Drive, ни в `main` | Запуск прекращается и указывает отсутствующее имя файла. |
| Checkpoint не совпадает с текущим MorphBPE v6 | Старый checkpoint и связанные файлы архивируются; модель создаётся заново. |
| CUDA self-test не прошёл | Trainer не запускается. |
| Colab runtime отключился | Повтори запуск ноутбука и нажми START; продолжение возможно с последнего корректно записанного checkpoint. |

GitHub Actions может проверить синтаксис Python, Rust-компиляцию и unit tests, но не может подтвердить длительное обучение на конкретном Colab GPU. Реальный GPU smoke test и качество модели требуют запуска в Colab.

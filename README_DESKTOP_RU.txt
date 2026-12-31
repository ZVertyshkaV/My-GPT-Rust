VERTYSHKA_AI 1.0.1 — WINDOWS / POWERSHELL
==========================================

Файлы
-----
Vertyshka_AI.exe — основное графическое Windows-приложение; Rust/CUDA-движок
встроен внутрь как ресурс и автоматически извлекается в локальный кеш при
старте. В папке приложения не нужен второй gpt_cuda.exe. Рядом обязательны
vert_cuda_kernels.dll (native CUDA kernels), словари, корпуса/checkpoint и CUDA
Runtime + cuBLAS DLL. Windows-сборка требует nvcc из CUDA Toolkit.

Скачать готовую Windows-сборку
-------------------------------
После успешного запуска workflow открой GitHub → Actions → "Vertyshka_AI
Windows x64 build" → последний успешный запуск → Artifacts → скачай один из
артефактов Vertyshka_AI-Windows-x64-POCKET, Vertyshka_AI-Windows-x64-FULL
или Vertyshka_AI-Windows-x64-100M. 100M — отдельный профиль с 13 слоями,
D=768, F=2048 и checkpoint brain_v7_100m.bin. Распакуй архив целиком в отдельную папку и запусти
Start_Vertyshka_AI.ps1 из PowerShell 7. В архив входит один Vertyshka_AI.exe со встроенным движком, словари и
PowerShell-скрипты; checkpoint и учебные корпуса не включены. Нужен CUDA
Toolkit с cuBLAS, доступный через CUDA_PATH или PATH.

При запуске `Start_Vertyshka_AI.ps1` автоматически запускается `Import_Vertyshka_Weights.ps1`.
Он ищет checkpoint в папке приложения, рядом с ней, в Downloads/Desktop/Documents и
в дополнительной папке `VERTYSHKA_WEIGHTS_DIR`. Найденные веса копируются в папку
приложения с проверкой размера; оригинал сохраняется. Скрипт не перезаписывает
существующий checkpoint. Для 100M подходит `brain_v7_100m.bin`; если его нет,
будет найден `brain_v6_full.bin` для безопасного warm-start.

Сборка и запуск — PowerShell 7
------------------------------
Открой PowerShell 7 в корневой папке репозитория:

    Set-ExecutionPolicy -Scope Process Bypass -Force

Собрать основную FULL 100M и запустить (по умолчанию):

    .\build_desktop.ps1

Собрать совместимую FULL 50M:

    .\build_desktop.ps1 -Full

Собрать компактную POCKET 50M:

    .\build_desktop.ps1 -Pocket

Запустить готовую сборку; при отсутствии exe или несовпадении режима будет
автоматическая пересборка:

    .\Start_Vertyshka_AI.ps1

Принудительная пересборка основной FULL 100M:

    .\Start_Vertyshka_AI.ps1 -Model100M -Rebuild

Принудительная пересборка POCKET:

    .\Start_Vertyshka_AI.ps1 -Pocket -Rebuild

Запуск FULL 50M:

    .\Start_Vertyshka_AI.ps1 -Full

Запуск FULL 100M:

    .\Start_Vertyshka_AI.ps1 -Model100M

Если в папке есть vertyshka-build-mode.txt, лаунчер сохраняет профиль готового артефакта. В чистом исходном checkout без файла режима профиль по умолчанию — FULL 100M. Для смены режима используй -Pocket, -Full или -Model100M.

Ни один BAT/CMD-лаунчер не требуется. Сборку выполняют PowerShell-скрипты.

Требования
----------
- Windows 10/11 x64 и PowerShell 7.
- Rust stable MSVC x64 (rustc в PATH).
- NVIDIA-драйвер и CUDA Toolkit с Runtime и cuBLAS DLL.
- C# compiler: .NET Framework 4.8 Developer Pack или Visual Studio Build Tools
  с .NET desktop build tools.
- Словари vocab_v5.txt и tokens_v5.txt.
- Для raw обучения: UTF-8 rus_corpus.txt и rust_corpus.txt.
- Для диалогового SFT: локальный sft.jsonl в формате messages JSONL. Шаблон примера: sft.example.jsonl (скопируй в sft.jsonl и расширь).
- Checkpoint не входит в Git: brain_v6.bin (POCKET), brain_v6_full.bin (FULL 50M)
  или brain_v7_100m.bin (FULL 100M). Для первого Windows 100M запуска нужен
  brain_v6_full.bin (50M FULL): GUI безопасно переносит веса в новый checkpoint,
  сбрасывает Adam state и не меняет исходный 50M файл.

Если веса лежат в другой папке, укажи её перед запуском:

    $env:VERTYSHKA_WEIGHTS_DIR = 'D:\\MyModels'
    .\\Start_Vertyshka_AI.ps1

Также можно выполнить поиск вручную:

    .\\Import_Vertyshka_Weights.ps1 -Mode 100M -SearchRoot 'D:\\MyModels'

Чтобы после проверенного копирования удалить исходник, добавь `-MoveSource` к
ручному запуску импортера. Автоматический запуск всегда сохраняет оригинал.

SFT и чат
---------
Скопируй пример и расширь его своими качественными диалогами:

    Copy-Item .\sft.example.jsonl .\sft.jsonl

Создай/проверь формат sft.jsonl: одна строка на диалог, например:

    {"messages":[{"role":"user","content":"Что такое Rust?"},{"role":"assistant","content":"Rust — системный язык программирования."}]}

В окне приложения нажми «Диалоговое SFT · 1000» или введи:

    sft sft.jsonl 1000

Перед SFT создаётся резервная копия исходного checkpoint. Для отката нажми
«Откатить последнее SFT» или введи `/откат-sft`.

После обучения обычный текст в окне отправляется через шаблон ролей assistant.
Для raw completion используй команду «сгенерируй <текст>».

Локальный API и инструменты
---------------------------
Введи в окне приложения:

    api 8000

Сервер доступен только на localhost:
    http://127.0.0.1:8000/v1/chat/completions

Проверка из PowerShell:

    Invoke-RestMethod http://127.0.0.1:8000/health

Остановка:

    Invoke-RestMethod -Method Post http://127.0.0.1:8000/admin/shutdown

Инструменты ограничены папкой workspace рядом с приложением: просмотр файлов,
чтение/запись небольших текстовых файлов, системная информация и открытие файла
в Notepad. Произвольные PowerShell/CMD команды не исполняются. API пока не
поддерживает streaming/SSE, embeddings, images и произвольные пользовательские
function schemas; запросы обслуживаются последовательно.

Ограничение проверки
--------------------
Windows CI собирает три отдельные конфигурации: POCKET, FULL 50M и FULL 100M.
Фактическую работу на пользовательской GTX 1650 нужно подтвердить отдельно.
GTX 1650 (4 GB) не имеет Tensor Cores и будет использовать FP32 SGEMM.
100M — основной профиль репозитория и Colab T4; на GTX 1650 он может
работать медленнее и потреблять больше системной памяти. Для старого ПК
оставлены совместимые варианты POCKET/FULL 50M.

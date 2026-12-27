VERTYSHKA_AI 1.0.1 — WINDOWS / POWERSHELL
==========================================

Что собирается
--------------
Vertyshka_AI.exe — графическое Windows-приложение.
gpt_cuda.exe — отдельный Rust/CUDA-движок, который запускается GUI.
Это два exe-файла. Для работы рядом также нужны словари, файлы корпуса/checkpoint
и установленные CUDA Runtime + cuBLAS DLL. Один самодостаточный exe пока не создаётся.

Подготовка
----------
1. Скачай или клонируй репозиторий.
2. Установи Rust stable для MSVC x64 (нужен rustc в PATH).
3. Установи NVIDIA-драйвер и CUDA Toolkit с Runtime и cuBLAS.
4. Установи .NET Framework 4.8 Developer Pack либо Visual Studio Build Tools
   с компонентом C# compiler / .NET desktop build tools.
5. Проверь, что рядом с исходником есть vocab_v5.txt и tokens_v5.txt.
6. Для обучения добавь UTF-8 файлы rus_corpus.txt и rust_corpus.txt.
   Checkpoint модели хранится отдельно: brain_v6.bin (POCKET) или
   brain_v6_full.bin (FULL). Эти файлы не входят в Git.

Сборка и запуск — только PowerShell 7
-------------------------------------
Открой PowerShell 7 в корневой папке репозитория:

    Set-ExecutionPolicy -Scope Process Bypass -Force

Обычная сборка POCKET и запуск:

    .\build_desktop.ps1

Сборка FULL и запуск:

    .\build_desktop.ps1 -Full

Запуск уже собранного POCKET приложения; если exe отсутствует или был собран
в другом режиме, скрипт автоматически пересоберёт нужный вариант:

    .\Start_Vertyshka_AI.ps1

Запуск FULL:

    .\Start_Vertyshka_AI.ps1 -Full

Принудительная пересборка перед запуском:

    .\Start_Vertyshka_AI.ps1 -Rebuild

Скрипты не вызывают cmd.exe и не используют BAT-файлы. Сборка компилирует
Rust-движок в gpt_cuda.exe, затем C# GUI в Vertyshka_AI.exe.

Что будет видно при ошибке
--------------------------
Если не найден rustc, CUDA Runtime/cuBLAS DLL или csc.exe, PowerShell-скрипт
останавливается с понятным сообщением. nvidia-smi сам по себе не подтверждает,
что установлен CUDA Toolkit с cuBLAS.

Ограничение проверки
--------------------
Исходники и PowerShell-скрипты обновлены в GitHub, но Windows EXE здесь не собран:
для фактической компиляции и запуска нужны Windows x64, Rust MSVC, C# compiler
и установленный CUDA Toolkit. После локальной сборки сначала проверь, что в логе
движка указано имя NVIDIA GPU; CUDA-сборка не должна молча переключаться на CPU.

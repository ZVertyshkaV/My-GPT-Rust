# Colab для Vertyshka_AI (Rust)

1. Открой `Vertyshka_AI_Colab.ipynb` в Google Colab.
2. В Colab → Secrets добавь `GITHUB_TOKEN` с минимальным правом **Contents: Read-only** для приватного `ZVertyshkaV/My-GPT-Rust`; разреши доступ ноутбуку.
3. Включи GPU в Runtime → Change runtime type → T4 GPU (если доступен).
4. Запускай ячейки сверху вниз. Ноутбук синхронизирует `main`, подключает Drive и проверяет окружение.

## Важное ограничение
Текущий README проекта указывает Windows 10/11 x64, MSVC и CUDA Runtime/cuBLAS DLL. Google Colab работает на Linux. Поэтому этот первый ноутбук **не запускает обучение** и намеренно не вызывает `train.py`: README отдельно предупреждает, что `train.py` — другая PyTorch-модель с несовместимыми весами. Следующая инженерная задача — портировать/проверить Rust CUDA backend на Linux, затем добавить сборку, тесты, запуск обучения и сохранение Rust checkpoint в Drive.

Корпуса положи в `MyDrive/Vertyshka_AI/` под именами `rus_corpus.txt` и `rust_corpus.txt`. Не загружай checkpoint или корпуса в GitHub.

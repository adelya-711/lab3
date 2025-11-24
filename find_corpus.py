# find_corpus.py
import os

print(" Поиск файла корпуса...")

# Проверим разные возможные пути
possible_paths = [
    "data/raw/corpus_preproc.jsonl",
    "../data/raw/corpus_preproc.jsonl",
    "../../data/raw/corpus_preproc.jsonl",
    "corpus_preproc.jsonl"
]

found = False
for path in possible_paths:
    if os.path.exists(path):
        print(f" Файл найден: {path}")
        print(f"   Полный путь: {os.path.abspath(path)}")
        found = True
        break

if not found:
    print(" Файл корпуса не найден по стандартным путям")
    print("\n Создайте структуру папок и поместите файл:")
    print("   data/raw/corpus_preproc.jsonl")

    # Создаем папки
    os.makedirs("data/raw", exist_ok=True)
    print("Папки data/raw созданы")
    print(" Теперь переместите файл corpus_preproc.jsonl в data/raw/")
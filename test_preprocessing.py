# test_preprocessing.py
import sys

sys.path.append('src')

from final_preprocessor import FinalTextPreprocessor, create_processed_data
from data_loader import DataLoader


def main():
    print("ФИНАЛЬНЫЙ ТЕСТ ПРЕПРОЦЕССОРА")
    print("=" * 60)

    # Тестируем на проблемных случаях
    preprocessor = FinalTextPreprocessor()

    problem_cases = [
        "военныйвооруженных силукраины(всу)александр",
        "президентсшадональд трампна",
        "сообщилминобороны рф",
        "зеленскимсломал его стратегию",
        "коллегойвладимиром зеленским",
        "лидердональд трампмогут",
        "передаетриа новости",
        "россиивладимир путини"
    ]

    print("ТЕСТ ПРОБЛЕМНЫХ СЛУЧАЕВ:")
    print("-" * 40)

    for case in problem_cases:
        cleaned = preprocessor.clean_text(case)
        tokens = preprocessor.preprocess_text(case)
        print(f"{case:35} -> {tokens}")

    print("\n" + "=" * 60)
    print("ТЕСТ НА РЕАЛЬНЫХ ДАННЫХ:")
    print("-" * 60)

    # Загрузка данных
    loader = DataLoader("data/raw/corpus_preproc.jsonl")
    data = loader.load_data()

    # Обрабатываем первые 3 записи
    for i in range(min(3, len(data))):
        original_text = data[i].get('text', '')[:200]

        print(f"\nЗАПИСЬ {i + 1}:")
        print(f"Оригинал: {original_text}")

        cleaned = preprocessor.clean_text(original_text)
        print(f"Очищенный: {cleaned[:150]}...")

        tokens = preprocessor.preprocess_text(original_text)
        print(f"Токены ({len(tokens)}): {tokens[:12]}")

    print("\n" + "=" * 60)
    print("СОЗДАНИЕ ОБРАБОТАННЫХ ДАННЫХ:")
    print("-" * 60)

    # Создаем обработанные данные
    try:
        processed_texts, features = create_processed_data()
        print(f" Успешно созданы обработанные данные")
        print(f"   Тексты: {len(processed_texts)}")
        print(f"   Признаки: {features.shape}")
    except Exception as e:
        print(f" Ошибка: {e}")


if __name__ == "__main__":
    main()
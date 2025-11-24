# main.py
import sys
import os
import json

# Добавляем src в путь Python
sys.path.append('src')

from data_loader import DataLoader
from text_preprocessing import TextPreprocessor, MetaFeaturesExtractor, BERTEmbedder


def test_preprocessing():
    """Тестирование препроцессинга"""
    print("=== ТЕСТИРОВАНИЕ ПРЕПРОЦЕССИНГА ===")

    # Загрузка данных
    loader = DataLoader("data/raw/corpus_preproc.jsonl")
    data = loader.load_data()

    if not data:
        print(" Нет данных для тестирования")
        return

    # Инициализация препроцессора
    preprocessor = TextPreprocessor(language='russian')

    # Тестирование на первых 3 записях
    for i, item in enumerate(data[:3]):
        print(f"\n--- Запись {i + 1} ---")
        print(f"Оригинальный текст: {item.get('text', '')[:100]}...")

        # Препроцессинг
        processed = preprocessor.preprocess_pipeline(item.get('text', ''))
        print(f"После препроцессинга: {processed[:10]}...")

        # Мета-признаки
        meta_features = MetaFeaturesExtractor.extract_all_meta_features(item.get('text', ''))
        print("Мета-признаки:", {k: round(v, 3) for k, v in meta_features.items()})


def test_bert():
    """Тестирование BERT эмбеддингов"""
    print("\n=== ТЕСТИРОВАНИЕ BERT ===")

    try:
        # Инициализация BERT
        bert_embedder = BERTEmbedder('cointegrated/rubert-tiny')

        # Тестовые тексты
        test_texts = [
            "Это пример текста для тестирования BERT",
            "Второй текст для проверки эмбеддингов"
        ]

        # Получение эмбеддингов
        embeddings = bert_embedder.get_bert_embeddings(test_texts)
        print(f" BERT эмбеддинги получены. Форма: {embeddings.shape}")

    except Exception as e:
        print(f" Ошибка BERT: {e}")


if __name__ == "__main__":
    test_preprocessing()
    test_bert()
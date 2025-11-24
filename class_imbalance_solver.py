import os

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'  # Отключаем oneDNN для чистого вывода

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Any, Optional, Union
from collections import Counter
import warnings

warnings.filterwarnings('ignore')

# Основные библиотеки
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

print("🔧 Инициализация методов борьбы с дисбалансом классов...")
print(f"PyTorch: {torch.__version__}")

# Проверка доступности библиотек
try:
    from sklearn.utils.class_weight import compute_class_weight

    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("⚠️ scikit-learn не установлен. Установите: pip install scikit-learn")

try:
    from imblearn.over_sampling import RandomOverSampler, SMOTE
    from imblearn.under_sampling import RandomUnderSampler

    IMBLEARN_AVAILABLE = True
except ImportError:
    IMBLEARN_AVAILABLE = False
    print("⚠️ imbalanced-learn не установлен. Установите: pip install imbalanced-learn")


class ClassImbalanceSolver:
    """Комплексный решатель проблем дисбаланса классов в текстовых данных"""

    def __init__(self, random_state=42):
        self.random_state = random_state
        self.class_weights = None
        self.sampling_strategy = None

    def analyze_class_distribution(self, labels: List[int]) -> Dict[str, Any]:
        """Анализ распределения классов"""
        counter = Counter(labels)
        total = len(labels)

        distribution = {
            'class_counts': dict(counter),
            'class_ratios': {cls: count / total for cls, count in counter.items()},
            'majority_class': counter.most_common(1)[0][0],
            'minority_class': counter.most_common()[-1][0],
            'imbalance_ratio': counter.most_common(1)[0][1] / counter.most_common()[-1][1]
        }

        print("📊 Анализ распределения классов:")
        for cls, count in counter.items():
            ratio = count / total * 100
            print(f"   Класс {cls}: {count} примеров ({ratio:.1f}%)")
        print(f"   Коэффициент дисбаланса: {distribution['imbalance_ratio']:.2f}")

        return distribution

    def compute_class_weights(self, labels: List[int], method: str = 'balanced') -> Dict[int, float]:
        """Вычисление весов классов"""
        if not SKLEARN_AVAILABLE:
            print("❌ scikit-learn не доступен, используем ручное вычисление весов")
            return self._compute_manual_weights(labels)

        classes = np.unique(labels)

        if method == 'balanced':
            weights = compute_class_weight(
                class_weight='balanced',
                classes=classes,
                y=labels
            )
        elif method == 'inverse':
            weights = self._compute_inverse_weights(labels)
        else:
            weights = np.ones(len(classes))

        self.class_weights = dict(zip(classes, weights))

        print("⚖️ Веса классов:")
        for cls, weight in self.class_weights.items():
            print(f"   Класс {cls}: {weight:.3f}")

        return self.class_weights

    def _compute_manual_weights(self, labels: List[int]) -> Dict[int, float]:
        """Ручное вычисление весов классов"""
        counter = Counter(labels)
        total = len(labels)
        n_classes = len(counter)

        weights = {}
        for cls, count in counter.items():
            weights[cls] = total / (n_classes * count)

        self.class_weights = weights
        return weights

    def _compute_inverse_weights(self, labels: List[int]) -> np.ndarray:
        """Вычисление обратных весов"""
        counter = Counter(labels)
        total = len(labels)
        return [total / (len(counter) * count) for count in counter.values()]

    def get_pytorch_class_weights(self, labels: List[int]) -> torch.Tensor:
        """Получение весов классов для PyTorch"""
        if self.class_weights is None:
            self.compute_class_weights(labels)

        weights = [self.class_weights[cls] for cls in sorted(self.class_weights.keys())]
        return torch.tensor(weights, dtype=torch.float)

    def apply_random_oversampling(self, texts: List[str], labels: List[int],
                                  strategy: str = 'auto') -> Tuple[List[str], List[int]]:
        """Случайная перевыборка (oversampling)"""
        if not IMBLEARN_AVAILABLE:
            print("❌ imbalanced-learn не доступен, пропускаем oversampling")
            return texts, labels

        sampler = RandomOverSampler(
            sampling_strategy=strategy,
            random_state=self.random_state
        )

        # Преобразуем тексты в числовые признаки для сэмплера
        text_indices = np.arange(len(texts)).reshape(-1, 1)
        text_indices_resampled, labels_resampled = sampler.fit_resample(text_indices, labels)

        texts_resampled = [texts[i[0]] for i in text_indices_resampled]

        print(f"🔄 Random Oversampling: {len(texts)} -> {len(texts_resampled)} примеров")
        return texts_resampled, labels_resampled

    def apply_random_undersampling(self, texts: List[str], labels: List[int],
                                   strategy: str = 'auto') -> Tuple[List[str], List[int]]:
        """Случайная недовыборка (undersampling)"""
        if not IMBLEARN_AVAILABLE:
            print("❌ imbalanced-learn не доступен, пропускаем undersampling")
            return texts, labels

        sampler = RandomUnderSampler(
            sampling_strategy=strategy,
            random_state=self.random_state
        )

        text_indices = np.arange(len(texts)).reshape(-1, 1)
        text_indices_resampled, labels_resampled = sampler.fit_resample(text_indices, labels)

        texts_resampled = [texts[i[0]] for i in text_indices_resampled]

        print(f"🔄 Random Undersampling: {len(texts)} -> {len(texts_resampled)} примеров")
        return texts_resampled, labels_resampled

    def apply_smote_oversampling(self, texts: List[str], labels: List[int],
                                 strategy: str = 'auto') -> Tuple[List[str], List[int]]:
        """SMOTE oversampling (демонстрация)"""
        if not IMBLEARN_AVAILABLE:
            print("❌ imbalanced-learn не доступен, пропускаем SMOTE")
            return texts, labels

        print("🔄 SMOTE требует эмбеддинги текстов, используем упрощенную версию...")

        # В реальном приложении здесь нужно создавать эмбеддинги
        # Для демонстрации используем случайную перевыборку
        return self.apply_random_oversampling(texts, labels, strategy)

    def create_weighted_sampler(self, labels: List[int]) -> WeightedRandomSampler:
        """Создание взвешенного сэмплера для PyTorch DataLoader"""
        class_counts = Counter(labels)
        class_weights = {cls: 1.0 / count for cls, count in class_counts.items()}
        sample_weights = [class_weights[label] for label in labels]

        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(labels),
            replacement=True
        )

        return sampler


class TextAugmenter:
    """Класс для аугментации текстовых данных"""

    def __init__(self, lang: str = 'ru', random_state: int = 42):
        self.lang = lang
        self.random_state = random_state
        np.random.seed(random_state)

    def synonym_replacement(self, text: str, aug_p: float = 0.1) -> str:
        """Замена синонимами (упрощенная версия)"""
        # В реальном приложении здесь должна быть модель синонимов
        # Для демонстрации возвращаем исходный текст
        return text

    def random_deletion(self, text: str, p: float = 0.1) -> str:
        """Случайное удаление слов"""
        words = text.split()
        if len(words) <= 1:
            return text

        # Случайно выбираем слова для удаления
        indices_to_keep = [i for i in range(len(words)) if np.random.random() > p]
        if not indices_to_keep:
            # Сохраняем хотя бы одно слово
            indices_to_keep = [np.random.randint(0, len(words))]

        return ' '.join([words[i] for i in indices_to_keep])

    def random_swap(self, text: str, n: int = 1) -> str:
        """Случайная перестановка слов"""
        words = text.split()
        if len(words) <= 1:
            return text

        for _ in range(n):
            idx1, idx2 = np.random.choice(len(words), 2, replace=False)
            words[idx1], words[idx2] = words[idx2], words[idx1]

        return ' '.join(words)

    def random_insertion(self, text: str, n: int = 1) -> str:
        """Случайная вставка слов"""
        words = text.split()
        if len(words) == 0:
            return text

        for _ in range(n):
            random_word = np.random.choice(words)
            random_idx = np.random.randint(0, len(words) + 1)
            words.insert(random_idx, random_word)

        return ' '.join(words)

    def easy_data_augmentation(self, text: str, num_aug: int = 4) -> List[str]:
        """Easy Data Augmentation (EDA)"""
        augmented_texts = []

        for _ in range(num_aug):
            # Выбираем случайный метод аугментации
            method = np.random.choice(['delete', 'swap', 'insert'])

            if method == 'delete':
                augmented = self.random_deletion(text)
            elif method == 'swap':
                augmented = self.random_swap(text)
            elif method == 'insert':
                augmented = self.random_insertion(text)
            else:
                augmented = text

            augmented_texts.append(augmented)

        return augmented_texts

    def augment_texts_for_class(self, texts: List[str], labels: List[int],
                                target_class: int, target_count: int) -> Tuple[List[str], List[int]]:
        """Аугментация текстов для конкретного класса до целевого количества"""
        class_texts = [text for text, label in zip(texts, labels) if label == target_class]
        current_count = len(class_texts)

        if current_count >= target_count:
            return texts, labels

        needed = target_count - current_count
        augmented_texts = []
        augmented_labels = []

        print(f"🔄 Аугментация класса {target_class}: {current_count} -> {target_count}")

        while len(augmented_texts) < needed:
            for text in class_texts:
                if len(augmented_texts) >= needed:
                    break

                # Применяем EDA
                augmented = self.easy_data_augmentation(text, num_aug=1)[0]
                augmented_texts.append(augmented)
                augmented_labels.append(target_class)

        all_texts = texts + augmented_texts
        all_labels = labels + augmented_labels

        return all_texts, all_labels


class BalancedDataset(Dataset):
    """Сбалансированный датасет с поддержкой методов борьбы с дисбалансом"""

    def __init__(self, texts, labels, augmenter=None, augment_minority=True):
        self.texts = texts
        self.labels = labels
        self.augmenter = augmenter
        self.augment_minority = augment_minority

        if self.augment_minority and self.augmenter:
            self._balance_with_augmentation()

    def _balance_with_augmentation(self):
        """Балансировка данных с помощью аугментации"""
        counter = Counter(self.labels)
        max_count = max(counter.values())

        balanced_texts = []
        balanced_labels = []

        for class_label in counter.keys():
            class_texts = [text for text, label in zip(self.texts, self.labels) if label == class_label]
            current_count = len(class_texts)

            if current_count < max_count and self.augmenter:
                # Аугментируем миноритарный класс
                needed = max_count - current_count
                augmented_count = 0

                while augmented_count < needed:
                    for text in class_texts:
                        if augmented_count >= needed:
                            break
                        augmented_texts = self.augmenter.easy_data_augmentation(text, num_aug=1)
                        balanced_texts.extend(augmented_texts)
                        balanced_labels.extend([class_label] * len(augmented_texts))
                        augmented_count += len(augmented_texts)

            balanced_texts.extend(class_texts)
            balanced_labels.extend([class_label] * current_count)

        self.texts = balanced_texts
        self.labels = balanced_labels

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return self.texts[idx], self.labels[idx]


# Демонстрационная функция
def demonstrate_imbalance_solving():
    """Демонстрация работы методов борьбы с дисбалансом"""

    print("🎯 ДЕМОНСТРАЦИЯ МЕТОДОВ БОРЬБЫ С ДИСБАЛАНСОМ")
    print("=" * 50)

    # Создаем синтетические данные с дисбалансом
    texts = [
                "Российские войска продолжают наступление в зоне СВО",
                "Президент США провел встречу с украинским коллегой",
                "Экономика России демонстрирует устойчивый рост",
                "Международные санкции не оказали ожидаемого эффекта",
                "Технологические компании развивают инновационные проекты"
            ] * 10  # 50 примеров

    labels = [0] * 40 + [1] * 10  # Сильный дисбаланс

    # Инициализация решателей
    imbalance_solver = ClassImbalanceSolver()
    augmenter = TextAugmenter(lang='ru')

    # Анализ исходного распределения
    print("\n1. 📊 АНАЛИЗ ИСХОДНОГО РАСПРЕДЕЛЕНИЯ:")
    distribution = imbalance_solver.analyze_class_distribution(labels)

    # 2. Вычисление весов классов
    print("\n2. ⚖️ ВЫЧИСЛЕНИЕ ВЕСОВ КЛАССОВ:")
    class_weights = imbalance_solver.compute_class_weights(labels)

    # 3. Random Oversampling
    print("\n3. 🔄 RANDOM OVERSAMPLING:")
    if IMBLEARN_AVAILABLE:
        texts_oversampled, labels_oversampled = imbalance_solver.apply_random_oversampling(texts, labels)
        imbalance_solver.analyze_class_distribution(labels_oversampled)
    else:
        print("   ❌ imbalanced-learn не установлен, пропускаем")

    # 4. Random Undersampling
    print("\n4. 🔄 RANDOM UNDERSAMPLING:")
    if IMBLEARN_AVAILABLE:
        texts_undersampled, labels_undersampled = imbalance_solver.apply_random_undersampling(texts, labels)
        imbalance_solver.analyze_class_distribution(labels_undersampled)
    else:
        print("   ❌ imbalanced-learn не установлен, пропускаем")

    # 5. Аугментация текстов
    print("\n5. 🎨 АУГМЕНТАЦИЯ ТЕКСТОВ:")
    print("   Пример аугментации:")
    sample_text = "Российские войска продолжают наступление в зоне СВО"
    print(f"   Исходный текст: {sample_text}")

    augmented_samples = augmenter.easy_data_augmentation(sample_text, num_aug=3)
    for i, aug_text in enumerate(augmented_samples, 1):
        print(f"   Вариант {i}: {aug_text}")

    # 6. Сбалансированный датасет
    print("\n6. 📊 СБАЛАНСИРОВАННЫЙ ДАТАСЕТ:")
    balanced_dataset = BalancedDataset(texts, labels, augmenter=augmenter)
    print(f"   Исходный размер: {len(texts)}")
    print(f"   Сбалансированный размер: {len(balanced_dataset)}")

    # 7. Взвешенный сэмплер
    print("\n7. ⚖️ ВЗВЕШЕННЫЙ СЭМПЛЕР:")
    sampler = imbalance_solver.create_weighted_sampler(labels)
    print(f"   Создан взвешенный сэмплер для {len(labels)} примеров")

    return {
        'original': (texts, labels),
        'class_weights': class_weights,
        'augmenter': augmenter,
        'imbalance_solver': imbalance_solver
    }


if __name__ == "__main__":
    print("🔧 ЗАПУСК CLASS_IMBALANCE_SOLVER.PY")
    print("=" * 50)

    results = demonstrate_imbalance_solving()
    print("\n✅ Демонстрация завершена!")

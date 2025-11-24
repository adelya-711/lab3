import os

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_USE_LEGACY_KERAS'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Any, Optional, Union
import warnings

warnings.filterwarnings('ignore')

# Основные библиотеки
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

# Локальные импорты
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score

print("🔍 Инициализация нейросетевых классификаторов...")
print(f"PyTorch: {torch.__version__}")
print(f"CUDA доступен: {torch.cuda.is_available()}")


# ==================== ДАТАСЕТЫ ====================

class TextDataset(Dataset):
    """Универсальный датасет для текстовых данных из корпуса"""

    def __init__(self, texts, labels, vocab=None, max_length=128):
        self.texts = texts
        self.labels = labels
        self.max_length = max_length

        if vocab is None:
            self.vocab = self._build_vocab(texts)
        else:
            self.vocab = vocab

    def _build_vocab(self, texts, vocab_size=50000):
        """Строим словарь из текстов корпуса"""
        from collections import Counter
        word_counts = Counter()

        for text in texts:
            words = str(text).lower().split()
            word_counts.update(words)

        word_to_idx = {'<PAD>': 0, '<UNK>': 1}
        most_common = word_counts.most_common(vocab_size - 2)

        for idx, (word, count) in enumerate(most_common, start=2):
            word_to_idx[word] = idx

        return word_to_idx

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]

        # Токенизация для обычных моделей
        words = text.lower().split()[:self.max_length]
        indices = [self.vocab.get(word, 1) for word in words]  # 1 = UNK

        # Паддинг
        if len(indices) < self.max_length:
            indices.extend([0] * (self.max_length - len(indices)))
        else:
            indices = indices[:self.max_length]

        return {
            'input_ids': torch.tensor(indices, dtype=torch.long),
            'labels': torch.tensor(label, dtype=torch.long)
        }


class BalancedTextDataset(TextDataset):
    """Сбалансированный датасет с поддержкой методов борьбы с дисбалансом"""

    def __init__(self, texts, labels, vocab=None, max_length=128,
                 balance_method=None, class_weights=None):
        super().__init__(texts, labels, vocab, max_length)

        self.balance_method = balance_method
        self.class_weights = class_weights

        if balance_method == 'weighted_sampler' and class_weights is not None:
            self.sampler = self._create_weighted_sampler(labels)
        else:
            self.sampler = None

    def _create_weighted_sampler(self, labels):
        """Создание взвешенного сэмплера"""
        from collections import Counter
        class_counts = Counter(labels)
        weights = [1.0 / class_counts[label] for label in labels]

        return WeightedRandomSampler(
            weights=weights,
            num_samples=len(labels),
            replacement=True
        )

    def get_sampler(self):
        """Получение сэмплера для балансировки"""
        return self.sampler


# ==================== АРХИТЕКТУРЫ МОДЕЛЕЙ ====================

class SimpleMLP(nn.Module):
    """Многослойный персептрон на эмбеддингах"""

    def __init__(self, input_dim, hidden_dims=[512, 256, 128], num_classes=2, dropout_rate=0.3):
        super(SimpleMLP, self).__init__()

        layers_list = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers_list.append(nn.Linear(prev_dim, hidden_dim))
            layers_list.append(nn.BatchNorm1d(hidden_dim))
            layers_list.append(nn.ReLU())
            layers_list.append(nn.Dropout(dropout_rate))
            prev_dim = hidden_dim

        self.features = nn.Sequential(*layers_list)
        self.classifier = nn.Linear(prev_dim, num_classes)

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


class TextCNN(nn.Module):
    """CNN для текста с 1D-свертками (архитектура Kim CNN)"""

    def __init__(self, vocab_size, embedding_dim=300, num_filters=100,
                 filter_sizes=[3, 4, 5], num_classes=2, dropout_rate=0.5):
        super(TextCNN, self).__init__()

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.convs = nn.ModuleList([
            nn.Conv1d(embedding_dim, num_filters, kernel_size=fs)
            for fs in filter_sizes
        ])
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(num_filters * len(filter_sizes), num_classes)

    def forward(self, x):
        embedded = self.embedding(x)
        embedded = embedded.permute(0, 2, 1)

        conved = [F.relu(conv(embedded)) for conv in self.convs]
        pooled = [F.max_pool1d(conv, conv.size(2)).squeeze(2) for conv in conved]

        cat = self.dropout(torch.cat(pooled, dim=1))
        return self.fc(cat)


class BiLSTMWithAttention(nn.Module):
    """Двунаправленный LSTM с механизмом внимания"""

    def __init__(self, vocab_size, embedding_dim=300, hidden_dim=256,
                 num_layers=2, num_classes=2, dropout_rate=0.3):
        super(BiLSTMWithAttention, self).__init__()

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embedding_dim, hidden_dim, num_layers,
            batch_first=True, bidirectional=True, dropout=dropout_rate
        )
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x):
        embedded = self.embedding(x)
        lstm_out, _ = self.lstm(embedded)

        # Механизм внимания
        attention_weights = torch.softmax(
            self.attention(lstm_out).squeeze(-1), dim=1
        )
        attention_weights = attention_weights.unsqueeze(-1)

        weighted = torch.sum(lstm_out * attention_weights, dim=1)
        output = self.fc(self.dropout(weighted))

        return output


class CNNLSTM(nn.Module):
    """Гибридная архитектура CNN + LSTM"""

    def __init__(self, vocab_size, embedding_dim=300, num_filters=100,
                 filter_size=3, lstm_hidden=128, num_classes=2, dropout_rate=0.3):
        super(CNNLSTM, self).__init__()

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.conv = nn.Conv1d(embedding_dim, num_filters, kernel_size=filter_size)
        self.lstm = nn.LSTM(num_filters, lstm_hidden, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(lstm_hidden * 2, num_classes)

    def forward(self, x):
        embedded = self.embedding(x)
        embedded = embedded.permute(0, 2, 1)

        conved = F.relu(self.conv(embedded))
        conved = conved.permute(0, 2, 1)

        lstm_out, _ = self.lstm(conved)
        output = lstm_out[:, -1, :]
        output = self.fc(self.dropout(output))

        return output


class SimpleTransformerClassifier(nn.Module):
    """Упрощенная трансформерная модель без сложных зависимостей"""

    def __init__(self, vocab_size, hidden_size=768, num_layers=4,
                 num_heads=8, num_classes=2, dropout_rate=0.1):
        super(SimpleTransformerClassifier, self).__init__()

        self.embedding = nn.Embedding(vocab_size, hidden_size, padding_idx=0)
        self.pos_encoding = PositionalEncoding(hidden_size)

        # Упрощенная реализация трансформера
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(hidden_size, num_heads, hidden_size * 4, dropout_rate)
            for _ in range(num_layers)
        ])

        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        embedded = self.embedding(x)
        embedded = self.pos_encoding(embedded)

        # Создаем маску для паддинга
        mask = (x != 0).float()

        # Применяем трансформерные блоки
        for transformer in self.transformer_blocks:
            embedded = transformer(embedded, mask)

        # Берем первый токен для классификации
        pooled_output = embedded[:, 0, :]
        output = self.classifier(self.dropout(pooled_output))

        return output


class TransformerBlock(nn.Module):
    """Упрощенный трансформерный блок"""

    def __init__(self, hidden_size, num_heads, ff_size, dropout_rate):
        super(TransformerBlock, self).__init__()

        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=num_heads,
            dropout=dropout_rate,
            batch_first=True
        )
        self.norm1 = nn.LayerNorm(hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)

        self.ff = nn.Sequential(
            nn.Linear(hidden_size, ff_size),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(ff_size, hidden_size),
            nn.Dropout(dropout_rate)
        )

        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x, mask):
        # Self-attention с правильной маской
        attn_output, _ = self.attention(x, x, x, key_padding_mask=~mask.bool())
        x = self.norm1(x + self.dropout(attn_output))

        # Feed forward
        ff_output = self.ff(x)
        x = self.norm2(x + self.dropout(ff_output))

        return x


class PositionalEncoding(nn.Module):
    """Позиционное кодирование для трансформеров"""

    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)

        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


# Специализированные классы для "русских" моделей
class RuBERTClassifier(SimpleTransformerClassifier):
    def __init__(self, vocab_size, num_classes=2):
        super().__init__(vocab_size, hidden_size=768, num_layers=12,
                         num_heads=12, num_classes=num_classes)


#class RuRoBERTaClassifier(SimpleTransformerClassifier):
#    def __init__(self, vocab_size, num_classes=2):
#        super().__init__(vocab_size, hidden_size=1024, num_layers=24,
#                         num_heads=16, num_classes=num_classes)


#class DistilBERTClassifier(SimpleTransformerClassifier):
#    def __init__(self, vocab_size, num_classes=2):
#        super().__init__(vocab_size, hidden_size=768, num_layers=6,
#                         num_heads=12, num_classes=num_classes)


# ==================== МЕТОДЫ БОРЬБЫ С ДИСБАЛАНСОМ ====================

class ClassImbalanceHandler:
    """Обработчик дисбаланса классов для нейросетевых моделей"""

    def __init__(self, random_state=42):
        self.random_state = random_state
        self.class_weights = None
        self.class_distribution = None

    def analyze_class_distribution(self, labels):
        """Анализ распределения классов"""
        from collections import Counter
        counter = Counter(labels)
        total = len(labels)

        self.class_distribution = {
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
        print(f"   Коэффициент дисбаланса: {self.class_distribution['imbalance_ratio']:.2f}")

        return self.class_distribution

    def compute_class_weights(self, labels, method='balanced'):
        """Вычисление весов классов для взвешенной функции потерь"""
        from sklearn.utils.class_weight import compute_class_weight

        classes = np.unique(labels)

        if method == 'balanced':
            weights = compute_class_weight(
                class_weight='balanced',
                classes=classes,
                y=labels
            )
        elif method == 'inverse':
            counter = Counter(labels)
            total = len(labels)
            weights = [total / (len(counter) * count) for count in counter.values()]
        else:
            weights = np.ones(len(classes))

        self.class_weights = dict(zip(classes, weights))

        print("⚖️ Веса классов для функции потерь:")
        for cls, weight in self.class_weights.items():
            print(f"   Класс {cls}: {weight:.3f}")

        return self.class_weights

    def get_pytorch_class_weights(self, labels):
        """Получение весов классов в формате PyTorch"""
        if self.class_weights is None:
            self.compute_class_weights(labels)

        weights = [self.class_weights[cls] for cls in sorted(self.class_weights.keys())]
        return torch.tensor(weights, dtype=torch.float)

    def apply_oversampling(self, texts, labels, strategy='auto'):
        """Применение случайной перевыборки"""
        try:
            from imblearn.over_sampling import RandomOverSampler

            sampler = RandomOverSampler(
                sampling_strategy=strategy,
                random_state=self.random_state
            )

            text_indices = np.arange(len(texts)).reshape(-1, 1)
            text_indices_resampled, labels_resampled = sampler.fit_resample(text_indices, labels)

            texts_resampled = [texts[i[0]] for i in text_indices_resampled]

            print(f"🔄 Random Oversampling: {len(texts)} -> {len(texts_resampled)} примеров")
            return texts_resampled, labels_resampled

        except ImportError:
            print("❌ imbalanced-learn не установлен. Пропускаем oversampling.")
            return texts, labels

    def create_weighted_sampler(self, labels):
        """Создание взвешенного сэмплера для DataLoader"""
        from collections import Counter
        class_counts = Counter(labels)
        sample_weights = [1.0 / class_counts[label] for label in labels]

        return WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(labels),
            replacement=True
        )


# ==================== ОСНОВНОЙ КЛАССИФИКАТОР ====================

class NeuralClassifiersComplete:
    """Полный классификатор для работы с корпусом данных с поддержкой борьбы с дисбалансом"""

    def __init__(self, device=None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"🚀 Используется устройство: {self.device}")

        self.models = {}
        self.results = {}
        self.vocab = None
        self.imbalance_handler = ClassImbalanceHandler()
        self.class_weights = None

    def create_embeddings(self, texts, max_features=5000):
        """Создание TF-IDF эмбеддингов для MLP"""
        vectorizer = TfidfVectorizer(max_features=max_features)
        embeddings = vectorizer.fit_transform(texts).toarray()
        return embeddings, vectorizer

    def create_mlp_model(self, input_dim, num_classes=2):
        model = SimpleMLP(input_dim, num_classes=num_classes)
        return model.to(self.device)

    def create_cnn_model(self, vocab_size, num_classes=2):
        model = TextCNN(vocab_size, num_classes=num_classes)
        return model.to(self.device)

    def create_bilstm_attention_model(self, vocab_size, num_classes=2):
        model = BiLSTMWithAttention(vocab_size, num_classes=num_classes)
        return model.to(self.device)

    def create_cnn_lstm_model(self, vocab_size, num_classes=2):
        model = CNNLSTM(vocab_size, num_classes=num_classes)
        return model.to(self.device)

    def create_transformer_model(self, model_type, vocab_size, num_classes=2):
        if model_type == 'rubert':
            model = RuBERTClassifier(vocab_size, num_classes)
        #elif model_type == 'ruroberta':
        #    model = RuRoBERTaClassifier(vocab_size, num_classes)
        #elif model_type == 'distilbert':
        #    model = DistilBERTClassifier(vocab_size, num_classes)
        else:
            raise ValueError(f"Неизвестный тип модели: {model_type}")

        return model.to(self.device)

    def apply_class_imbalance_methods(self, train_texts, train_labels, method='weighted_loss'):
        """Применение методов борьбы с дисбалансом классов"""

        # Анализ распределения
        distribution = self.imbalance_handler.analyze_class_distribution(train_labels)

        if method == 'weighted_loss':
            # Использование взвешенной функции потерь
            self.class_weights = self.imbalance_handler.get_pytorch_class_weights(train_labels)
            print("✅ Применено взвешивание классов в функции потерь")
            return train_texts, train_labels

        elif method == 'oversampling':
            # Случайная перевыборка
            texts_resampled, labels_resampled = self.imbalance_handler.apply_oversampling(
                train_texts, train_labels
            )
            print("✅ Применен случайный oversampling")
            return texts_resampled, labels_resampled

        elif method == 'weighted_sampler':
            # Взвешенный сэмплирование в DataLoader
            self.class_weights = self.imbalance_handler.get_pytorch_class_weights(train_labels)
            print("✅ Будет использован взвешенный сэмплер в DataLoader")
            return train_texts, train_labels

        else:
            print("⚠️ Метод не распознан, дисбаланс не обработан")
            return train_texts, train_labels

    def train_model(self, model, train_loader, val_loader=None,
                    epochs=10, learning_rate=1e-3, model_name="model",
                    use_class_weights=False, sampler=None):
        """Обучение модели с поддержкой методов борьбы с дисбалансом"""

        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

        # Использование взвешенной функции потерь если указано
        if use_class_weights and self.class_weights is not None:
            criterion = nn.CrossEntropyLoss(weight=self.class_weights.to(self.device))
            print(f"⚖️ Используются веса классов: {self.class_weights}")
        else:
            criterion = nn.CrossEntropyLoss()

        train_losses = []
        val_accuracies = []

        for epoch in range(epochs):
            model.train()
            total_loss = 0

            for batch in train_loader:
                optimizer.zero_grad()

                inputs = batch['input_ids'].to(self.device)
                labels = batch['labels'].to(self.device)

                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()

            avg_loss = total_loss / len(train_loader)
            train_losses.append(avg_loss)

            # Валидация
            val_accuracy = 0.0
            if val_loader:
                val_accuracy = self.evaluate_model(model, val_loader)
                val_accuracies.append(val_accuracy)
                print(f'Epoch {epoch + 1}/{epochs}, Loss: {avg_loss:.4f}, Val Acc: {val_accuracy:.4f}')
            else:
                print(f'Epoch {epoch + 1}/{epochs}, Loss: {avg_loss:.4f}')

        self.results[model_name] = {
            'train_losses': train_losses,
            'val_accuracies': val_accuracies if val_loader else [0.0] * epochs
        }

        return model

    def evaluate_model(self, model, data_loader):
        """Оценка модели на валидационных данных"""
        model.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            for batch in data_loader:
                inputs = batch['input_ids'].to(self.device)
                labels = batch['labels'].to(self.device)

                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        return correct / total if total > 0 else 0.0

    def predict(self, model, texts, max_length=128):
        """Предсказание на новых текстах из корпуса"""
        model.eval()
        predictions = []

        if self.vocab is None:
            raise ValueError("Словарь не инициализирован. Сначала обучите модель.")

        temp_dataset = TextDataset(texts, [0] * len(texts), self.vocab, max_length)

        with torch.no_grad():
            for i in range(len(texts)):
                batch = temp_dataset[i]
                inputs = batch['input_ids'].unsqueeze(0).to(self.device)

                outputs = model(inputs)
                _, predicted = torch.max(outputs, 1)
                predictions.append(predicted.cpu().item())

        return predictions

    def run_all_models(self, train_texts, train_labels, val_texts=None, val_labels=None,
                       vocab_size=50000, batch_size=32, epochs=5, imbalance_method=None):
        """Запуск всех архитектур на данных корпуса с поддержкой борьбы с дисбалансом"""
        print("🧠 ЗАПУСК ВСЕХ АРХИТЕКТУР НА ДАННЫХ КОРПУСА")
        print("=" * 60)

        # Применение методов борьбы с дисбалансом
        if imbalance_method:
            print(f"\n🛠️ Применение метода борьбы с дисбалансом: {imbalance_method}")
            train_texts, train_labels = self.apply_class_imbalance_methods(
                train_texts, train_labels, method=imbalance_method
            )

        # Создаем общий словарь из обучающих данных
        train_dataset = TextDataset(train_texts, train_labels, max_length=128)
        self.vocab = train_dataset.vocab
        vocab_size_actual = len(self.vocab)

        print(f"📊 Размер словаря из корпуса: {vocab_size_actual}")

        # Создаем датасеты с учетом выбранного метода балансировки
        use_weighted_sampler = (imbalance_method == 'weighted_sampler')

        if use_weighted_sampler:
            train_dataset = BalancedTextDataset(
                train_texts, train_labels, self.vocab,
                balance_method='weighted_sampler',
                class_weights=self.class_weights
            )
            sampler = train_dataset.get_sampler()
            train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler)
        else:
            train_dataset = TextDataset(train_texts, train_labels, self.vocab)
            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

        val_loader = None
        if val_texts is not None and val_labels is not None:
            val_dataset = TextDataset(val_texts, val_labels, self.vocab)
            val_loader = DataLoader(val_dataset, batch_size=batch_size)

        num_classes = len(set(train_labels))
        print(f"🎯 Количество классов: {num_classes}")

        results = {}

        # Определяем использование взвешенных потерь
        use_class_weights = (imbalance_method == 'weighted_loss')

        # 1. MLP на TF-IDF
        print("\n1. 🧮 Многослойный персептрон (MLP) на TF-IDF...")
        try:
            tfidf_features, _ = self.create_embeddings(train_texts)

            class TFIDFDataset(Dataset):
                def __init__(self, features, labels):
                    self.features = torch.tensor(features, dtype=torch.float32)
                    self.labels = torch.tensor(labels, dtype=torch.long)

                def __len__(self):
                    return len(self.features)

                def __getitem__(self, idx):
                    return {'input_ids': self.features[idx], 'labels': self.labels[idx]}

            tfidf_dataset = TFIDFDataset(tfidf_features, train_labels)
            tfidf_loader = DataLoader(tfidf_dataset, batch_size=batch_size, shuffle=True)

            mlp_model = self.create_mlp_model(tfidf_features.shape[1], num_classes)
            self.train_model(mlp_model, tfidf_loader, None,
                             epochs=min(epochs, 3), model_name='MLP',
                             use_class_weights=use_class_weights)
            self.models['MLP'] = mlp_model

            if val_texts is not None:
                val_tfidf, _ = self.create_embeddings(val_texts)
                val_tfidf_dataset = TFIDFDataset(val_tfidf, val_labels)
                val_tfidf_loader = DataLoader(val_tfidf_dataset, batch_size=batch_size)
                mlp_accuracy = self.evaluate_model(mlp_model, val_tfidf_loader)
                results['MLP'] = mlp_accuracy
                print(f"   ✅ MLP Accuracy: {mlp_accuracy:.4f}")
        except Exception as e:
            print(f"   ❌ Ошибка MLP: {e}")
            results['MLP'] = 0.0

        # 2. CNN (Kim CNN)
        print("\n2. 🎯 CNN для текста (архитектура Kim CNN)...")
        try:
            cnn_model = self.create_cnn_model(vocab_size_actual, num_classes)
            self.train_model(cnn_model, train_loader, val_loader,
                             epochs=min(epochs, 3), model_name='CNN',
                             use_class_weights=use_class_weights)
            self.models['CNN'] = cnn_model

            if val_loader:
                cnn_accuracy = self.evaluate_model(cnn_model, val_loader)
                results['CNN'] = cnn_accuracy
                print(f"   ✅ CNN Accuracy: {cnn_accuracy:.4f}")
            else:
                results['CNN'] = 0.0
        except Exception as e:
            print(f"   ❌ Ошибка CNN: {e}")
            results['CNN'] = 0.0

        # 3. BiLSTM с вниманием
        print("\n3. 🔄 Двунаправленный LSTM с механизмом внимания...")
        try:
            bilstm_model = self.create_bilstm_attention_model(vocab_size_actual, num_classes)
            self.train_model(bilstm_model, train_loader, val_loader,
                             epochs=min(epochs, 3), model_name='BiLSTM+Attention',
                             use_class_weights=use_class_weights)
            self.models['BiLSTM+Attention'] = bilstm_model

            if val_loader:
                bilstm_accuracy = self.evaluate_model(bilstm_model, val_loader)
                results['BiLSTM+Attention'] = bilstm_accuracy
                print(f"   ✅ BiLSTM+Attention Accuracy: {bilstm_accuracy:.4f}")
            else:
                results['BiLSTM+Attention'] = 0.0
        except Exception as e:
            print(f"   ❌ Ошибка BiLSTM: {e}")
            results['BiLSTM+Attention'] = 0.0

        # 4. CNN + LSTM гибрид
        print("\n4. 🤝 Гибридная архитектура CNN + LSTM...")
        try:
            cnn_lstm_model = self.create_cnn_lstm_model(vocab_size_actual, num_classes)
            self.train_model(cnn_lstm_model, train_loader, val_loader,
                             epochs=min(epochs, 3), model_name='CNN+LSTM',
                             use_class_weights=use_class_weights)
            self.models['CNN+LSTM'] = cnn_lstm_model

            if val_loader:
                cnn_lstm_accuracy = self.evaluate_model(cnn_lstm_model, val_loader)
                results['CNN+LSTM'] = cnn_lstm_accuracy
                print(f"   ✅ CNN+LSTM Accuracy: {cnn_lstm_accuracy:.4f}")
            else:
                results['CNN+LSTM'] = 0.0
        except Exception as e:
            print(f"   ❌ Ошибка CNN+LSTM: {e}")
            results['CNN+LSTM'] = 0.0

        # 5. Трансформерные модели
        print("\n5. 🚀 Трансформерные модели (оффлайн версии)...")

        transformer_models = {
            'RuBERT': 'rubert',
            #'RuRoBERTa': 'ruroberta',
            #'DistilBERT': 'distilbert'
        }

        for name, model_type in transformer_models.items():
            print(f"   - Обучение {name}...")
            try:
                transformer_model = self.create_transformer_model(model_type, vocab_size_actual, num_classes)
                self.train_model(transformer_model, train_loader, val_loader,
                                 epochs=min(epochs, 2), model_name=name,
                                 use_class_weights=use_class_weights)
                self.models[name] = transformer_model

                if val_loader:
                    transformer_accuracy = self.evaluate_model(transformer_model, val_loader)
                    results[name] = transformer_accuracy
                    print(f"     ✅ {name} Accuracy: {transformer_accuracy:.4f}")
                else:
                    results[name] = 0.0
            except Exception as e:
                print(f"     ❌ Ошибка в {name}: {e}")
                results[name] = 0.0

        print("\n✅ Все архитектуры завершены!")
        return results

    def get_model_comparison(self):
        """Сравнение результатов всех моделей"""
        comparison_data = []

        for model_name, results in self.results.items():
            if 'val_accuracies' in results and results['val_accuracies']:
                best_val_acc = max(results['val_accuracies']) if results['val_accuracies'] else 0.0
                comparison_data.append({
                    'Model': model_name,
                    'Best_Val_Accuracy': best_val_acc,
                    'Final_Train_Loss': results['train_losses'][-1] if results['train_losses'] else None
                })

        if comparison_data:
            return pd.DataFrame(comparison_data).sort_values('Best_Val_Accuracy', ascending=False)
        else:
            return pd.DataFrame(columns=['Model', 'Best_Val_Accuracy', 'Final_Train_Loss'])


# Пример использования
if __name__ == "__main__":
    # Тестирование на синтетических данных с дисбалансом
    print("🧪 ТЕСТИРОВАНИЕ НА СИНТЕТИЧЕСКИХ ДАННЫХ С ДИСБАЛАНСОМ")

    # Создаем тестовые данные с сильным дисбалансом
    test_texts = [
                     "Российские войска продолжают наступление в зоне СВО",
                     "Президент США провел встречу с украинским коллегой",
                     "Экономика России демонстрирует устойчивый рост",
                     "Международные санкции не оказали ожидаемого эффекта",
                     "Технологические компании развивают инновационные проекты"
                 ] * 20  # 100 примеров

    # Создаем сильный дисбаланс: 80 примеров класса 0, 20 примеров класса 1
    test_labels = [0] * 80 + [1] * 20

    # Тестируем разные методы борьбы с дисбалансом
    methods = [None, 'weighted_loss', 'oversampling', 'weighted_sampler']

    for method in methods:
        print(f"\n{'=' * 60}")
        print(f"🧪 ТЕСТИРОВАНИЕ С МЕТОДОМ: {method if method else 'Без обработки'}")
        print(f"{'=' * 60}")

        classifier = NeuralClassifiersComplete()
        results = classifier.run_all_models(
            test_texts, test_labels, epochs=2, batch_size=4, imbalance_method=method
        )

        comparison = classifier.get_model_comparison()
        print("\n📊 СРАВНЕНИЕ МОДЕЛЕЙ:")
        if not comparison.empty:
            print(comparison.to_string(index=False))
        else:
            print("Нет данных для сравнения")
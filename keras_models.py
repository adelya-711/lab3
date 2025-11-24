import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
import numpy as np


class KerasTextModels:
    """Keras модели для текстовой классификации"""

    def __init__(self, max_features=50000, max_length=128, embedding_dim=300):
        self.max_features = max_features
        self.max_length = max_length
        self.embedding_dim = embedding_dim
        self.models = {}

    def create_simple_cnn(self, num_classes=2):
        """Простая CNN архитектура"""
        model = models.Sequential([
            layers.Embedding(self.max_features, self.embedding_dim, input_length=self.max_length),
            layers.Conv1D(128, 5, activation='relu'),
            layers.GlobalMaxPooling1D(),
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(num_classes, activation='softmax')
        ])

        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

        return model

    def create_bilstm_model(self, num_classes=2):
        """BiLSTM модель"""
        model = models.Sequential([
            layers.Embedding(self.max_features, self.embedding_dim, input_length=self.max_length),
            layers.Bidirectional(layers.LSTM(64, return_sequences=True)),
            layers.Bidirectional(layers.LSTM(32)),
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(num_classes, activation='softmax')
        ])

        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

        return model

    def create_cnn_lstm_model(self, num_classes=2):
        """CNN + LSTM гибридная модель"""
        model = models.Sequential([
            layers.Embedding(self.max_features, self.embedding_dim, input_length=self.max_length),
            layers.Conv1D(64, 3, activation='relu'),
            layers.MaxPooling1D(2),
            layers.LSTM(64),
            layers.Dense(32, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(num_classes, activation='softmax')
        ])

        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

        return model

    def create_attention_model(self, num_classes=2):
        """Модель с механизмом внимания"""
        inputs = layers.Input(shape=(self.max_length,))
        embedding = layers.Embedding(self.max_features, self.embedding_dim)(inputs)

        # LSTM с return_sequences=True для внимания
        lstm_out = layers.Bidirectional(layers.LSTM(64, return_sequences=True))(embedding)

        # Механизм внимания
        attention = layers.Dense(1, activation='tanh')(lstm_out)
        attention = layers.Flatten()(attention)
        attention = layers.Activation('softmax')(attention)
        attention = layers.RepeatVector(64 * 2)(attention)  # *2 для bidirectional
        attention = layers.Permute([2, 1])(attention)

        # Применяем внимание
        sent_representation = layers.multiply([lstm_out, attention])
        sent_representation = layers.Lambda(lambda x: tf.keras.backend.sum(x, axis=1))(sent_representation)

        # Классификатор
        outputs = layers.Dense(num_classes, activation='softmax')(sent_representation)

        model = models.Model(inputs=inputs, outputs=outputs)
        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

        return model
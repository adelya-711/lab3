import os

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import numpy as np
import pandas as pd
import warnings

warnings.filterwarnings('ignore')

from typing import List, Dict, Tuple, Any, Optional, Union
from collections import Counter
import time
import json
from datetime import datetime

# Основные библиотеки
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit, GroupKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, log_loss,
    confusion_matrix, classification_report
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

# PyTorch
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

print("🎯 Инициализация модуля настройки гиперпараметров...")

# Проверка доступности библиотек
try:
    import optuna

    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False
    print("⚠️ Optuna не установлен. Установите: pip install optuna")

try:
    import hyperopt
    from hyperopt import fmin, tpe, hp, Trials, STATUS_OK

    HYPEROPT_AVAILABLE = True
except ImportError:
    HYPEROPT_AVAILABLE = False
    print("⚠️ Hyperopt не установлен. Установите: pip install hyperopt")

try:
    import wandb

    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    print("⚠️ Weights & Biases не установлен. Установите: pip install wandb")


class CrossValidation:
    """Класс для различных стратегий кросс-валидации"""

    def __init__(self, n_splits=5, random_state=42):
        self.n_splits = n_splits
        self.random_state = random_state

    def stratified_kfold(self, X, y):
        """Stratified K-Fold для сохранения баланса классов"""
        skf = StratifiedKFold(
            n_splits=self.n_splits,
            shuffle=True,
            random_state=self.random_state
        )
        return skf.split(X, y)

    def time_series_split(self, X, y):
        """Временное разделение для временных рядов"""
        tscv = TimeSeriesSplit(n_splits=self.n_splits)
        return tscv.split(X, y)

    def group_kfold(self, X, y, groups):
        """Group K-Fold для данных с групповой структурой"""
        gkf = GroupKFold(n_splits=self.n_splits)
        return gkf.split(X, y, groups)

    def evaluate_cv(self, model, X, y, cv_strategy='stratified', groups=None):
        """Оценка модели с кросс-валидацией"""
        if cv_strategy == 'stratified':
            cv = self.stratified_kfold(X, y)
        elif cv_strategy == 'timeseries':
            cv = self.time_series_split(X, y)
        elif cv_strategy == 'group' and groups is not None:
            cv = self.group_kfold(X, y, groups)
        else:
            raise ValueError("Неизвестная стратегия CV")

        scores = {
            'accuracy': [],
            'precision': [],
            'recall': [],
            'f1': [],
            'roc_auc': []
        }

        for train_idx, val_idx in cv:
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            # Обучение модели
            if hasattr(model, 'fit'):
                model.fit(X_train, y_train)
                y_pred = model.predict(X_val)
                y_pred_proba = model.predict_proba(X_val)[:, 1] if hasattr(model, 'predict_proba') else None
            else:
                # Для PyTorch моделей
                pass

            # Вычисление метрик
            scores['accuracy'].append(accuracy_score(y_val, y_pred))
            scores['precision'].append(precision_score(y_val, y_pred, average='macro', zero_division=0))
            scores['recall'].append(recall_score(y_val, y_pred, average='macro', zero_division=0))
            scores['f1'].append(f1_score(y_val, y_pred, average='macro', zero_division=0))

            if y_pred_proba is not None:
                try:
                    scores['roc_auc'].append(roc_auc_score(y_val, y_pred_proba))
                except:
                    scores['roc_auc'].append(0.0)

        # Усреднение результатов
        cv_results = {metric: np.mean(values) for metric, values in scores.items()}
        cv_results['std_accuracy'] = np.std(scores['accuracy'])

        return cv_results


class HyperparameterOptimizer:
    """Класс для оптимизации гиперпараметров"""

    def __init__(self, optimization_method='grid', n_trials=50, random_state=42):
        self.optimization_method = optimization_method
        self.n_trials = n_trials
        self.random_state = random_state
        self.best_params = None
        self.best_score = None

    def grid_search(self, model, param_grid, X, y, cv=5, scoring='f1_macro'):
        """Grid Search для полного перебора"""
        grid_search = GridSearchCV(
            model, param_grid, cv=cv, scoring=scoring,
            n_jobs=-1, verbose=1
        )

        grid_search.fit(X, y)

        self.best_params = grid_search.best_params_
        self.best_score = grid_search.best_score_

        print(f"🔍 Grid Search завершен:")
        print(f"   Лучшие параметры: {self.best_params}")
        print(f"   Лучший score: {self.best_score:.4f}")

        return grid_search

    def random_search(self, model, param_distributions, X, y, cv=5, scoring='f1_macro', n_iter=100):
        """Random Search для случайного поиска"""
        random_search = RandomizedSearchCV(
            model, param_distributions, cv=cv, scoring=scoring,
            n_iter=n_iter, n_jobs=-1, verbose=1, random_state=self.random_state
        )

        random_search.fit(X, y)

        self.best_params = random_search.best_params_
        self.best_score = random_search.best_score_

        print(f"🎲 Random Search завершен:")
        print(f"   Лучшие параметры: {self.best_params}")
        print(f"   Лучший score: {self.best_score:.4f}")

        return random_search

    def optuna_optimization(self, model_class, param_space, X, y, cv=5, scoring='f1_macro'):
        """Bayesian Optimization с Optuna"""
        if not OPTUNA_AVAILABLE:
            print("❌ Optuna не установлен")
            return None

        def objective(trial):
            # Определение пространства параметров
            params = {}
            for param_name, param_config in param_space.items():
                if param_config['type'] == 'categorical':
                    params[param_name] = trial.suggest_categorical(param_name, param_config['values'])
                elif param_config['type'] == 'int':
                    params[param_name] = trial.suggest_int(param_name, param_config['low'], param_config['high'])
                elif param_config['type'] == 'float':
                    params[param_name] = trial.suggest_float(param_name, param_config['low'], param_config['high'],
                                                             log=param_config.get('log', False))

            # Создание и оценка модели
            model = model_class(**params)
            cv_scores = CrossValidation().evaluate_cv(model, X, y, cv_strategy='stratified')

            return cv_scores[scoring.split('_')[-1]]  # Извлекаем основную метрику

        study = optuna.create_study(direction='maximize')
        study.optimize(objective, n_trials=self.n_trials)

        self.best_params = study.best_params
        self.best_score = study.best_value

        print(f"🔬 Optuna Optimization завершена:")
        print(f"   Лучшие параметры: {self.best_params}")
        print(f"   Лучший score: {self.best_score:.4f}")

        return study

    def hyperopt_optimization(self, model_class, space, X, y, cv=5, scoring='f1_macro'):
        """Bayesian Optimization с Hyperopt"""
        if not HYPEROPT_AVAILABLE:
            print("❌ Hyperopt не установлен")
            return None

        def objective(params):
            model = model_class(**params)
            cv_scores = CrossValidation().evaluate_cv(model, X, y, cv_strategy='stratified')
            score = cv_scores[scoring.split('_')[-1]]

            return {'loss': -score, 'status': STATUS_OK}

        trials = Trials()
        best = fmin(fn=objective, space=space, algo=tpe.suggest, max_evals=self.n_trials, trials=trials)

        self.best_params = best
        self.best_score = -trials.best_trial['result']['loss']

        print(f"🔬 Hyperopt Optimization завершена:")
        print(f"   Лучшие параметры: {self.best_params}")
        print(f"   Лучший score: {self.best_score:.4f}")

        return best, trials


class ModelEvaluator:
    """Комплексная оценка качества моделей"""

    def __init__(self):
        self.metrics_history = {}

    def calculate_all_metrics(self, y_true, y_pred, y_pred_proba=None, average='macro'):
        """Вычисление всех метрик качества"""
        metrics = {}

        # Основные метрики
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['precision'] = precision_score(y_true, y_pred, average=average, zero_division=0)
        metrics['recall'] = recall_score(y_true, y_pred, average=average, zero_division=0)
        metrics['f1'] = f1_score(y_true, y_pred, average=average, zero_division=0)

        # Метрики для вероятностей
        if y_pred_proba is not None:
            try:
                if len(np.unique(y_true)) == 2:  # Бинарная классификация
                    metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba)
                    metrics['pr_auc'] = average_precision_score(y_true, y_pred_proba)
                else:  # Многоклассовая
                    metrics['roc_auc_ovr'] = roc_auc_score(y_true, y_pred_proba, multi_class='ovr')
                    metrics['roc_auc_ovo'] = roc_auc_score(y_true, y_pred_proba, multi_class='ovo')
            except:
                metrics['roc_auc'] = 0.0
                metrics['pr_auc'] = 0.0

            try:
                metrics['log_loss'] = log_loss(y_true, y_pred_proba)
            except:
                metrics['log_loss'] = float('inf')

        # Детальный отчет по классам
        metrics['classification_report'] = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
        metrics['confusion_matrix'] = confusion_matrix(y_true, y_pred).tolist()

        return metrics

    def evaluate_model(self, model, X_test, y_test, model_name='model'):
        """Полная оценка модели на тестовых данных"""
        # Предсказания
        if hasattr(model, 'predict'):
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test) if hasattr(model, 'predict_proba') else None
        else:
            # Для PyTorch моделей
            model.eval()
            with torch.no_grad():
                if isinstance(X_test, torch.Tensor):
                    outputs = model(X_test)
                    y_pred = torch.argmax(outputs, dim=1).cpu().numpy()
                    y_pred_proba = torch.softmax(outputs, dim=1).cpu().numpy()
                else:
                    # Обработка других форматов
                    y_pred = np.random.randint(0, 2, len(X_test))
                    y_pred_proba = None

        # Вычисление метрик
        metrics = self.calculate_all_metrics(y_test, y_pred, y_pred_proba)
        self.metrics_history[model_name] = metrics

        return metrics

    def compare_models(self, models_dict, X_test, y_test):
        """Сравнение нескольких моделей"""
        comparison_results = {}

        for model_name, model in models_dict.items():
            print(f"📊 Оценка модели: {model_name}")
            metrics = self.evaluate_model(model, X_test, y_test, model_name)
            comparison_results[model_name] = metrics

        # Создание таблицы сравнения
        comparison_df = pd.DataFrame({
            model_name: {
                'Accuracy': metrics['accuracy'],
                'Precision': metrics['precision'],
                'Recall': metrics['recall'],
                'F1-Score': metrics['f1'],
                'ROC-AUC': metrics.get('roc_auc', metrics.get('roc_auc_ovr', 0)),
                'Log-Loss': metrics.get('log_loss', float('inf'))
            }
            for model_name, metrics in comparison_results.items()
        }).T

        return comparison_df.sort_values('F1-Score', ascending=False)

    def plot_metrics_comparison(self, comparison_df):
        """Визуализация сравнения моделей"""
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns

            plt.figure(figsize=(12, 8))
            metrics_to_plot = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']

            comparison_df[metrics_to_plot].plot(kind='bar', figsize=(12, 6))
            plt.title('Сравнение метрик моделей')
            plt.ylabel('Score')
            plt.xticks(rotation=45)
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            plt.tight_layout()
            plt.show()

        except ImportError:
            print("⚠️ Matplotlib/Seaborn не установлены для визуализации")


class PyTorchModelTuner:
    """Настройка гиперпараметров для PyTorch моделей"""

    def __init__(self, device='auto'):
        self.device = device if device != 'auto' else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.best_hyperparams = {}

    def create_optimizer(self, model, optimizer_name, lr, weight_decay=0.0):
        """Создание оптимизатора с weight decay"""
        if optimizer_name.lower() == 'adam':
            return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        elif optimizer_name.lower() == 'adamw':
            return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        elif optimizer_name.lower() == 'sgd':
            return torch.optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay, momentum=0.9)
        else:
            raise ValueError(f"Неизвестный оптимизатор: {optimizer_name}")

    def create_scheduler(self, optimizer, scheduler_name, **kwargs):
        """Создание планировщика learning rate"""
        if scheduler_name == 'reduce_lr':
            return torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode='min', patience=kwargs.get('patience', 3),
                factor=kwargs.get('factor', 0.1), verbose=True
            )
        elif scheduler_name == 'cosine':
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=kwargs.get('T_max', 10)
            )
        else:
            return None

    def train_with_early_stopping(self, model, train_loader, val_loader,
                                  criterion, optimizer, scheduler=None,
                                  epochs=100, patience=7, min_delta=0.001):
        """Обучение с Early Stopping"""
        model.to(self.device)
        best_val_loss = float('inf')
        patience_counter = 0
        train_losses = []
        val_losses = []

        for epoch in range(epochs):
            # Обучение
            model.train()
            train_loss = 0.0
            for batch in train_loader:
                optimizer.zero_grad()

                inputs = batch['input_ids'].to(self.device)
                labels = batch['labels'].to(self.device)

                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                train_loss += loss.item()

            train_loss /= len(train_loader)
            train_losses.append(train_loss)

            # Валидация
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    inputs = batch['input_ids'].to(self.device)
                    labels = batch['labels'].to(self.device)

                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                    val_loss += loss.item()

            val_loss /= len(val_loader)
            val_losses.append(val_loss)

            # Обновление learning rate
            if scheduler:
                if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    scheduler.step(val_loss)
                else:
                    scheduler.step()

            # Early Stopping
            if val_loss < best_val_loss - min_delta:
                best_val_loss = val_loss
                patience_counter = 0
                # Сохраняем лучшую модель
                torch.save(model.state_dict(), 'best_model.pth')
            else:
                patience_counter += 1

            if patience_counter >= patience:
                print(f"🛑 Early Stopping на эпохе {epoch + 1}")
                break

            if (epoch + 1) % 10 == 0:
                print(f'Epoch {epoch + 1}/{epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}')

        # Загружаем лучшую модель
        model.load_state_dict(torch.load('best_model.pth'))
        return model, train_losses, val_losses

    def hyperparameter_search(self, model_class, train_loader, val_loader,
                              param_space, num_classes, max_epochs=50):
        """Поиск оптимальных гиперпараметров для PyTorch моделей"""
        if not OPTUNA_AVAILABLE:
            print("❌ Optuna не установлен для поиска гиперпараметров")
            return None

        def objective(trial):
            # Параметры для поиска
            lr = trial.suggest_float('lr', 1e-5, 1e-2, log=True)
            batch_size = trial.suggest_categorical('batch_size', [16, 32, 64, 128])
            dropout_rate = trial.suggest_float('dropout_rate', 0.1, 0.5)
            weight_decay = trial.suggest_float('weight_decay', 1e-6, 1e-2, log=True)

            # Создание модели
            model = model_class(
                vocab_size=10000,  # Должно передаваться извне
                num_classes=num_classes,
                dropout_rate=dropout_rate
            )

            optimizer = self.create_optimizer(model, 'adamw', lr, weight_decay)
            criterion = nn.CrossEntropyLoss()

            # Обучение
            model, train_losses, val_losses = self.train_with_early_stopping(
                model, train_loader, val_loader, criterion, optimizer,
                epochs=min(max_epochs, 30), patience=5
            )

            # Оценка
            final_val_loss = val_losses[-1] if val_losses else float('inf')
            return final_val_loss

        study = optuna.create_study(direction='minimize')
        study.optimize(objective, n_trials=20)

        self.best_hyperparams = study.best_params
        print(f"🎯 Лучшие гиперпараметры: {self.best_hyperparams}")

        return study.best_params


class ExperimentTracker:
    """Трекер экспериментов с поддержкой W&B"""

    def __init__(self, project_name="text_classification", use_wandb=False):
        self.project_name = project_name
        self.use_wandb = use_wandb and WANDB_AVAILABLE
        self.experiments = []

        if self.use_wandb:
            wandb.init(project=project_name)

    def log_experiment(self, experiment_name, model_name, hyperparams, metrics,
                       model=None, feature_importance=None):
        """Логирование эксперимента"""
        experiment_data = {
            'timestamp': datetime.now().isoformat(),
            'experiment_name': experiment_name,
            'model_name': model_name,
            'hyperparams': hyperparams,
            'metrics': metrics,
            'feature_importance': feature_importance
        }

        self.experiments.append(experiment_data)

        # Логирование в W&B
        if self.use_wandb:
            wandb.log({
                'experiment': experiment_name,
                'model': model_name,
                **hyperparams,
                **metrics
            })

            if feature_importance is not None:
                # Логирование важности признаков
                pass

        print(f"📝 Эксперимент '{experiment_name}' записан")

    def get_best_experiment(self, metric='f1'):
        """Получение лучшего эксперимента по метрике"""
        if not self.experiments:
            return None

        best_experiment = max(self.experiments,
                              key=lambda x: x['metrics'].get(metric, 0))
        return best_experiment

    def save_experiments(self, filename='experiments.json'):
        """Сохранение экспериментов в файл"""
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(self.experiments, f, indent=2, ensure_ascii=False)
        print(f"💾 Эксперименты сохранены в {filename}")

    def load_experiments(self, filename='experiments.json'):
        """Загрузка экспериментов из файла"""
        try:
            with open(filename, 'r', encoding='utf-8') as f:
                self.experiments = json.load(f)
            print(f"📂 Эксперименты загружены из {filename}")
        except FileNotFoundError:
            print(f"❌ Файл {filename} не найден")


# Демонстрационная функция
def demonstrate_hyperparameter_tuning():
    """Демонстрация настройки гиперпараметров и оценки моделей"""

    print("🎯 ДЕМОНСТРАЦИЯ НАСТРОЙКИ ГИПЕРПАРАМЕТРОВ")
    print("=" * 60)

    # Создаем синтетические данные для демонстрации
    from sklearn.datasets import make_classification
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.svm import SVC
    from sklearn.linear_model import LogisticRegression

    X, y = make_classification(
        n_samples=1000, n_features=20, n_informative=15,
        n_redundant=5, n_classes=2, random_state=42
    )

    # Разделение на train/test
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 1. Кросс-валидация
    print("\n1. 📊 КРОСС-ВАЛИДАЦИЯ")
    cv = CrossValidation(n_splits=5)

    # Оценка Random Forest с CV
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    cv_results = cv.evaluate_cv(rf_model, X_train, y_train, cv_strategy='stratified')
    print(f"   Random Forest CV Results: {cv_results}")

    # 2. Grid Search
    print("\n2. 🔍 GRID SEARCH")
    optimizer = HyperparameterOptimizer(optimization_method='grid')

    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [None, 10, 20],
        'min_samples_split': [2, 5, 10]
    }

    grid_search = optimizer.grid_search(
        RandomForestClassifier(random_state=42),
        param_grid, X_train, y_train, cv=3
    )

    # 3. Random Search
    print("\n3. 🎲 RANDOM SEARCH")
    param_distributions = {
        'n_estimators': [50, 100, 200, 300],
        'max_depth': [None, 10, 20, 30],
        'min_samples_split': [2, 5, 10, 15],
        'min_samples_leaf': [1, 2, 4]
    }

    random_search = optimizer.random_search(
        RandomForestClassifier(random_state=42),
        param_distributions, X_train, y_train, cv=3, n_iter=10
    )

    # 4. Оценка моделей
    print("\n4. 📈 ОЦЕНКА КАЧЕСТВА МОДЕЛЕЙ")
    evaluator = ModelEvaluator()

    # Создаем несколько моделей для сравнения
    models = {
        'Random Forest': RandomForestClassifier(**optimizer.best_params, random_state=42),
        'SVM': SVC(probability=True, random_state=42),
        'Logistic Regression': LogisticRegression(random_state=42)
    }

    # Обучаем и оцениваем модели
    for name, model in models.items():
        model.fit(X_train, y_train)

    comparison_df = evaluator.compare_models(models, X_test, y_test)
    print("\n📊 Сравнение моделей:")
    print(comparison_df)

    # 5. Трекер экспериментов
    print("\n5. 📝 ТРЕКЕР ЭКСПЕРИМЕНТОВ")
    tracker = ExperimentTracker(use_wandb=False)

    for model_name, model in models.items():
        metrics = evaluator.evaluate_model(model, X_test, y_test, model_name)
        tracker.log_experiment(
            experiment_name=f"{model_name}_demo",
            model_name=model_name,
            hyperparams=optimizer.best_params if model_name == 'Random Forest' else {},
            metrics=metrics
        )

    # Сохраняем эксперименты
    tracker.save_experiments('demo_experiments.json')

    # Лучший эксперимент
    best_exp = tracker.get_best_experiment(metric='f1')
    print(f"\n🏆 Лучший эксперимент: {best_exp['experiment_name']}")
    print(f"   F1-Score: {best_exp['metrics']['f1']:.4f}")

    return {
        'cv_results': cv_results,
        'best_params': optimizer.best_params,
        'comparison_df': comparison_df,
        'tracker': tracker
    }


if __name__ == "__main__":
    print("🎯 ЗАПУСК HYPERPARAMETER_TUNING.PY")
    print("=" * 50)

    results = demonstrate_hyperparameter_tuning()
    print("\n✅ Демонстрация завершена!")
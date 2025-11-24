import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any, Union, Optional
import warnings

warnings.filterwarnings('ignore')

# Базовые классификаторы
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, BaggingClassifier, VotingClassifier, StackingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier

# Проверяем доступность библиотек градиентного бустинга
XGB_AVAILABLE = LGB_AVAILABLE = CATBOOST_AVAILABLE = False

try:
    import xgboost as xgb

    XGB_AVAILABLE = True
    print("✅ XGBoost доступен")
except ImportError:
    print("❌ XGBoost не установлен")

try:
    import lightgbm as lgb

    LGB_AVAILABLE = True
    print("✅ LightGBM доступен")
except ImportError:
    print("❌ LightGBM не установлен")

try:
    from catboost import CatBoostClassifier

    CATBOOST_AVAILABLE = True
    print("✅ CatBoost доступен")
except ImportError:
    print("❌ CatBoost не установлен")

# AutoML библиотеки (опционально)
AUTOSKLEARN_AVAILABLE = TPOT_AVAILABLE = H2O_AVAILABLE = False

try:
    import autosklearn.classification
    import autosklearn.metrics

    AUTOSKLEARN_AVAILABLE = True
    print("✅ AutoSklearn доступен")
except ImportError:
    print("❌ AutoSklearn не установлен")

try:
    from tpot import TPOTClassifier

    TPOT_AVAILABLE = True
    print("✅ TPOT доступен")
except ImportError:
    print("❌ TPOT не установлен")

try:
    import h2o
    from h2o.automl import H2OAutoML

    H2O_AVAILABLE = True
    print("✅ H2O доступен")
except ImportError:
    print("❌ H2O не установлен")


class RobustClassicalClassifiers:
    """Устойчивый класс классификаторов с исправленной логикой именования моделей"""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.models = {}
        self.results = {}
        self.scaler = StandardScaler()
        self.is_fitted = False

    def prepare_data(self, X: np.ndarray, y: np.ndarray = None) -> Tuple[np.ndarray, np.ndarray]:
        """Подготовка данных"""
        if len(X.shape) == 1:
            X = X.reshape(-1, 1)
        return X, y

    def evaluate_model(self, model, X: np.ndarray, y: np.ndarray, cv: int = 5) -> Dict[str, float]:
        """Оценка модели с кросс-валидацией"""
        try:
            cv_scores = cross_val_score(
                model, X, y,
                cv=StratifiedKFold(n_splits=cv, shuffle=True, random_state=self.random_state),
                scoring='accuracy'
            )
            return {
                'mean_cv_score': np.mean(cv_scores),
                'std_cv_score': np.std(cv_scores),
                'cv_scores': cv_scores.tolist()
            }
        except Exception as e:
            print(f"Ошибка при оценке модели: {e}")
            return {
                'mean_cv_score': 0.0,
                'std_cv_score': 0.0,
                'cv_scores': [],
                'error': str(e)
            }

    # === БАЗОВЫЕ АЛГОРИТМЫ (всегда доступны) ===

    def logistic_regression(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        """Логистическая регрессия"""
        X_processed, y_processed = self.prepare_data(X, y)

        models = {
            'lr_l2': LogisticRegression(penalty='l2', random_state=self.random_state, max_iter=1000),
            'lr_l1': LogisticRegression(penalty='l1', solver='liblinear', random_state=self.random_state,
                                        max_iter=1000),
        }

        results = {}
        for name, model in models.items():
            pipeline = Pipeline([
                ('scaler', StandardScaler()),
                ('classifier', model)
            ])
            scores = self.evaluate_model(pipeline, X_processed, y_processed)
            try:
                pipeline.fit(X_processed, y_processed)
                self.models[name] = pipeline
                results[name] = scores
            except Exception as e:
                print(f"Ошибка при обучении {name}: {e}")
                results[name] = {'error': str(e)}

        self.results['logistic_regression'] = results
        return results

    def svm_classifier(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        """SVM классификатор"""
        X_processed, y_processed = self.prepare_data(X, y)

        models = {
            'svm_linear': SVC(kernel='linear', random_state=self.random_state, probability=True),
            'svm_rbf': SVC(kernel='rbf', random_state=self.random_state, probability=True),
        }

        results = {}
        for name, model in models.items():
            pipeline = Pipeline([
                ('scaler', StandardScaler()),
                ('classifier', model)
            ])
            scores = self.evaluate_model(pipeline, X_processed, y_processed)
            try:
                pipeline.fit(X_processed, y_processed)
                self.models[name] = pipeline
                results[name] = scores
            except Exception as e:
                print(f"Ошибка при обучении {name}: {e}")
                results[name] = {'error': str(e)}

        self.results['svm'] = results
        return results

    def random_forest_classifier(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        """Случайный лес"""
        X_processed, y_processed = self.prepare_data(X, y)

        model = RandomForestClassifier(
            n_estimators=100,
            random_state=self.random_state,
            n_jobs=-1
        )

        scores = self.evaluate_model(model, X_processed, y_processed)
        try:
            model.fit(X_processed, y_processed)
            self.models['random_forest'] = model
            self.results['random_forest'] = scores
        except Exception as e:
            print(f"Ошибка при обучении Random Forest: {e}")
            scores = {'error': str(e)}

        return scores

    def naive_bayes_classifier(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        """Наивный байесовский классификатор"""
        X_processed, y_processed = self.prepare_data(X, y)

        model = GaussianNB()

        scores = self.evaluate_model(model, X_processed, y_processed)
        try:
            model.fit(X_processed, y_processed)
            self.models['naive_bayes'] = model
            self.results['naive_bayes'] = scores
        except Exception as e:
            print(f"Ошибка при обучении Naive Bayes: {e}")
            scores = {'error': str(e)}

        return scores

    def knn_classifier(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        """K-ближайших соседей"""
        X_processed, y_processed = self.prepare_data(X, y)

        model = KNeighborsClassifier(n_jobs=-1)

        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('classifier', model)
        ])

        scores = self.evaluate_model(pipeline, X_processed, y_processed)
        try:
            pipeline.fit(X_processed, y_processed)
            self.models['knn'] = pipeline
            self.results['knn'] = scores
        except Exception as e:
            print(f"Ошибка при обучении KNN: {e}")
            scores = {'error': str(e)}

        return scores

    # === ГРАДИЕНТНЫЙ БУСТИНГ (если доступен) ===

    def gradient_boosting_models(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        """Градиентный бустинг - КАЖДАЯ МОДЕЛЬ СОХРАНЯЕТСЯ ОТДЕЛЬНО"""
        X_processed, y_processed = self.prepare_data(X, y)
        results = {}

        # XGBoost
        if XGB_AVAILABLE:
            try:
                xgb_model = xgb.XGBClassifier(
                    n_estimators=100,
                    random_state=self.random_state,
                    n_jobs=-1,
                    verbosity=0  # Убираем лишний вывод
                )
                xgb_scores = self.evaluate_model(xgb_model, X_processed, y_processed)
                xgb_model.fit(X_processed, y_processed)
                self.models['xgboost'] = xgb_model  # Сохраняем как 'xgboost'
                results['xgboost'] = xgb_scores
                print(f"  ✅ XGBoost обучен: {xgb_scores['mean_cv_score']:.4f}")
            except Exception as e:
                print(f"  ❌ Ошибка при обучении XGBoost: {e}")
                results['xgboost'] = {'error': str(e)}

        # LightGBM
        if LGB_AVAILABLE:
            try:
                lgb_model = lgb.LGBMClassifier(
                    n_estimators=100,
                    random_state=self.random_state,
                    n_jobs=-1,
                    verbose=-1  # Убираем лишний вывод
                )
                lgb_scores = self.evaluate_model(lgb_model, X_processed, y_processed)
                lgb_model.fit(X_processed, y_processed)
                self.models['lightgbm'] = lgb_model  # Сохраняем как 'lightgbm'
                results['lightgbm'] = lgb_scores
                print(f"  ✅ LightGBM обучен: {lgb_scores['mean_cv_score']:.4f}")
            except Exception as e:
                print(f"  ❌ Ошибка при обучении LightGBM: {e}")
                results['lightgbm'] = {'error': str(e)}

        # CatBoost
        if CATBOOST_AVAILABLE:
            try:
                cat_model = CatBoostClassifier(
                    iterations=100,
                    random_state=self.random_state,
                    verbose=False,
                    thread_count=-1
                )
                cat_scores = self.evaluate_model(cat_model, X_processed, y_processed)
                cat_model.fit(X_processed, y_processed)
                self.models['catboost'] = cat_model  # Сохраняем как 'catboost'
                results['catboost'] = cat_scores
                print(f"  ✅ CatBoost обучен: {cat_scores['mean_cv_score']:.4f}")
            except Exception as e:
                print(f"  ❌ Ошибка при обучении CatBoost: {e}")
                results['catboost'] = {'error': str(e)}

        if results:
            self.results['gradient_boosting'] = results
        else:
            self.results['gradient_boosting'] = {'error': 'Нет доступных библиотек градиентного бустинга'}

        return results

    # === АНСАМБЛИРОВАНИЕ ===

    def bagging_classifier(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        """Баггинг классификатор"""
        X_processed, y_processed = self.prepare_data(X, y)

        base_estimator = DecisionTreeClassifier(random_state=self.random_state)

        bagging_model = BaggingClassifier(
            estimator=base_estimator,
            n_estimators=10,
            random_state=self.random_state,
            n_jobs=-1
        )

        scores = self.evaluate_model(bagging_model, X_processed, y_processed)
        try:
            bagging_model.fit(X_processed, y_processed)
            self.models['bagging'] = bagging_model
            self.results['bagging'] = scores
            print(f"  ✅ Bagging обучен: {scores['mean_cv_score']:.4f}")
        except Exception as e:
            print(f"  ❌ Ошибка при обучении Bagging: {e}")
            scores = {'error': str(e)}

        return scores

    def voting_classifier(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        """Голосующий классификатор"""
        X_processed, y_processed = self.prepare_data(X, y)

        # Создаем базовые модели
        estimators = [
            ('lr', LogisticRegression(random_state=self.random_state, max_iter=1000)),
            ('svm', SVC(probability=True, random_state=self.random_state)),
            ('rf', RandomForestClassifier(random_state=self.random_state))
        ]

        voting_model = VotingClassifier(
            estimators=estimators,
            voting='soft',
            n_jobs=-1
        )

        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('voting', voting_model)
        ])

        scores = self.evaluate_model(pipeline, X_processed, y_processed)
        try:
            pipeline.fit(X_processed, y_processed)
            self.models['voting'] = pipeline
            self.results['voting'] = scores
            print(f"  ✅ Voting обучен: {scores['mean_cv_score']:.4f}")
        except Exception as e:
            print(f"  ❌ Ошибка при обучении Voting: {e}")
            scores = {'error': str(e)}

        return scores

    def stacking_classifier(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        """Стекинг классификатор"""
        X_processed, y_processed = self.prepare_data(X, y)

        # Базовые модели
        base_estimators = [
            ('lr', LogisticRegression(random_state=self.random_state, max_iter=1000)),
            ('svm', SVC(probability=True, random_state=self.random_state)),
            ('rf', RandomForestClassifier(random_state=self.random_state))
        ]

        # Мета-модель
        meta_estimator = LogisticRegression(random_state=self.random_state, max_iter=1000)

        stacking_model = StackingClassifier(
            estimators=base_estimators,
            final_estimator=meta_estimator,
            cv=5,
            n_jobs=-1
        )

        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('stacking', stacking_model)
        ])

        scores = self.evaluate_model(pipeline, X_processed, y_processed)
        try:
            pipeline.fit(X_processed, y_processed)
            self.models['stacking'] = pipeline
            self.results['stacking'] = scores
            print(f"  ✅ Stacking обучен: {scores['mean_cv_score']:.4f}")
        except Exception as e:
            print(f"  ❌ Ошибка при обучении Stacking: {e}")
            scores = {'error': str(e)}

        return scores

    # === AUTOML ПОДХОДЫ (если доступны) ===

    def automl_classifiers(self, X: np.ndarray, y: np.ndarray, time_limit: int = 60) -> Dict[str, Any]:
        """AutoML классификаторы"""
        results = {}

        # TPOT
        if TPOT_AVAILABLE:
            try:
                print("  Запуск TPOT...")
                tpot = TPOTClassifier(
                    generations=2,
                    population_size=10,
                    random_state=self.random_state,
                    verbosity=1,
                    n_jobs=-1,
                    max_time_mins=time_limit // 60
                )
                tpot.fit(X, y)

                cv_scores = cross_val_score(tpot.fitted_pipeline_, X, y, cv=3)
                results['tpot'] = {
                    'mean_cv_score': np.mean(cv_scores),
                    'std_cv_score': np.std(cv_scores),
                    'cv_scores': cv_scores.tolist()
                }
                self.models['tpot'] = tpot
                print(f"  ✅ TPOT завершен: {np.mean(cv_scores):.4f}")
            except Exception as e:
                print(f"  ❌ Ошибка TPOT: {e}")
                results['tpot'] = {'error': str(e)}

        # AutoSklearn
        if AUTOSKLEARN_AVAILABLE:
            try:
                print("  Запуск AutoSklearn...")
                automl = autosklearn.classification.AutoSklearnClassifier(
                    time_left_for_this_task=time_limit,
                    n_jobs=-1,
                    random_state=self.random_state
                )
                automl.fit(X, y)

                cv_scores = cross_val_score(automl, X, y, cv=3)
                results['autosklearn'] = {
                    'mean_cv_score': np.mean(cv_scores),
                    'std_cv_score': np.std(cv_scores),
                    'cv_scores': cv_scores.tolist()
                }
                self.models['autosklearn'] = automl
                print(f"  ✅ AutoSklearn завершен: {np.mean(cv_scores):.4f}")
            except Exception as e:
                print(f"  ❌ Ошибка AutoSklearn: {e}")
                results['autosklearn'] = {'error': str(e)}

        # H2O
        if H2O_AVAILABLE:
            try:
                print("  Запуск H2O AutoML...")
                h2o.init()
                df = pd.DataFrame(X)
                df['target'] = y
                h2o_frame = h2o.H2OFrame(df)
                h2o_frame['target'] = h2o_frame['target'].asfactor()

                automl = H2OAutoML(
                    max_runtime_secs=time_limit,
                    seed=self.random_state
                )
                automl.train(y='target', training_frame=h2o_frame)

                results['h2o_automl'] = {
                    'leaderboard': automl.leaderboard.as_data_frame(),
                    'leader_model': str(automl.leader)
                }
                self.models['h2o_automl'] = automl
                print(f"  ✅ H2O AutoML завершен")
            except Exception as e:
                print(f"  ❌ Ошибка H2O: {e}")
                results['h2o_automl'] = {'error': str(e)}

        if results:
            self.results['automl'] = results

        return results

    # === ОСНОВНЫЕ МЕТОДЫ ===

    def run_all_classifiers(self, X: np.ndarray, y: np.ndarray,
                            include_automl: bool = False) -> Dict[str, Any]:
        """Запуск всех доступных классификаторов"""
        print("=" * 60)
        print("ЗАПУСК КЛАССИФИКАТОРОВ")
        print("=" * 60)

        # Всегда доступные алгоритмы
        print("1. Базовые алгоритмы...")
        self.logistic_regression(X, y)
        self.svm_classifier(X, y)
        self.random_forest_classifier(X, y)
        self.naive_bayes_classifier(X, y)
        self.knn_classifier(X, y)

        # Градиентный бустинг (если доступен)
        print("2. Градиентный бустинг...")
        self.gradient_boosting_models(X, y)

        # Ансамбли
        print("3. Ансамбли...")
        self.bagging_classifier(X, y)
        self.voting_classifier(X, y)
        self.stacking_classifier(X, y)

        # AutoML (опционально)
        if include_automl:
            print("4. AutoML...")
            self.automl_classifiers(X, y)

        self.is_fitted = True
        print("✅ Все классификаторы завершены")
        return self.get_comparison_report()

    def get_comparison_report(self) -> pd.DataFrame:
        """Сравнительный отчет"""
        comparison_data = []

        for model_type, results in self.results.items():
            if isinstance(results, dict):
                if 'mean_cv_score' in results:
                    # Одиночная модель
                    comparison_data.append({
                        'Model': model_type,
                        'Mean CV Score': results.get('mean_cv_score', 0),
                        'Std CV Score': results.get('std_cv_score', 0),
                        'Status': '✅' if 'mean_cv_score' in results else '❌'
                    })
                else:
                    # Множественные модели
                    for submodel, subresults in results.items():
                        if isinstance(subresults, dict) and 'mean_cv_score' in subresults:
                            comparison_data.append({
                                'Model': f"{model_type}_{submodel}",
                                'Mean CV Score': subresults.get('mean_cv_score', 0),
                                'Std CV Score': subresults.get('std_cv_score', 0),
                                'Status': '✅'
                            })
                        elif isinstance(subresults, dict) and 'error' in subresults:
                            comparison_data.append({
                                'Model': f"{model_type}_{submodel}",
                                'Mean CV Score': 0,
                                'Std CV Score': 0,
                                'Status': f'❌ {subresults["error"][:30]}...'
                            })

        df = pd.DataFrame(comparison_data)
        if not df.empty:
            df = df.sort_values('Mean CV Score', ascending=False)
        return df

    def predict(self, X: np.ndarray, model_name: str = None) -> np.ndarray:
        """Предсказание"""
        if not self.is_fitted:
            raise ValueError("Сначала вызовите run_all_classifiers()")

        X_processed, _ = self.prepare_data(X, None)

        if model_name:
            # Прямой поиск модели
            if model_name in self.models:
                return self.models[model_name].predict(X_processed)
            else:
                # Если модель не найдена, ищем по части имени
                available_models = list(self.models.keys())
                for available_model in available_models:
                    if model_name.lower() in available_model.lower():
                        print(f"  Используем модель: {available_model}")
                        return self.models[available_model].predict(X_processed)

                raise ValueError(f"Модель {model_name} не найдена. Доступные модели: {available_models}")
        else:
            best_model_name = self.get_best_model()
            return self.models[best_model_name].predict(X_processed)

    def get_best_model(self) -> str:
        """Лучшая модель - возвращает реальное имя модели из словаря"""
        df = self.get_comparison_report()
        if df.empty:
            raise ValueError("Нет результатов")

        best_model_display_name = df.iloc[0]['Model']

        # Маппинг отображаемых имен на реальные имена моделей
        model_mapping = {
            'gradient_boosting_xgboost': 'xgboost',
            'gradient_boosting_lightgbm': 'lightgbm',
            'gradient_boosting_catboost': 'catboost',
            'logistic_regression_lr_l2': 'lr_l2',
            'logistic_regression_lr_l1': 'lr_l1',
            'svm_svm_linear': 'svm_linear',
            'svm_svm_rbf': 'svm_rbf',
            'random_forest': 'random_forest',
            'naive_bayes': 'naive_bayes',
            'knn': 'knn',
            'bagging': 'bagging',
            'voting': 'voting',
            'stacking': 'stacking',
            'tpot': 'tpot',
            'autosklearn': 'autosklearn',
            'h2o_automl': 'h2o_automl'
        }

        # Получаем реальное имя модели
        real_model_name = model_mapping.get(best_model_display_name, best_model_display_name)

        # Проверяем, что модель существует
        if real_model_name not in self.models:
            # Если нет, ищем первую доступную модель
            available_models = list(self.models.keys())
            if available_models:
                real_model_name = available_models[0]
                print(f"  ⚠️  Лучшая модель {best_model_display_name} не найдена, используем {real_model_name}")
            else:
                raise ValueError("Нет доступных моделей")

        print(f"  🏆 Лучшая модель: {best_model_display_name} -> {real_model_name}")
        return real_model_name

    def get_model_info(self) -> Dict[str, Any]:
        """Информация о всех обученных моделях"""
        info = {
            'total_models': len(self.models),
            'available_models': list(self.models.keys()),
            'results_summary': {}
        }

        for model_name, model in self.models.items():
            info['results_summary'][model_name] = {
                'model_type': type(model).__name__,
                'is_fitted': hasattr(model, 'predict')
            }

        return info


# Упрощенные функции
def quick_classify(X: np.ndarray, y: np.ndarray) -> RobustClassicalClassifiers:
    """Быстрая классификация"""
    classifier = RobustClassicalClassifiers()
    classifier.run_all_classifiers(X, y)
    return classifier


if __name__ == "__main__":
    # Тестирование
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split

    print("ТЕСТИРОВАНИЕ КЛАССИФИКАТОРОВ")
    print("=" * 50)

    # Создаем данные
    X, y = make_classification(
        n_samples=500,
        n_features=20,
        n_classes=2,
        random_state=42
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Запускаем классификаторы
    classifier = RobustClassicalClassifiers()
    results = classifier.run_all_classifiers(X_train, y_train)

    print("\nРЕЗУЛЬТАТЫ:")
    print("=" * 50)
    print(results.to_string(index=False))

    # Информация о моделях
    model_info = classifier.get_model_info()
    print(f"\n📊 Обучено моделей: {model_info['total_models']}")
    print(f"📋 Доступные модели: {model_info['available_models']}")

    # Лучшая модель
    best_model = classifier.get_best_model()
    print(f"\n🏆 ЛУЧШАЯ МОДЕЛЬ: {best_model}")

    # Предсказание
    try:
        y_pred = classifier.predict(X_test, best_model)
        accuracy = accuracy_score(y_test, y_pred)
        print(f"📊 Точность на тесте: {accuracy:.4f}")

        # Дополнительная проверка
        print(f"\n🔍 Проверка доступности модели '{best_model}': {best_model in classifier.models}")

    except Exception as e:
        print(f"❌ Ошибка при предсказании: {e}")
        print(f"Доступные модели: {list(classifier.models.keys())}")
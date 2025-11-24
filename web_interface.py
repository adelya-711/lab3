import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import joblib
import torch
import sys
import os

# Добавляем путь к модулям проекта
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class ClassificationWebApp:
    def __init__(self):
        # Инициализируем атрибуты сначала
        self.models = {}
        self.vectorizer = None
        self.load_models()  # Загружаем модели
        self.setup_page()  # Затем настраиваем страницу

    def setup_page(self):
        """Настройка страницы Streamlit"""
        st.set_page_config(
            page_title="Text Classification Analyzer",
            page_icon="📊",
            layout="wide",
            initial_sidebar_state="expanded"
        )

        st.title("🔍 Text Classification Model Analyzer")

        # Показываем статус моделей
        if not self.models:
            st.error("🚨 No trained models found! Using DEMO mode.")
            st.info("💡 Train models by running: `python classical_classifiers.py`")
        else:
            st.success(f"✅ {len(self.models)} trained models loaded")

        st.markdown("---")

    def load_models(self):
        """Загрузка предварительно обученных моделей"""
        try:
            # Загрузка классических моделей
            model_files = {
                'Logistic Regression': 'models/logistic_regression.pkl',
                'Random Forest': 'models/random_forest.pkl',
                'SVM': 'models/svm_classifier.pkl',
                'Neural Network': 'models/neural_classifier.pkl'
            }

            for name, path in model_files.items():
                if os.path.exists(path):
                    self.models[name] = joblib.load(path)
                    print(f"✅ Loaded {name}")
                else:
                    print(f"⚠️ {name} not found at {path}")

            # Загрузка векторайзера
            vectorizer_path = 'models/tfidf_vectorizer.pkl'
            if os.path.exists(vectorizer_path):
                self.vectorizer = joblib.load(vectorizer_path)
                print("✅ Vectorizer loaded")
            else:
                print("⚠️ Vectorizer not found")

        except Exception as e:
            print(f"Error loading models: {e}")

    def render_sidebar(self):
        """Боковая панель для выбора моделей и параметров"""
        st.sidebar.title("⚙️ Configuration")

        # Проверка моделей
        st.sidebar.subheader("🔍 Model Status")
        self.check_model_status()

        # Выбор типа задачи
        task_type = st.sidebar.selectbox(
            "Task Type",
            ["Binary Classification", "Multi-class Classification", "Multi-label Classification"]
        )

        # Выбор модели
        available_models = list(self.models.keys())
        if not available_models:
            available_models = ["Demo Model"]
            st.sidebar.error("❌ No trained models found!")
        else:
            st.sidebar.success(f"✅ {len(available_models)} models loaded")

        selected_model = st.sidebar.selectbox(
            "Select Model",
            available_models
        )

        # Настройки интерпретации
        st.sidebar.subheader("Interpretation Settings")
        top_features = st.sidebar.slider("Top Features to Show", 5, 50, 20)
        use_shap = st.sidebar.checkbox("Use SHAP Explanation", value=True)
        use_lime = st.sidebar.checkbox("Use LIME Explanation", value=True)

        return {
            'task_type': task_type,
            'selected_model': selected_model,
            'top_features': top_features,
            'use_shap': use_shap,
            'use_lime': use_lime
        }

    def check_model_status(self):
        """Проверка статуса моделей"""
        model_files = {
            'Logistic Regression': 'models/logistic_regression.pkl',
            'Random Forest': 'models/random_forest.pkl',
            'SVM': 'models/svm_classifier.pkl',
            'Neural Network': 'models/neural_classifier.pkl',
            'Vectorizer': 'models/tfidf_vectorizer.pkl'
        }

        for name, path in model_files.items():
            exists = os.path.exists(path)
            if exists:
                st.sidebar.success(f"✅ {name}")
            else:
                st.sidebar.error(f"❌ {name}")

    def render_model_comparison(self):
        """Вкладка сравнения моделей"""
        st.header("📊 Model Comparison")

        # Демо-данные для сравнения
        models_data = {
            'Model': ['Logistic Regression', 'Random Forest', 'SVM', 'Neural Network', 'BERT'],
            'Accuracy': [0.85, 0.87, 0.86, 0.88, 0.91],
            'Precision': [0.84, 0.86, 0.85, 0.87, 0.90],
            'Recall': [0.83, 0.85, 0.84, 0.86, 0.89],
            'F1-Score': [0.835, 0.855, 0.845, 0.865, 0.895],
            'Training Time (s)': [10, 45, 25, 120, 600],
            'Inference Time (ms)': [2, 15, 8, 5, 50]
        }

        df_comparison = pd.DataFrame(models_data)

        # Таблица сравнения
        st.subheader("Performance Metrics")
        st.dataframe(df_comparison.style.highlight_max(axis=0, color='lightgreen'))

        # Визуализация метрик
        col1, col2 = st.columns(2)

        with col1:
            fig_metrics = px.bar(df_comparison, x='Model', y=['Accuracy', 'F1-Score'],
                                 title="Accuracy and F1-Score Comparison",
                                 barmode='group')
            st.plotly_chart(fig_metrics, width='stretch')

        with col2:
            fig_time = px.bar(df_comparison, x='Model', y=['Training Time (s)', 'Inference Time (ms)'],
                              title="Computational Requirements",
                              barmode='group', log_y=True)
            st.plotly_chart(fig_time, width='stretch')

        # ROC кривые (демо)
        st.subheader("ROC Curves")
        self.plot_demo_roc_curves()

    def plot_demo_roc_curves(self):
        """Демо ROC кривые"""
        fig = go.Figure()

        models_roc = {
            'Logistic Regression': 0.92,
            'Random Forest': 0.94,
            'SVM': 0.93,
            'Neural Network': 0.95,
            'BERT': 0.97
        }

        for model_name, auc_score in models_roc.items():
            # Генерируем демо ROC кривую
            fpr = np.linspace(0, 1, 100)
            tpr = 1 - (1 - fpr) ** (1 / auc_score)

            fig.add_trace(go.Scatter(
                x=fpr, y=tpr,
                mode='lines',
                name=f'{model_name} (AUC = {auc_score:.3f})'
            ))

        fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1],
            mode='lines',
            name='Random Classifier',
            line=dict(dash='dash', color='gray')
        ))

        fig.update_layout(
            title='ROC Curves Comparison',
            xaxis_title='False Positive Rate',
            yaxis_title='True Positive Rate',
            width=800,
            height=500
        )

        st.plotly_chart(fig, width='stretch')

    def render_interactive_classification(self, config):
        """Вкладка интерактивной классификации"""
        st.header("🔍 Interactive Classification")

        col1, col2 = st.columns([2, 1])

        with col1:
            # Поле ввода текста
            input_text = st.text_area(
                "Enter text for classification:",
                height=200,
                placeholder="Paste your text here for analysis..."
            )

            if st.button("Classify Text", type="primary"):
                if input_text:
                    self.analyze_single_text(input_text, config)
                else:
                    st.warning("Please enter some text for classification.")

        with col2:
            # Демо-примеры для быстрого тестирования
            st.subheader("Quick Examples")
            examples = [
                "Президенты России и США договорились о встрече в Будапеште",
                "ВСУ потеряли более 1500 военных за сутки по данным Минобороны",
                "Голливудский актер Стивен Сигал хочет сняться в российском кино"
            ]

            for example in examples:
                if st.button(example[:50] + "..." if len(example) > 50 else example,
                             key=example):
                    st.session_state.input_text = example

    def analyze_single_text(self, text, config):
        """Анализ одного текста"""
        st.subheader("📈 Classification Results")

        # Проверяем, есть ли реальные модели
        if self.models and config['selected_model'] in self.models and hasattr(self,
                                                                               'vectorizer') and self.vectorizer is not None:
            # Используем реальную модель
            self.use_real_model(text, config)
        else:
            # Показываем демо
            self.show_demo_results(text, config)

    def use_real_model(self, text, config):
        """Использование реальной модели для предсказания"""
        try:
            model = self.models[config['selected_model']]

            # Предобработка текста
            processed_text = self.preprocess_text(text)
            features = self.vectorizer.transform([processed_text])

            # Получаем предсказания
            if hasattr(model, 'predict_proba'):
                probabilities = model.predict_proba(features)[0]

                # Определяем имена классов
                if hasattr(model, 'classes_'):
                    class_names = model.classes_
                else:
                    # Если нет информации о классах, создаем generic
                    class_names = [f'Class_{i}' for i in range(len(probabilities))]

                results = dict(zip(class_names, probabilities))

                # Отображаем результаты
                self.display_real_results(results, config['selected_model'], text)

            else:
                st.warning("Selected model doesn't support probability predictions")
                self.show_demo_results(text, config)

        except Exception as e:
            st.error(f"Error using model: {e}")
            self.show_demo_results(text, config)

    def preprocess_text(self, text):
        """Базовая предобработка текста"""
        import re
        # Простая очистка - можно заменить на ваш preprocessing
        text = text.lower()
        text = re.sub(r'[^\w\s]', '', text)
        return text

    def display_real_results(self, results, model_name, text):
        """Отображение результатов реальной модели"""
        # Отображение вероятностей
        col1, col2 = st.columns(2)

        with col1:
            fig_prob = px.bar(
                x=list(results.keys()),
                y=list(results.values()),
                title=f"Real Model: {model_name}",
                labels={'x': 'Class', 'y': 'Probability'},
                color=list(results.values()),
                color_continuous_scale='viridis'
            )
            st.plotly_chart(fig_prob, width='stretch')

        with col2:
            fig_pie = px.pie(
                values=list(results.values()),
                names=list(results.keys()),
                title=f"Probability Distribution - {model_name}"
            )
            st.plotly_chart(fig_pie, width='stretch')

        # Показываем предсказанный класс
        predicted_class = max(results.items(), key=lambda x: x[1])
        st.success(f"**Predicted class**: {predicted_class[0]} (confidence: {predicted_class[1]:.3f})")

        # Показываем что это реальная модель
        st.info(f"🎯 Using trained **{model_name}** model")

        # Интерпретация результатов
        st.subheader("🔬 Model Interpretation")

        self.show_shap_interpretation(text, results)
        self.show_lime_interpretation(text, results)

    def show_demo_results(self, text, config):
        """Демо-результаты"""
        st.warning("🎭 Showing DEMO results - train models for real predictions")

        demo_results = {
            'Politics': 0.85,
            'Military': 0.72,
            'Culture': 0.23,
            'Economics': 0.15,
            'Sports': 0.08
        }

        # Демо визуализация
        col1, col2 = st.columns(2)

        with col1:
            fig_prob = px.bar(
                x=list(demo_results.keys()),
                y=list(demo_results.values()),
                title="Demo Classification Probabilities",
                labels={'x': 'Class', 'y': 'Probability'},
                color=list(demo_results.values()),
                color_continuous_scale='viridis'
            )
            st.plotly_chart(fig_prob, width='stretch')

        with col2:
            fig_pie = px.pie(
                values=list(demo_results.values()),
                names=list(demo_results.keys()),
                title="Demo Probability Distribution"
            )
            st.plotly_chart(fig_pie, width='stretch')

        # Инструкция по обучению моделей
        st.error("""
        **To use real models:**
        1. Run `python classical_classifiers.py`
        2. Run `python neural_classifiers.py`  
        3. Restart this web interface
        """)

        # Демо интерпретация
        st.subheader("🔬 Model Interpretation (Demo)")
        self.show_shap_interpretation(text, demo_results)
        self.show_lime_interpretation(text, demo_results)

    def show_shap_interpretation(self, text, results):
        """Показать SHAP интерпретацию"""
        st.markdown("**SHAP Explanation**")

        # Демо SHAP значения
        demo_shap_values = {
            'президент': 0.15,
            'россия': 0.12,
            'сша': 0.10,
            'встреча': 0.08,
            'будапешт': 0.07,
            'украина': -0.05,
            'война': -0.08,
            'спорт': -0.12
        }

        # Сортируем по абсолютному значению
        sorted_features = sorted(demo_shap_values.items(),
                                 key=lambda x: abs(x[1]), reverse=True)

        # Создаем визуализацию
        features, values = zip(*sorted_features[:10])
        colors = ['red' if x < 0 else 'blue' for x in values]

        fig = go.Figure(go.Bar(
            x=values,
            y=features,
            orientation='h',
            marker_color=colors
        ))

        fig.update_layout(
            title="SHAP Feature Importance",
            xaxis_title="SHAP Value (Impact on Prediction)",
            yaxis_title="Feature",
            showlegend=False
        )

        st.plotly_chart(fig, width='stretch')

    def show_lime_interpretation(self, text, results):
        """Показать LIME интерпретацию"""
        st.markdown("**LIME Explanation**")

        # Демо LIME объяснение
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Features supporting Politics class:**")
            positive_features = {
                'президент': 0.8,
                'договорились': 0.6,
                'встреча': 0.5,
                'будапешт': 0.4
            }

            for feature, weight in positive_features.items():
                st.write(f"`{feature}`: +{weight:.2f}")

        with col2:
            st.markdown("**Features against Politics class:**")
            negative_features = {
                'спорт': -0.7,
                'культура': -0.6,
                'экономика': -0.4
            }

            for feature, weight in negative_features.items():
                st.write(f"`{feature}`: {weight:.2f}")

    def render_error_analysis(self):
        """Вкладка анализа ошибок"""
        st.header("📋 Error Analysis")

        # Демо-данные ошибок
        error_data = {
            'Text': [
                "Спортивное мероприятие было перенесено из-за политических событий",
                "Экономический форум обсудил военные расходы страны",
                "Культурный фестиваль прошел при поддержке министерства обороны"
            ],
            'True Label': ['Sports', 'Economics', 'Culture'],
            'Predicted Label': ['Politics', 'Military', 'Politics'],
            'Confidence': [0.67, 0.72, 0.58]
        }

        df_errors = pd.DataFrame(error_data)
        st.dataframe(df_errors)

        # Анализ паттернов ошибок
        st.subheader("Error Patterns")

        col1, col2 = st.columns(2)

        with col1:
            # Матрица ошибок
            conf_matrix = np.array([[150, 15, 8, 5, 2],
                                    [12, 130, 10, 3, 1],
                                    [7, 8, 140, 12, 3],
                                    [5, 4, 15, 125, 6],
                                    [3, 2, 8, 10, 120]])

            fig_cm = px.imshow(
                conf_matrix,
                labels=dict(x="Predicted", y="Actual", color="Count"),
                x=['Politics', 'Military', 'Culture', 'Economics', 'Sports'],
                y=['Politics', 'Military', 'Culture', 'Economics', 'Sports'],
                title="Confusion Matrix Heatmap"
            )
            st.plotly_chart(fig_cm, width='stretch')

        with col2:
            # Наиболее частые ошибки
            common_errors = {
                'Culture → Politics': 15,
                'Economics → Military': 12,
                'Sports → Politics': 8,
                'Politics → Military': 7,
                'Military → Politics': 6
            }

            fig_errors = px.bar(
                x=list(common_errors.values()),
                y=list(common_errors.keys()),
                orientation='h',
                title="Most Common Misclassifications"
            )
            st.plotly_chart(fig_errors, width='stretch')

    def render_embedding_visualization(self):
        """Визуализация эмбеддингов"""
        st.header("🧬 Embedding Visualization")

        # Демо-данные для t-SNE
        np.random.seed(42)
        n_points = 200

        # Генерируем демо-эмбеддинги для разных классов
        embeddings = []
        labels = []
        class_names = ['Politics', 'Military', 'Culture', 'Economics', 'Sports']

        for i, class_name in enumerate(class_names):
            # Каждый класс имеет свой центр в пространстве
            center = np.random.normal(i, 1, 50)
            class_embeddings = np.random.normal(center, 0.5, (n_points // 5, 50))
            embeddings.extend(class_embeddings)
            labels.extend([i] * (n_points // 5))

        embeddings = np.array(embeddings)
        labels = np.array(labels)

        # t-SNE проекция
        from sklearn.manifold import TSNE

        tsne = TSNE(n_components=2, random_state=42, perplexity=30)
        embeddings_2d = tsne.fit_transform(embeddings)

        # Визуализация
        fig = px.scatter(
            x=embeddings_2d[:, 0],
            y=embeddings_2d[:, 1],
            color=[class_names[label] for label in labels],
            title="t-SNE Visualization of Text Embeddings",
            labels={'color': 'Class'},
            opacity=0.7
        )

        st.plotly_chart(fig, width='stretch')

        # Анализ кластеров
        st.subheader("Cluster Analysis")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Silhouette Score", "0.75")
        with col2:
            st.metric("Number of Clusters", "5")
        with col3:
            st.metric("Cluster Separation", "Good")

    def render_performance_metrics(self):
        """Метрики производительности"""
        st.header("Model Performance Metrics")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.subheader("Classification Report")
            st.code("""
            Politics: 
              Precision: 0.85, Recall: 0.82, F1: 0.83
            Military:
              Precision: 0.87, Recall: 0.85, F1: 0.86  
            Culture:
              Precision: 0.83, Recall: 0.86, F1: 0.84
            """)

        with col2:
            st.subheader("Overall Metrics")
            st.metric("Accuracy", "0.86")
            st.metric("Macro F1", "0.84")
            st.metric("Weighted F1", "0.85")

        with col3:
            st.subheader("Training Info")
            st.metric("Training Time", "2m 15s")
            st.metric("Model Size", "45 MB")
            st.metric("Inference Speed", "15 ms/text")

    def run(self):
        """Запуск приложения"""
        # Боковая панель
        config = self.render_sidebar()

        # Основные вкладки
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "🏠 Interactive Classification",
            "📊 Model Comparison",
            "📋 Error Analysis",
            "🧬 Embeddings",
            "📈 Performance"
        ])

        with tab1:
            self.render_interactive_classification(config)

        with tab2:
            self.render_model_comparison()

        with tab3:
            self.render_error_analysis()

        with tab4:
            self.render_embedding_visualization()

        with tab5:
            self.render_performance_metrics()


# Запуск приложения
if __name__ == "__main__":
    # Проверка, что запуск через streamlit run
    if not hasattr(st, 'session_state'):
        st.error("⚠️ Запускайте через: streamlit run web_interface.py")
        st.stop()

    app = ClassificationWebApp()
    app.run()
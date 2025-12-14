"""Модель прогнозирования времени"""

import numpy as np
import joblib
from typing import Dict, List, Optional
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score

from ..types import WeekData, MLInputData, ForecastingOutput
from ..preprocessing import FeatureEngineer, DataNormalizer


class ForecastingModel:
    """Модель для прогнозирования часов работы"""

    def __init__(self):
        self.rf_model: Optional[RandomForestRegressor] = None
        self.linear_model: Optional[Ridge] = None
        self.normalizer: Optional[DataNormalizer] = None
        self.is_trained = False
        self.feature_columns: Optional[List[str]] = None

    def train(self, weeks: List[WeekData]) -> Dict[str, float]:
        """Обучение модели на исторических данных"""
        if len(weeks) < 8:
            raise ValueError("Need at least 8 weeks of data for training")

        # Извлечение признаков
        df = FeatureEngineer.extract_temporal_features(weeks)

        # Разделение на признаки и целевую переменную
        feature_cols = [col for col in df.columns if col != "target_hours"]
        self.feature_columns = feature_cols

        X = df[feature_cols].values
        y = df["target_hours"].values

        # Разделение на train/test (80/20)
        split_idx = int(len(X) * 0.8)
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]

        # Нормализация
        self.normalizer = DataNormalizer()
        X_train_scaled = self.normalizer.fit_transform(X_train)
        X_test_scaled = self.normalizer.transform(X_test)

        # Обучение Random Forest
        self.rf_model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            random_state=42,
            n_jobs=-1,
        )
        self.rf_model.fit(X_train_scaled, y_train)

        # Обучение Linear Model
        self.linear_model = Ridge(alpha=1.0, random_state=42)
        self.linear_model.fit(X_train_scaled, y_train)

        # Оценка качества
        rf_pred = self.rf_model.predict(X_test_scaled)
        linear_pred = self.linear_model.predict(X_test_scaled)
        ensemble_pred = 0.7 * rf_pred + 0.3 * linear_pred

        mae = mean_absolute_error(y_test, ensemble_pred)
        r2 = r2_score(y_test, ensemble_pred)

        self.is_trained = True

        return {
            "mae": float(mae),
            "r2": float(r2),
            "test_samples": len(y_test),
        }

    def predict(self, weeks: List[WeekData], context: Optional[Dict] = None) -> ForecastingOutput:
        """Прогнозирование часов на следующую неделю"""
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")

        if len(weeks) < 4:
            # Если недостаточно данных, используем среднее
            avg_hours = sum(w.totalHours for w in weeks) / len(weeks) if weeks else 0.0
            return ForecastingOutput(
                weeklyHours=avg_hours,
                monthlyHours=avg_hours * 4,
                confidence=0.3,
                trend="stable",
            )

        # Извлечение признаков для последней недели
        df = FeatureEngineer.extract_temporal_features(weeks)
        last_week_features = df.iloc[-1:][self.feature_columns].values

        # Нормализация
        X_scaled = self.normalizer.transform(last_week_features)

        # Предсказания
        rf_pred = self.rf_model.predict(X_scaled)[0]
        linear_pred = self.linear_model.predict(X_scaled)[0]

        # Ensemble
        ensemble_pred = 0.7 * rf_pred + 0.3 * linear_pred

        # Confidence на основе разброса предсказаний
        pred_std = abs(rf_pred - linear_pred)
        confidence = 1.0 / (1.0 + pred_std)

        # Определение тренда
        if len(weeks) >= 2:
            recent_trend = weeks[-1].totalHours - weeks[-2].totalHours
            if recent_trend > 2:
                trend = "increasing"
            elif recent_trend < -2:
                trend = "decreasing"
            else:
                trend = "stable"
        else:
            trend = "stable"

        # Прогноз по проектам (упрощенный - пропорционально текущему распределению)
        weekly_hours_by_project: Dict[int, float] = {}
        if weeks and weeks[-1].projectStats:
            total_current = weeks[-1].totalHours
            if total_current > 0:
                for stat in weeks[-1].projectStats:
                    ratio = stat.hours / total_current
                    weekly_hours_by_project[stat.projectId] = ensemble_pred * ratio

        return ForecastingOutput(
            weeklyHours=float(ensemble_pred),
            weeklyHoursByProject=weekly_hours_by_project,
            monthlyHours=float(ensemble_pred * 4),
            confidence=float(min(confidence, 1.0)),
            trend=trend,
        )

    def save(self, path: str) -> None:
        """Сохранение модели"""
        if not self.is_trained:
            raise ValueError("Model not trained")

        model_dir = Path(path).parent
        model_dir.mkdir(parents=True, exist_ok=True)

        joblib.dump(
            {
                "rf_model": self.rf_model,
                "linear_model": self.linear_model,
                "normalizer": self.normalizer,
                "feature_columns": self.feature_columns,
            },
            path,
        )

    @staticmethod
    def load(path: str) -> "ForecastingModel":
        """Загрузка модели"""
        data = joblib.load(path)
        model = ForecastingModel()
        model.rf_model = data["rf_model"]
        model.linear_model = data["linear_model"]
        model.normalizer = data["normalizer"]
        model.feature_columns = data["feature_columns"]
        model.is_trained = True
        return model


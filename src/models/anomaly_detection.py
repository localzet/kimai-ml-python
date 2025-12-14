"""Обнаружение аномалий в записях времени"""

import numpy as np
from typing import List, Dict, Optional
from sklearn.ensemble import IsolationForest
from collections import defaultdict

from ..types import TimesheetEntry, AnomalyOutput, MLInputData
from ..preprocessing import FeatureEngineer


class AnomalyDetector:
    """Детектор аномалий в записях времени"""

    def __init__(self, contamination: float = 0.1):
        self.isolation_forest: Optional[IsolationForest] = None
        self.contamination = contamination
        self.is_trained = False

    def train(self, entries: List[TimesheetEntry]) -> Dict[str, float]:
        """Обучение детектора"""
        if len(entries) < 20:
            raise ValueError("Need at least 20 entries for training")

        # Извлечение признаков
        features = FeatureEngineer.extract_anomaly_features(entries)

        # Обучение Isolation Forest
        self.isolation_forest = IsolationForest(
            contamination=self.contamination,
            random_state=42,
            n_estimators=100,
            n_jobs=-1,
        )
        self.isolation_forest.fit(features)

        self.is_trained = True

        return {
            "trained_samples": len(entries),
            "features_count": features.shape[1],
        }

    def detect(self, entries: List[TimesheetEntry]) -> List[AnomalyOutput]:
        """Обнаружение аномалий"""
        if not self.is_trained:
            raise ValueError("Detector not trained. Call train() first.")

        if not entries:
            return []

        # Извлечение признаков
        features = FeatureEngineer.extract_anomaly_features(entries)

        # Предсказания Isolation Forest
        predictions = self.isolation_forest.predict(features)
        scores = self.isolation_forest.score_samples(features)

        # Нормализация scores к [0, 1] (чем ниже score, тем более аномально)
        min_score = scores.min()
        max_score = scores.max()
        score_range = max_score - min_score + 1e-10
        normalized_scores = 1.0 - (scores - min_score) / score_range

        anomalies = []

        for i, entry in enumerate(entries):
            if predictions[i] == -1:  # Аномалия обнаружена
                severity = self._determine_severity(entry, normalized_scores[i])
                anomaly_type = self._classify_anomaly_type(entry)
                reason = self._generate_reason(entry, normalized_scores[i])

                anomalies.append(
                    AnomalyOutput(
                        entryId=entry.id,
                        type=anomaly_type,
                        severity=severity,
                        reason=reason,
                        score=float(normalized_scores[i]),
                    )
                )

        return anomalies

    def _determine_severity(self, entry: TimesheetEntry, score: float) -> str:
        """Определение серьезности аномалии"""
        # Комбинируем score и дополнительные факторы
        severity_score = score

        # Дополнительные проверки
        if entry.duration > 10 * 60:  # > 10 часов
            severity_score += 0.2
        elif entry.duration < 5:  # < 5 минут
            severity_score += 0.1

        if entry.hourOfDay < 5 or entry.hourOfDay > 23:
            severity_score += 0.15

        if severity_score > 0.8:
            return "high"
        elif severity_score > 0.5:
            return "medium"
        else:
            return "low"

    def _classify_anomaly_type(self, entry: TimesheetEntry) -> str:
        """Классификация типа аномалии"""
        if entry.duration > 8 * 60:  # > 8 часов
            return "duration"
        elif entry.duration < 5:  # < 5 минут
            return "duration"
        elif entry.hourOfDay < 6 or entry.hourOfDay > 23:
            return "time"
        else:
            return "pattern"

    def _generate_reason(self, entry: TimesheetEntry, score: float) -> str:
        """Генерация объяснения аномалии"""
        reasons = []

        if entry.duration > 8 * 60:
            reasons.append(f"Очень длинная сессия: {entry.duration / 60:.1f} часов")
        elif entry.duration < 5:
            reasons.append(f"Очень короткая сессия: {entry.duration} минут")

        if entry.hourOfDay < 6:
            reasons.append(f"Работа в ночное время: {entry.hourOfDay}:00")
        elif entry.hourOfDay > 23:
            reasons.append(f"Работа поздно вечером: {entry.hourOfDay}:00")

        if score > 0.7:
            reasons.append("Необычный паттерн работы")

        return "; ".join(reasons) if reasons else "Обнаружена аномалия"


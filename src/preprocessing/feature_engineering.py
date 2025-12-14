"""Feature engineering для ML моделей"""

import numpy as np
import pandas as pd
from typing import List, Dict, Optional
from datetime import datetime
from dateutil import parser

from ..types import WeekData, TimesheetEntry


class FeatureEngineer:
    """Класс для извлечения признаков из данных"""

    @staticmethod
    def extract_temporal_features(weeks: List[WeekData]) -> pd.DataFrame:
        """Извлечение временных признаков из недель"""
        features = []

        for i, week in enumerate(weeks):
            # Базовые временные признаки
            start_date = datetime.strptime(f"{week.year}-W{week.week:02d}-1", "%Y-W%W-%w")
            month = start_date.month
            quarter = (month - 1) // 3 + 1

            # Исторические признаки
            hours_last_week = FeatureEngineer._get_hours_n_weeks_ago(weeks, i, 1)
            hours_last_month = FeatureEngineer._get_hours_n_weeks_ago(weeks, i, 4)
            avg_hours_4_weeks = FeatureEngineer._get_avg_hours(weeks, i, 4)
            avg_hours_8_weeks = FeatureEngineer._get_avg_hours(weeks, i, 8)

            # Тренды
            trend_4_weeks = FeatureEngineer._calculate_trend(weeks, i, 4)
            trend_8_weeks = FeatureEngineer._calculate_trend(weeks, i, 8)

            # Волатильность
            std_hours_4_weeks = FeatureEngineer._get_std_hours(weeks, i, 4)

            features.append({
                "week_of_year": week.week,
                "year": week.year,
                "month": month,
                "quarter": quarter,
                # Циклические признаки
                "sin_week": np.sin(2 * np.pi * week.week / 52),
                "cos_week": np.cos(2 * np.pi * week.week / 52),
                "sin_month": np.sin(2 * np.pi * month / 12),
                "cos_month": np.cos(2 * np.pi * month / 12),
                # Исторические
                "hours_last_week": hours_last_week,
                "hours_last_month": hours_last_month,
                "avg_hours_4_weeks": avg_hours_4_weeks,
                "avg_hours_8_weeks": avg_hours_8_weeks,
                # Тренды
                "trend_4_weeks": trend_4_weeks,
                "trend_8_weeks": trend_8_weeks,
                # Волатильность
                "std_hours_4_weeks": std_hours_4_weeks,
                # Целевая переменная
                "target_hours": week.totalHours,
            })

        return pd.DataFrame(features)

    @staticmethod
    def _get_hours_n_weeks_ago(weeks: List[WeekData], current_index: int, n: int) -> float:
        """Получить часы N недель назад"""
        target_index = current_index - n
        if target_index >= 0 and target_index < len(weeks):
            return weeks[target_index].totalHours
        return 0.0

    @staticmethod
    def _get_avg_hours(weeks: List[WeekData], current_index: int, n: int) -> float:
        """Средние часы за N недель"""
        start_index = max(0, current_index - n)
        if start_index < current_index:
            recent_weeks = weeks[start_index:current_index]
            if recent_weeks:
                return sum(w.totalHours for w in recent_weeks) / len(recent_weeks)
        return 0.0

    @staticmethod
    def _calculate_trend(weeks: List[WeekData], current_index: int, n: int) -> float:
        """Вычислить тренд (slope) за N недель"""
        start_index = max(0, current_index - n)
        if start_index < current_index:
            recent_hours = [w.totalHours for w in weeks[start_index:current_index]]
            if len(recent_hours) >= 2:
                x = np.arange(len(recent_hours))
                slope = np.polyfit(x, recent_hours, 1)[0]
                return slope
        return 0.0

    @staticmethod
    def _get_std_hours(weeks: List[WeekData], current_index: int, n: int) -> float:
        """Стандартное отклонение часов за N недель"""
        start_index = max(0, current_index - n)
        if start_index < current_index:
            recent_hours = [w.totalHours for w in weeks[start_index:current_index]]
            if len(recent_hours) > 1:
                return float(np.std(recent_hours))
        return 0.0

    @staticmethod
    def extract_anomaly_features(entries: List[TimesheetEntry]) -> np.ndarray:
        """Извлечение признаков для обнаружения аномалий"""
        features = []
        project_avg_duration: Dict[int, float] = {}

        # Вычисляем среднюю длительность по проектам
        project_durations: Dict[int, List[int]] = {}
        for entry in entries:
            if entry.projectId:
                if entry.projectId not in project_durations:
                    project_durations[entry.projectId] = []
                project_durations[entry.projectId].append(entry.duration)

        for project_id, durations in project_durations.items():
            project_avg_duration[project_id] = np.mean(durations) if durations else 0.0

        for entry in entries:
            # Нормализованная длительность (0-1, нормализация к 8 часам)
            duration_norm = min(entry.duration / (8 * 60), 1.0)

            # Время дня (0-1)
            hour_norm = entry.hourOfDay / 23.0

            # День недели (0-1)
            day_norm = entry.dayOfWeek / 6.0

            # Отношение к среднему по проекту
            project_avg = project_avg_duration.get(entry.projectId, entry.duration)
            duration_ratio = entry.duration / project_avg if project_avg > 0 else 1.0
            duration_ratio = min(duration_ratio, 5.0)  # Ограничиваем максимум

            # Количество тегов
            tags_count = len(entry.tags) if entry.tags else 0

            features.append([
                duration_norm,
                hour_norm,
                day_norm,
                duration_ratio,
                tags_count,
            ])

        return np.array(features)


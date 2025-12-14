"""Анализ продуктивности"""

import numpy as np
from typing import List, Dict, Optional
from collections import defaultdict
from datetime import datetime, timedelta
from dateutil import parser

from ..types import TimesheetEntry, ProductivityOutput, OptimalWorkHours, BreakRecommendations


class ProductivityAnalyzer:
    """Анализатор продуктивности"""

    def analyze(self, entries: List[TimesheetEntry]) -> ProductivityOutput:
        """Анализ продуктивности"""
        # 1. Анализ по часам дня
        hourly_efficiency = self._analyze_hourly_efficiency(entries)

        # 2. Анализ по дням недели
        daily_efficiency = self._analyze_daily_efficiency(entries)

        # 3. Определение оптимальных часов
        optimal_hours = self._find_optimal_hours(hourly_efficiency, daily_efficiency)

        # 4. Рекомендации по перерывам
        break_recommendations = self._analyze_breaks(entries)

        return ProductivityOutput(
            optimalWorkHours=optimal_hours,
            efficiencyByTime=[
                {"hour": h["hour"], "efficiency": h["efficiency"]} for h in hourly_efficiency
            ],
            breakRecommendations=break_recommendations,
        )

    def _analyze_hourly_efficiency(self, entries: List[TimesheetEntry]) -> List[Dict]:
        """Анализ эффективности по часам дня"""
        hourly_data = defaultdict(lambda: {"work": 0, "total": 0})

        for entry in entries:
            hour = entry.hourOfDay
            duration = entry.duration

            hourly_data[hour]["work"] += duration
            hourly_data[hour]["total"] += 60  # час = 60 минут

        efficiency = []
        for hour in range(24):
            data = hourly_data[hour]
            if data["total"] > 0:
                eff = data["work"] / data["total"]
            else:
                eff = 0.0

            efficiency.append(
                {
                    "hour": hour,
                    "efficiency": float(eff),
                    "workMinutes": data["work"],
                    "totalMinutes": data["total"],
                }
            )

        return efficiency

    def _analyze_daily_efficiency(self, entries: List[TimesheetEntry]) -> Dict[int, float]:
        """Анализ эффективности по дням недели"""
        daily_data = defaultdict(lambda: {"work": 0, "days": set()})

        for entry in entries:
            day = entry.dayOfWeek
            duration = entry.duration

            # Извлекаем дату из begin
            try:
                date = parser.parse(entry.begin).date()
                daily_data[day]["days"].add(date)
            except:
                pass

            daily_data[day]["work"] += duration

        efficiency = {}
        for day in range(7):
            data = daily_data[day]
            n_days = len(data["days"]) if data["days"] else 1
            # Средние часы в день
            avg_hours = (data["work"] / 60) / n_days if n_days > 0 else 0
            efficiency[day] = float(avg_hours)

        return efficiency

    def _find_optimal_hours(
        self, hourly_efficiency: List[Dict], daily_efficiency: Dict[int, float]
    ) -> OptimalWorkHours:
        """Нахождение оптимальных часов работы"""
        # Сортировка по эффективности
        sorted_hours = sorted(hourly_efficiency, key=lambda x: x["efficiency"], reverse=True)

        # Топ-8 часов
        top_hours = [h["hour"] for h in sorted_hours[:8] if h["efficiency"] > 0]

        # Топ-5 дней
        sorted_days = sorted(daily_efficiency.items(), key=lambda x: x[1], reverse=True)
        top_days = [d[0] for d in sorted_days[:5]]

        return OptimalWorkHours(
            start=min(top_hours) if top_hours else 9,
            end=max(top_hours) if top_hours else 18,
            days=top_days if top_days else list(range(5)),  # Пн-Пт по умолчанию
        )

    def _analyze_breaks(self, entries: List[TimesheetEntry]) -> BreakRecommendations:
        """Анализ перерывов"""
        sessions = self._extract_sessions(entries)

        if not sessions:
            return BreakRecommendations(optimalBreakDuration=15, breakFrequency=2.0)

        avg_session_duration = np.mean([s["duration"] for s in sessions])

        # Рекомендации на основе средней длительности сессии
        if avg_session_duration > 120:  # > 2 часов
            break_duration = 15
            break_frequency = 2.0  # каждые 2 часа
        elif avg_session_duration > 60:  # > 1 час
            break_duration = 10
            break_frequency = 1.5
        else:
            break_duration = 5
            break_frequency = 1.0

        return BreakRecommendations(
            optimalBreakDuration=break_duration, breakFrequency=break_frequency
        )

    def _extract_sessions(self, entries: List[TimesheetEntry]) -> List[Dict]:
        """Извлечение сессий работы из записей"""
        # Группировка по дням
        daily_entries = defaultdict(list)
        for entry in entries:
            try:
                date_key = parser.parse(entry.begin).date()
                daily_entries[date_key].append(entry)
            except:
                continue

        sessions = []
        for date, day_entries in daily_entries.items():
            # Сортировка по времени начала
            sorted_entries = sorted(day_entries, key=lambda e: e.begin)

            # Объединение близких записей в сессии
            current_session = {
                "start": sorted_entries[0].begin,
                "end": sorted_entries[0].end or sorted_entries[0].begin,
                "duration": sorted_entries[0].duration,
            }

            for entry in sorted_entries[1:]:
                try:
                    # Если перерыв < 30 минут, считаем продолжением сессии
                    current_end = parser.parse(current_session["end"])
                    next_start = parser.parse(entry.begin)
                    gap = (next_start - current_end).total_seconds() / 60

                    if gap < 30:
                        current_session["end"] = entry.end or entry.begin
                        current_session["duration"] += entry.duration
                    else:
                        sessions.append(current_session)
                        current_session = {
                            "start": entry.begin,
                            "end": entry.end or entry.begin,
                            "duration": entry.duration,
                        }
                except:
                    continue

            sessions.append(current_session)

        return sessions


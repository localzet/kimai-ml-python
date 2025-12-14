"""Генератор рекомендаций по оптимизации"""

import numpy as np
from typing import List, Dict, Optional
from sklearn.cluster import KMeans
from collections import defaultdict

from ..types import MLInputData, RecommendationOutput, Project


class RecommendationEngine:
    """Движок для генерации рекомендаций"""

    def __init__(self):
        self.kmeans: Optional[KMeans] = None

    def generate_recommendations(self, data: MLInputData) -> List[RecommendationOutput]:
        """Генерация рекомендаций"""
        recommendations = []

        # 1. Анализ эффективности проектов
        project_efficiency = self._calculate_project_efficiency(data)

        # 2. Кластеризация проектов
        project_clusters = self._cluster_projects(data.projects)

        # 3. Анализ распределения времени
        time_distribution = self._analyze_time_distribution(data.weeks)

        # 4. Генерация рекомендаций
        recommendations.extend(
            self._recommend_time_allocation(project_efficiency, time_distribution, data)
        )
        recommendations.extend(
            self._recommend_project_priority(project_efficiency, project_clusters, data)
        )
        recommendations.extend(self._recommend_schedule_optimization(data))

        return recommendations

    def _calculate_project_efficiency(self, data: MLInputData) -> Dict[int, float]:
        """Вычисление эффективности проектов (доход на час)"""
        efficiency = {}
        rate_per_hour = data.settings.get("ratePerMinute", 0) * 60

        for project in data.projects:
            if project.totalHours > 0:
                total_amount = project.totalHours * rate_per_hour
                efficiency[project.id] = total_amount / project.totalHours
            else:
                efficiency[project.id] = 0.0

        return efficiency

    def _cluster_projects(self, projects: List[Project]) -> Dict[int, int]:
        """Кластеризация проектов по характеристикам"""
        if len(projects) < 3:
            return {p.id: 0 for p in projects}

        features = []
        project_ids = []

        for project in projects:
            features.append([project.totalHours, project.avgHoursPerWeek, project.weeksCount])
            project_ids.append(project.id)

        features = np.array(features)

        # Нормализация
        features = (features - features.mean(axis=0)) / (features.std(axis=0) + 1e-10)

        # Кластеризация
        n_clusters = min(3, len(projects))
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        clusters = self.kmeans.fit_predict(features)

        return {pid: int(cluster) for pid, cluster in zip(project_ids, clusters)}

    def _analyze_time_distribution(self, weeks: List) -> Dict[int, float]:
        """Анализ распределения времени по проектам"""
        distribution = defaultdict(float)

        for week in weeks:
            if hasattr(week, "projectStats") and week.projectStats:
                for stat in week.projectStats:
                    distribution[stat.projectId] += stat.hours

        # Нормализация к среднему за неделю
        if weeks:
            n_weeks = len(weeks)
            for project_id in distribution:
                distribution[project_id] /= n_weeks

        return dict(distribution)

    def _recommend_time_allocation(
        self, efficiency: Dict[int, float], distribution: Dict[int, float], data: MLInputData
    ) -> List[RecommendationOutput]:
        """Рекомендации по распределению времени"""
        recommendations = []

        if len(efficiency) < 2:
            return recommendations

        # Сортировка по эффективности
        sorted_projects = sorted(efficiency.items(), key=lambda x: x[1], reverse=True)

        if sorted_projects[0][1] > 0:
            top_project_id = sorted_projects[0][0]
            current_hours = distribution.get(top_project_id, 0)

            if current_hours > 0:
                recommended_hours = current_hours * 1.2  # +20%

                recommendations.append(
                    RecommendationOutput(
                        type="time_allocation",
                        priority="high",
                        title="Увеличьте время на высокоэффективные проекты",
                        description=f"Проект '{self._get_project_name(data, top_project_id)}' показывает высокую эффективность",
                        actionItems=[
                            f"Увеличьте время на проект до {recommended_hours:.1f} часов/неделю",
                            "Перераспределите 15-20% времени с менее эффективных проектов",
                        ],
                        expectedImpact="Потенциальное увеличение дохода на 10-15%",
                        confidence=0.75,
                    )
                )

        return recommendations

    def _recommend_project_priority(
        self, efficiency: Dict[int, float], clusters: Dict[int, int], data: MLInputData
    ) -> List[RecommendationOutput]:
        """Рекомендации по приоритетам проектов"""
        recommendations = []

        if len(efficiency) < 2:
            return recommendations

        # Находим проекты с низкой эффективностью
        sorted_projects = sorted(efficiency.items(), key=lambda x: x[1])
        low_efficiency = [p for p in sorted_projects[:3] if p[1] > 0]

        if low_efficiency:
            recommendations.append(
                RecommendationOutput(
                    type="project_priority",
                    priority="medium",
                    title="Пересмотрите приоритеты проектов",
                    description="Некоторые проекты показывают низкую эффективность",
                    actionItems=[
                        f"Проанализируйте проект '{self._get_project_name(data, low_efficiency[0][0])}'",
                        "Рассмотрите возможность перераспределения времени",
                    ],
                    expectedImpact="Оптимизация использования времени",
                    confidence=0.6,
                )
            )

        return recommendations

    def _recommend_schedule_optimization(self, data: MLInputData) -> List[RecommendationOutput]:
        """Рекомендации по оптимизации расписания"""
        recommendations = []

        if not data.timesheets:
            return recommendations

        # Анализ распределения по часам
        hourly_distribution = defaultdict(int)
        for entry in data.timesheets:
            hourly_distribution[entry.hourOfDay] += entry.duration

        # Находим пиковые часы
        if hourly_distribution:
            sorted_hours = sorted(hourly_distribution.items(), key=lambda x: x[1], reverse=True)
            top_hours = [h[0] for h in sorted_hours[:3]]

            recommendations.append(
                RecommendationOutput(
                    type="schedule_optimization",
                    priority="medium",
                    title="Оптимизируйте расписание работы",
                    description=f"Наиболее продуктивные часы: {', '.join(map(str, top_hours))}:00",
                    actionItems=[
                        f"Планируйте важные задачи на {top_hours[0]}:00",
                        "Используйте менее продуктивные часы для рутинных задач",
                    ],
                    expectedImpact="Улучшение продуктивности на 10-15%",
                    confidence=0.7,
                )
            )

        return recommendations

    def _get_project_name(self, data: MLInputData, project_id: int) -> str:
        """Получить название проекта"""
        for project in data.projects:
            if project.id == project_id:
                return project.name
        return f"Проект {project_id}"


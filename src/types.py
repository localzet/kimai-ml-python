"""Типы данных для ML модуля"""

from typing import List, Dict, Optional, Literal
from pydantic import BaseModel
from datetime import datetime


class TimesheetEntry(BaseModel):
    """Запись времени"""
    id: int
    begin: str
    end: Optional[str]
    duration: int  # минуты
    projectId: Optional[int]
    projectName: str
    activityId: Optional[int]
    activityName: str
    description: Optional[str] = None
    tags: List[str] = []
    dayOfWeek: int
    hourOfDay: int
    weekOfYear: int
    month: int
    year: int


class Project(BaseModel):
    """Проект"""
    id: int
    name: str
    totalHours: float
    avgHoursPerWeek: float
    weeksCount: int


class ProjectStats(BaseModel):
    """Статистика по проекту"""
    projectId: int
    minutes: int
    hours: float


class WeekData(BaseModel):
    """Данные за неделю"""
    year: int
    week: int
    totalMinutes: int
    totalHours: float
    totalAmount: float
    projectStats: List[ProjectStats] = []


class ProjectSettings(BaseModel):
    """Настройки проекта"""
    enabled: bool
    weeklyGoalHours: Optional[float] = None
    paymentPeriodWeeks: Optional[int] = None


class MLInputData(BaseModel):
    """Входные данные для ML"""
    timesheets: List[TimesheetEntry]
    projects: List[Project]
    weeks: List[WeekData]
    settings: Dict[str, any]
    context: Optional[Dict[str, any]] = None


class ForecastingOutput(BaseModel):
    """Результат прогнозирования"""
    weeklyHours: float
    weeklyHoursByProject: Dict[int, float] = {}
    monthlyHours: float
    confidence: float
    trend: Literal["increasing", "decreasing", "stable"]


class AnomalyOutput(BaseModel):
    """Результат обнаружения аномалии"""
    entryId: int
    type: Literal["duration", "time", "pattern", "project"]
    severity: Literal["low", "medium", "high"]
    reason: str
    score: float


class RecommendationOutput(BaseModel):
    """Рекомендация"""
    type: Literal["time_allocation", "project_priority", "schedule_optimization"]
    priority: Literal["low", "medium", "high"]
    title: str
    description: str
    actionItems: List[str]
    expectedImpact: str
    confidence: float


class ProductivityPeak(BaseModel):
    """Пик продуктивности"""
    hourOfDay: int
    dayOfWeek: int
    productivityScore: float


class WorkPattern(BaseModel):
    """Паттерн работы"""
    type: Literal["morning", "afternoon", "evening", "night", "flexible"]
    hours: List[int]
    efficiency: float


class OptimalWorkHours(BaseModel):
    """Оптимальные часы работы"""
    start: int
    end: int
    days: List[int]


class BreakRecommendations(BaseModel):
    """Рекомендации по перерывам"""
    optimalBreakDuration: int
    breakFrequency: float


class ProductivityOutput(BaseModel):
    """Результат анализа продуктивности"""
    optimalWorkHours: OptimalWorkHours
    efficiencyByTime: List[Dict[str, float]]
    breakRecommendations: BreakRecommendations


class MLOutputData(BaseModel):
    """Выходные данные ML"""
    forecasting: Optional[ForecastingOutput] = None
    anomalies: Optional[List[AnomalyOutput]] = None
    recommendations: Optional[List[RecommendationOutput]] = None
    productivity: Optional[ProductivityOutput] = None


"""FastAPI сервер для ML моделей"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional
import logging
import os

from ..types import MLInputData, MLOutputData
from ..models import (
    ForecastingModel,
    AnomalyDetector,
    RecommendationEngine,
    ProductivityAnalyzer,
)

# Настройка логирования
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Kimai ML API",
    description="ML models for Kimai Aggregator",
    version="0.1.0",
)

# CORS middleware
CORS_ORIGINS = os.getenv("CORS_ORIGINS", "*").split(",")
if CORS_ORIGINS == ["*"]:
    # Для разработки разрешаем все
    allow_origins = ["*"]
else:
    # Для продакшена только указанные домены
    allow_origins = [origin.strip() for origin in CORS_ORIGINS]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_credentials=True,
    allow_methods=["POST", "GET", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-API-Key"],
)

# Глобальные экземпляры моделей (lazy loading)
forecasting_model: Optional[ForecastingModel] = None
anomaly_detector: Optional[AnomalyDetector] = None
recommendation_engine: Optional[RecommendationEngine] = None
productivity_analyzer: Optional[ProductivityAnalyzer] = None


def get_forecasting_model() -> ForecastingModel:
    """Получить или создать модель прогнозирования"""
    global forecasting_model
    if forecasting_model is None:
        forecasting_model = ForecastingModel()
    return forecasting_model


def get_anomaly_detector() -> AnomalyDetector:
    """Получить или создать детектор аномалий"""
    global anomaly_detector
    if anomaly_detector is None:
        anomaly_detector = AnomalyDetector()
    return anomaly_detector


def get_recommendation_engine() -> RecommendationEngine:
    """Получить или создать движок рекомендаций"""
    global recommendation_engine
    if recommendation_engine is None:
        recommendation_engine = RecommendationEngine()
    return recommendation_engine


def get_productivity_analyzer() -> ProductivityAnalyzer:
    """Получить или создать анализатор продуктивности"""
    global productivity_analyzer
    if productivity_analyzer is None:
        productivity_analyzer = ProductivityAnalyzer()
    return productivity_analyzer


@app.get("/")
async def root():
    """Корневой эндпоинт"""
    return {"message": "Kimai ML API", "version": "0.1.0"}


@app.get("/health")
async def health():
    """Health check"""
    return {"status": "ok"}


@app.post("/api/predict", response_model=MLOutputData)
async def predict(data: MLInputData):
    """Прогнозирование часов работы"""
    try:
        logger.info(f"Predict request: {len(data.weeks)} weeks, {len(data.timesheets)} entries")

        # Преобразуем данные
        from ..types import WeekData

        weeks = [
            WeekData(
                year=w.year,
                week=w.week,
                totalMinutes=w.totalMinutes,
                totalHours=w.totalHours,
                totalAmount=w.totalAmount,
                projectStats=w.projectStats,
            )
            for w in data.weeks
        ]

        model = get_forecasting_model()

        # Если недостаточно данных для обучения, используем простой прогноз
        if len(weeks) < 8:
            # Простое прогнозирование на основе среднего
            if weeks:
                avg_hours = sum(w.totalHours for w in weeks) / len(weeks)
                from ..types import ForecastingOutput

                forecasting = ForecastingOutput(
                    weeklyHours=avg_hours,
                    monthlyHours=avg_hours * 4,
                    confidence=0.3,
                    trend="stable",
                )
            else:
                forecasting = None
        else:
            # Обучение модели (если еще не обучена)
            try:
                model.train(weeks)
                logger.info("Model trained successfully")
            except Exception as e:
                logger.warning(f"Training failed, using simple prediction: {e}")

            # Прогнозирование
            forecasting = model.predict(weeks, data.context)

        return MLOutputData(forecasting=forecasting)

    except Exception as e:
        logger.error(f"Error in predict: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/detect-anomalies", response_model=MLOutputData)
async def detect_anomalies(data: MLInputData):
    """Обнаружение аномалий"""
    try:
        logger.info(f"Detect anomalies request: {len(data.timesheets)} entries")

        if not data.timesheets:
            return MLOutputData(anomalies=[])

        # Преобразуем данные
        from ..types import TimesheetEntry

        entries = [
            TimesheetEntry(
                id=e.id,
                begin=e.begin,
                end=e.end,
                duration=e.duration,
                projectId=e.projectId,
                projectName=e.projectName,
                activityId=e.activityId,
                activityName=e.activityName,
                description=e.description,
                tags=e.tags,
                dayOfWeek=e.dayOfWeek,
                hourOfDay=e.hourOfDay,
                weekOfYear=e.weekOfYear,
                month=e.month,
                year=e.year,
            )
            for e in data.timesheets
        ]

        detector = get_anomaly_detector()

        # Обучение (если достаточно данных)
        if len(entries) >= 20:
            try:
                detector.train(entries)
                logger.info("Anomaly detector trained successfully")
            except Exception as e:
                logger.warning(f"Training failed: {e}")

        # Обнаружение
        anomalies = detector.detect(entries)

        return MLOutputData(anomalies=anomalies)

    except Exception as e:
        logger.error(f"Error in detect_anomalies: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/recommendations", response_model=MLOutputData)
async def get_recommendations(data: MLInputData):
    """Получение рекомендаций"""
    try:
        logger.info(f"Recommendations request: {len(data.projects)} projects")

        engine = get_recommendation_engine()
        recommendations = engine.generate_recommendations(data)

        return MLOutputData(recommendations=recommendations)

    except Exception as e:
        logger.error(f"Error in get_recommendations: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/productivity", response_model=MLOutputData)
async def analyze_productivity(data: MLInputData):
    """Анализ продуктивности"""
    try:
        logger.info(f"Productivity analysis request: {len(data.timesheets)} entries")

        if not data.timesheets:
            raise HTTPException(status_code=400, detail="No timesheet entries provided")

        # Преобразуем данные
        from ..types import TimesheetEntry

        entries = [
            TimesheetEntry(
                id=e.id,
                begin=e.begin,
                end=e.end,
                duration=e.duration,
                projectId=e.projectId,
                projectName=e.projectName,
                activityId=e.activityId,
                activityName=e.activityName,
                description=e.description,
                tags=e.tags,
                dayOfWeek=e.dayOfWeek,
                hourOfDay=e.hourOfDay,
                weekOfYear=e.weekOfYear,
                month=e.month,
                year=e.year,
            )
            for e in data.timesheets
        ]

        analyzer = get_productivity_analyzer()
        productivity = analyzer.analyze(entries)

        return MLOutputData(productivity=productivity)

    except Exception as e:
        logger.error(f"Error in analyze_productivity: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)


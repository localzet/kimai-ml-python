"""Нормализация данных"""

import numpy as np
from sklearn.preprocessing import StandardScaler
from typing import Optional


class DataNormalizer:
    """Класс для нормализации данных"""

    def __init__(self):
        self.scaler: Optional[StandardScaler] = None
        self.is_fitted = False

    def fit(self, X: np.ndarray) -> "DataNormalizer":
        """Обучение нормализатора"""
        self.scaler = StandardScaler()
        self.scaler.fit(X)
        self.is_fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Нормализация данных"""
        if not self.is_fitted or self.scaler is None:
            raise ValueError("Normalizer not fitted")
        return self.scaler.transform(X)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Обучение и нормализация"""
        return self.fit(X).transform(X)


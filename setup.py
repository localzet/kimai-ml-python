"""Setup script для установки пакета"""

from setuptools import setup, find_packages

setup(
    name="kimai-ml",
    version="0.1.0",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.10",
    install_requires=[
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "scikit-learn>=1.3.0",
        "fastapi>=0.100.0",
        "uvicorn[standard]>=0.23.0",
        "pydantic>=2.0.0",
        "joblib>=1.3.0",
        "python-dateutil>=2.8.0",
    ],
)


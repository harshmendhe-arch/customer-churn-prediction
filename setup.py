from setuptools import setup, find_packages

setup(
    name="customer-churn-prediction",
    version="0.1.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="A machine learning project for predicting customer churn",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "pandas>=1.5.0",
        "numpy>=1.23.0",
        "scikit-learn>=1.2.0",
        "pyyaml>=6.0",
        "joblib>=1.2.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "jupyter>=1.0.0",
            "matplotlib>=3.6.0",
            "seaborn>=0.12.0",
        ]
    },
)
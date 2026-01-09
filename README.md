# Customer Churn Prediction in Marketing

A machine learning project to predict customer churn using marketing data.

## 📋 Project Overview

This project aims to predict customer churn using various machine learning techniques. By identifying customers likely to churn, businesses can take proactive measures to retain them.

## 🏗️ Project Structure

```
customer-churn-prediction/
├── data/
│   ├── raw/              # Original, immutable data
│   ├── processed/        # Cleaned, transformed data
│   └── external/         # External data sources
├── notebooks/            # Jupyter notebooks for exploration
├── src/
│   ├── data/             # Data loading and preprocessing
│   ├── features/         # Feature engineering
│   ├── models/           # Model training and prediction
│   └── utils/            # Helper functions
├── tests/                # Unit tests
├── logs/                 # Log files
├── models/saved_models/  # Trained model artifacts
├── reports/figures/      # Generated graphics and figures
├── config/               # Configuration files
├── main.py               # Main entry point
├── setup.py              # Package installation
└── requirements.txt      # Dependencies
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- pip

### Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/customer-churn-prediction.git
cd customer-churn-prediction
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Set up environment variables:
```bash
cp .env.example .env
# Edit .env with your configuration
```

5. Install the package in development mode:
```bash
pip install -e .
```

## 📊 Usage

### Running the Pipeline

```bash
python main.py
```

### Running Notebooks

```bash
jupyter notebook notebooks/
```

### Running Tests

```bash
pytest tests/
```

## 📁 Data

Place your raw data files in the `data/raw/` directory. The preprocessing pipeline will generate cleaned data in `data/processed/`.

## 🤖 Models

Trained models are saved in `models/saved_models/`. The project supports:
- Logistic Regression
- Random Forest
- XGBoost
- Neural Networks

## 📈 Results

Check the `reports/` directory for:
- Model evaluation metrics
- Feature importance analysis
- Visualizations in `reports/figures/`

## 🧪 Testing

Run the test suite:
```bash
pytest tests/ -v
```

## 📝 Configuration

Edit `config/config.yml` to customize:
- Data paths
- Model hyperparameters
- Training settings

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 📧 Contact

Your Name - your.email@example.com

Project Link: [https://github.com/yourusername/customer-churn-prediction](https://github.com/yourusername/customer-churn-prediction)

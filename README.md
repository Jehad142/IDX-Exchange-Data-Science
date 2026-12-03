# California Home Price Prediction Using Machine Learning

[Dataset](#dataset) |
[Architecture](#system-architecture) |
[Methodology](#data-preprocessing) |
[Evaluation](#model-evaluation) |
[Application](#streamlit-application) |
[Reproducibility](#reproducibility-instructions) |
[Execution](#execution-instructions) |
[Limitations](#limitations-and-future-work)

## Project Overview

This project develops machine learning models to predict the closing
price of single-family residential properties in California based on
their available characteristics at the time of prediction.

The repository contains exploratory data analysis (EDA), preprocessing
workflows, feature engineering, model development, performance
evaluation, and an interactive Streamlit application.

## Dataset

### Data Source

The dataset consists of 28 monthly data files obtained from the California Regional Multiple Listing Service (CRMLS), covering January 2024 through April 2026.

The data contains residential property characteristics, geographical information, listing attributes, and historical closing prices.

### Data Split

A chronological splitting strategy is used to evaluate the ability of the models to generalize to future property transactions.

| Dataset | Period | Months | Records Before Cleaning | Records After Cleaning |
|---------|--------|-------:|------------------------:|-----------------------:|
| Training | January 2024 – February 2026 | 26 | 568,074 | 281,762 |
| Validation | March 2026 | 1 | 23,372 | 11,390 |
| Testing | April 2026 | 1 | 24,261 | 12,310 |
| **Total** | **January 2024 – April 2026** | **28** | **615,707** | **305,462** |

The validation dataset is used for model comparison and selection, while the test dataset is reserved for final performance evaluation.

### Target Variable

The prediction target is `ClosePrice`, representing the final closing price of a residential property.

A logarithmic transformation is applied to the target variable during model development to reduce the impact of price skewness.

Model predictions are converted back to the original dollar scale for performance evaluation and application use.

### Data Availability

The original CRMLS datasets are proprietary and are not included in this repository due to data access and confidentiality restrictions.

All restricted datasets and property-level information must remain local and must not be committed to the repository.

## System Architecture

The project follows an end-to-end machine learning workflow, from raw data preparation to interactive property price prediction.

```mermaid
flowchart TD
    A[CRMLS Monthly Data] --> B[Data Preparation]
    B --> C[Chronological Data Split]

    C --> D[Training Data]
    C --> E[Validation Data]
    C --> F[Test Data]

    D --> G[Preprocessing and Feature Engineering]
    G --> H[Model Development]
    H --> I[Cross-Validation and Hyperparameter Tuning]

    I --> J[Model Selection]
    E --> J

    J --> K[Final Model Evaluation]
    F --> K

    K --> L[Saved Model Artifacts]
    L --> M[Streamlit Application]
```

## Data Preprocessing

A consistent preprocessing workflow is implemented across the training, validation, and test datasets, including:

- Data cleaning, feature selection, and removal of leakage-prone variables.
- Handling missing numerical, categorical, and binary values.
- Categorical encoding, including target encoding of selected geographical features.

Preprocessing operations that learn from the data are fitted using the training dataset to prevent information leakage.

## Feature Engineering

Several feature engineering strategies are investigated to determine their contribution to model performance.

| Feature Group | Description |
|---------------|-------------|
| School Districts | Geographical and school district characteristics |
| HOA | Homeowners association membership and fee information |
| Flooring | Property flooring characteristics |
| Bed to Bath Ratio | Relationship between bedroom and bathroom counts |
| Comparable Sales | Historical sales information from the five nearest properties sold within the previous six months |

Feature combinations are evaluated to identify which engineered features improve predictive performance.

## Model Development

### Models Tested

Multiple regression algorithms are investigated to establish baseline performance and evaluate more advanced modeling approaches.

| Model | Description |
|-------|-------------|
| Linear Regression | Baseline regression model |
| Decision Tree | Nonlinear tree-based regression |
| Regularized Decision Tree | Decision tree with complexity constraints |
| Random Forest | Ensemble of decision trees |
| XGBoost | Gradient-boosted decision tree ensemble |
| LightGBM | Efficient gradient-boosting framework |

### Cross-Validation Strategy

A five-fold month-based cross-validation strategy is used to preserve the chronological structure of the dataset and evaluate model generalization to future property transactions.

Although 26 months of historical training data are available, an 18-month rolling training window is used during training and cross-validation.

### Hyperparameter Optimization

`RandomizedSearchCV` is used to optimize XGBoost hyperparameters, including maximum tree depth (max_depth), learning rate (learning_rate), and number of estimators (n_estimators).

The best configuration is selected based on mean cross-validation R².

## Model Evaluation

### Evaluation Metrics

Model performance is evaluated using the following regression metrics:

| Metric | Description |
|--------|-------------|
| R² | Coefficient of determination |
| MAE | Mean absolute prediction error in dollars |
| MAPE | Mean absolute percentage error |
| MdAPE | Median absolute percentage error |

### Model Comparison

The following table summarizes the March 2026 validation performance
of selected models using School Districts, HOA, Flooring, and
Comparable Sales features.

| Model | R² | MAE ($) | MAPE (%) | MdAPE (%) |
|-------|---:|--------:|---------:|----------:|
| Random Forest | 0.8975 | 148,664.30 | 11.10 | 7.61 |
| XGBoost | 0.9083 | 144,078.88 | 10.90 | 7.73 |
| **Tuned XGBoost** | **0.9165** | **135,936.05** | **10.22** | **7.06** |

### Best-Performing Model

Tuned XGBoost with School Districts, HOA, Flooring, and Comparable
Sales was selected as the final prediction model based on validation
performance.

| Metric | Validation (March 2026) | Test (April 2026) |
|--------|------------------------:|------------------:|
| R² | 0.9165 | 0.9077 |
| MAE ($) | 135,936.05 | 146,370.47 |
| MAPE (%) | 10.22 | 10.63 |
| MdAPE (%) | 7.06 | 7.43 |

### Additional Performance Analysis

Model performance is further investigated through actual versus predicted prices, residual analysis, prediction errors across property price ranges, and feature importance analysis. Detailed results and visualizations are available in the model development and evaluation notebooks.

## Streamlit Application

An interactive Streamlit application demonstrates the practical use of the final trained XGBoost model, providing residential property price predictions and interactive property maps.

The application uses the saved model pipeline and precomputed property features. See the [Execution Instructions](#launch-the-streamlit-application) to launch the application.

## Repository Map

```text
.
├── data                       # Local datasets (excluded from version control)
├── external_data/
│   └── GeoJSON.geojson        # School district geographical boundaries
├── notebooks/                 # Data analysis, model development, and evaluation
├── results/                   # Evaluation results
├── models/                    # Trained model artifacts (excluded from version control)
├── src/
│   └── idx_exchange_data_science/
│       ├── __init__.py
│       └── preprocessing.py   # Shared preprocessing and feature engineering
├── app.py                     # Interactive Streamlit application
├── requirements.txt           # Primary Python dependencies
├── requirements-lock.txt      # Complete Python dependency snapshot
├── .gitignore                 # Excluded local and restricted files
└── README.md                  # Project documentation
```

## Reproducibility Instructions

### Prerequisites

- Python 3.11
- Conda or Miniconda
- Git
- Authorized access to the required CRMLS datasets
- OpenMP runtime, if required by the operating system

### 1. Clone the Repository

```bash
git clone https://github.com/Jehad142/IDX-Exchange-Data-Science.git
cd IDX-Exchange-Data-Science
```

### 2. Create and Activate the Environment

```bash
conda create -n idx_exchange python=3.11 -y
conda activate idx_exchange
```

### 3. Install Python Dependencies

Install the primary project dependencies:

```bash
python -m pip install -r requirements.txt
```

The requirements file contains pinned versions of the primary Python packages. Additional required Python dependencies are automatically installed by pip.

### 4. Dependency Version Locking

Two dependency files are provided to support environment reproducibility.

| File | Purpose |
|------|---------|
| `requirements.txt` | Primary project dependencies with pinned versions |
| `requirements-lock.txt` | Complete snapshot of installed Python packages and their dependencies |

For more precise reproduction of the documented Python environment, use the following command instead of installing from `requirements.txt`:

```bash
python -m pip install -r requirements-lock.txt
```

**Platform note:** The dependency snapshot was generated on macOS (Apple Silicon) using Python 3.11. Some dependencies may be platform-specific and require adjustments when installing on Windows or Linux.

### 5. Platform-Specific Dependencies

On macOS XGBoost and LightGBM may require the OpenMP runtime.

If an OpenMP-related import error occurs install the runtime using Conda:

```bash
conda install -c conda-forge llvm-openmp
```
### 6. Register the Jupyter Kernel

Register the Conda environment as a Jupyter kernel:

```bash
python -m ipykernel install --user --name idx_exchange --display-name "IDX Exchange"
```

When opening the project notebooks, select the `IDX Exchange` kernel.

### 7. Data Setup

Obtain the authorized CRMLS monthly datasets covering January 2024 through April 2026.

Place the required datasets and supporting feature engineering files in their designated local directories.

Restricted datasets must remain local and must not be committed to the public repository.


## Execution Instructions

### Run the Jupyter Notebooks

Activate the project environment:

```bash
conda activate idx_exchange
```

Launch JupyterLab:

```bash
jupyter lab
```

Alternatively, open the repository in VS Code and select the `IDX Exchange` Jupyter kernel.

Execute the notebooks in the following workflow order:
| Step | Notebook | Description |
|-----:|----------|-------------|
| 1 | [`01_exploration.ipynb`](notebooks/01_exploration.ipynb) | Exploratory data analysis and dataset understanding |
| 2 | [`02_preprocessing.ipynb`](notebooks/02_preprocessing.ipynb) | Data cleaning, preprocessing, and preparation |
| 3 | [`03_baseline_model.ipynb`](notebooks/03_baseline_model.ipynb) | Baseline model development and evaluation |
| 4 | [`04_model_comparison.ipynb`](notebooks/04_model_comparison.ipynb) | Model comparison and feature engineering experiments |
| 5 | [`05_advanced_models.ipynb`](notebooks/05_advanced_models.ipynb) | Advanced model development, hyperparameter tuning, and model artifact generation |
| 6 | [`06_evaluation.ipynb`](notebooks/06_evaluation.ipynb) | Final model evaluation on the held-out April 2026 test dataset |

Run each notebook sequentially from top to bottom before proceeding to the next notebook.


### Launch the Streamlit Application

Ensure the required trained model artifacts and authorized local datasets are available.

Activate the project environment:

```bash
conda activate idx_exchange
```

From the repository root run:

```bash
streamlit run app.py
```

The application opens at [http://localhost:8501](http://localhost:8501)

Users can:

- Select an existing property or modify the characteristics of a reference property.
- View the property location on an interactive map.
- Generate an estimated closing price using the trained XGBoost model.
- Compare predicted and actual closing prices and view the absolute percentage error for existing properties.

## Limitations and Future Work

- Predictive accuracy depends on the quality and availability of property characteristics and historical sales data.
- Model performance may vary across geographical regions and property price ranges.
- Changes in housing market conditions may affect predictive accuracy over time.
- Future work could explore additional neighborhood and economic features and retraining the model with updated market data to improve predictive performance.
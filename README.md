
# HelpSeek ML — Workplace Treatment-Seeking Study

[![HelpSeek ML CI](https://github.com/snehamehta1325/helpseek-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/snehamehta1325/helpseek-ml/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?logo=flask&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?logo=scikitlearn&logoColor=white)

[![Live Demo](https://img.shields.io/badge/Live_Demo-Launch_App-7C3AED?style=for-the-badge)](https://helpseek-ml.onrender.com)

> Hosted on Render's free tier. The first request after inactivity may take 50 seconds or more.

## Project Overview

HelpSeek ML is a machine learning research application that explores self-reported mental health treatment-seeking patterns using the OSMI tech-workplace surveys.

The project combines classification experiments, data leakage investigation, external validation and an interactive Flask dashboard.

**This is an educational research prototype, not a diagnostic tool. It must not be used to judge employees or make clinical or employment decisions.**

## Research Methodology — Leak → Fix → Validate

1. **Leak:** The initial model achieved 80% accuracy, but missing `work_interfere` responses were strongly associated with the "No" class, indicating potential data leakage.
2. **Fix:** Removed the problematic feature and switched to logistic regression, achieving 66.3% holdout accuracy.
3. **Validate:** The model trained on 2014 data achieved 71.6% accuracy on 1,146 respondents from the 2016 survey, compared with a majority-class baseline of 57.3%.

Question wording differs between survey years, which limits direct comparability.

## Model Performance

### 2014 Holdout Evaluation

| Metric | Result |
|---|---:|
| Accuracy | 66.3% |
| Precision | 68.1% |
| Recall | 63.3% |
| F1-score | 65.6% |
| Total survey records | 1,259 |
| Training samples | 1,007 |
| Testing samples | 252 |

**Evaluation strategy:** Stratified 80/20 holdout split with `random_state=42`.

**Final model:** Logistic Regression, excluding the `work_interfere` feature.

### Confusion Matrix

| Actual / Predicted | No | Yes |
|---|---:|---:|
| No | 86 | 38 |
| Yes | 47 | 81 |

### 2016 External Validation

| Metric | Result |
|---|---:|
| External validation accuracy | 71.6% |
| Majority-class baseline | 57.3% |
| Improvement over baseline | 14.3 percentage points |
| External validation samples | 1,146 |

## Key Features

- **Prediction Studio:** Interactive seven-question classification form with score explanations.
- **Model Analytics:** Performance metrics, confusion matrix and class distribution.
- **Experiment Lab:** Comparison of six machine learning models, with and without the potentially leaking feature.
- **Research Insights:** Factor rates, permutation importance, group-level analysis and external validation.
- **Wellbeing Self-check:** WHO-5 wellbeing questionnaire calculated in the browser without saving responses.

## Application Screenshots

### Prediction Results

![Prediction Results](docs/result.png)

### Research Insights

![Research Insights](docs/insights.png)

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy, SciPy |
| Backend | Flask |
| Frontend | HTML, CSS, JavaScript, Jinja2 |
| Testing | Python unittest |
| Continuous Integration | GitHub Actions |
| Version Control | Git, GitHub |

## Repository Structure

```text
helpseek-ml/
├── .github/workflows/
│   └── ci.yml
├── docs/
├── static/
├── templates/
├── tests/
├── app.py
├── ml_engine.py
├── experiments.py
├── external.py
├── metrics.json
├── experiments.json
├── external.json
├── survey.csv
├── survey2016.csv
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Usage

Python 3.12 is used in the GitHub Actions workflow.

### 1. Clone the repository

```bash
git clone https://github.com/snehamehta1325/helpseek-ml.git
cd helpseek-ml
```

### 2. Create a virtual environment

Windows PowerShell:

```powershell
py -m venv .venv
```

### 3. Install dependencies

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 4. Train and evaluate the model

```powershell
.\.venv\Scripts\python.exe ml_engine.py
.\.venv\Scripts\python.exe experiments.py
.\.venv\Scripts\python.exe external.py
```

### 5. Launch the application

```powershell
.\.venv\Scripts\python.exe app.py
```

Open http://127.0.0.1:5000 in your browser.

## Automated Testing and Continuous Integration

Run the local test suite:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The GitHub Actions workflow is configured to:

- Set up Python 3.12 on Ubuntu.
- Install and check project dependencies.
- Train the machine learning model.
- Run classification experiments.
- Perform external validation.
- Execute automated tests.

Workflow status is displayed at the top of this README.

## Limitations and Responsible Use

- The datasets contain historical, self-reported survey responses, primarily from technology workers.
- Family history is a prominent predictive signal in the analysed data.
- Performance may vary across demographic groups, particularly those with small sample sizes.
- Differences in survey wording affect comparisons between 2014 and 2016.
- Statistical associations do not establish causation.
- The model predicts reported treatment-seeking patterns, not mental health conditions.
- The application is intended exclusively for educational and research purposes.

## Academic Context and Development Note

HelpSeek ML, previously named MindScope AI, is an MCA final-year project specialising in Artificial Intelligence and Data Science.

AI assistance (Claude) was used for code changes, testing and documentation.

## Dataset and Credits

- **OSMI Mental Health in Tech Survey 2014:** `survey.csv`
- **OSMI Mental Health in Tech Survey 2016:** `survey2016.csv`
- Dataset attribution: Open Sourcing Mental Illness (OSMI), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
- The CSV files are unchanged; data cleaning is performed in code.
- WHO-5 Well-Being Index, WHO Regional Office for Europe, 1998.

## Author

**Sneha Mehta**

MCA — Artificial Intelligence & Data Science  
Graphic Era Hill University

[LinkedIn](https://www.linkedin.com/in/sneha-mehta-ai) | [GitHub](https://github.com/snehamehta1325)

---

*An educational machine learning research project focused on responsible model evaluation, reproducibility and transparent reporting.*

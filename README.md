# HelpSeek ML: Workplace Treatment-Seeking Study

A Flask ML project that studies who reported seeking mental-health treatment in the OSMI tech-workplace surveys. **It is not a diagnostic tool** and must not be used to judge employees.

## Leak → Fix → Validate
1. **Leak:** the first model scored 80%, but blank `work_interfere` answers almost all belonged to the "No" class.
2. **Fix:** removed that field and switched to logistic regression. Holdout accuracy: 66.3%.
3. **Validate:** the 2014-trained model scored 71.6% on 1,146 respondents from 2016 (majority baseline 57.3%). Question wording differs between years.

## Features
- 7-question prediction form with "What changes the score?"
- Experiment Lab: six models, with and without the leaking field
- Insights: factor rates, permutation importance, group check, 2016 validation
- WHO-5 wellbeing self-check, calculated in the browser and never saved

![Result](docs/result.png)
![Insights](docs/insights.png)

## Run it (Windows PowerShell)
```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe ml_engine.py
.\.venv\Scripts\python.exe experiments.py
.\.venv\Scripts\python.exe external.py
.\.venv\Scripts\python.exe app.py
```
Open http://127.0.0.1:5000. Tests: `.\.venv\Scripts\python.exe -m unittest discover -s tests`

## Limitations
Old, self-reported, mostly tech-worker data. Family history is the main signal. Results differ across small groups. Associations are not causes.

## Tech stack
Python, Flask, Jinja2, scikit-learn, pandas, NumPy, HTML, CSS, JavaScript

## Development note
An MCA final-year project (AI and Data Science), previously named MindScope AI. AI assistance (Claude) was used for code changes, testing and documentation.

## Credits
- Data: Open Sourcing Mental Illness (OSMI) surveys 2014 (`survey.csv`) and 2016 (`survey2016.csv`), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The CSV files are unchanged; cleaning happens in code.
- WHO-5 Well-Being Index, WHO Regional Office for Europe, 1998.

# AI-Based Software Effort Estimation System

**[Open the live demo](https://effort-lab-bhuvaneshwari.yellowlens8.chatgpt.site)** · No installation or sign-in required.

Compare Random Forest and XGBoost estimates for duration, staffing and cost. The browser demo uses precomputed model outputs and keeps synthetic simulations separate. GitHub Pages publishes the project overview and demo link. For manager and employee accounts, task scheduling, reports and Copilot, [run the full Flask app](#windows-setup) on a Python server.

L. A. Bhuvaneshwari · MCA, KLN College of Engineering

Estimate duration, staffing and cost bands, explore similar projects, ask what-if questions and review employee progress. Flask, SQLite, Random Forest, XGBoost and Chroma run locally. OpenAI is optional.

## Windows setup

Use Python 3.12 and PowerShell from the repository root. Use a fresh checkout for a clean database. The setup creates a private environment file only when missing. It does not replace your SQLite database.

```powershell
python --version
python -m venv .venv
$projectPython = (Resolve-Path ".\.venv\Scripts\python.exe").Path
Set-Location "Source Code"
& $projectPython -m pip install -r requirements.txt
& $projectPython setup_local.py
& $projectPython -m flask --app app create-manager lead lead@example.org
& $projectPython app.py
```

Choose your own manager username, email and password (12+ characters). Create the manager once. Open [Register](http://127.0.0.1:5000/register) to create an employee account before assigning a task. On later runs, resolve the existing virtual environment’s Python path again, enter Source Code and run the last command. On Linux or macOS use python3.12 -m venv .venv and .venv/bin/python instead of the Windows executable.

1. Sign in, open **Estimation workspace** and choose **New estimate**.
2. Try size 834, AI/ML Platform, Expert, Go/Angular and High. Compare both algorithms.
3. Try **Budget guide**, **Similar projects** or “What if I change project size to 600?” Reopen the saved estimate to confirm it stayed unchanged.
4. As manager, assign a task. Sign in as the employee, submit a progress report, then open **Task reviews** for the deadline calculation and latest blockers.

External CSS, icons, charts and Bootstrap modals use CDNs. The ML engine and default search operate without an API key. See the [Copilot guide](Source%20Code/ai/README.md) for semantic search, PDF ingestion, provider configuration and privacy.

## Model evaluation

From Source Code, with the virtual environment active, run `python main.py --evaluate`. Run `python main.py` for the interactive estimator and `python -m unittest -v ai.test_copilot` for integration tests.

Both interfaces train the same six classifiers in memory from the small CSV. Only project size, app type, experience, technology and complexity enter the feature matrix. The CSV does not establish a common unit for size or verify real outcomes. Treat size as the dataset's 50–999 scale. The original pickle files remain for reference. They are no longer loaded or overwritten. Saved records retain their original bands.

Measured on one random 800/200 split of 1,000 CSV records, seed 42, scikit-learn 1.7.2 and XGBoost 3.1.3. The web application fits on all available rows after evaluation is run separately.

| Target | Random Forest accuracy | XGBoost accuracy |
| --- | ---: | ---: |
| Duration | 94% | 97.5% |
| Staffing | 49% | 47.5% |
| Cost | 43.5% | 42.5% |

These scores measure agreement with binned dataset estimates. Independently check staffing, rates and costs before making commitments. Retrieved examples come from the same dataset and do not independently validate a prediction.

## Local data

Use a private, random FLASK_SECRET_KEY in Source Code/.env. A missing key causes a temporary session key on restart. Existing installations should rotate old shared credentials and review existing manager accounts. New self-registrations are employee-only. Keep .env, private documents and instance/ out of Git. Historical commits may contain earlier demo data. This is a local development application.

## Planning simulation and original data audit

Sign in and choose **Estimation workspace → Open planning simulation**. The first request trains a separate pair of models per target. The form never saves scenarios to SQLite or indexes them in Copilot. Run these commands inside Source Code in the activated environment.

- `python simulation.py` generates `instance/synthetic_projects.csv` locally and evaluates the simulation.
- `python audit_original.py` checks staffing and cost on the original dataset with five stratified folds, grouping identical inputs together.

The simulation samples 12,000 feature combinations and removes duplicates. Its assumptions are visible in simulation.py. Only the five input fields are used to train the classifiers. The train and test sets use disjoint size values, but share the same outcome generator. High scores indicate the models can learn that generator. They cannot establish accuracy on actual projects.

| Synthetic band accuracy | Random Forest | XGBoost |
| --- | ---: | ---: |
| Duration | 94.41% | 95.33% |
| Staffing | 97.37% | 97.79% |
| Cost | 95.95% | 96.66% |

On the original CSV the five-fold mean accuracy of the best tested classifier was 51.11% for staffing (majority baseline 52.20%) and 48.70% for cost (baseline 38.60%). A better field study would collect planned deadlines, scope units, available capacity, billing rates and infrastructure budgets at estimation time, then record final invoices and actual team size separately. Reserve later projects for validation.

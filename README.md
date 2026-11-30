# Financial Risk Model

LendingClub loan default prediction model paired with a portfolio-loss Monte Carlo simulation and interactive dashboard.

The machine learning models estimate the probability of loan default. `src/monte_carlo.py` converts these probabilities into a portfolio-level loss distribution, accounting for correlated defaults through a shared economic factor and random loss given default (LGD). The dashboard visualizes simulated portfolio losses and risk metrics.

## Features

- **Default Prediction:** Machine learning models estimate individual loan default probabilities.
- **Portfolio Simulation:** Monte Carlo simulation generates portfolio-level loss distributions.
- **Correlated Defaults:** A shared economic factor models the relationship between loan defaults during different economic conditions.
- **Random LGD:** Loss given default is modeled as a random variable.
- **Risk Visualization:** Interactive dashboard displays simulated loss distributions and portfolio risk metrics.
- **Synthetic Portfolio:** Fallback data allows the dashboard to remain functional when calibrated model predictions are unavailable.

## Model Training

Training scripts generate loan default predictions using LendingClub loan data.

- `src/train_baseline.py`: Trains baseline prediction models.
- `src/train_models.py`: Trains and evaluates machine learning models and generates calibrated default probabilities.
- `src/monte_carlo.py`: Uses predicted default probabilities to simulate portfolio-level losses.

Calibrated predictions are stored in `models/xgb_full_test_scores.npz`.

## Deployment

The dashboard is hosted on **Vercel**.

The deployment architecture separates the frontend from the Python backend:

- **Frontend:** Static dashboard hosted through Vercel.
- **Backend:** Python serverless functions handle API requests and Monte Carlo simulations.
- **Model Artifacts:** Calibrated prediction files provide loan-level default probabilities for portfolio simulations.

Production environment variables and credentials are managed through Vercel's project settings rather than committed to the repository.

## Tech Stack

- Python
- PostgreSQL
- XGBoost
- Scikit-learn
- Pandas / NumPy
- Monte Carlo Simulation
- HTML / CSS / JavaScript
- Vercel
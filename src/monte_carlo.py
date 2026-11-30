"""Simulates potential losses across a loan portfolio.
Each loan has a chance of defaulting. A shared economic factor makes
defaults more likely during bad economic conditions.
The amount lost on each defaulted loan is random, based on its loan balance.
Uses XGBoost default predictions from 2018+ loans when available.
"""
from pathlib import Path
import numpy as np
from scipy.stats import norm
ROOT = Path(__file__).resolve().parents[1]
SCORE_CANDIDATES = [
    ROOT / "models" / "xgb_full_test_scores.npz",
    ROOT.parent / "financial-risk-model" / "models" / "xgb_full_test_scores.npz",
]
# Unsecured consumer notes. The score file stores probabilities only, so
# balances are drawn from a size distribution typical of this book.
EAD_MEDIAN = 14_000.0
EAD_LOG_SIGMA = 0.42
EAD_MIN = 1_000.0
EAD_MAX = 40_000.0
def load_calibrated_pds():
    for path in SCORE_CANDIDATES:
        if path.exists():
            scores = np.load(path)
            pd = np.clip(scores["pd_calibrated"].astype(np.float64), 1e-4, 1 - 1e-4)
            return pd, "Calibrated XGBoost probabilities, 2018+ test loans"
    return None, None
def build_book(n_loans, seed=7):
    """Sample a loan book: probability of default and exposure at default."""
    rng = np.random.default_rng(seed)
    saved, source = load_calibrated_pds()
    if saved is None:
        saved = np.clip(rng.beta(1.15, 4.1, size=max(n_loans, 8000)), 1e-4, 0.95)
        source = "Synthetic book (calibrated score file was not found)"
    n = int(min(n_loans, len(saved)))
    index = rng.choice(len(saved), size=n, replace=False)
    probability = saved[index]
    exposure = np.exp(rng.normal(np.log(EAD_MEDIAN), EAD_LOG_SIGMA, size=n))
    exposure = np.clip(exposure, EAD_MIN, EAD_MAX)
    return probability, exposure, source
def _beta_params(mean, concentration):
    mean = float(np.clip(mean, 0.05, 0.95))
    concentration = float(max(concentration, 2.0))
    return mean * concentration, (1.0 - mean) * concentration
def simulate_losses(
    probability,
    exposure,
    n_sims=4000,
    rho=0.12,
    lgd_mean=0.80,
    lgd_concentration=24.0,
    seed=42,
    batch_size=200,
):
    """Simulate portfolio loss with a one-factor Gaussian copula.
    Asset value of loan i in scenario s:
        A = sqrt(rho) * Z_s + sqrt(1 - rho) * e_{s,i}
    The loan defaults when A is below Phi^{-1}(PD_i). Loss is
    exposure * LGD * 1{default}, with LGD drawn from a Beta distribution.
    """
    probability = np.asarray(probability, dtype=np.float64)
    exposure = np.asarray(exposure, dtype=np.float64)
    n_loans = probability.shape[0]
    rho = float(np.clip(rho, 0.0, 0.95))
    n_sims = int(n_sims)
    threshold = norm.ppf(probability)
    sqrt_rho = np.sqrt(rho)
    sqrt_idio = np.sqrt(1.0 - rho)
    alpha, beta = _beta_params(lgd_mean, lgd_concentration)
    lgd_mean = alpha / (alpha + beta)
    rng = np.random.default_rng(seed)
    losses = np.empty(n_sims, dtype=np.float64)
    defaults = np.empty(n_sims, dtype=np.float64)
    for start in range(0, n_sims, batch_size):
        stop = min(start + batch_size, n_sims)
        width = stop - start
        systemic = rng.standard_normal((width, 1))
        idiosyncratic = rng.standard_normal((width, n_loans))
        asset = sqrt_rho * systemic + sqrt_idio * idiosyncratic
        defaulted = asset < threshold
        lgd = rng.beta(alpha, beta, size=(width, n_loans))
        losses[start:stop] = (defaulted * lgd * exposure).sum(axis=1)
        defaults[start:stop] = defaulted.sum(axis=1)
    expected_loss = float(np.sum(probability * lgd_mean * exposure))
    return losses, defaults, expected_loss, lgd_mean
def _histogram(losses, bins=42):
    right = float(np.quantile(losses, 0.995))
    right = max(right * 1.04, float(np.mean(losses)) * 1.5, 1.0)
    counts, edges = np.histogram(losses, bins=bins, range=(0.0, right))
    return counts.astype(int).tolist(), edges.astype(float).tolist()
def summarize(losses, defaults, expected_loss, exposure, probability, lgd_mean, rho, source):
    var_95 = float(np.quantile(losses, 0.95))
    var_99 = float(np.quantile(losses, 0.99))
    es_99 = float(losses[losses >= var_99].mean()) if np.any(losses >= var_99) else var_99
    counts, edges = _histogram(losses)
    percentile_levels = [5, 25, 50, 75, 90, 95, 99, 99.5]
    percentiles = {
        str(level): float(np.quantile(losses, level / 100.0))
        for level in percentile_levels
    }
    total_exposure = float(np.sum(exposure))
    return {
        "source": source,
        "n_loans": int(probability.shape[0]),
        "n_sims": int(losses.shape[0]),
        "rho": rho,
        "lgd_mean": lgd_mean,
        "exposure": total_exposure,
        "mean_pd": float(np.mean(probability)),
        "expected_loss": expected_loss,
        "simulated_mean": float(np.mean(losses)),
        "simulated_std": float(np.std(losses)),
        "var_95": var_95,
        "var_99": var_99,
        "es_99": es_99,
        "tail_capital": var_99 - expected_loss,
        "mean_defaults": float(np.mean(defaults)),
        "histogram": {"counts": counts, "edges": edges},
        "percentiles": percentiles,
        "loss_rate_el": expected_loss / total_exposure,
        "loss_rate_var99": var_99 / total_exposure,
    }
def run_simulation(
    n_sims=4000,
    n_loans=2500,
    rho=0.12,
    lgd_mean=0.80,
    seed=42,
):
    n_sims = int(np.clip(n_sims, 200, 20000))
    n_loans = int(np.clip(n_loans, 200, 12000))
    rho = float(np.clip(rho, 0.0, 0.6))
    lgd_mean = float(np.clip(lgd_mean, 0.2, 0.95))
    probability, exposure, source = build_book(n_loans, seed=7)
    losses, defaults, expected_loss, lgd_used = simulate_losses(
        probability,
        exposure,
        n_sims=n_sims,
        rho=rho,
        lgd_mean=lgd_mean,
        seed=seed,
    )
    return summarize(
        losses,
        defaults,
        expected_loss,
        exposure,
        probability,
        lgd_used,
        rho,
        source,
    )
if __name__ == "__main__":
    result = run_simulation()
    print(result["source"])
    print(f"Loans {result['n_loans']:,}   sims {result['n_sims']:,}   rho {result['rho']:.2f}")
    print(f"Exposure ${result['exposure']:,.0f}   mean PD {result['mean_pd']:.3f}")
    print(f"Expected loss ${result['expected_loss']:,.0f}")
    print(f"Simulated mean ${result['simulated_mean']:,.0f}")
    print(f"VaR 99 ${result['var_99']:,.0f}   ES 99 ${result['es_99']:,.0f}")
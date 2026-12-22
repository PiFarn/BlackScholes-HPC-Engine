import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.optimize import brentq
import bs_hpc

def bs_call_price(S: float, K: float, r: float, sigma: float, T: float) -> float:
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return float(S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2))

def implied_vol_call(price: float, S: float, K: float, r: float, T: float) -> float:
    intrinsic = max(S - K * np.exp(-r * T), 0.0)
    if price <= intrinsic + 1e-8:
        return np.nan
    return float(brentq(lambda sig: bs_call_price(S, K, r, sig, T) - price, 1e-4, 3.0))

def generate_exotics_figure():
    S, r, T = 100.0, 0.05, 1.0
    v0, kappa, theta, xi = 0.04, 2.0, 0.04, 0.40  # sigma_0 = 20%, high vol-of-vol to highlight skew

    # 1. Left panel data: Heston Implied Volatility Skew across Strikes
    strikes = np.linspace(75.0, 125.0, 11)
    iv_neg_rho = []
    iv_zero_rho = []

    for K in strikes:
        h_neg = bs_hpc.HestonParams(S, float(K), r, T, v0, kappa, theta, xi, rho=-0.75, is_call=True)
        p_neg, _ = bs_hpc.price_heston_mc(h_neg, num_steps=150, num_paths=250_000, num_threads=8, seed=42)
        iv_neg_rho.append(implied_vol_call(p_neg, S, float(K), r, T) * 100.0)

        h_zero = bs_hpc.HestonParams(S, float(K), r, T, v0, kappa, theta, xi, rho=0.0, is_call=True)
        p_zero, _ = bs_hpc.price_heston_mc(h_zero, num_steps=150, num_paths=250_000, num_threads=8, seed=42)
        iv_zero_rho.append(implied_vol_call(p_zero, S, float(K), r, T) * 100.0)

    # 2. Right panel data: Control Variate Variance Reduction on Arithmetic Asian Call
    K_atm, sigma_bs = 100.0, 0.20
    opt = bs_hpc.OptionParams(S, K_atm, r, sigma_bs, T, is_call=True)
    num_steps = 252

    # Measure 95% CI width across sample sizes: NumPy raw MC vs C++20 Control Variate
    path_counts = [10_000, 25_000, 50_000, 100_000, 250_000]
    np_ci_widths = []
    cpp_cv_ci_widths = []

    rng = np.random.default_rng(42)
    dt = T / num_steps
    drift = (r - 0.5 * sigma_bs**2) * dt
    vol_dt = sigma_bs * np.sqrt(dt)

    for n_paths in path_counts:
        # Raw NumPy Monte Carlo 95% CI half-width
        z = rng.standard_normal((n_paths, num_steps))
        paths = S * np.exp(np.cumsum(drift + vol_dt * z, axis=1))
        payoffs = np.exp(-r * T) * np.maximum(np.mean(paths, axis=1) - K_atm, 0.0)
        np_err = np.std(payoffs, ddof=1) / np.sqrt(n_paths)
        np_ci_widths.append(1.96 * np_err)

        # C++20 Antithetic + Geometric Control Variate 95% CI half-width
        _, cpp_err = bs_hpc.price_asian_mc(opt, num_steps=num_steps, num_paths=n_paths, num_threads=8)
        cpp_cv_ci_widths.append(1.96 * cpp_err)

    # Plotting
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=150)

    # Left Panel: Heston Implied Volatility Skew
    ax1.plot(strikes, iv_neg_rho, "o-", linewidth=2.3, markersize=6.5, color="#d62728",
             label=r"Heston QE ($\rho = -0.75$, Leverage Skew)")
    ax1.plot(strikes, iv_zero_rho, "s--", linewidth=2.0, markersize=6, color="#1f77b4",
             label=r"Heston QE ($\rho = 0.00$, Symmetric Smile)")
    ax1.axhline(20.0, linestyle=":", linewidth=1.6, color="#555555", label="Black-Scholes Flat Vol (20.0%)")
    ax1.set_title("Heston Model: Implied Volatility Skew (Andersen QE)", fontsize=11.5, fontweight="bold", pad=12)
    ax1.set_xlabel("Strike Price ($K$)", fontsize=10.5)
    ax1.set_ylabel("Implied Volatility (%)", fontsize=10.5)
    ax1.legend(frameon=True, facecolor="white", fontsize=9)

    # Right Panel: Control Variate Variance Reduction (Log-Log)
    ax2.loglog(path_counts, np_ci_widths, "o-", linewidth=2.2, markersize=6.5, color="#ff7f0e",
               label="Standard Monte Carlo (Raw Payoff)")
    ax2.loglog(path_counts, cpp_cv_ci_widths, "s-", linewidth=2.3, markersize=6.5, color="#2ca02c",
               label="C++20 Antithetic + Geometric Control Variate")
    ax2.set_title("Arithmetic Asian Call: Variance Reduction (95% CI)", fontsize=11.5, fontweight="bold", pad=12)
    ax2.set_xlabel("Number of Simulated Paths ($N$)", fontsize=10.5)
    ax2.set_ylabel("95% Confidence Interval Half-Width ($)", fontsize=10.5)
    ax2.legend(frameon=True, facecolor="white", fontsize=9)

    # Annotate variance reduction ratio at largest path count
    ratio = np_ci_widths[-1] / cpp_cv_ci_widths[-1]
    ax2.annotate(
        f"~{ratio:.0f}x tighter CI\n(> {ratio**2:.0f}x variance reduction)",
        xy=(path_counts[-1], cpp_cv_ci_widths[-1]),
        xytext=(path_counts[-3], cpp_cv_ci_widths[-1] * 2.8),
        arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.4),
        fontsize=9, fontweight="bold", color="#1b6e1b",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#eef9ee", edgecolor="#2ca02c")
    )

    plt.tight_layout()
    output_path = "assets/exotics_heston_summary.png"
    plt.savefig(output_path)
    print(f"Exotics & Heston chart successfully generated: {output_path}")

if __name__ == "__main__":
    generate_exotics_figure()

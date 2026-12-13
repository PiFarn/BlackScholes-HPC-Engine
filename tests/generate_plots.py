import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
import bs_hpc

def bs_call_exact(S: float, K: float, r: float, sigma: float, T: float) -> float:
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return float(S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2))

def mc_numpy_time(S: float, K: float, r: float, sigma: float, T: float, num_paths: int) -> float:
    t0 = time.perf_counter()
    rng = np.random.default_rng(42)
    z = rng.standard_normal(num_paths // 2)
    drift = (r - 0.5 * sigma**2) * T
    vol_sqrt_t = sigma * np.sqrt(T)
    s_plus = S * np.exp(drift + vol_sqrt_t * z)
    s_minus = S * np.exp(drift - vol_sqrt_t * z)
    payoffs = 0.5 * (np.maximum(s_plus - K, 0.0) + np.maximum(s_minus - K, 0.0))
    _ = np.exp(-r * T) * np.mean(payoffs)
    return (time.perf_counter() - t0) * 1000.0

def generate_benchmark_figure():
    S, K, r, sigma, T = 100.0, 100.0, 0.05, 0.20, 1.0
    opt = bs_hpc.OptionParams(S, K, r, sigma, T, is_call=True, is_american=False)
    exact_price = bs_call_exact(S, K, r, sigma, T)

    # 1. Données de convergence EDP (Crank-Nicolson)
    grid_sizes = [100, 200, 400, 800, 1600, 3200, 6400]
    pde_errors = []
    for n in grid_sizes:
        grid = bs_hpc.price_pde_crank_nicolson(opt, space_steps=n, time_steps=n // 2)
        price_num = grid[n // 4]
        pde_errors.append(abs(price_num - exact_price))

    # Pente théorique O(dS^2) calée sur le premier point
    ref_slope = [pde_errors[0] * (grid_sizes[0] / n)**2 for n in grid_sizes]

    # 2. Données de performance Monte-Carlo (10M trajectoires)
    num_paths = 10_000_000
    t_numpy = mc_numpy_time(S, K, r, sigma, T, num_paths)

    thread_counts = [1, 2, 4, 8]
    cpp_times = []
    for nt in thread_counts:
        # Warmup rapide
        _ = bs_hpc.price_monte_carlo(opt, num_paths=100_000, num_threads=nt)
        t0 = time.perf_counter()
        _ = bs_hpc.price_monte_carlo(opt, num_paths=num_paths, num_threads=nt)
        cpp_times.append((time.perf_counter() - t0) * 1000.0)

    # Configuration esthétique professionnelle
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)

    # Panneau gauche : Convergence Log-Log EDP
    ax1.loglog(grid_sizes, pde_errors, "o-", linewidth=2.2, markersize=7, color="#1f77b4", label="EDP Crank-Nicolson (C++20)")
    ax1.loglog(grid_sizes, ref_slope, "--", linewidth=1.5, color="#7f7f7f", label=r"Ordre théorique $\mathcal{O}(\Delta S^2)$")
    ax1.set_title("Convergence Spatiale EDP (Crank-Nicolson)", fontsize=12, fontweight="bold", pad=12)
    ax1.set_xlabel("Nombre de pas d'espace ($N_S$)", fontsize=10.5)
    ax1.set_ylabel("Erreur absolue $|V_{num} - V_{BS}|$", fontsize=10.5)
    ax1.legend(frameon=True, facecolor="white", fontsize=9.5)

    # Panneau droit : Temps d'exécution & Speedup Monte-Carlo
    labels = ["Python\n(NumPy)"] + [f"C++20\n({nt}T)" for nt in thread_counts]
    times = [t_numpy] + cpp_times
    colors = ["#d62728"] + ["#2ca02c"] * len(thread_counts)

    bars = ax2.bar(labels, times, color=colors, width=0.55, edgecolor="black", alpha=0.88)
    ax2.set_title(f"Monte-Carlo ({num_paths:,} paths) : Temps & Speedup", fontsize=12, fontweight="bold", pad=12)
    ax2.set_ylabel("Temps d'exécution (ms) — plus bas = meilleur", fontsize=10.5)
    ax2.set_ylim(0, max(times) * 1.18)

    for bar, t_val in zip(bars, times):
        speedup = t_numpy / t_val
        label_txt = f"{t_val:.1f} ms\n(x{speedup:.1f})" if speedup > 1.05 else f"{t_val:.0f} ms\n(réf.)"
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(times) * 0.02,
            label_txt,
            ha="center", va="bottom", fontsize=9, fontweight="bold"
        )

    plt.tight_layout()
    output_path = "assets/benchmarks_summary.png"
    plt.savefig(output_path)
    print(f"Graphique généré avec succès : {output_path}")

if __name__ == "__main__":
    generate_benchmark_figure()

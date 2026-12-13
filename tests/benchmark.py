import time
import numpy as np
from scipy.stats import norm
import bs_hpc

# ==============================================================================
# 1. Référence Analytique (Formule fermée de Black-Scholes)
# ==============================================================================
def black_scholes_analytical(S: float, K: float, r: float, sigma: float, T: float, is_call: bool = True) -> float:
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if is_call:
        return float(S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2))
    return float(K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1))

# ==============================================================================
# 2. Référence Python / NumPy Vectorisée (pour mesurer le speedup C++)
# ==============================================================================
def monte_carlo_numpy(S: float, K: float, r: float, sigma: float, T: float, num_paths: int, is_call: bool = True) -> float:
    rng = np.random.default_rng(42)
    half_paths = num_paths // 2
    z = rng.standard_normal(half_paths)
    drift = (r - 0.5 * sigma**2) * T
    vol_sqrt_t = sigma * np.sqrt(T)
    
    s_plus = S * np.exp(drift + vol_sqrt_t * z)
    s_minus = S * np.exp(drift - vol_sqrt_t * z)
    
    if is_call:
        payoffs = 0.5 * (np.maximum(s_plus - K, 0.0) + np.maximum(s_minus - K, 0.0))
    else:
        payoffs = 0.5 * (np.maximum(K - s_plus, 0.0) + np.maximum(K - s_minus, 0.0))
        
    return float(np.exp(-r * T) * np.mean(payoffs))

# ==============================================================================
# 3. Suite de Validation & Benchmarks
# ==============================================================================
def run_validation_and_benchmarks():
    S, K, r, sigma, T = 100.0, 100.0, 0.05, 0.20, 1.0
    call_opt = bs_hpc.OptionParams(S, K, r, sigma, T, True)
    put_opt = bs_hpc.OptionParams(S, K, r, sigma, T, False)

    bs_call = black_scholes_analytical(S, K, r, sigma, T, True)
    bs_put = black_scholes_analytical(S, K, r, sigma, T, False)

    print("=" * 72)
    print("1. VALIDATION MATHÉMATIQUE & PARITÉ CALL-PUT")
    print("=" * 72)

    # Test EDP Crank-Nicolson
    space_steps, time_steps = 4000, 1000
    t0 = time.perf_counter()
    pde_call_grid = bs_hpc.price_pde_crank_nicolson(call_opt, space_steps=space_steps, time_steps=time_steps)
    t_pde = (time.perf_counter() - t0) * 1000
    pde_call_price = pde_call_grid[space_steps // 4]

    pde_put_grid = bs_hpc.price_pde_crank_nicolson(put_opt, space_steps=space_steps, time_steps=time_steps)
    pde_put_price = pde_put_grid[space_steps // 4]

    # Vérification parité Call - Put = S - K * exp(-rT)
    parity_lhs = pde_call_price - pde_put_price
    parity_rhs = S - K * np.exp(-r * T)

    print(f"Black-Scholes Analytique (Call) : {bs_call:.6f}")
    print(f"EDP Crank-Nicolson C++   (Call) : {pde_call_price:.6f} | Erreur: {abs(pde_call_price - bs_call):.2e} ({t_pde:.2f} ms)")
    print(f"Parité Call-Put (EDP)           : {parity_lhs:.6f} vs Théorique: {parity_rhs:.6f} (Écart: {abs(parity_lhs - parity_rhs):.2e})")

    print("\n" + "=" * 72)
    print("2. BENCHMARK MONTE-CARLO : PYTHON/NUMPY VS C++20 MULTI-THREADÉ")
    print("=" * 72)

    num_paths = 10_000_000

    # Mesure NumPy
    t0 = time.perf_counter()
    price_np = monte_carlo_numpy(S, K, r, sigma, T, num_paths, True)
    t_np = (time.perf_counter() - t0) * 1000

    # Mesure C++20 (1 thread vs 8 threads)
    t0 = time.perf_counter()
    price_cpp_1t, _ = bs_hpc.price_monte_carlo(call_opt, num_paths=num_paths, num_threads=1)
    t_cpp_1t = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    price_cpp_mt, err_cpp_mt = bs_hpc.price_monte_carlo(call_opt, num_paths=num_paths, num_threads=8)
    t_cpp_mt = (time.perf_counter() - t0) * 1000

    print(f"Trajectoires simulées : {num_paths:,} (avec variables antithétiques)")
    print(f"Python + NumPy (vectorisé) : {price_np:.6f} | Temps : {t_np:7.2f} ms")
    print(f"C++20 (1 thread)           : {price_cpp_1t:.6f} | Temps : {t_cpp_1t:7.2f} ms (Speedup vs NumPy: x{t_np/t_cpp_1t:.1f})")
    print(f"C++20 (8 threads, no-lock) : {price_cpp_mt:.6f} | Temps : {t_cpp_mt:7.2f} ms (Speedup vs NumPy: x{t_np/t_cpp_mt:.1f})")
    print(f"Intervalle de confiance 95%: [{price_cpp_mt - 1.96*err_cpp_mt:.6f}, {price_cpp_mt + 1.96*err_cpp_mt:.6f}]")

if __name__ == "__main__":
    run_validation_and_benchmarks()

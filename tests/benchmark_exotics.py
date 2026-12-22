import time
import numpy as np
import bs_hpc

def asian_python_numpy(S: float, K: float, r: float, sigma: float, T: float, num_steps: int, num_paths: int) -> float:
    rng = np.random.default_rng(42)
    dt = T / num_steps
    z = rng.standard_normal((num_paths, num_steps))
    log_returns = (r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
    paths = S * np.exp(np.cumsum(log_returns, axis=1))
    arith_avg = np.mean(paths, axis=1)
    payoffs = np.maximum(arith_avg - K, 0.0)
    return float(np.exp(-r * T) * np.mean(payoffs))

def run_exotic_benchmarks():
    S, K, r, sigma, T = 100.0, 100.0, 0.05, 0.20, 1.0
    opt = bs_hpc.OptionParams(S, K, r, sigma, T, is_call=True)
    num_steps = 252
    num_paths = 500_000

    print("=" * 76)
    print(f"EXOTIC & STOCHASTIC VOLATILITY BENCHMARK ({num_paths:,} paths x {num_steps} steps)")
    print("=" * 76)

    # 1. Arithmetic Asian Option (Python/NumPy vs C++20 Multi-threaded + Control Variate)
    t0 = time.perf_counter()
    p_asian_np = asian_python_numpy(S, K, r, sigma, T, num_steps, num_paths)
    t_asian_np = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    p_asian_cpp, err_asian_cpp = bs_hpc.price_asian_mc(opt, num_steps=num_steps, num_paths=num_paths, num_threads=8)
    t_asian_cpp = (time.perf_counter() - t0) * 1000.0

    print(f"1. Arithmetic Asian Call (252 steps):")
    print(f"   Python + NumPy (raw MC)      : {p_asian_np:.5f} | Time: {t_asian_np:7.2f} ms")
    print(f"   C++20 (8T + Geom Control Var): {p_asian_cpp:.5f} (+/- {1.96*err_asian_cpp:.5f}) | Time: {t_asian_cpp:7.2f} ms (Speedup: x{t_asian_np/t_asian_cpp:.1f})")

    # 2. Continuous Barrier Option (Down-and-Out Call, B = 85)
    t0 = time.perf_counter()
    p_bar, err_bar = bs_hpc.price_barrier_mc(
        opt, barrier=85.0, barrier_type=bs_hpc.BarrierType.DownAndOut,
        num_steps=num_steps, num_paths=num_paths, num_threads=8
    )
    t_bar = (time.perf_counter() - t0) * 1000.0
    print(f"\n2. Down-and-Out Barrier Call (B=85, Brownian Bridge):")
    print(f"   C++20 (8 threads)            : {p_bar:.5f} (+/- {1.96*err_bar:.5f}) | Time: {t_bar:7.2f} ms")

    # 3. Heston Stochastic Volatility Model (Andersen QE Scheme)
    heston = bs_hpc.HestonParams(
        spot=S, strike=K, rate=r, maturity=T,
        v0=0.04, kappa=2.0, theta=0.04, xi=0.30, rho=-0.70, is_call=True
    )
    t0 = time.perf_counter()
    p_heston, err_heston = bs_hpc.price_heston_mc(heston, num_steps=num_steps, num_paths=num_paths, num_threads=8)
    t_heston = (time.perf_counter() - t0) * 1000.0
    print(f"\n3. Heston Stochastic Volatility Call (Andersen QE Scheme):")
    print(f"   C++20 (8 threads)            : {p_heston:.5f} (+/- {1.96*err_heston:.5f}) | Time: {t_heston:7.2f} ms")

if __name__ == "__main__":
    run_exotic_benchmarks()

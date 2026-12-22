# BlackScholes-HPC-Engine

[![C++20 & Python CI](https://github.com/PiFarn/BlackScholes-HPC-Engine/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/PiFarn/BlackScholes-HPC-Engine/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](tests/test_all.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

High-performance derivatives pricing engine developed in **C++20** and exposed to **Python 3** via **pybind11**. This project implements and benchmarks two reference numerical methods in quantitative finance: Partial Differential Equation (PDE) finite-difference solving and parallel Monte Carlo simulation.

---

## Architecture & Technical Choices (HPC / Low-Latency)

* **PDE Solver (Crank-Nicolson, Rannacher Smoothing & PSOR):**
  * Semi-implicit finite-difference scheme ($\theta = 0.5$) with **Rannacher time-stepping** (4 Implicit Euler steps at $t = T$) to damp payoff kink oscillations while preserving second-order convergence $\mathcal{O}(\Delta t^2, \Delta S^2)$.
  * **European Options:** Tridiagonal linear system resolution in $\mathcal{O}(N)$ via the Thomas algorithm (TDMA) with **zero dynamic memory allocation** inside the time-stepping loop (`std::span`, pre-allocated buffer reuse to maximize L1/L2 cache locality).
  * **American Options:** Linear complementarity problem ($V \ge \text{Payoff}$) solved via **Projected Successive Over-Relaxation (PSOR)** to capture the early-exercise premium.
* **Multi-Threaded & SIMD-Vectorized (AVX-512 / AVX2) Monte Carlo Engine:**
  * **AVX-512 & AVX2 Intrinsic Kernels (`<immintrin.h>`):** Register-resident SIMD kernels processing up to **32 paths (16 antithetic pairs)** per iteration on AVX-512 (`__m512d`) or **16 paths (8 pairs)** on AVX2 (`__m256d`), powered by vectorized **Xoroshiro128+** PRNGs and custom minimax polynomial implementations of `log(x)`, `sin(x)`/`cos(x)` (Box-Muller), and `exp(x)` (< $10^{-13}$ relative error) with automatic compile-time dispatch (`AVX-512 -> AVX2 -> Scalar`).
  * Native parallelization via `std::async` with zero contention (`lock-free`): each worker thread owns its own PRNG state with deterministic prime seed offsets and thread-local accumulators (eliminating *false sharing*).
  * Variance reduction via **antithetic variates** ($\pm Z$) and rigorous standard error estimation.
* **Exotic Options Pricing Engine (`exotics.hpp`):**
  * **Arithmetic Asian Options:** Multi-threaded Monte Carlo combining antithetic variates with the closed-form geometric-average Asian option as an analytical control variate.
  * **Continuous Barrier Options (`DownAndOut`, `UpAndOut`, `DownAndIn`, `UpAndIn`):** Multi-step path simulation with **Rao-Blackwellized Brownian Bridge** survival probability weighting to eliminate discrete monitoring bias.
* **Stochastic Volatility Engine (`heston.hpp`):**
  * **Heston Model (Andersen QE Scheme):** Multi-threaded Monte Carlo implementing Leif Andersen's Quadratic-Exponential (QE) variance discretization with exact martingale correction (`k0*`), guaranteeing strictly positive variance and unbiased drift across high vol-of-vol regimes.
* **Analytical-Grade Greeks Computation:**
  * **PDE Greeks:** $\Delta$ and $\Gamma$ extracted directly in $\mathcal{O}(1)$ from the spatial price grid via second-order central finite differences; $\mathcal{V}$ (Vega) via central volatility bumping.
  * **Monte Carlo Greeks:** Computed using **Common Random Numbers (CRN)** across bumped paths to eliminate finite-difference bump noise.
* **C++20 / Python Interoperability (`pybind11`):**
  * Explicit release of the Python GIL (`py::gil_scoped_release`) during compute-intensive workloads.
  * **Zero-copy** transfer of pricing grids to NumPy via `py::capsule`.

---

## Benchmarks & Mathematical Validation

![Benchmarks & Convergence](assets/benchmarks_summary.png)

Measurements performed over 10,000,000 paths ($S_0 = 100$, $K = 100$, $r = 5\%$, $\sigma = 20\%$, $T = 1.0$) compiled with `-O3 -march=native -flto`:

### 1. Validation & Accuracy (vs. Closed-Form Black-Scholes Formula)

| Method | Call Price | Absolute Error | Execution Time |
| :--- | :---: | :---: | :---: |
| **Analytical Black-Scholes** | `10.450584` | — | — |
| **C++20 Crank-Nicolson PDE** (4000 × 1000) | `10.450555` | `2.86e-05` | `49.03 ms` |
| **C++20 Full-AVX2 Monte Carlo** ($10^7$ paths) | `10.447307` | `3.28e-03` (95% CI: `±0.0064`) | `18.23 ms` |

* **Put-Call Parity Verification (PDE):** Deviation of `4.75e-07` from the theoretical value $S_0 - K e^{-rT}$.
* **American Put Early-Exercise Premium (PSOR):** European Put = `5.5734` vs. American Put = `6.0900` ($S_0 = K = 100$).

### 2. Monte Carlo Performance: Python/NumPy vs. C++20

| Implementation | Execution Time ($10^7$ paths) | Speedup vs. NumPy |
| :--- | :---: | :---: |
| **Python + NumPy (vectorized)** | `572.15 ms` | `x1.0` (baseline) |
| **C++20 Full-AVX2 (1 thread)** | `45.01 ms` | **`x12.7`** |
| **C++20 Full-AVX2 (8 threads, zero-contention)** | **`18.23 ms`** | **`x31.4`** |

### 3. Exotic Options & Heston Stochastic Volatility (500,000 paths × 252 steps)

![Exotics & Heston Skew](assets/exotics_heston_summary.png)

| Instrument / Model | Price (95% CI) | Execution Time (8T) | Speedup vs. NumPy |
| :--- | :---: | :---: | :---: |
| **Arithmetic Asian Call (NumPy raw MC)** | `5.79100` | `8070.83 ms` | `x1.0` (baseline) |
| **Arithmetic Asian Call (C++20 + Control Variate)** | `5.77201` (`±0.00080`) | **`870.71 ms`** | **`x9.3`** |
| **Down-and-Out Barrier Call ($B=85$, Brownian Bridge)** | `9.96095` (`±0.03034`) | **`1262.59 ms`** | — |
| **Heston Stochastic Volatility Call (Andersen QE)** | `10.37863` (`±0.03390`) | **`1832.00 ms`** | — |

---

## Build & Usage

### Prerequisites
* **C++20**-compliant compiler (GCC ≥ 11, Clang ≥ 14, or MSVC)
* **CMake** ≥ 3.18
* **Python** ≥ 3.10 (`numpy`, `scipy`, `matplotlib`)

### Build & Tests
```bash
# 1. Configure and build in Release mode
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# 2. Run the unit test suite and benchmarks
PYTHONPATH=build python3 tests/test_all.py
PYTHONPATH=build python3 tests/benchmark.py
PYTHONPATH=build python3 tests/benchmark_exotics.py
```

### Python Integration Example
```python
import bs_hpc

# Define an ATM European Call option
option = bs_hpc.OptionParams(
    spot=100.0, strike=100.0, rate=0.05,
    volatility=0.20, maturity=1.0, is_call=True, is_american=False
)

# 1. Parallel Monte Carlo pricing (8 threads)
price, std_err = bs_hpc.price_monte_carlo(option, num_paths=10_000_000, num_threads=8)
print(f"MC Price: {price:.6f} (+/- {1.96 * std_err:.6f})")

# 2. Full price grid via Crank-Nicolson PDE (returns a zero-copy numpy.ndarray)
price_grid = bs_hpc.price_pde_crank_nicolson(option, space_steps=4000, time_steps=1000)

# 3. Greeks via PDE or Common Random Numbers Monte Carlo
greeks = bs_hpc.greeks_pde(option, space_steps=2000, time_steps=500)
print(f"Delta: {greeks.delta:.4f}, Gamma: {greeks.gamma:.4f}, Vega: {greeks.vega:.4f}")

# 4. American Put option pricing via PSOR
am_put = bs_hpc.OptionParams(100.0, 100.0, 0.05, 0.20, 1.0, is_call=False, is_american=True)
am_price = bs_hpc.greeks_pde(am_put, space_steps=2000, time_steps=500).price
print(f"American Put Price: {am_price:.4f}")

# 5. Arithmetic Asian Call option (with geometric control variate)
asian_price, asian_err = bs_hpc.price_asian_mc(option, num_steps=252, num_paths=500_000, num_threads=8)
print(f"Asian Call Price: {asian_price:.4f} (+/- {1.96 * asian_err:.5f})")

# 6. Continuous-monitoring Barrier option (Brownian Bridge)
barrier_price, _ = bs_hpc.price_barrier_mc(
    option, barrier=85.0, barrier_type=bs_hpc.BarrierType.DownAndOut,
    num_steps=252, num_paths=500_000, num_threads=8
)
print(f"Down-and-Out Call Price: {barrier_price:.4f}")

# 7. Heston Stochastic Volatility Call option (Andersen QE scheme)
heston_params = bs_hpc.HestonParams(
    spot=100.0, strike=100.0, rate=0.05, maturity=1.0,
    v0=0.04, kappa=2.0, theta=0.04, xi=0.30, rho=-0.70, is_call=True
)
heston_price, heston_err = bs_hpc.price_heston_mc(heston_params, num_steps=252, num_paths=500_000, num_threads=8)
print(f"Heston Call Price: {heston_price:.4f} (+/- {1.96 * heston_err:.4f})")
```

---

## License

This project is licensed under the [MIT License](LICENSE).

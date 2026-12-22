# BlackScholes-HPC-Engine

High-performance derivatives pricing engine developed in **C++20** and exposed to **Python 3** via **pybind11**. This project implements and benchmarks two reference numerical methods in quantitative finance: Partial Differential Equation (PDE) finite-difference solving and parallel Monte Carlo simulation.

---

## Architecture & Technical Choices (HPC / Low-Latency)

* **PDE Solver (Crank-Nicolson & Thomas Algorithm):**
  * Semi-implicit finite-difference scheme (\(\theta = 0.5\)), unconditionally stable and second-order accurate \(\mathcal{O}(\Delta t^2, \Delta S^2)\).
  * Tridiagonal linear system resolution in \(\mathcal{O}(N)\) via the Thomas algorithm (TDMA) with **zero dynamic memory allocation** inside the time-stepping loop (`std::span`, pre-allocated buffer reuse to maximize L1/L2 cache locality).
* **Multi-Threaded Monte Carlo Engine:**
  * Native parallelization via `std::async` with zero contention (`lock-free`): each worker thread owns its own `std::mt19937_64` generator with deterministic prime seed offsets and thread-local accumulators (eliminating *false sharing*).
  * Variance reduction via **antithetic variates** (\(\pm Z\)) and rigorous standard error estimation.
* **C++20 / Python Interoperability (`pybind11`):**
  * Explicit release of the Python GIL (`py::gil_scoped_release`) during compute-intensive workloads.
  * **Zero-copy** transfer of pricing grids to NumPy via `py::capsule`.

---

## Benchmarks & Mathematical Validation

![Benchmarks & Convergence](assets/benchmarks_summary.png)

Measurements performed over 10,000,000 paths (\(S_0 = 100\), \(K = 100\), \(r = 5\%\), \(\sigma = 20\%\), \(T = 1.0\)) compiled with `-O3 -march=native -flto`:

### 1. Validation & Accuracy (vs. Closed-Form Black-Scholes Formula)

| Method | Call Price | Absolute Error | Execution Time |
| :--- | :---: | :---: | :---: |
| **Analytical Black-Scholes** | `10.450584` | — | — |
| **C++20 Crank-Nicolson PDE** (4000 × 1000) | `10.450555` | `2.86e-05` | `46.70 ms` |
| **C++20 Monte Carlo** (\(10^7\) paths) | `10.454671` | `4.09e-03` (95% CI: `±0.0064`) | `61.45 ms` |

* **Put-Call Parity Verification (PDE):** Deviation of `4.75e-07` from the theoretical value \(S_0 - K e^{-rT}\).

### 2. Monte Carlo Performance: Python/NumPy vs. C++20

| Implementation | Execution Time (\(10^7\) paths) | Speedup vs. NumPy |
| :--- | :---: | :---: |
| **Python + NumPy (vectorized)** | `980.41 ms` | `x1.0` (baseline) |
| **C++20 (1 thread)** | `293.90 ms` | **`x3.3`** |
| **C++20 (8 threads, zero-contention)** | **`61.45 ms`** | **`x16.0`** |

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
```

### Python Integration Example
```python
import bs_hpc

# Define an ATM European Call option
option = bs_hpc.OptionParams(
    spot=100.0, strike=100.0, rate=0.05,
    volatility=0.20, maturity=1.0, is_call=True
)

# Parallel Monte Carlo pricing (8 threads)
price, std_err = bs_hpc.price_monte_carlo(option, num_paths=10_000_000, num_threads=8)
print(f"MC Price: {price:.6f} (+/- {1.96 * std_err:.6f})")

# Full price grid via Crank-Nicolson PDE (returns a zero-copy numpy.ndarray)
price_grid = bs_hpc.price_pde_crank_nicolson(option, space_steps=4000, time_steps=1000)
```


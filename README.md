# BlackScholes-HPC-Engine

Moteur haute performance de valorisation de produits dérivés développé en **C++20** et exposé en **Python 3** via **pybind11**. Ce projet implémente et compare deux méthodes numériques de référence en finance quantitative : la résolution d'Équations aux Dérivées Partielles (EDP) par différences finies et la simulation Monte-Carlo parallèle.

---

## Architecture & Choix Techniques (HPC / Low-Latency)

* **Solveur EDP (Crank-Nicolson & Algorithme de Thomas) :**
  * Schéma aux différences finies semi-implicite (θ = 0.5), inconditionnellement stable et convergent à l'ordre \(\mathcal{O}(\Delta t^2, \Delta S^2)\).
  * Résolution linéaire tridiagonale en \(\mathcal{O}(N)\) via l'algorithme de Thomas (TDMA) avec **zéro allocation dynamique** dans la boucle temporelle (`std::span`, réutilisation de tampons pré-alloués pour maximiser la localité en cache L1/L2).
* **Moteur Monte-Carlo Multi-threadé :**
  * Parallélisation native via `std::async` sans verrou (`lock-free` / zéro contention) : chaque worker thread dispose de son propre générateur `std::mt19937_64` avec décalage déterministe de graine et de ses accumulateurs locaux (élimination du *false sharing*).
  * Réduction de variance par **variables antithétiques** (± Z) et estimation rigoureuse de l'erreur standard.
* **Interopérabilité C++20 / Python (`pybind11`) :**
  * Libération explicite du GIL (`py::gil_scoped_release`) durant les calculs intensifs.
  * Transfert de grilles de prix vers NumPy **sans copie mémoire** (`zero-copy`) via `py::capsule`.

---

## Benchmarks & Validation Mathématique

![Benchmarks & Convergence](assets/benchmarks_summary.png)


Mesures réalisées sur 10 000 000 de trajectoires (S₀ = 100, K = 100, r = 5%, σ = 20%, T = 1.0) compilées avec `-O3 -march=native -flto` :

### 1. Validation & Précision (vs Formule Fermée de Black-Scholes)

| Méthode | Prix Call | Erreur Absolue | Temps d'exécution |
| :--- | :---: | :---: | :---: |
| **Black-Scholes Analytique** | `10.450584` | — | — |
| **EDP Crank-Nicolson C++20** (4000 × 1000) | `10.450559` | `2.45e-05` | `71.18 ms` |
| **Monte-Carlo C++20** (10⁷ trajectoires) | `10.454671` | `4.09e-03` (IC 95% : `±0.0064`) | `88.73 ms` |

* **Vérification de la Parité Call-Put (EDP) :** Écart de `9.87e-10` par rapport à la valeur théorique \(S_0 - K e^{-rT}\).

### 2. Performance Monte-Carlo : Python/NumPy vs C++20

| Implémentation | Temps d'exécution (10⁷ paths) | Speedup vs NumPy |
| :--- | :---: | :---: |
| **Python + NumPy (vectorisé)** | `1861.58 ms` | `x1.0` (référence) |
| **C++20 (1 thread)** | `452.25 ms` | **`x4.1`** |
| **C++20 (8 threads, zero-contention)** | **`88.73 ms`** | **`x21.0`** |

---

## Compilation & Utilisation

### Prérequis
* Compilateur compatible **C++20** (GCC ≥ 11, Clang ≥ 14 ou MSVC)
* **CMake** ≥ 3.18
* **Python** ≥ 3.10 (`numpy`, `scipy`)

### Build & Tests
```bash
# 1. Configuration et compilation en mode Release
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# 2. Exécution de la suite de validation et des benchmarks
PYTHONPATH=build python3 tests/benchmark.py
```

### Exemple d'intégration Python
```python
import bs_hpc

# Définition d'un Call Européen ATM
option = bs_hpc.OptionParams(
    spot=100.0, strike=100.0, rate=0.05,
    volatility=0.20, maturity=1.0, is_call=True
)

# Valorisation par Monte-Carlo parallèle (8 threads)
price, std_err = bs_hpc.price_monte_carlo(option, num_paths=10_000_000, num_threads=8)
print(f"Prix MC : {price:.6f} (+/- {1.96 * std_err:.6f})")

# Grille complète des prix par EDP Crank-Nicolson (retourne un numpy.ndarray zero-copy)
price_grid = bs_hpc.price_pde_crank_nicolson(option, space_steps=4000, time_steps=1000)
```

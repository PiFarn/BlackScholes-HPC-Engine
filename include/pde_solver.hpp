#pragma once

#include "option.hpp"
#include <cstddef>
#include <span>
#include <vector>

/**
 * Solves the Black-Scholes PDE using the Crank-Nicolson finite-difference scheme.
 * 
 * @param params      Option parameters (S0, K, r, sigma, T, is_call)
 * @param space_steps Number of discretization steps along the underlying asset axis (S)
 * @param time_steps  Number of time steps until maturity (T)
 * @return            Vector of option prices across the entire spatial grid at t = 0
 */
[[nodiscard]] std::vector<double> solve_crank_nicolson(
    const OptionParams& params,
    std::size_t space_steps,
    std::size_t time_steps
);

/**
 * Thomas algorithm (TDMA) to solve a tridiagonal system Ax = d in O(N).
 * Note: Uses std::span (C++20) to avoid any heap allocations inside the time loop.
 * 
 * @param lower Sub-diagonal (size N - 1)
 * @param diag  Main diagonal (size N)
 * @param upper Super-diagonal (size N - 1)
 * @param rhs   Right-hand side vector d (size N), overwritten with solution x on output
 */
void solve_tridiagonal_thomas(
    std::span<const double> lower,
    std::span<const double> diag,
    std::span<const double> upper,
    std::span<double> rhs
);

/**
 * Computes option price and Greeks (Delta, Gamma, Vega) via Crank-Nicolson PDE.
 * Delta and Gamma are extracted in O(1) from the spatial grid; Vega via central finite differences.
 */
[[nodiscard]] GreeksResult compute_greeks_pde(
    const OptionParams& params,
    std::size_t space_steps,
    std::size_t time_steps
);


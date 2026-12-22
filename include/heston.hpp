#pragma once

#include "mc_engine.hpp"
#include <cstddef>
#include <cstdint>

struct HestonParams {
    double spot;        // Initial underlying price (S0)
    double strike;      // Option strike price (K)
    double rate;        // Risk-free interest rate (r)
    double maturity;    // Time to maturity in years (T)
    double v0;          // Initial variance (v0 = sigma0^2)
    double kappa;       // Mean-reversion speed of variance
    double theta;       // Long-run variance level
    double xi;          // Volatility of volatility (vol-of-vol)
    double rho;         // Correlation between spot and variance Brownian motions
    bool is_call = true;
};

/**
 * Prices a European option under the Heston stochastic volatility model
 * using Leif Andersen's Quadratic-Exponential (QE) scheme with martingale correction
 * and multi-threaded execution.
 */
[[nodiscard]] MCResult price_heston_qe_mc(
    const HestonParams& params,
    std::size_t num_steps,
    std::size_t num_paths,
    unsigned int num_threads = 8,
    std::uint64_t base_seed = 42
);

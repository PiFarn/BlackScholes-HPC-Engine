#pragma once

#include "option.hpp"
#include <cstddef>
#include <cstdint>

struct MCResult {
    double price;
    double std_error;
};

/**
 * Simulates Monte Carlo paths in parallel (std::async / std::thread)
 * using antithetic variates for variance reduction.
 * 
 * @param params      Option parameters
 * @param num_paths   Total number of paths (antithetic pairs)
 * @param num_threads Number of CPU threads to utilize
 * @param base_seed   Initial seed for the Mersenne Twister generator (std::mt19937_64)
 * @return            Struct containing the discounted option price and standard error
 */
[[nodiscard]] MCResult run_monte_carlo_parallel(
    const OptionParams& params,
    std::size_t num_paths,
    unsigned int num_threads = 4,
    std::uint64_t base_seed = 42
);

/**
 * Computes option price and Greeks via Monte Carlo using Common Random Numbers (CRN)
 * to eliminate finite-difference bump variance.
 */
[[nodiscard]] GreeksResult compute_greeks_mc(
    const OptionParams& params,
    std::size_t num_paths,
    unsigned int num_threads = 4,
    std::uint64_t base_seed = 42
);


#pragma once

#include "option.hpp"
#include "mc_engine.hpp"
#include <cstddef>
#include <cstdint>

enum class BarrierType {
    DownAndOut,
    UpAndOut,
    DownAndIn,
    UpAndIn
};

/**
 * Prices a discrete arithmetic-average Asian option via multi-threaded Monte Carlo
 * using antithetic variates and the closed-form geometric Asian option as a control variate.
 */
[[nodiscard]] MCResult price_asian_arithmetic_mc(
    const OptionParams& params,
    std::size_t num_steps,
    std::size_t num_paths,
    unsigned int num_threads = 8,
    std::uint64_t base_seed = 42
);

/**
 * Prices a continuous-monitoring Barrier option via multi-threaded Monte Carlo
 * with antithetic variates and Brownian Bridge crossing-probability correction.
 */
[[nodiscard]] MCResult price_barrier_mc(
    const OptionParams& params,
    double barrier_level,
    BarrierType barrier_type,
    std::size_t num_steps,
    std::size_t num_paths,
    unsigned int num_threads = 8,
    std::uint64_t base_seed = 42
);

#include "mc_engine.hpp"
#include <algorithm>
#include <cmath>
#include <future>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {

struct ThreadAccumulator {
    double sum_payoff = 0.0;
    double sum_sq_payoff = 0.0;
    std::size_t pairs_processed = 0;
};

// Function executed independently by each worker thread (no shared writable memory)
ThreadAccumulator simulate_chunk(
    const OptionParams& params,
    std::size_t num_pairs,
    std::uint64_t seed
) {
    // Thread-local 64-bit Mersenne Twister generator (prevents cache false sharing)
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> norm_dist(0.0, 1.0);

    // Pre-compute constants outside the hot loop
    const double drift = (params.rate - 0.5 * params.volatility * params.volatility) * params.maturity;
    const double vol_sqrt_t = params.volatility * std::sqrt(params.maturity);
    const double s0 = params.spot;

    ThreadAccumulator acc;
    acc.pairs_processed = num_pairs;

    for (std::size_t i = 0; i < num_pairs; ++i) {
        const double z = norm_dist(rng);

        // Direct path (+Z) and antithetic path (-Z)
        const double s_t_plus  = s0 * std::exp(drift + vol_sqrt_t * z);
        const double s_t_minus = s0 * std::exp(drift - vol_sqrt_t * z);

        // Average of the antithetic pair (variance-reduced elementary estimator)
        const double pair_payoff = 0.5 * (params.payoff(s_t_plus) + params.payoff(s_t_minus));

        acc.sum_payoff += pair_payoff;
        acc.sum_sq_payoff += pair_payoff * pair_payoff;
    }

    return acc;
}

} // namespace

MCResult run_monte_carlo_parallel(
    const OptionParams& params,
    std::size_t num_paths,
    unsigned int num_threads,
    std::uint64_t base_seed
) {
    if (num_paths < 2) {
        throw std::invalid_argument("num_paths must be at least 2");
    }

    // Auto-detect hardware thread count if num_threads == 0
    if (num_threads == 0) {
        num_threads = std::max(1u, std::thread::hardware_concurrency());
    }

    // Each antithetic pair generates 2 paths
    const std::size_t total_pairs = num_paths / 2;
    const unsigned int effective_threads = static_cast<unsigned int>(
        std::min<std::size_t>(num_threads, total_pairs)
    );

    const std::size_t pairs_per_thread = total_pairs / effective_threads;
    const std::size_t remainder_pairs  = total_pairs % effective_threads;

    std::vector<std::future<ThreadAccumulator>> futures;
    futures.reserve(effective_threads);

    // Launch tasks asynchronously across OS threads
    for (unsigned int t = 0; t < effective_threads; ++t) {
        const std::size_t chunk_pairs = pairs_per_thread + (t < remainder_pairs ? 1 : 0);
        // Prime offset to decorrelate Mersenne Twister sequences across threads
        const std::uint64_t thread_seed = base_seed + static_cast<std::uint64_t>(t) * 1000003ULL;

        futures.emplace_back(
            std::async(std::launch::async, simulate_chunk, params, chunk_pairs, thread_seed)
        );
    }

    // Reduce (aggregate) results from all threads
    double total_sum = 0.0;
    double total_sum_sq = 0.0;
    std::size_t actual_pairs = 0;

    for (auto& fut : futures) {
        const ThreadAccumulator res = fut.get();
        total_sum += res.sum_payoff;
        total_sum_sq += res.sum_sq_payoff;
        actual_pairs += res.pairs_processed;
    }

    const double n = static_cast<double>(actual_pairs);
    const double discount = std::exp(-params.rate * params.maturity);

    const double mean_payoff = total_sum / n;
    const double variance = std::max(0.0, (total_sum_sq / n) - (mean_payoff * mean_payoff));

    const double price = discount * mean_payoff;
    const double std_error = discount * std::sqrt(variance / n);

    return MCResult{price, std_error};
}

GreeksResult compute_greeks_mc(
    const OptionParams& params,
    std::size_t num_paths,
    unsigned int num_threads,
    std::uint64_t base_seed
) {
    // Central price
    const double price = run_monte_carlo_parallel(params, num_paths, num_threads, base_seed).price;

    // 0.5% relative Spot bump to stabilize the Gamma estimator
    const double ds = 0.005 * params.spot;
    OptionParams spot_up = params;
    spot_up.spot += ds;
    OptionParams spot_down = params;
    spot_down.spot -= ds;

    // CRITICAL: reuse the exact same base_seed (Common Random Numbers)
    const double p_up   = run_monte_carlo_parallel(spot_up, num_paths, num_threads, base_seed).price;
    const double p_down = run_monte_carlo_parallel(spot_down, num_paths, num_threads, base_seed).price;

    const double delta = (p_up - p_down) / (2.0 * ds);
    const double gamma = (p_up - 2.0 * price + p_down) / (ds * ds);

    // Volatility bump (0.1% = 0.001) using the same base_seed
    const double d_sigma = 0.001;
    OptionParams vol_up = params;
    vol_up.volatility += d_sigma;
    OptionParams vol_down = params;
    vol_down.volatility = std::max(1e-5, params.volatility - d_sigma);

    const double pv_up   = run_monte_carlo_parallel(vol_up, num_paths, num_threads, base_seed).price;
    const double pv_down = run_monte_carlo_parallel(vol_down, num_paths, num_threads, base_seed).price;
    const double vega = (pv_up - pv_down) / (vol_up.volatility - vol_down.volatility);

    return GreeksResult{price, delta, gamma, vega};
}


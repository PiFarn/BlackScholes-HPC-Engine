#include "exotics.hpp"
#include <algorithm>
#include <cmath>
#include <future>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {

inline double norm_cdf(double x) noexcept {
    return 0.5 * std::erfc(-x * 0.70710678118654752440);
}

// Closed-form exact price of a discrete geometric-average Asian option (control variate)
double geometric_asian_exact(const OptionParams& params, std::size_t num_steps) {
    const double n = static_cast<double>(num_steps);
    const double dt = params.maturity / n;
    const double sigma = params.volatility;
    const double r = params.rate;

    // Effective volatility and drift of the geometric average
    const double sigma_g = sigma * std::sqrt((2.0 * n + 1.0) / (6.0 * n));
    const double mu_g = 0.5 * (r - 0.5 * sigma * sigma) * (n + 1.0) * dt + 0.5 * sigma_g * sigma_g;

    const double sqrt_t = std::sqrt(params.maturity);
    const double d1 = (std::log(params.spot / params.strike) + (mu_g + 0.5 * sigma_g * sigma_g) * params.maturity) / (sigma_g * sqrt_t);
    const double d2 = d1 - sigma_g * sqrt_t;

    const double discount = std::exp(-r * params.maturity);
    const double fwd_factor = std::exp(mu_g * params.maturity);

    if (params.is_call) {
        return discount * (params.spot * fwd_factor * norm_cdf(d1) - params.strike * norm_cdf(d2));
    }
    return discount * (params.strike * norm_cdf(-d2) - params.spot * fwd_factor * norm_cdf(-d1));
}

struct ExoticAcc {
    double sum = 0.0;
    double sum_sq = 0.0;
    std::size_t pairs = 0;
};

ExoticAcc asian_worker(
    const OptionParams& params,
    std::size_t num_steps,
    std::size_t num_pairs,
    double geom_exact_undiscounted,
    std::uint64_t seed
) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> norm_dist(0.0, 1.0);

    const double dt = params.maturity / static_cast<double>(num_steps);
    const double drift_dt = (params.rate - 0.5 * params.volatility * params.volatility) * dt;
    const double vol_sqrt_dt = params.volatility * std::sqrt(dt);
    const double inv_steps = 1.0 / static_cast<double>(num_steps);

    ExoticAcc acc;
    acc.pairs = num_pairs;

    for (std::size_t p = 0; p < num_pairs; ++p) {
        double s_plus = params.spot;
        double s_minus = params.spot;

        double arith_sum_plus = 0.0;
        double arith_sum_minus = 0.0;
        double log_sum_plus = 0.0;
        double log_sum_minus = 0.0;

        for (std::size_t step = 0; step < num_steps; ++step) {
            const double z = norm_dist(rng);
            s_plus  *= std::exp(drift_dt + vol_sqrt_dt * z);
            s_minus *= std::exp(drift_dt - vol_sqrt_dt * z);

            arith_sum_plus  += s_plus;
            arith_sum_minus += s_minus;
            log_sum_plus    += std::log(s_plus);
            log_sum_minus   += std::log(s_minus);
        }

        const double arith_avg_plus  = arith_sum_plus * inv_steps;
        const double arith_avg_minus = arith_sum_minus * inv_steps;
        const double geom_avg_plus   = std::exp(log_sum_plus * inv_steps);
        const double geom_avg_minus  = std::exp(log_sum_minus * inv_steps);

        const double pay_arith = 0.5 * (params.payoff(arith_avg_plus) + params.payoff(arith_avg_minus));
        const double pay_geom  = 0.5 * (params.payoff(geom_avg_plus) + params.payoff(geom_avg_minus));

        // Control variate adjustment (beta = 1.0 optimal for arithmetic vs geometric Asian)
        const double cv_payoff = pay_arith - (pay_geom - geom_exact_undiscounted);

        acc.sum += cv_payoff;
        acc.sum_sq += cv_payoff * cv_payoff;
    }

    return acc;
}

ExoticAcc barrier_worker(
    const OptionParams& params,
    double barrier,
    BarrierType btype,
    std::size_t num_steps,
    std::size_t num_pairs,
    std::uint64_t seed
) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> norm_dist(0.0, 1.0);

    const double dt = params.maturity / static_cast<double>(num_steps);
    const double drift_dt = (params.rate - 0.5 * params.volatility * params.volatility) * dt;
    const double vol_sqrt_dt = params.volatility * std::sqrt(dt);
    const double neg_two_over_var_dt = -2.0 / (params.volatility * params.volatility * dt);

    const bool is_up = (btype == BarrierType::UpAndOut || btype == BarrierType::UpAndIn);
    const bool is_out = (btype == BarrierType::DownAndOut || btype == BarrierType::UpAndOut);

    auto simulate_single_path = [&](const std::vector<double>& z_vec, double sign) -> double {
        double s_curr = params.spot;
        if (is_up ? (s_curr >= barrier) : (s_curr <= barrier)) {
            return is_out ? 0.0 : params.payoff(s_curr * std::exp(drift_dt * num_steps));
        }

        // Conditional survival probability (Rao-Blackwellized Brownian Bridge)
        double survival_prob = 1.0;

        for (std::size_t step = 0; step < num_steps; ++step) {
            const double s_next = s_curr * std::exp(drift_dt + sign * vol_sqrt_dt * z_vec[step]);

            if (is_up ? (s_next >= barrier) : (s_next <= barrier)) {
                survival_prob = 0.0;
                // Still advance s_curr to T in case of Knock-In payoff
                for (std::size_t rem = step + 1; rem < num_steps; ++rem) {
                    s_curr = s_next * std::exp(drift_dt + sign * vol_sqrt_dt * z_vec[rem]);
                    // Accumulate remaining log-returns cleanly
                }
                // Exact terminal spot from step to end:
                double rem_z = 0.0;
                for (std::size_t rem = step + 1; rem < num_steps; ++rem) rem_z += z_vec[rem];
                s_curr = s_next * std::exp(drift_dt * static_cast<double>(num_steps - 1 - step) + sign * vol_sqrt_dt * rem_z);
                break;
            }

            const double log_b_curr = std::log(barrier / s_curr);
            const double log_b_next = std::log(barrier / s_next);
            const double p_cross = std::exp(neg_two_over_var_dt * log_b_curr * log_b_next);
            survival_prob *= (1.0 - p_cross);
            s_curr = s_next;
        }

        const double weight = is_out ? survival_prob : (1.0 - survival_prob);
        return weight * params.payoff(s_curr);
    };

    ExoticAcc acc;
    acc.pairs = num_pairs;
    std::vector<double> z_buf(num_steps);

    for (std::size_t p = 0; p < num_pairs; ++p) {
        for (std::size_t step = 0; step < num_steps; ++step) {
            z_buf[step] = norm_dist(rng);
        }
        const double pay_plus  = simulate_single_path(z_buf,  1.0);
        const double pay_minus = simulate_single_path(z_buf, -1.0);
        const double pair_pay  = 0.5 * (pay_plus + pay_minus);

        acc.sum += pair_pay;
        acc.sum_sq += pair_pay * pair_pay;
    }

    return acc;
}

} // namespace

MCResult price_asian_arithmetic_mc(
    const OptionParams& params,
    std::size_t num_steps,
    std::size_t num_paths,
    unsigned int num_threads,
    std::uint64_t base_seed
) {
    if (num_steps < 1 || num_paths < 2) {
        throw std::invalid_argument("num_steps must be >= 1 and num_paths >= 2");
    }
    if (num_threads == 0) {
        num_threads = std::max(1u, std::thread::hardware_concurrency());
    }

    const double discount = std::exp(-params.rate * params.maturity);
    const double geom_exact_undiscounted = geometric_asian_exact(params, num_steps) / discount;

    const std::size_t total_pairs = num_paths / 2;
    const unsigned int eff_threads = static_cast<unsigned int>(std::min<std::size_t>(num_threads, total_pairs));
    const std::size_t pairs_per_t = total_pairs / eff_threads;
    const std::size_t rem = total_pairs % eff_threads;

    std::vector<std::future<ExoticAcc>> futures;
    futures.reserve(eff_threads);

    for (unsigned int t = 0; t < eff_threads; ++t) {
        const std::size_t chunk = pairs_per_t + (t < rem ? 1 : 0);
        const std::uint64_t seed = base_seed + static_cast<std::uint64_t>(t) * 1000003ULL;
        futures.emplace_back(std::async(std::launch::async, asian_worker, params, num_steps, chunk, geom_exact_undiscounted, seed));
    }

    double sum = 0.0, sum_sq = 0.0;
    std::size_t actual = 0;
    for (auto& f : futures) {
        const auto res = f.get();
        sum += res.sum;
        sum_sq += res.sum_sq;
        actual += res.pairs;
    }

    const double n = static_cast<double>(actual);
    const double mean = sum / n;
    const double var = std::max(0.0, (sum_sq / n) - (mean * mean));
    return MCResult{discount * mean, discount * std::sqrt(var / n)};
}

MCResult price_barrier_mc(
    const OptionParams& params,
    double barrier_level,
    BarrierType barrier_type,
    std::size_t num_steps,
    std::size_t num_paths,
    unsigned int num_threads,
    std::uint64_t base_seed
) {
    if (num_steps < 1 || num_paths < 2) {
        throw std::invalid_argument("num_steps must be >= 1 and num_paths >= 2");
    }
    if (num_threads == 0) {
        num_threads = std::max(1u, std::thread::hardware_concurrency());
    }

    const std::size_t total_pairs = num_paths / 2;
    const unsigned int eff_threads = static_cast<unsigned int>(std::min<std::size_t>(num_threads, total_pairs));
    const std::size_t pairs_per_t = total_pairs / eff_threads;
    const std::size_t rem = total_pairs % eff_threads;

    std::vector<std::future<ExoticAcc>> futures;
    futures.reserve(eff_threads);

    for (unsigned int t = 0; t < eff_threads; ++t) {
        const std::size_t chunk = pairs_per_t + (t < rem ? 1 : 0);
        const std::uint64_t seed = base_seed + static_cast<std::uint64_t>(t) * 1000003ULL;
        futures.emplace_back(std::async(std::launch::async, barrier_worker, params, barrier_level, barrier_type, num_steps, chunk, seed));
    }

    double sum = 0.0, sum_sq = 0.0;
    std::size_t actual = 0;
    for (auto& f : futures) {
        const auto res = f.get();
        sum += res.sum;
        sum_sq += res.sum_sq;
        actual += res.pairs;
    }

    const double n = static_cast<double>(actual);
    const double discount = std::exp(-params.rate * params.maturity);
    const double mean = sum / n;
    const double var = std::max(0.0, (sum_sq / n) - (mean * mean));
    return MCResult{discount * mean, discount * std::sqrt(var / n)};
}

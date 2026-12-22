#include "heston.hpp"
#include <algorithm>
#include <cmath>
#include <future>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {

struct HestonAcc {
    double sum = 0.0;
    double sum_sq = 0.0;
    std::size_t paths = 0;
};

HestonAcc heston_qe_worker(
    const HestonParams& params,
    std::size_t num_steps,
    std::size_t num_paths,
    std::uint64_t seed
) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    std::normal_distribution<double> norm(0.0, 1.0);

    const double dt = params.maturity / static_cast<double>(num_steps);
    const double kappa = params.kappa;
    const double theta = params.theta;
    const double xi = params.xi;
    const double rho = params.rho;
    const double r = params.rate;

    // Andersen (2008) QE precomputed constants
    const double exp_k_dt = std::exp(-kappa * dt);
    const double one_minus_exp = 1.0 - exp_k_dt;
    const double xi2 = xi * xi;

    // Broadie-Kaya / Andersen central discretization weights (gamma1 = gamma2 = 0.5)
    constexpr double gamma1 = 0.5;
    constexpr double gamma2 = 0.5;
    const double k1 = gamma1 * dt * (kappa * rho / xi - 0.5) - rho / xi;
    const double k2 = gamma2 * dt * (kappa * rho / xi - 0.5) + rho / xi;
    const double k3 = gamma1 * dt * (1.0 - rho * rho);
    const double k4 = gamma2 * dt * (1.0 - rho * rho);
    const double A  = k2 + 0.5 * k4;
    constexpr double psi_crit = 1.5;

    const double log_s0 = std::log(params.spot);

    HestonAcc acc;
    acc.paths = num_paths;

    for (std::size_t p = 0; p < num_paths; ++p) {
        double v = params.v0;
        double log_s = log_s0;

        for (std::size_t step = 0; step < num_steps; ++step) {
            // Conditional mean m and variance s^2 of v(t + dt) given v(t)
            const double m = theta + (v - theta) * exp_k_dt;
            const double s2 = (v * xi2 * exp_k_dt / kappa) * one_minus_exp +
                              (theta * xi2 / (2.0 * kappa)) * one_minus_exp * one_minus_exp;
            const double psi = s2 / (m * m);

            double v_next = 0.0;
            double k0_star = 0.0;

            if (psi <= psi_crit) {
                // Quadratic regime: v_next = a * (b + Z_v)^2 using std::normal_distribution
                const double inv_psi = 1.0 / psi;
                const double two_inv_psi = 2.0 * inv_psi;
                const double b2 = two_inv_psi - 1.0 + std::sqrt(two_inv_psi * (two_inv_psi - 1.0));
                const double b = std::sqrt(b2);
                const double a = m / (1.0 + b2);

                const double z_v = norm(rng);
                v_next = a * (b + z_v) * (b + z_v);

                // Andersen (2008) Eq. 33 exact martingale correction
                const double one_minus_2Aa = 1.0 - 2.0 * A * a;
                k0_star = -A * b2 * a / one_minus_2Aa + 0.5 * std::log(one_minus_2Aa) - (k1 + 0.5 * k3) * v;
            } else {
                // Exponential regime: point mass p0 at 0, exponential tail otherwise
                const double p0 = (psi - 1.0) / (psi + 1.0);
                const double beta = (1.0 - p0) / m;
                const double u_v = unif(rng);

                if (u_v <= p0) {
                    v_next = 0.0;
                } else {
                    v_next = -std::log((1.0 - u_v) / (1.0 - p0)) / beta;
                }

                // Andersen (2008) Eq. 34 exact martingale correction
                k0_star = -std::log(p0 + beta * (1.0 - p0) / (beta - A)) - (k1 + 0.5 * k3) * v;
            }

            // Advance log-asset price
            const double z_s = norm(rng);
            const double vol_int = std::sqrt(std::max(0.0, k3 * v + k4 * v_next));
            log_s += r * dt + k0_star + k1 * v + k2 * v_next + vol_int * z_s;
            v = v_next;
        }

        const double s_T = std::exp(log_s);
        const double payoff = params.is_call
            ? std::max(s_T - params.strike, 0.0)
            : std::max(params.strike - s_T, 0.0);

        acc.sum += payoff;
        acc.sum_sq += payoff * payoff;
    }

    return acc;
}

} // namespace

MCResult price_heston_qe_mc(
    const HestonParams& params,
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

    const unsigned int eff_threads = static_cast<unsigned int>(std::min<std::size_t>(num_threads, num_paths));
    const std::size_t paths_per_t = num_paths / eff_threads;
    const std::size_t rem = num_paths % eff_threads;

    std::vector<std::future<HestonAcc>> futures;
    futures.reserve(eff_threads);

    for (unsigned int t = 0; t < eff_threads; ++t) {
        const std::size_t chunk = paths_per_t + (t < rem ? 1 : 0);
        const std::uint64_t seed = base_seed + static_cast<std::uint64_t>(t) * 1000003ULL;
        futures.emplace_back(std::async(std::launch::async, heston_qe_worker, params, num_steps, chunk, seed));
    }

    double sum = 0.0, sum_sq = 0.0;
    std::size_t actual = 0;
    for (auto& f : futures) {
        const auto res = f.get();
        sum += res.sum;
        sum_sq += res.sum_sq;
        actual += res.paths;
    }

    const double n = static_cast<double>(actual);
    const double discount = std::exp(-params.rate * params.maturity);
    const double mean = sum / n;
    const double var = std::max(0.0, (sum_sq / n) - (mean * mean));
    return MCResult{discount * mean, discount * std::sqrt(var / n)};
}

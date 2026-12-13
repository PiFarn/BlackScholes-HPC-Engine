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

// Fonction exécutée indépendamment par chaque worker thread (aucune mémoire partagée en écriture)
ThreadAccumulator simulate_chunk(
    const OptionParams& params,
    std::size_t num_pairs,
    std::uint64_t seed
) {
    // Générateur Mersenne Twister 64-bit local au thread (évite tout faux partage de cache / false sharing)
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> norm_dist(0.0, 1.0);

    // Pré-calcul des constantes hors de la boucle critique
    const double drift = (params.rate - 0.5 * params.volatility * params.volatility) * params.maturity;
    const double vol_sqrt_t = params.volatility * std::sqrt(params.maturity);
    const double s0 = params.spot;

    ThreadAccumulator acc;
    acc.pairs_processed = num_pairs;

    for (std::size_t i = 0; i < num_pairs; ++i) {
        const double z = norm_dist(rng);

        // Trajectoire directe (+Z) et trajectoire antithétique (-Z)
        const double s_t_plus  = s0 * std::exp(drift + vol_sqrt_t * z);
        const double s_t_minus = s0 * std::exp(drift - vol_sqrt_t * z);

        // Moyenne de la paire antithétique (estimateur élémentaire à variance réduite)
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

    // Détection automatique du nombre de cœurs matériels si num_threads == 0
    if (num_threads == 0) {
        num_threads = std::max(1u, std::thread::hardware_concurrency());
    }

    // Chaque paire antithétique génère 2 trajectoires
    const std::size_t total_pairs = num_paths / 2;
    const unsigned int effective_threads = static_cast<unsigned int>(
        std::min<std::size_t>(num_threads, total_pairs)
    );

    const std::size_t pairs_per_thread = total_pairs / effective_threads;
    const std::size_t remainder_pairs  = total_pairs % effective_threads;

    std::vector<std::future<ThreadAccumulator>> futures;
    futures.reserve(effective_threads);

    // Lancement asynchrone des tâches sur les threads OS
    for (unsigned int t = 0; t < effective_threads; ++t) {
        const std::size_t chunk_pairs = pairs_per_thread + (t < remainder_pairs ? 1 : 0);
        // Décalage premier pour décorréler les séquences Mersenne Twister entre threads
        const std::uint64_t thread_seed = base_seed + static_cast<std::uint64_t>(t) * 1000003ULL;

        futures.emplace_back(
            std::async(std::launch::async, simulate_chunk, params, chunk_pairs, thread_seed)
        );
    }

    // Réduction (agrégation) des résultats de tous les threads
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
    // Prix central
    const double price = run_monte_carlo_parallel(params, num_paths, num_threads, base_seed).price;

    // Bump relatif de 0.5% sur le Spot pour stabiliser l'estimateur du Gamma
    const double ds = 0.005 * params.spot;
    OptionParams spot_up = params;
    spot_up.spot += ds;
    OptionParams spot_down = params;
    spot_down.spot -= ds;

    // IMPÉRATIF : réutilisation de la même base_seed (Common Random Numbers)
    const double p_up   = run_monte_carlo_parallel(spot_up, num_paths, num_threads, base_seed).price;
    const double p_down = run_monte_carlo_parallel(spot_down, num_paths, num_threads, base_seed).price;

    const double delta = (p_up - p_down) / (2.0 * ds);
    const double gamma = (p_up - 2.0 * price + p_down) / (ds * ds);

    // Bump de volatilité (0.1% = 0.001) avec la même base_seed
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

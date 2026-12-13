#pragma once

#include "option.hpp"
#include <cstddef>
#include <cstdint>

struct MCResult {
    double price;
    double std_error;
};

/**
 * Simule des trajectoires Monte-Carlo en parallèle (std::async / std::thread)
 * avec réduction de variance par variables antithétiques.
 * 
 * @param params      Paramètres de l'option
 * @param num_paths   Nombre total de trajectoires (paires antithétiques)
 * @param num_threads Nombre de threads CPU à mobiliser
 * @param base_seed   Graine initiale du générateur Mersenne Twister (std::mt19937_64)
 * @return            Structure contenant le prix actualisé et l'erreur standard
 */
[[nodiscard]] MCResult run_monte_carlo_parallel(
    const OptionParams& params,
    std::size_t num_paths,
    unsigned int num_threads = 4,
    std::uint64_t base_seed = 42
);

/**
 * Calcule le prix et les Grecques par Monte-Carlo en utilisant la méthode des
 * nombres aléatoires communs (Common Random Numbers - CRN) pour éliminer la variance de bump.
 */
[[nodiscard]] GreeksResult compute_greeks_mc(
    const OptionParams& params,
    std::size_t num_paths,
    unsigned int num_threads = 4,
    std::uint64_t base_seed = 42
);

#pragma once

#include "option.hpp"
#include <cstddef>
#include <span>
#include <vector>

/**
 * Résout l'EDP de Black-Scholes par schéma aux différences finies Crank-Nicolson.
 * 
 * @param params      Paramètres de l'option (S0, K, r, sigma, T, is_call)
 * @param space_steps Nombre de points de discrétisation sur l'axe du sous-jacent (S)
 * @param time_steps  Nombre de pas de temps jusqu'à maturité (T)
 * @return            Vecteur des prix de l'option sur toute la grille spatiale à t = 0
 */
[[nodiscard]] std::vector<double> solve_crank_nicolson(
    const OptionParams& params,
    std::size_t space_steps,
    std::size_t time_steps
);

/**
 * Algorithme de Thomas (TDMA) pour résoudre un système tridiagonal Ax = d en O(N).
 * Note : utilisation de std::span (C++20) pour éviter toute allocation mémoire dans la boucle temporelle.
 * 
 * @param lower Sous-diagonale (taille N - 1)
 * @param diag  Diagonale principale (taille N)
 * @param upper Sur-diagonale (taille N - 1)
 * @param rhs   Membre de droite d (taille N), écrasé avec la solution x en sortie
 */
void solve_tridiagonal_thomas(
    std::span<const double> lower,
    std::span<const double> diag,
    std::span<const double> upper,
    std::span<double> rhs
);

/**
 * Calcule le prix et les Grecques (Delta, Gamma, Vega) par EDP Crank-Nicolson.
 * Delta et Gamma sont extraits en O(1) depuis la grille spatiale ; Vega par différence centrée.
 */
[[nodiscard]] GreeksResult compute_greeks_pde(
    const OptionParams& params,
    std::size_t space_steps,
    std::size_t time_steps
);
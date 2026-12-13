#include "pde_solver.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

void solve_tridiagonal_thomas(
    std::span<const double> lower,
    std::span<const double> diag,
    std::span<const double> upper,
    std::span<double> rhs
) {
    const std::size_t n = diag.size();
    if (n == 0) return;

    // Note : pour une performance maximale sans allocation dans la boucle temporelle,
    // la version interne ci-dessous réutilise des tampons pré-alloués.
    std::vector<double> c_prime(n - 1, 0.0);

    c_prime[0] = upper[0] / diag[0];
    rhs[0] = rhs[0] / diag[0];

    for (std::size_t i = 1; i < n; ++i) {
        const double denom = diag[i] - lower[i - 1] * c_prime[i - 1];
        if (i < n - 1) {
            c_prime[i] = upper[i] / denom;
        }
        rhs[i] = (rhs[i] - lower[i - 1] * rhs[i - 1]) / denom;
    }

    // Substitution arrière (back-substitution)
    for (std::size_t i = n - 1; i-- > 0;) {
        rhs[i] -= c_prime[i] * rhs[i + 1];
    }
}

namespace {

// Version interne "zero-allocation" réutilisant un tampon pré-alloué à chaque pas de temps
inline void thomas_inplace_buffered(
    std::span<const double> lower,
    std::span<const double> diag,
    std::span<const double> upper,
    std::span<double> rhs,
    std::span<double> c_prime_buffer
) noexcept {
    const std::size_t n = diag.size();
    c_prime_buffer[0] = upper[0] / diag[0];
    rhs[0] = rhs[0] / diag[0];

    for (std::size_t i = 1; i < n; ++i) {
        const double denom = diag[i] - lower[i - 1] * c_prime_buffer[i - 1];
        if (i < n - 1) {
            c_prime_buffer[i] = upper[i] / denom;
        }
        rhs[i] = (rhs[i] - lower[i - 1] * rhs[i - 1]) / denom;
    }

    for (std::size_t i = n - 1; i-- > 0;) {
        rhs[i] -= c_prime_buffer[i] * rhs[i + 1];
    }
}

} // namespace

std::vector<double> solve_crank_nicolson(
    const OptionParams& params,
    std::size_t space_steps,
    std::size_t time_steps
) {
    if (space_steps < 3 || time_steps < 1) {
        throw std::invalid_argument("space_steps must be >= 3 and time_steps >= 1");
    }

    // Borne supérieure suffisamment éloignée du Strike pour annuler l'effet de bord
    const double s_max = 4.0 * std::max(params.spot, params.strike);
    const double ds = s_max / static_cast<double>(space_steps);
    const double dt = params.maturity / static_cast<double>(time_steps);

    const double r = params.rate;
    const double sigma_sq = params.volatility * params.volatility;

    // Grille complète de taille (space_steps + 1), indices 0 .. M
    const std::size_t M = space_steps;
    std::vector<double> V(M + 1, 0.0);

    // 1. Condition terminale à maturité (t = T)
    for (std::size_t i = 0; i <= M; ++i) {
        const double s_i = static_cast<double>(i) * ds;
        V[i] = params.payoff(s_i);
    }

    // Nombre de points intérieurs (i = 1 .. M - 1)
    const std::size_t N_int = M - 1;

    // 2. Pré-allocation unique des coefficients tridiagonaux (Crank-Nicolson : theta = 0.5)
    // Système implicite (LHS) : A * V^{n} = B * V^{n+1} + bc
    std::vector<double> a_lower(N_int - 1, 0.0); // Sous-diagonale LHS
    std::vector<double> a_diag(N_int, 0.0);      // Diagonale principale LHS
    std::vector<double> a_upper(N_int - 1, 0.0); // Sur-diagonale LHS

    std::vector<double> b_lower(N_int, 0.0);     // Coefficients partie explicite RHS
    std::vector<double> b_diag(N_int, 0.0);
    std::vector<double> b_upper(N_int, 0.0);

    for (std::size_t k = 0; k < N_int; ++k) {
        const double i = static_cast<double>(k + 1); // Indice spatial réel i in [1, M-1]
        const double alpha = 0.25 * dt * (sigma_sq * i * i - r * i);
        const double beta  = -0.5 * dt * (sigma_sq * i * i + r);
        const double gamma = 0.25 * dt * (sigma_sq * i * i + r * i);

        // Matrice implicite (I - 0.5 * dt * L)
        a_diag[k] = 1.0 - beta;
        if (k > 0)         a_lower[k - 1] = -alpha;
        if (k < N_int - 1) a_upper[k]     = -gamma;

        // Matrice explicite (I + 0.5 * dt * L)
        b_lower[k] = alpha;
        b_diag[k]  = 1.0 + beta;
        b_upper[k] = gamma;
    }

    // Tampons de travail réutilisés à chaque pas de temps (zéro allocation dans la boucle)
    std::vector<double> rhs(N_int, 0.0);
    std::vector<double> c_prime_buffer(N_int - 1, 0.0);

    // 3. Remontée dans le temps de t = T vers t = 0
    for (std::size_t step = 0; step < time_steps; ++step) {
        // Temps restant jusqu'à maturité au pas n (après ce pas de temps)
        const double tau_next = static_cast<double>(step + 1) * dt;
        const double discount = std::exp(-r * tau_next);

        // Conditions aux bords de Dirichlet à t_n
        const double v_0_next = params.is_call ? 0.0 : params.strike * discount;
        const double v_M_next = params.is_call ? (s_max - params.strike * discount) : 0.0;

        // Construction du membre de droite (partie explicite B * V^{n+1})
        for (std::size_t k = 0; k < N_int; ++k) {
            const std::size_t i = k + 1;
            rhs[k] = b_lower[k] * V[i - 1] + b_diag[k] * V[i] + b_upper[k] * V[i + 1];
        }

        // Ajout de la contribution des conditions aux bords au pas implicite t_n
        // Note : b_lower[0] = alpha_1, et le terme implicite transféré à droite vaut +alpha_1 * V_0^n
        rhs[0]         += b_lower[0] * v_0_next;
        rhs[N_int - 1] += b_upper[N_int - 1] * v_M_next;

        // Résolution linéaire tridiagonale en O(N)
        thomas_inplace_buffered(a_lower, a_diag, a_upper, rhs, c_prime_buffer);

        // Mise à jour de la grille V pour le pas de temps courant
        V[0] = v_0_next;
        for (std::size_t k = 0; k < N_int; ++k) {
            V[k + 1] = rhs[k];
        }
        V[M] = v_M_next;
    }

    return V;
}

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

    // Note: for maximum performance with zero allocation inside the time loop,
    // the internal version below reuses pre-allocated buffers.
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

    // Back-substitution
    for (std::size_t i = n - 1; i-- > 0;) {
        rhs[i] -= c_prime[i] * rhs[i + 1];
    }
}

namespace {

// Zero-allocation internal version reusing a pre-allocated buffer at each time step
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

// PSOR (Projected Successive Over-Relaxation) solver for linear complementarity problems (American Options)
void solve_tridiagonal_psor(
    std::span<const double> lower,
    std::span<const double> diag,
    std::span<const double> upper,
    std::span<const double> rhs,
    std::span<const double> payoff_int,
    std::span<double> x,
    double omega = 1.2,
    double tol = 1e-8,
    std::size_t max_iter = 10000
) {
    const std::size_t n = diag.size();

    for (std::size_t iter = 0; iter < max_iter; ++iter) {
        double max_diff = 0.0;

        for (std::size_t i = 0; i < n; ++i) {
            const double left_term  = (i > 0)     ? lower[i - 1] * x[i - 1] : 0.0;
            const double right_term = (i < n - 1) ? upper[i] * x[i + 1]     : 0.0;

            // Gauss-Seidel iteration + Successive Over-Relaxation (SOR)
            const double gs_val = (rhs[i] - left_term - right_term) / diag[i];
            const double sor_val = x[i] + omega * (gs_val - x[i]);

            // Obstacle projection (early exercise constraint: V >= Payoff)
            const double new_val = std::max(payoff_int[i], sor_val);

            const double diff = std::abs(new_val - x[i]);
            if (diff > max_diff) {
                max_diff = diff;
            }
            x[i] = new_val;
        }

        if (max_diff < tol) {
            break;
        }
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

    // Upper boundary placed far enough from the Strike to eliminate boundary distortion
    const double s_max = 4.0 * std::max(params.spot, params.strike);
    const double ds = s_max / static_cast<double>(space_steps);
    const double dt = params.maturity / static_cast<double>(time_steps);

    const double r = params.rate;
    const double sigma_sq = params.volatility * params.volatility;

    // Full spatial grid of size (space_steps + 1), indices 0 .. M
    const std::size_t M = space_steps;
    std::vector<double> V(M + 1, 0.0);

    // 1. Terminal condition at maturity (t = T)
    for (std::size_t i = 0; i <= M; ++i) {
        const double s_i = static_cast<double>(i) * ds;
        V[i] = params.payoff(s_i);
    }

    // Number of interior grid points (i = 1 .. M - 1)
    const std::size_t N_int = M - 1;

    // 2. One-time pre-allocation of tridiagonal coefficients
    // Helper lambda to populate matrices according to theta (1.0 = Implicit Euler, 0.5 = Crank-Nicolson)
    auto build_tridiagonal_system = [&](double theta,
                                        std::vector<double>& a_l, std::vector<double>& a_d, std::vector<double>& a_u,
                                        std::vector<double>& b_l, std::vector<double>& b_d, std::vector<double>& b_u) {
        for (std::size_t k = 0; k < N_int; ++k) {
            const double i = static_cast<double>(k + 1);
            const double alpha = 0.5 * dt * (sigma_sq * i * i - r * i);
            const double beta  = -dt * (sigma_sq * i * i + r);
            const double gamma = 0.5 * dt * (sigma_sq * i * i + r * i);

            // Implicit matrix: I - theta * dt * L
            a_d[k] = 1.0 - theta * beta;
            if (k > 0)         a_l[k - 1] = -theta * alpha;
            if (k < N_int - 1) a_u[k]     = -theta * gamma;

            // Explicit matrix: I + (1 - theta) * dt * L
            b_l[k] = (1.0 - theta) * alpha;
            b_d[k] = 1.0 + (1.0 - theta) * beta;
            b_u[k] = (1.0 - theta) * gamma;
        }
    };

    // Matrices for Implicit Euler (Rannacher smoothing, theta = 1.0)
    std::vector<double> imp_a_lower(N_int - 1, 0.0), imp_a_diag(N_int, 0.0), imp_a_upper(N_int - 1, 0.0);
    std::vector<double> imp_b_lower(N_int, 0.0), imp_b_diag(N_int, 0.0), imp_b_upper(N_int, 0.0);
    build_tridiagonal_system(1.0, imp_a_lower, imp_a_diag, imp_a_upper, imp_b_lower, imp_b_diag, imp_b_upper);

    // Matrices for Crank-Nicolson (theta = 0.5)
    std::vector<double> cn_a_lower(N_int - 1, 0.0), cn_a_diag(N_int, 0.0), cn_a_upper(N_int - 1, 0.0);
    std::vector<double> cn_b_lower(N_int, 0.0), cn_b_diag(N_int, 0.0), cn_b_upper(N_int, 0.0);
    build_tridiagonal_system(0.5, cn_a_lower, cn_a_diag, cn_a_upper, cn_b_lower, cn_b_diag, cn_b_upper);

    // Pre-compute payoff on interior nodes (obstacle for PSOR)
    std::vector<double> payoff_int(N_int, 0.0);
    for (std::size_t k = 0; k < N_int; ++k) {
        payoff_int[k] = V[k + 1];
    }

    std::vector<double> rhs(N_int, 0.0);
    std::vector<double> c_prime_buffer(N_int - 1, 0.0);
    std::vector<double> x_sol(N_int, 0.0);

    // Enable Rannacher smoothing on the first 4 time steps if grid resolution permits
    const std::size_t rannacher_steps = (time_steps >= 10) ? 4 : 0;

    // 3. Backward time-stepping from t = T to t = 0
    for (std::size_t step = 0; step < time_steps; ++step) {
        const bool use_implicit = (step < rannacher_steps);
        const auto& a_lower = use_implicit ? imp_a_lower : cn_a_lower;
        const auto& a_diag  = use_implicit ? imp_a_diag  : cn_a_diag;
        const auto& a_upper = use_implicit ? imp_a_upper : cn_a_upper;
        const auto& b_lower = use_implicit ? imp_b_lower : cn_b_lower;
        const auto& b_diag  = use_implicit ? imp_b_diag  : cn_b_diag;
        const auto& b_upper = use_implicit ? imp_b_upper : cn_b_upper;

        const double tau_next = static_cast<double>(step + 1) * dt;
        const double discount = std::exp(-r * tau_next);

        const double v_0_next = params.is_call
            ? 0.0
            : (params.is_american ? params.strike : params.strike * discount);
        const double v_M_next = params.is_call
            ? (s_max - params.strike * discount)
            : 0.0;

        for (std::size_t k = 0; k < N_int; ++k) {
            const std::size_t i = k + 1;
            rhs[k] = b_lower[k] * V[i - 1] + b_diag[k] * V[i] + b_upper[k] * V[i + 1];
        }

        // Note: for pure Implicit Euler (theta = 1), b_lower and b_upper are 0,
        // so the implicit boundary term is always alpha_1 * v_0_next (i.e. cn_b_lower[0] * 2 * theta)
        const double theta_cur = use_implicit ? 1.0 : 0.5;
        rhs[0]         += (2.0 * theta_cur * cn_b_lower[0]) * v_0_next;
        rhs[N_int - 1] += (2.0 * theta_cur * cn_b_upper[N_int - 1]) * v_M_next;

        if (!params.is_american) {
            thomas_inplace_buffered(a_lower, a_diag, a_upper, rhs, c_prime_buffer);
            V[0] = v_0_next;
            for (std::size_t k = 0; k < N_int; ++k) {
                V[k + 1] = rhs[k];
            }
            V[M] = v_M_next;
        } else {
            for (std::size_t k = 0; k < N_int; ++k) {
                x_sol[k] = V[k + 1];
            }
            solve_tridiagonal_psor(a_lower, a_diag, a_upper, rhs, payoff_int, x_sol);
            V[0] = v_0_next;
            for (std::size_t k = 0; k < N_int; ++k) {
                V[k + 1] = x_sol[k];
            }
            V[M] = v_M_next;
        }
    }

    return V;
}

GreeksResult compute_greeks_pde(
    const OptionParams& params,
    std::size_t space_steps,
    std::size_t time_steps
) {
    // S_max = 4 * max(S0, K). If S0 >= K, S0 lies exactly at index space_steps / 4.
    const double s_max = 4.0 * std::max(params.spot, params.strike);
    const double ds = s_max / static_cast<double>(space_steps);

    const std::vector<double> grid = solve_crank_nicolson(params, space_steps, time_steps);

    // Linear interpolation / exact index around S0
    const double exact_idx = params.spot / ds;
    const std::size_t idx = std::clamp<std::size_t>(
        static_cast<std::size_t>(std::llround(exact_idx)), 1, space_steps - 1
    );

    const double price = grid[idx];
    // Second-order central finite differences on the spatial grid (O(1) cost)
    const double delta = (grid[idx + 1] - grid[idx - 1]) / (2.0 * ds);
    const double gamma = (grid[idx + 1] - 2.0 * grid[idx] + grid[idx - 1]) / (ds * ds);

  // Vega via central finite difference on volatility (0.1% = 0.001 bump)
    const double d_sigma = 0.001;
    OptionParams up_vol = params;
    up_vol.volatility += d_sigma;
    OptionParams down_vol = params;
    down_vol.volatility = std::max(1e-5, params.volatility - d_sigma);
    const double price_up = solve_crank_nicolson(up_vol, space_steps, time_steps)[idx];
    const double price_down = solve_crank_nicolson(down_vol, space_steps, time_steps)[idx];
    const double vega = (price_up - price_down) / (up_vol.volatility - down_vol.volatility);
    return GreeksResult{price, delta, gamma, vega};
}

#pragma once

#include <algorithm>

struct OptionParams {
    double spot;
    double strike;
    double rate;
    double volatility;
    double maturity;
    bool is_call = true;

    // Calcul du payoff à maturité (inline pour la performance dans les boucles critiques)
    [[nodiscard]] inline double payoff(double spot_price) const noexcept {
        if (is_call) {
            return std::max(spot_price - strike, 0.0);
        }
        return std::max(strike - spot_price, 0.0);
    }
};

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <vector>

// Vos futurs headers C++ purs
#include "option.hpp"
#include "pde_solver.hpp"
#include "mc_engine.hpp"


namespace py = pybind11;

// Utilitaire : convertit un std::vector<double> en array NumPy 1D (sans fuite mémoire)
py::array_t<double> vector_to_numpy(std::vector<double>&& vec) {
    auto* vec_ptr = new std::vector<double>(std::move(vec));
    auto capsule = py::capsule(vec_ptr, [](void* p) {
        delete reinterpret_cast<std::vector<double>*>(p);
    });
    return py::array_t<double>(
        {vec_ptr->size()},          // Dimensions (1D)
        {sizeof(double)},           // Strides
        vec_ptr->data(),            // Pointeur brut vers les données
        capsule                     // Gestionnaire de durée de vie Python
    );
}

PYBIND11_MODULE(bs_hpc, m) {
    m.doc() = "Moteur haute performance Black-Scholes (EDP Crank-Nicolson & Monte-Carlo C++20)";

    // 1. Exposition d'une structure de paramètres d'option
    py::class_<OptionParams>(m, "OptionParams")
        .def(py::init<double, double, double, double, double, bool>(),
             py::arg("spot"), py::arg("strike"), py::arg("rate"),
             py::arg("volatility"), py::arg("maturity"), py::arg("is_call") = true)
        .def_readwrite("spot", &OptionParams::spot)
        .def_readwrite("strike", &OptionParams::strike)
        .def_readwrite("rate", &OptionParams::rate)
        .def_readwrite("volatility", &OptionParams::volatility)
        .def_readwrite("maturity", &OptionParams::maturity)
        .def_readwrite("is_call", &OptionParams::is_call);

    // 2. Exposition du solveur EDP (Crank-Nicolson)
    m.def("price_pde_crank_nicolson",
        [](const OptionParams& params, size_t space_steps, size_t time_steps) {
            std::vector<double> price_grid;
            {
                // Libération explicite du GIL Python pendant le calcul C++
                py::gil_scoped_release release;
                price_grid = solve_crank_nicolson(params, space_steps, time_steps);
            }
            // Retour direct sous forme de numpy.ndarray sans recopie des données
            return vector_to_numpy(std::move(price_grid));
        },
        py::arg("params"), py::arg("space_steps") = 500, py::arg("time_steps") = 500,
        "Resout l'EDP de Black-Scholes par Crank-Nicolson et renvoie la grille de prix."
    );

    // 3. Exposition du moteur Monte-Carlo multi-threadé
    m.def("price_monte_carlo",
        [](const OptionParams& params, size_t num_paths, unsigned int num_threads) {
            MCResult res;
            {
                // Indispensable pour que les threads C++ tournent en parallèle sans bloquer Python
                py::gil_scoped_release release;
                res = run_monte_carlo_parallel(params, num_paths, num_threads);
            }
            return py::make_tuple(res.price, res.std_error);
        },
        py::arg("params"), py::arg("num_paths") = 1000000, py::arg("num_threads") = 4,
        "Simule des trajectoires Monte-Carlo (variables antithetiques) et renvoie (prix, erreur_std)."
    );
}

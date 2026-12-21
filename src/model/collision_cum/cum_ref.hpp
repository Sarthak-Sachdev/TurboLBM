#pragma once

#include <array>

namespace turbolbm::model::cum {

using Pop = std::array<double, 27>;
using Cube = std::array<double, 27>;
using Vec3 = std::array<double, 3>;

int direction(int i, int j, int k);

Cube forward(const Pop& pop, const Vec3& u);
Pop backward(const Cube& kappa, const Vec3& u);

Pop collide_plain(const Pop& g, const Vec3& force, double w1, double w2);

Pop product_equilibrium(double rho, const Vec3& u);

template <class T>
std::array<T, 27> collide_shifted(const std::array<T, 27>& gs, T rho, const std::array<T, 3>& u, const T* force, T w1, T w2);

template <class T>
std::array<T, 27> prune(const std::array<T, 27>& f);
template <class T>
std::array<T, 27> collide_shifted_q19(std::array<T, 27> gs, T rho, const std::array<T, 3>& u, const T* force, T w1, T w2);

std::array<double, 6> second_order(const Pop& gs, const Vec3& u);

}

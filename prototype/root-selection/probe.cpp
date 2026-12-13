// Throwaway probe for the selection of Prony roots when the Lanczos rank
// exceeds the maximum number of terms (see docs/adr/0003). Build from the
// repository root:
//   c++ -std=c++14 -O2 -DNDEBUG -Icpp/include -I"$(brew --prefix eigen@3)/include/eigen3" \
//       -I"$(brew --prefix)/include" prototype/root-selection/probe.cpp \
//       -L"$(brew --prefix)/lib" -lfftw3 -o probe
#include <algorithm>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>
#include <Eigen/Dense>
#include <mxpfit/fast_esprit.hpp>

using Index = Eigen::Index;
using C     = std::complex<double>;
using VecC  = Eigen::VectorXcd;
using VecR  = Eigen::VectorXd;

static VecC all_roots(const mxpfit::FastESPRIT<double>& fe, double eps)
{
    const auto& lz = fe.lanczos();
    const Index k  = lz.rank();
    const Index nc = lz.matrixQ().rows();
    Eigen::MatrixXd Q0 = lz.matrixQ().block(0, 0, nc - 1, k);
    Eigen::MatrixXd Q1 = lz.matrixQ().block(1, 0, nc - 1, k);
    Eigen::VectorXd nu = lz.matrixQ().block(nc - 1, 0, 1, k).adjoint();
    Eigen::MatrixXd G  = Q0.adjoint() * Q1;
    Eigen::VectorXd phi = G.adjoint() * nu;
    G += (1.0 / (1.0 - nu.squaredNorm())) * nu * phi.adjoint();
    VecC z = G.eigenvalues();
    return mxpfit::detail::prony_roots_on_unit_disk<double>::compute(
        z, std::sqrt(eps));
}

// Roots from the M dominant right singular vectors of H ~ P B Q^H
static VecC subspace_roots(const mxpfit::FastESPRIT<double>& fe, Index M, double eps)
{
    const auto& lz = fe.lanczos();
    const Index k  = lz.rank();
    const Index nc = lz.matrixQ().rows();
    Eigen::MatrixXd B = Eigen::MatrixXd::Zero(k, k);
    for (Index i = 0; i < k; ++i) B(i, i) = lz.diagonalAlpha()(i);
    for (Index i = 0; i + 1 < k; ++i) B(i, i + 1) = lz.superdiagonalBeta()(i);
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(B, Eigen::ComputeFullV);
    const Index m = std::min(M, k);
    Eigen::MatrixXd W = lz.matrixQ().leftCols(k) * svd.matrixV().leftCols(m);
    Eigen::MatrixXd W0 = W.topRows(nc - 1), W1 = W.bottomRows(nc - 1);
    Eigen::VectorXd nu = W.row(nc - 1).adjoint();
    Eigen::MatrixXd G  = W0.adjoint() * W1;
    Eigen::VectorXd phi = G.adjoint() * nu;
    G += (1.0 / (1.0 - nu.squaredNorm())) * nu * phi.adjoint();
    VecC z = G.eigenvalues();
    return mxpfit::detail::prony_roots_on_unit_disk<double>::compute(z, std::sqrt(eps));
}

static VecC lsq(const VecC& z, const VecR& h)
{
    Eigen::MatrixXcd V(h.size(), z.size());
    for (Index j = 0; j < z.size(); ++j)
    {
        C p = 1.0;
        for (Index i = 0; i < h.size(); ++i) { V(i, j) = p; p *= z(j); }
    }
    return V.colPivHouseholderQr().solve(h.cast<C>());
}

static double fit_err(const VecC& z, const VecR& h, double* imag_part = nullptr)
{
    VecC w = lsq(z, h);
    double e = 0, im = 0;
    std::vector<C> p(z.size(), C(1.0));
    for (Index i = 0; i < h.size(); ++i)
    {
        C s = 0;
        for (Index j = 0; j < z.size(); ++j) { s += w(j) * p[j]; p[j] *= z(j); }
        e  = std::max(e, std::abs(s.real() - h(i)));
        im = std::max(im, std::abs(s.imag()));
    }
    if (imag_part) *imag_part = im;
    return e;
}

static VecC pick(const VecC& z, const std::vector<Index>& idx, Index m)
{
    VecC r(std::min<Index>(m, z.size()));
    for (Index i = 0; i < r.size(); ++i) r(i) = z(idx[i]);
    return r;
}

static void report(const char* name, const VecR& h, Index L, Index M,
                   double eps, unsigned seed, bool verbose)
{
    const Index N = h.size();
    mxpfit::FastESPRIT<double> fe(N, L, M);
    std::srand(seed);
    auto res = fe.compute(h, 0.0, 1.0, eps);
    VecC z   = all_roots(fe, eps);
    VecC w   = lsq(z, h);
    const Index n = z.size();
    std::vector<Index> first(n), bymod(n), byw(n), byw2(n);
    std::iota(first.begin(), first.end(), 0);
    bymod = first; byw = first; byw2 = first;
    std::stable_sort(bymod.begin(), bymod.end(), [&](Index a, Index b) {
        return std::abs(z(a)) > std::abs(z(b)); });
    std::stable_sort(byw.begin(), byw.end(), [&](Index a, Index b) {
        return std::abs(w(a)) > std::abs(w(b)); });
    // weight times the 2-norm of the Vandermonde column
    auto energy = [&](Index a) {
        double r2 = std::norm(z(a));
        double s  = std::abs(r2 - 1.0) < 1e-14 ? double(N)
                                               : (1 - std::pow(r2, N)) / (1 - r2);
        return std::abs(w(a)) * std::sqrt(s); };
    std::stable_sort(byw2.begin(), byw2.end(), [&](Index a, Index b) {
        return energy(a) > energy(b); });

    std::printf("== %s N=%lld L=%lld M=%lld eps=%.0e seed=%u: rank=%lld, in disk=%lld, returned=%lld\n",
                name, (long long)N, (long long)L, (long long)M, eps, seed,
                (long long)fe.lanczos().rank(), (long long)n, (long long)res.size());
    if (verbose)
        for (Index i = 0; i < n; ++i)
            std::printf("   [%2lld] |z|=%.6f arg/pi=%+.6f |w|=%.3e energy=%.3e\n",
                        (long long)i, std::abs(z(i)), std::arg(z(i)) / EIGEN_PI,
                        std::abs(w(i)), energy(i));
    auto show = [&](const char* rule, const std::vector<Index>& idx) {
        double im;
        double e = fit_err(pick(z, idx, M), h, &im);
        std::printf("   %-22s keeps {", rule);
        for (Index i = 0; i < std::min<Index>(M, n); ++i) std::printf(" %lld", (long long)idx[i]);
        std::printf(" }  max|fit-h|=%.3e  max|Im fit|=%.1e\n", e, im);
    };
    show("first M (oracle)", first);
    show("largest modulus", bymod);
    show("largest |w|", byw);
    show("largest |w|*||v(z)||", byw2);
    double im;
    {
        VecC zs = subspace_roots(fe, M, eps);
        double e = fit_err(zs, h, &im);
        std::printf("   %-22s %lld roots  max|fit-h|=%.3e  max|Im fit|=%.1e\n",
                    "top-M singular subspace", (long long)zs.size(), e, im);
        if (verbose) for (Index i = 0; i < zs.size(); ++i)
            std::printf("      |z|=%.6f arg/pi=%+.6f\n", std::abs(zs(i)), std::arg(zs(i)) / EIGEN_PI);
    }
    std::printf("   %-22s max|fit-h|=%.3e\n", "all roots (no cut)", fit_err(z, h, &im));
}

int main()
{
    const double pi = EIGEN_PI;
    // Example 2
    for (Index N : {256, 1024, 4096})
    {
        std::mt19937 gen(2000u + static_cast<unsigned>(N));
        std::uniform_real_distribution<double> u(-3, 3);
        VecR h(N);
        for (Index i = 0; i < N; ++i)
            h(i) = 34 + 600 * std::cos(pi * i / 4) + 2 * std::cos(pi * i / 2) + u(gen);
        for (unsigned seed : {20181001u, 1u, 7u})
            report("example2", h, N / 2, 5, 1e-5, seed, seed == 20181001u && N == 256);
    }
    // Example 1 (sinc) with M below what the accuracy needs
    for (Index N : {256, 1024})
    {
        VecR h(N);
        for (Index i = 0; i < N; ++i)
        {
            double t = i / 16.0;
            h(i) = i == 0 ? 1.0 : std::sin(t) / t;
        }
        for (Index M : {6, 10})
            for (unsigned seed : {20181001u, 7u})
                report("sinc", h, N / 2, M, 1e-12, seed, M == 6 && N == 256 && seed == 7u ? false : (M == 6 && N == 256));
    }
    // Gaussian with M too small
    {
        Index N = 512;
        VecR h(N);
        for (Index i = 0; i < N; ++i) { double t = i * 8.0 / N; h(i) = std::exp(-t * t); }
        for (Index M : {4, 8})
            report("gaussian", h, N / 2, M, 1e-14, 20181001u, false);
    }
    // Damped noisy sum: 3 decaying modes plus noise, M = 3
    {
        Index N = 512;
        std::mt19937 gen(42);
        std::uniform_real_distribution<double> u(-1e-3, 1e-3);
        VecR h(N);
        for (Index i = 0; i < N; ++i)
            h(i) = 5 * std::exp(-0.05 * i) + 2 * std::exp(-0.01 * i) * std::cos(0.7 * i)
                   + 0.5 * std::exp(-0.2 * i) + u(gen);
        for (unsigned seed : {20181001u, 7u})
            report("damped+noise", h, N / 2, 4, 1e-8, seed, seed == 7u);
    }
    return 0;
}

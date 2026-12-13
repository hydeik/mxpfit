// PROTOTYPE (issue #14): oracle probe for the least-squares solves of the
// weights. Throwaway; never merged.
//
// The kernel fixtures never leave the first pass of the conjugate gradient
// iteration, so neither the iteration nor the fallback to the dense SVD solve
// is exercised by them. This program builds harder Vandermonde systems, runs
// the oracle on them and writes inputs and outputs as JSON to stdout:
//
// - `cgls`:    Eigen's LeastSquaresConjugateGradient with the Vandermonde
//              preconditioner (state of the solver recorded);
// - `library`: `detail::solve_overdetermined_vandermonde` (CGLS, then the
//              dense fallback when CGLS reports no convergence);
// - `svd`:     `jacobiSvd(ComputeThinU | ComputeThinV).solve()` alone, as in
//              the plain ESPRIT, with the singular values and the rank Eigen
//              truncates at.
#include <cmath>
#include <complex>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <Eigen/SVD>

#include <mxpfit/prony_like_method_common.hpp>
#include <mxpfit/vandermonde_least_squares.hpp>
#include <mxpfit/vandermonde_matrix.hpp>

using Index = Eigen::Index;

template <typename R>
struct Tag;
template <>
struct Tag<float>
{
    static const char* name() { return "c32"; }
    static int digits() { return 9; }
};
template <>
struct Tag<double>
{
    static const char* name() { return "c64"; }
    static int digits() { return 17; }
};

template <typename R>
void put_real(R x)
{
    if (std::isfinite(x))
        std::printf("%.*g", Tag<R>::digits(), double(x));
    else
        std::printf("null");
}

template <typename R>
void put_cvec(const char* key,
              const Eigen::Matrix<std::complex<R>, Eigen::Dynamic, 1>& v)
{
    std::printf("\"%s\":[", key);
    for (Index i = 0; i < v.size(); ++i)
    {
        std::printf(i ? ",[" : "[");
        put_real(v(i).real());
        std::printf(",");
        put_real(v(i).imag());
        std::printf("]");
    }
    std::printf("]");
}

static bool first_case = true;

template <typename R>
void run_case(const std::string& name,
              const Eigen::Matrix<std::complex<R>, Eigen::Dynamic, 1>& roots,
              const Eigen::Matrix<std::complex<R>, Eigen::Dynamic, 1>& rhs,
              R eps, Index max_iter)
{
    using C    = std::complex<R>;
    using CVec = Eigen::Matrix<C, Eigen::Dynamic, 1>;
    using CMat = Eigen::Matrix<C, Eigen::Dynamic, Eigen::Dynamic>;
    using GEMV = mxpfit::MatrixFreeGEMV<mxpfit::VandermondeMatrix<C>>;

    mxpfit::VandermondeMatrix<C> matV(rhs.size(), roots);
    GEMV opV(matV);
    mxpfit::VandermondeLeastSquaresSolver<C> solver(opV);
    solver.setTolerance(eps);
    solver.setMaxIterations(max_iter);
    const CVec w_cgls    = solver.solve(rhs);
    const bool converged = (solver.info() != Eigen::NoConvergence);

    CVec w_lib(roots.size());
    mxpfit::detail::solve_overdetermined_vandermonde(roots, rhs, w_lib, eps,
                                                     max_iter);

    const CMat dense = matV.toDenseMatrix();
    Eigen::JacobiSVD<CMat> svd(dense, Eigen::ComputeThinU | Eigen::ComputeThinV);
    const CVec w_svd = svd.solve(rhs);

    auto resid = [&](const CVec& w) { return (dense * w - rhs).norm() / rhs.norm(); };

    std::printf(first_case ? "\n{" : ",\n{");
    first_case = false;
    std::printf("\"name\":\"%s\",\"scalar\":\"%s\",\"eps\":", name.c_str(),
                Tag<R>::name());
    put_real(eps);
    std::printf(",\"max_iterations\":%ld,", long(max_iter));
    put_cvec<R>("roots", roots);
    std::printf(",");
    put_cvec<R>("rhs", rhs);
    std::printf(",\"cgls\":{");
    put_cvec<R>("weights", w_cgls);
    std::printf(",\"converged\":%s,\"iterations\":%ld,\"error\":",
                converged ? "true" : "false", long(solver.iterations()));
    put_real(solver.error());
    std::printf(",\"residual\":");
    put_real(resid(w_cgls));
    std::printf("},\"library\":{");
    put_cvec<R>("weights", w_lib);
    std::printf(",\"residual\":");
    put_real(resid(w_lib));
    std::printf("},\"svd\":{");
    put_cvec<R>("weights", w_svd);
    std::printf(",\"rank\":%ld,\"singular_values\":[", long(svd.rank()));
    for (Index i = 0; i < svd.singularValues().size(); ++i)
    {
        std::printf(i ? "," : "");
        put_real(svd.singularValues()(i));
    }
    std::printf("],\"residual\":");
    put_real(resid(w_svd));
    std::printf("}}");
}

template <typename R>
void all_cases()
{
    using C    = std::complex<R>;
    using CVec = Eigen::Matrix<C, Eigen::Dynamic, 1>;
    const R eps_fit  = (sizeof(R) == 4) ? R(1.0e-4) : R(1.0e-12);
    const R mach_eps = std::numeric_limits<R>::epsilon();
    const R pi       = R(3.14159265358979323846);
    const Index m    = 200;

    std::mt19937 gen(1414u);
    std::uniform_real_distribution<R> uni(R(-1), R(1));

    auto rhs_of = [&](const CVec& roots, R noise) {
        CVec w(roots.size());
        for (Index j = 0; j < w.size(); ++j) w(j) = C(R(1) + uni(gen), uni(gen));
        CVec b = mxpfit::VandermondeMatrix<C>(m, roots).toDenseMatrix() * w;
        for (Index i = 0; i < m; ++i) b(i) += noise * C(uni(gen), uni(gen));
        return b;
    };
    auto disk = [&](Index n) {
        CVec z(n);
        for (Index j = 0; j < n; ++j)
        {
            const R r  = R(0.2) + R(0.75) * std::abs(uni(gen));
            const R th = pi * uni(gen);
            z(j)       = std::polar(r, th);
        }
        return z;
    };

    // Real roots in (0, 1): decaying exponentials, as in a fit of a smooth
    // decaying function.
    {
        const Index n = 10;
        CVec z(n);
        for (Index j = 0; j < n; ++j)
            z(j) = std::exp(-R(0.1) * std::pow(R(2), R(j)) / R(16));
        run_case<R>("decaying", z, rhs_of(z, R(0)), eps_fit, 100);
        // Tolerance at the level of the machine epsilon: the first pass is
        // not enough and the iteration proper runs.
        run_case<R>("decaying_tight", z, rhs_of(z, R(0)), R(4) * mach_eps, 100);
    }
    // Random roots in the unit disk, noisy right-hand side.
    {
        const CVec z = disk(20);
        const CVec b = rhs_of(z, R(1.0e-3));
        run_case<R>("disk", z, b, eps_fit, 100);
        run_case<R>("disk_tight", z, b, R(4) * mach_eps, 100);
        // The iteration limit is hit: reported as no convergence.
        run_case<R>("disk_tight_maxit1", z, b, R(4) * mach_eps, 1);

        CVec zd = z;
        zd(1)   = zd(0);
        run_case<R>("duplicate", zd, rhs_of(zd, R(1.0e-3)), eps_fit, 100);

        CVec zn = z;
        zn(1)   = zn(0) * (R(1) + R(100) * mach_eps);
        run_case<R>("near_duplicate", zn, rhs_of(zn, R(1.0e-3)), eps_fit, 100);

        CVec zs = z;
        zs(1)   = zs(0) * (R(1) + std::sqrt(mach_eps));
        run_case<R>("close_pair", zs, rhs_of(zs, R(1.0e-3)), eps_fit, 100);
    }
    // Roots on the unit circle: undamped oscillations. The Cholesky
    // factorization of the Gramian takes its branch for a tiny denominator.
    {
        const Index n = 8;
        CVec z(n);
        for (Index j = 0; j < n; ++j) z(j) = std::polar(R(1), pi * uni(gen));
        run_case<R>("unit_circle", z, rhs_of(z, R(1.0e-3)), eps_fit, 100);
    }
    // Roots clustered next to 1: a numerically rank-deficient Vandermonde
    // matrix, where the truncation of the SVD solve decides the weights.
    {
        const Index n = 12;
        CVec z(n);
        for (Index j = 0; j < n; ++j) z(j) = std::exp(-R(j + 1) * R(1.0e-3));
        run_case<R>("clustered", z, rhs_of(z, R(0)), eps_fit, 100);
        run_case<R>("clustered_noisy", z, rhs_of(z, R(1.0e-3)), eps_fit, 100);
    }
    // Roots slightly outside the unit circle.
    {
        CVec z = disk(6);
        for (Index j = 0; j < z.size(); ++j) z(j) *= R(1.01) / std::abs(z(j));
        run_case<R>("outside", z, rhs_of(z, R(1.0e-3)), eps_fit, 100);
    }
}

int main()
{
    std::printf("{\"cases\":[");
    all_cases<float>();
    all_cases<double>();
    std::printf("\n]}\n");
    return 0;
}

///
/// \file generate_fixtures.cpp
///
/// Generator of the oracle fixtures for the Rust port of mxpfit.
///
/// Each fixture is one JSON file holding the inputs of one case together with
/// the outputs this C++ implementation (the oracle) produced for them. The
/// layout of the files is described in `tests/fixtures/README.md`.
///
/// Usage: oracle_generate_fixtures <output-directory> [<commit>]
///
/// Fixtures are generated once and then frozen. Regenerating them is a
/// deliberate act: the FFTW plans are created with `FFTW_MEASURE`, so the
/// results that go through the Hankel matrix-vector product are reproduced
/// only to rounding level between two runs.
///
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include <sys/stat.h>

#include <fftw3.h>

#include <Eigen/Core>
#include <Eigen/QR>
#include <Eigen/SVD>

#include <mxpfit/balanced_truncation.hpp>
#include <mxpfit/esprit.hpp>
#include <mxpfit/exponential_sum.hpp>
#include <mxpfit/fast_esprit.hpp>
#include <mxpfit/hankel_matrix.hpp>
#include <mxpfit/jacobi_svd.hpp>
#include <mxpfit/matrix_free_gemv.hpp>
#include <mxpfit/partial_lanczos_bidiagonalization.hpp>
#include <mxpfit/prony_like_method_common.hpp>
#include <mxpfit/quasi_cauchy_rrd.hpp>
#include <mxpfit/self_adjoint_coneigensolver.hpp>
#include <mxpfit/vandermonde_least_squares.hpp>
#include <mxpfit/vandermonde_matrix.hpp>

#include "json_writer.hpp"

#ifndef MXPFIT_ORACLE_SYSTEM
#define MXPFIT_ORACLE_SYSTEM "unknown"
#endif
#ifndef MXPFIT_ORACLE_BUILD
#define MXPFIT_ORACLE_BUILD "unknown"
#endif

namespace
{

using Index = Eigen::Index;
using oracle::JsonWriter;

template <typename T>
using RealOf = typename Eigen::NumTraits<T>::Real;
template <typename T>
using Vec = Eigen::Matrix<T, Eigen::Dynamic, 1>;
template <typename T>
using Mat = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;

//==============================================================================
// Parameters of the cases
//==============================================================================

//
// Accuracy parameters of the end-to-end cases. The double precision values are
// those of the example programs; the single precision values are chosen with
// a comparable margin above the machine epsilon.
//
template <typename R>
struct Params;

template <>
struct Params<double>
{
    static constexpr double sinc_eps     = 1.0e-12; // Example 1
    static constexpr double noisy_eps    = 1.0e-5;  // Example 2
    static constexpr double bt_delta     = 1.0e-12; // Example 3
    static constexpr double gaussian_eps = 1.0e-14; // Gaussian
    static constexpr double complex_eps  = 1.0e-10; // complex samples
    // Kernel-level cases with random inputs: the quasi-Cauchy RRD stops at
    // pivots below `epsilon * rrd_delta^2` (the value of the C++ tests).
    static constexpr double rrd_delta = 1.0e-10;
};

template <>
struct Params<float>
{
    static constexpr float sinc_eps     = 1.0e-4f;
    static constexpr float noisy_eps    = 1.0e-5f;
    static constexpr float bt_delta     = 1.0e-4f;
    static constexpr float gaussian_eps = 1.0e-5f;
    // The rounding of the samples alone gives the Hankel matrix of the
    // complex samples singular values of about 1.3e-5.
    static constexpr float complex_eps  = 1.0e-4f;
    // With the double precision value the pivots, and with them the
    // con-eigenvalues, reach 1e-27; the squared column norms formed by the
    // one-sided Jacobi SVD then underflow in single precision and the
    // con-eigenvalues collapse to zero.
    static constexpr float rrd_delta = 1.0e-4f;
};

constexpr double Params<double>::sinc_eps;
constexpr double Params<double>::noisy_eps;
constexpr double Params<double>::bt_delta;
constexpr double Params<double>::gaussian_eps;
constexpr double Params<double>::complex_eps;
constexpr double Params<double>::rrd_delta;
constexpr float Params<float>::sinc_eps;
constexpr float Params<float>::noisy_eps;
constexpr float Params<float>::bt_delta;
constexpr float Params<float>::gaussian_eps;
constexpr float Params<float>::complex_eps;
constexpr float Params<float>::rrd_delta;

//
// Seed of the C library generator behind Eigen's `setRandom()`, which the
// oracle uses for the starting vector of the Lanczos bidiagonalization. It is
// reset before every such computation; the vector actually used is stored in
// the fixture, so nothing depends on the platform `rand()`.
//
constexpr unsigned lanczos_seed = 20181001u;

//==============================================================================
// Scalar helpers
//==============================================================================

inline const char* scalar_tag(float)
{
    return "f32";
}
inline const char* scalar_tag(double)
{
    return "f64";
}
inline const char* scalar_tag(std::complex<float>)
{
    return "c32";
}
inline const char* scalar_tag(std::complex<double>)
{
    return "c64";
}

template <typename R>
R uniform(std::mt19937& gen, R lo, R hi)
{
    return std::uniform_real_distribution<R>(lo, hi)(gen);
}

// Uniform on [-1, 1] (real), or on [-1, 1] + i[-1, 1] (complex): the
// distribution of Eigen's `setRandom()`.
template <typename R>
void draw(std::mt19937& gen, R& v)
{
    v = uniform<R>(gen, R(-1), R(1));
}

template <typename R>
void draw(std::mt19937& gen, std::complex<R>& v)
{
    const R re = uniform<R>(gen, R(-1), R(1));
    const R im = uniform<R>(gen, R(-1), R(1));
    v          = std::complex<R>(re, im);
}

template <typename Derived>
void set_random(std::mt19937& gen, Eigen::DenseBase<Derived>& m)
{
    for (Index j = 0; j < m.cols(); ++j)
    {
        for (Index i = 0; i < m.rows(); ++i)
        {
            draw(gen, m.derived().coeffRef(i, j));
        }
    }
}

template <typename R>
R real_part(const R& v)
{
    return v;
}

template <typename R>
R real_part(const std::complex<R>& v)
{
    return v.real();
}

// Converts a complex value to the scalar type of the sampled data.
template <typename R>
void assign_from_complex(R& dst, const std::complex<R>& v)
{
    dst = v.real();
}

template <typename R>
void assign_from_complex(std::complex<R>& dst, const std::complex<R>& v)
{
    dst = v;
}

//==============================================================================
// Test functions
//==============================================================================

//
// f(x) = sinc(x) = sin(x) / x, as in cpp/examples/fast_esprit.cpp
//
template <typename R>
R sinc(R x)
{
    static const R eps            = std::numeric_limits<R>::epsilon();
    static const R sqrt_eps       = std::sqrt(eps);
    static const R forth_root_eps = std::sqrt(sqrt_eps);

    const R abs_x = std::abs(x);
    if (abs_x >= forth_root_eps)
    {
        return std::sin(x) / x;
    }
    else
    {
        R result = R(1);
        if (abs_x >= eps)
        {
            R x2 = x * x;
            result -= x2 / R(6);
            if (abs_x >= sqrt_eps)
            {
                result += x2 * x2 / R(120);
            }
        }
        return result;
    }
}

// Sample of the test function of Example 1 for a real scalar type.
template <typename R>
void sample_sinc(R x, R& out)
{
    out = sinc(x);
}

// For a complex scalar type the modulated function sinc(x) exp(ix) is used, so
// that the data is genuinely complex.
template <typename R>
void sample_sinc(R x, std::complex<R>& out)
{
    out = sinc(x) * std::polar(R(1), x);
}

// Factor relating the Prony roots of the test function for the scalar type T
// to those of sinc(x): 1 for a real type, exp(ih) for a complex type.
template <typename R>
std::complex<R> sinc_root_factor(R, R)
{
    return std::complex<R>(R(1));
}

template <typename R>
std::complex<R> sinc_root_factor(std::complex<R>, R h)
{
    return std::polar(R(1), h);
}

template <typename T>
Vec<T> sinc_samples(Index N, RealOf<T> h)
{
    Vec<T> f(N);
    for (Index i = 0; i < N; ++i)
    {
        sample_sinc(RealOf<T>(i) * h, f(i));
    }
    return f;
}

//
// Random exponential sum with the distribution of
// `ExponentialSum::setRandom()`, drawn from a seeded generator.
//
template <typename R>
void random_exponential_sum(std::mt19937& gen, mxpfit::ExponentialSum<R>& f)
{
    for (Index i = 0; i < f.size(); ++i)
    {
        f.exponent(i) = uniform<R>(gen, R(0), R(1));
        f.weight(i)   = uniform<R>(gen, R(0), R(1));
    }
}

template <typename R>
void random_exponential_sum(std::mt19937& gen,
                            mxpfit::ExponentialSum<std::complex<R>>& f)
{
    static const R pi = R(EIGEN_PI);
    for (Index i = 0; i < f.size(); ++i)
    {
        const R radius = uniform<R>(gen, R(0), R(1));
        const R angle  = pi * (uniform<R>(gen, R(0), R(1)) - R(0.5));
        const R w_re   = R(2) * uniform<R>(gen, R(0), R(1)) - R(1);
        const R w_im   = R(2) * uniform<R>(gen, R(0), R(1)) - R(1);
        f.exponent(i)  = -std::log(std::polar(radius, angle));
        f.weight(i)    = std::complex<R>(w_re, w_im);
    }
}

//==============================================================================
// Fixture files
//==============================================================================

struct Context
{
    std::string out_dir;
    std::string commit;
    // Names of the fixtures written so far, relative to `out_dir`.
    std::vector<std::string> files;
};

void make_directory(const std::string& path)
{
    if (::mkdir(path.c_str(), 0755) != 0 && errno != EEXIST)
    {
        std::cerr << "oracle: cannot create directory " << path << ": "
                  << std::strerror(errno) << '\n';
        std::exit(EXIT_FAILURE);
    }
}

std::string eigen_version()
{
    return std::to_string(EIGEN_WORLD_VERSION) + "." +
           std::to_string(EIGEN_MAJOR_VERSION) + "." +
           std::to_string(EIGEN_MINOR_VERSION);
}

//
// One fixture file. The constructor writes the header; the caller then writes
// the `input`, `output` and (optionally) `diagnostics` objects.
//
class Fixture
{
public:
    Fixture(Context& ctx, const std::string& layer, const std::string& name,
            const char* tag)
        : m_name(layer + "/" + name + "_" + tag + ".json"),
          m_path(ctx.out_dir + "/" + m_name),
          m_os(m_path),
          m_writer(m_os)
    {
        if (!m_os)
        {
            std::cerr << "oracle: cannot open " << m_path << '\n';
            std::exit(EXIT_FAILURE);
        }
        ctx.files.push_back(m_name);

        m_writer.begin_object();
        m_writer.field("schema_version", 1);
        m_writer.field("layer", layer);
        m_writer.field("case", name);
        m_writer.field("scalar", tag);
        m_writer.begin_object("metadata");
        m_writer.field("generator", "oracle/generate_fixtures.cpp");
        m_writer.field("commit", ctx.commit);
        m_writer.field("compiler", __VERSION__);
        m_writer.field("system", MXPFIT_ORACLE_SYSTEM);
        m_writer.field("build", MXPFIT_ORACLE_BUILD);
        m_writer.field("eigen", eigen_version());
        m_writer.field("fftw", fftw_version);
        m_writer.end_object();
    }

    ~Fixture()
    {
        m_writer.end_object();
        m_os.close();
        if (!m_os)
        {
            std::cerr << "oracle: failed to write " << m_path << '\n';
            std::exit(EXIT_FAILURE);
        }
        std::cout << "  " << m_path << '\n';
    }

    JsonWriter& writer()
    {
        return m_writer;
    }

private:
    std::string m_name;
    std::string m_path;
    std::ofstream m_os;
    JsonWriter m_writer;
};

//
// Writes `MANIFEST`, the sorted list of the fixtures of this run, one name per
// line relative to the output directory. The tests of the Rust port check the
// directory against it, so that no fixture goes missing unnoticed.
//
void write_manifest(const Context& ctx)
{
    std::vector<std::string> names(ctx.files);
    std::sort(names.begin(), names.end());

    const std::string path = ctx.out_dir + "/MANIFEST";
    std::ofstream os(path);
    for (const auto& name : names)
    {
        os << name << '\n';
    }
    os.close();
    if (!os)
    {
        std::cerr << "oracle: failed to write " << path << '\n';
        std::exit(EXIT_FAILURE);
    }
}

inline long long as_int(Index i)
{
    return static_cast<long long>(i);
}

//
// Guards against freezing a fixture the oracle itself got wrong: `value` is a
// residual or an orthogonality defect of the computed result and must not
// exceed `factor` times the machine epsilon.
//
template <typename R>
void require_small(const std::string& what, R value, R factor)
{
    const R bound = factor * std::numeric_limits<R>::epsilon();
    if (!(value <= bound))
    {
        std::cerr << "oracle: sanity check failed for " << what << ": "
                  << value << " exceeds " << bound << '\n';
        std::exit(EXIT_FAILURE);
    }
}

//==============================================================================
// Kernel-level cases
//==============================================================================

//------------------------------------------------------------------------------
// Quasi-Cauchy RRD of the self-adjoint matrix
//
//   C(i, j) = a(i) * conj(a(j)) / (x(i) + conj(x(j)))
//------------------------------------------------------------------------------
template <typename T>
struct RRDResult
{
    Mat<T> X;
    Vec<RealOf<T>> D;
};

template <typename T>
RRDResult<T> emit_quasi_cauchy_rrd(Context& ctx, const std::string& variant,
                                   const Vec<T>& a, const Vec<T>& x,
                                   RealOf<T> threshold)
{
    using RRD = mxpfit::SelfAdjointQuasiCauchyRRD<T>;

    RRD rrd;
    rrd.setThreshold(threshold);
    rrd.compute(a, x);

    const Mat<T> C     = RRD::makeDenseExpr(a, x);
    const Mat<T> C_rec = rrd.matrixPL() *
                         rrd.vectorD().cwiseAbs2().asDiagonal() *
                         rrd.matrixPL().adjoint();
    const RealOf<T> resid = (C - C_rec).norm() / C.norm();
    require_small<RealOf<T>>("quasi_cauchy_rrd_" + variant, resid, 1.0e2);

    Fixture fixture(ctx, "kernel", "quasi_cauchy_rrd_" + variant,
                    scalar_tag(T()));
    auto& w = fixture.writer();
    w.begin_object("input");
    w.field("a", a);
    w.field("x", x);
    w.field("threshold", threshold);
    w.end_object();
    w.begin_object("output");
    w.field("rank", as_int(rrd.rank()));
    w.field("X", rrd.matrixPL());
    w.field("D", rrd.vectorD());
    w.end_object();
    w.begin_object("diagnostics");
    w.field("relative_residual", resid);
    w.end_object();

    return RRDResult<T>{rrd.matrixPL(), rrd.vectorD()};
}

//------------------------------------------------------------------------------
// Con-eigenvalue decomposition of A = X D^2 X^H
//------------------------------------------------------------------------------
template <typename T>
void emit_coneigensolver(Context& ctx, const std::string& variant,
                         const Mat<T>& X, const Vec<RealOf<T>>& D)
{
    using Real = RealOf<T>;

    mxpfit::SelfAdjointConeigenSolver<T> ceig;
    ceig.compute(X, D);

    const auto& U = ceig.coneigenvectors();
    Real max_defect = Real();
    for (Index j = 0; j < U.cols(); ++j)
    {
        const T t  = (U.col(j).transpose() * U.col(j)).value();
        max_defect = std::max(max_defect, std::abs(T(1) - t));
    }
    require_small<Real>("coneigensolver_" + variant, max_defect, 1.0e3);
    if (!(ceig.coneigenvalues().minCoeff() > Real()))
    {
        std::cerr << "oracle: coneigensolver_" << variant
                  << " has a con-eigenvalue that is not positive\n";
        std::exit(EXIT_FAILURE);
    }

    Fixture fixture(ctx, "kernel", "coneigensolver_" + variant,
                    scalar_tag(T()));
    auto& w = fixture.writer();
    w.begin_object("input");
    w.field("X", X);
    w.field("D", D);
    w.end_object();
    w.begin_object("output");
    w.field("coneigenvalues", ceig.coneigenvalues());
    w.field("coneigenvectors", U);
    w.end_object();
    w.begin_object("diagnostics");
    w.field("max_normalization_defect", max_defect);
    w.end_object();
}

//------------------------------------------------------------------------------
// One-sided Jacobi SVD, A = U S V^H
//------------------------------------------------------------------------------
template <typename T>
void emit_jacobi_svd(Context& ctx, const std::string& variant,
                     const Mat<T>& A, RealOf<T> tol)
{
    using Real = RealOf<T>;

    Mat<T> U = A; // overwritten by the left singular vectors
    Vec<Real> sigma(A.cols());
    Mat<T> V(A.cols(), A.cols());
    mxpfit::one_sided_jacobi_svd(U, sigma, V, tol);

    const Real resid =
        (A - U * sigma.asDiagonal() * V.adjoint()).norm() / A.norm();
    require_small<Real>("jacobi_svd_" + variant, resid, 1.0e3);

    Fixture fixture(ctx, "kernel", "jacobi_svd_" + variant, scalar_tag(T()));
    auto& w = fixture.writer();
    w.begin_object("input");
    w.field("A", A);
    w.field("tolerance", tol);
    w.end_object();
    w.begin_object("output");
    w.field("singular_values", sigma);
    w.field("U", U);
    w.field("V", V);
    w.end_object();
    w.begin_object("diagnostics");
    w.field("relative_residual", resid);
    w.end_object();
}

//
// The matrix handed to the one-sided Jacobi SVD inside the con-eigensolver:
// R^H, where G = D (X^T X) D = Q R.
//
template <typename T>
Mat<T> coneigensolver_jacobi_input(const Mat<T>& X, const Vec<RealOf<T>>& D)
{
    const Index n = X.cols();
    Mat<T> G(n, n);
    G.noalias() = X.transpose() * X;
    for (Index j = 0; j < n; ++j)
    {
        for (Index i = 0; i < n; ++i)
        {
            G(i, j) *= D(i) * D(j);
        }
    }
    Eigen::HouseholderQR<Eigen::Ref<Mat<T>>> qr(G);
    Mat<T> Rt(n, n);
    Rt.setZero();
    Rt = G.template triangularView<Eigen::Upper>().adjoint();
    return Rt;
}

//------------------------------------------------------------------------------
// Partial Lanczos bidiagonalization of a dense matrix, A = P B Q^H
//------------------------------------------------------------------------------
template <typename T>
void emit_lanczos(Context& ctx, const std::string& variant, const Mat<T>& A,
                  Index nsteps, RealOf<T> tol)
{
    using Real = RealOf<T>;

    std::srand(lanczos_seed);
    mxpfit::PartialLanczosBidiagonalization<Mat<T>> plbd;
    plbd.setTolerance(tol);
    plbd.compute(A, nsteps);

    const Index rank = plbd.rank();
    // The starting vector the oracle actually used (normalized).
    const Vec<T> q0 = plbd.matrixQ().col(0);

    const Real resid = (A - plbd.reconstructedMatrix()).norm() / A.norm();
    const auto Q     = plbd.matrixQ().leftCols(rank);
    const auto P     = plbd.matrixP().leftCols(rank);
    const Real defect_Q =
        (Q.adjoint() * Q - Mat<T>::Identity(rank, rank)).norm();
    const Real defect_P =
        (P.adjoint() * P - Mat<T>::Identity(rank, rank)).norm();
    require_small<Real>("lanczos_" + variant + " (Q)", defect_Q, 1.0e3);
    require_small<Real>("lanczos_" + variant + " (P)", defect_P, 1.0e3);

    Fixture fixture(ctx, "kernel", "lanczos_" + variant, scalar_tag(T()));
    auto& w = fixture.writer();
    w.begin_object("input");
    w.field("A", A);
    w.field("nsteps", as_int(nsteps));
    w.field("tolerance", tol);
    w.field("start_vector", q0);
    w.end_object();
    w.begin_object("output");
    w.field("rank", as_int(rank));
    w.field("error", plbd.error());
    w.field("alpha", plbd.diagonalAlpha().head(rank));
    w.field("beta", plbd.superdiagonalBeta().head(rank - 1));
    w.field("P", plbd.matrixP().leftCols(rank));
    w.field("Q", plbd.matrixQ().leftCols(rank));
    w.end_object();
    w.begin_object("diagnostics");
    w.field("relative_residual", resid);
    w.field("orthogonality_defect_P", defect_P);
    w.field("orthogonality_defect_Q", defect_Q);
    w.end_object();
}

//------------------------------------------------------------------------------
// Fast Hankel matrix-vector products
//------------------------------------------------------------------------------
template <typename T>
void emit_hankel(Context& ctx, const std::string& variant, const Vec<T>& coeffs,
                 Index nrows, Index ncols, std::mt19937& gen)
{
    using Real   = RealOf<T>;
    using Hankel = mxpfit::HankelMatrix<T>;
    using GEMV   = mxpfit::MatrixFreeGEMV<Hankel>;

    Vec<T> x(ncols);
    Vec<T> y(nrows);
    set_random(gen, x);
    set_random(gen, y);

    Hankel matH(nrows, ncols);
    matH.setCoeffs(coeffs);
    GEMV opH(matH);

    const Vec<T> Hx  = opH * x;
    const Vec<T> Hty = opH.transpose() * y;
    const Vec<T> Hcx = opH.conjugate() * x;
    const Vec<T> Hhy = opH.adjoint() * y;

    // Error of the FFT-based product against the dense product
    const Mat<T> dense = matH.toDenseMatrix();
    const Real err_apply   = (Hx - dense * x).norm() / (dense * x).norm();
    const Real err_adjoint = (Hhy - dense.adjoint() * y).norm() /
                             (dense.adjoint() * y).norm();
    require_small<Real>("hankel_matvec_" + variant, err_apply, 1.0e2);
    require_small<Real>("hankel_matvec_" + variant, err_adjoint, 1.0e2);

    Fixture fixture(ctx, "kernel", "hankel_matvec_" + variant, scalar_tag(T()));
    auto& w = fixture.writer();
    w.begin_object("input");
    w.field("rows", as_int(nrows));
    w.field("cols", as_int(ncols));
    w.field("coeffs", coeffs);
    w.field("x", x);
    w.field("y", y);
    w.end_object();
    w.begin_object("output");
    w.field("apply", Hx);
    w.field("apply_transpose", Hty);
    w.field("apply_conjugate", Hcx);
    w.field("apply_adjoint", Hhy);
    w.end_object();
    w.begin_object("diagnostics");
    w.field("fft_length", as_int(2 * ((nrows + ncols) / 2)));
    w.field("relative_error_apply_vs_dense", err_apply);
    w.field("relative_error_adjoint_vs_dense", err_adjoint);
    w.end_object();
}

//------------------------------------------------------------------------------
// Least-squares solution of the overdetermined Vandermonde system V w = rhs
//------------------------------------------------------------------------------
template <typename T>
void emit_vandermonde_least_squares(Context& ctx, const std::string& variant,
                                    const Vec<std::complex<RealOf<T>>>& roots,
                                    const Vec<T>& rhs, RealOf<T> eps,
                                    Index max_iter)
{
    using Real    = RealOf<T>;
    using Complex = std::complex<Real>;
    using GEMV    = mxpfit::MatrixFreeGEMV<mxpfit::VandermondeMatrix<Complex>>;

    //
    // Same steps as `detail::solve_overdetermined_vandermonde`, kept apart so
    // that the state of the iterative solver can be recorded.
    //
    mxpfit::VandermondeMatrix<Complex> matV(rhs.size(), roots);
    GEMV opV(matV);
    mxpfit::VandermondeLeastSquaresSolver<Complex> solver(opV);
    solver.setTolerance(eps);
    solver.setMaxIterations(max_iter);
    Vec<Complex> weights = solver.solve(rhs.template cast<Complex>());
    const bool converged = (solver.info() != Eigen::NoConvergence);
    if (!converged)
    {
        auto denseV = matV.toDenseMatrix();
        weights = denseV.jacobiSvd(Eigen::ComputeThinU | Eigen::ComputeThinV)
                      .solve(rhs.template cast<Complex>());
    }

    // The library function must give the very same result.
    Vec<Complex> check(roots.size());
    mxpfit::detail::solve_overdetermined_vandermonde(roots, rhs, check, eps,
                                                     max_iter);
    if (!(check.array() == weights.array()).all())
    {
        std::cerr << "oracle: Vandermonde least squares (" << variant
                  << ") differs from the library function\n";
        std::exit(EXIT_FAILURE);
    }

    const Mat<Complex> dense = matV.toDenseMatrix();
    const Vec<Complex> b     = rhs.template cast<Complex>();
    const Real resid         = (dense * weights - b).norm() / b.norm();

    Fixture fixture(ctx, "kernel", "vandermonde_least_squares_" + variant,
                    scalar_tag(T()));
    auto& w = fixture.writer();
    w.begin_object("input");
    w.field("roots", roots);
    w.field("rhs", rhs);
    w.field("eps", eps);
    w.field("max_iterations", as_int(max_iter));
    w.end_object();
    w.begin_object("output");
    w.field("weights", weights);
    w.end_object();
    w.begin_object("diagnostics");
    w.field("cgls_converged", converged);
    w.field("cgls_iterations", as_int(solver.iterations()));
    w.field("cgls_error", solver.error());
    w.field("relative_residual", resid);
    w.end_object();
}

//------------------------------------------------------------------------------
// The weights solve on systems that leave the easy regime
//
// Unlike `emit_vandermonde_least_squares`, the conjugate gradient iteration
// and the dense SVD solve are both run on every system and recorded apart,
// together with the path the library function takes. The solve always runs in
// the complex type, so these cases exist for the complex scalars only.
//------------------------------------------------------------------------------
//
// Fields of the weights solve that the oracle may leave non-finite (a
// diverged iteration, the condition number of a singular matrix): written as
// `null` in that case.
//
template <typename R>
void real_or_null(JsonWriter& w, const std::string& name, R v)
{
    if (std::isfinite(v))
    {
        w.field(name, v);
    }
    else
    {
        w.null_field(name);
    }
}

template <typename T>
void vector_or_null(JsonWriter& w, const std::string& name, const Vec<T>& v)
{
    if (v.allFinite())
    {
        w.field(name, v);
    }
    else
    {
        w.null_field(name);
    }
}

template <typename R>
void emit_weights_solve(Context& ctx, const std::string& variant,
                        const Vec<std::complex<R>>& roots,
                        const Vec<std::complex<R>>& rhs, R eps, Index max_iter)
{
    using Complex = std::complex<R>;
    using GEMV    = mxpfit::MatrixFreeGEMV<mxpfit::VandermondeMatrix<Complex>>;

    mxpfit::VandermondeMatrix<Complex> matV(rhs.size(), roots);
    GEMV opV(matV);
    mxpfit::VandermondeLeastSquaresSolver<Complex> solver(opV);
    solver.setTolerance(eps);
    solver.setMaxIterations(max_iter);
    const Vec<Complex> w_cgls = solver.solve(rhs);
    const bool converged      = (solver.info() != Eigen::NoConvergence);

    const Mat<Complex> dense = matV.toDenseMatrix();
    Eigen::JacobiSVD<Mat<Complex>> svd(dense, Eigen::ComputeThinU |
                                                  Eigen::ComputeThinV);
    const Vec<Complex> w_dense = svd.solve(rhs);

    // The library function must return the result of the path taken.
    Vec<Complex> weights(roots.size());
    mxpfit::detail::solve_overdetermined_vandermonde(roots, rhs, weights, eps,
                                                     max_iter);
    const Vec<Complex>& expected = converged ? w_cgls : w_dense;
    if (!(weights.array() == expected.array()).all())
    {
        std::cerr << "oracle: weights solve (" << variant
                  << ") differs from the library function\n";
        std::exit(EXIT_FAILURE);
    }

    auto residual = [&](const Vec<Complex>& w) {
        return (dense * w - rhs).norm() / rhs.norm();
    };

    // The condition number is computed in double precision for both
    // precisions: the smallest singular values of the single precision SVD
    // carry no accuracy on the ill-conditioned systems.
    const Vec<std::complex<double>> roots_d =
        roots.template cast<std::complex<double>>();
    const Mat<std::complex<double>> dense_d =
        mxpfit::VandermondeMatrix<std::complex<double>>(rhs.size(), roots_d)
            .toDenseMatrix();
    const Vec<double> sv_d = dense_d.jacobiSvd().singularValues();
    const double cond      = sv_d(0) / sv_d(sv_d.size() - 1);

    const R near_unit_circle = std::cbrt(std::numeric_limits<R>::epsilon());
    Index n_near             = 0;
    for (Index k = 0; k < roots.size(); ++k)
    {
        if (std::abs(R(1) - std::norm(roots(k))) < near_unit_circle)
        {
            ++n_near;
        }
    }

    Fixture fixture(ctx, "kernel", "vandermonde_least_squares_" + variant,
                    scalar_tag(Complex()));
    auto& w = fixture.writer();
    w.begin_object("input");
    w.field("roots", roots);
    w.field("rhs", rhs);
    w.field("eps", eps);
    w.field("max_iterations", as_int(max_iter));
    w.end_object();
    w.begin_object("output");
    w.field("weights", weights);
    w.field("cgls_converged", converged);
    w.field("cgls_iterations", as_int(solver.iterations()));
    vector_or_null(w, "cgls_weights", w_cgls);
    w.field("dense_rank", as_int(svd.rank()));
    w.field("dense_weights", w_dense);
    w.end_object();
    w.begin_object("diagnostics");
    real_or_null(w, "cgls_error", solver.error());
    w.field("relative_residual", residual(weights));
    real_or_null(w, "cgls_relative_residual", residual(w_cgls));
    w.field("dense_relative_residual", residual(w_dense));
    w.field("dense_singular_values", svd.singularValues());
    real_or_null(w, "condition_number", cond);
    w.field("roots_near_unit_circle", as_int(n_near));
    w.end_object();
}

//------------------------------------------------------------------------------
// All cases of the weights solve for one precision
//------------------------------------------------------------------------------
template <typename R>
void weights_solve_cases(Context& ctx)
{
    using Complex = std::complex<R>;

    const R eps_fit  = Params<R>::sinc_eps;
    const R mach_eps = std::numeric_limits<R>::epsilon();
    const R pi       = R(EIGEN_PI);
    const Index m    = 200;

    std::mt19937 gen(1414u);

    // Samples of an exponential sum with the given roots and random weights,
    // with noise of the given magnitude.
    auto rhs_of = [&](const Vec<Complex>& roots, R noise) {
        Vec<Complex> w(roots.size());
        for (Index j = 0; j < w.size(); ++j)
        {
            const R re = uniform<R>(gen, R(0), R(2));
            const R im = uniform<R>(gen, R(-1), R(1));
            w(j)       = Complex(re, im);
        }
        Vec<Complex> b =
            mxpfit::VandermondeMatrix<Complex>(m, roots).toDenseMatrix() * w;
        for (Index i = 0; i < m; ++i)
        {
            const R re = uniform<R>(gen, R(-1), R(1));
            const R im = uniform<R>(gen, R(-1), R(1));
            b(i) += noise * Complex(re, im);
        }
        return b;
    };
    // Random roots with radius in [lo, hi)
    auto annulus = [&](Index n, R lo, R hi) {
        Vec<Complex> z(n);
        for (Index j = 0; j < n; ++j)
        {
            const R radius = uniform<R>(gen, lo, hi);
            const R angle  = uniform<R>(gen, -pi, pi);
            z(j)           = std::polar(radius, angle);
        }
        return z;
    };

    // Random roots on the unit circle
    auto circle = [&](Index n) {
        Vec<Complex> z(n);
        for (Index j = 0; j < n; ++j)
        {
            z(j) = std::polar(R(1), uniform<R>(gen, -pi, pi));
        }
        return z;
    };

    // Real roots in (0, 1): decaying exponentials, as in a fit of a smooth
    // decaying function.
    {
        const Index n = 10;
        Vec<Complex> z(n);
        for (Index j = 0; j < n; ++j)
        {
            z(j) = std::exp(-R(0.1) * std::pow(R(2), R(j)) / R(16));
        }
        const Vec<Complex> b = rhs_of(z, R());
        emit_weights_solve<R>(ctx, "decaying", z, b, eps_fit, 100);
        // Tolerance at the level of the machine epsilon: the first pass is
        // not enough and the iteration proper runs.
        emit_weights_solve<R>(ctx, "decaying_tight", z, b, R(4) * mach_eps,
                              100);
    }
    // Random roots in the unit disk, noisy right-hand side.
    {
        const Vec<Complex> z = annulus(20, R(0.2), R(0.95));
        const Vec<Complex> b = rhs_of(z, R(1.0e-3));
        emit_weights_solve<R>(ctx, "disk", z, b, eps_fit, 100);
        emit_weights_solve<R>(ctx, "disk_tight", z, b, R(4) * mach_eps, 100);
        // The iteration limit is hit: reported as no convergence.
        emit_weights_solve<R>(ctx, "disk_tight_maxit1", z, b, R(4) * mach_eps,
                              1);

        Vec<Complex> zd = z;
        zd(1)           = zd(0);
        emit_weights_solve<R>(ctx, "duplicate", zd, rhs_of(zd, R(1.0e-3)),
                              eps_fit, 100);

        Vec<Complex> zn = z;
        zn(1)           = zn(0) * (R(1) + R(100) * mach_eps);
        emit_weights_solve<R>(ctx, "near_duplicate", zn, rhs_of(zn, R(1.0e-3)),
                              eps_fit, 100);

        Vec<Complex> zs = z;
        zs(1)           = zs(0) * (R(1) + std::sqrt(mach_eps));
        emit_weights_solve<R>(ctx, "close_pair", zs, rhs_of(zs, R(1.0e-3)),
                              eps_fit, 100);
    }
    // Roots clustered next to 1: a numerically rank-deficient Vandermonde
    // matrix, where the truncation of the SVD solve decides the weights.
    {
        const Index n = 12;
        Vec<Complex> z(n);
        for (Index j = 0; j < n; ++j)
        {
            z(j) = std::exp(-R(j + 1) * R(1.0e-3));
        }
        emit_weights_solve<R>(ctx, "clustered", z, rhs_of(z, R()), eps_fit,
                              100);
        emit_weights_solve<R>(ctx, "clustered_noisy", z, rhs_of(z, R(1.0e-3)),
                              eps_fit, 100);
    }
    // Roots slightly outside the unit circle.
    {
        Vec<Complex> z = annulus(6, R(0.2), R(0.95));
        for (Index j = 0; j < z.size(); ++j)
        {
            z(j) *= R(1.01) / std::abs(z(j));
        }
        emit_weights_solve<R>(ctx, "outside", z, rhs_of(z, R(1.0e-3)), eps_fit,
                              100);
    }
    // Roots on the unit circle: undamped oscillations. The factorization of
    // the Gramian takes formula (4.14) for its diagonal.
    {
        const Vec<Complex> z = circle(8);
        emit_weights_solve<R>(ctx, "unit_circle", z, rhs_of(z, R(1.0e-3)),
                              eps_fit, 100);

        // Roots whose modulus is 1 exactly, or to the last bit.
        Vec<Complex> ze(6);
        ze << Complex(R(1), R()), Complex(R(-1), R()), Complex(R(), R(1)),
            Complex(R(), R(-1)), Complex(R(0.6), R(0.8)),
            Complex(R(-0.8), R(0.6));
        emit_weights_solve<R>(ctx, "unit_circle_exact", ze,
                              rhs_of(ze, R(1.0e-3)), eps_fit, 100);
    }
    // Roots at radius 1 - delta, on both sides of the threshold
    // |1 - |z|^2| < cbrt(epsilon) below which formula (4.14) is taken
    // (delta < 3.0e-6 in double precision, delta < 2.5e-3 in single
    // precision). In single precision 1 - 1e-9 is 1.
    {
        const char* tags[] = {"1e-9", "1e-7", "1e-5", "1e-3", "1e-2"};
        const R deltas[]   = {R(1.0e-9), R(1.0e-7), R(1.0e-5), R(1.0e-3),
                              R(1.0e-2)};
        for (int i = 0; i < 5; ++i)
        {
            Vec<Complex> z = circle(8);
            z *= R(1) - deltas[i];
            emit_weights_solve<R>(ctx,
                                  std::string("near_unit_circle_") + tags[i],
                                  z, rhs_of(z, R(1.0e-3)), eps_fit, 100);
        }
    }
}

//------------------------------------------------------------------------------
// All kernel-level cases for one scalar type
//------------------------------------------------------------------------------
template <typename T>
void kernel_cases(Context& ctx)
{
    using Real    = RealOf<T>;
    using Complex = std::complex<Real>;

    static const Real eps = Eigen::NumTraits<Real>::epsilon();

    //
    // --- Random inputs with the distribution of the C++ tests (n = 100)
    //
    {
        std::mt19937 gen(1001u);
        const Index n = 100;

        // cpp/test/mxpfit/self_adjoint_coneigensolver.cpp
        Vec<T> a(n);
        Vec<T> x(n);
        set_random(gen, a);
        a *= Real(5);
        set_random(gen, x);
        x = (x.array().real() < Real()).select(-x, x);
        const Real delta     = Params<Real>::rrd_delta;
        const Real threshold = eps * delta * delta;

        const auto rrd = emit_quasi_cauchy_rrd<T>(ctx, "random", a, x, threshold);
        emit_coneigensolver<T>(ctx, "random", rrd.X, rrd.D);

        Mat<T> A(n, n);
        set_random(gen, A);
        emit_jacobi_svd<T>(ctx, "random", A, eps * std::sqrt(Real(n)));

        Mat<T> B(n, 80);
        set_random(gen, B);
        emit_lanczos<T>(ctx, "random", B, 30, eps);

        Vec<T> c1(100);
        set_random(gen, c1);
        emit_hankel<T>(ctx, "random_60x41", c1, 60, 41, gen);
        Vec<T> c2(99);
        set_random(gen, c2);
        emit_hankel<T>(ctx, "random_60x40", c2, 60, 40, gen);

        // Nodes in the annulus 0.5 <= |z| < 1; noisy samples of an
        // exponential sum with these nodes.
        const Index n_nodes   = 20;
        const Index n_samples = 100;
        const Real pi         = Real(EIGEN_PI);
        Vec<Complex> roots(n_nodes);
        Vec<Complex> w_true(n_nodes);
        for (Index i = 0; i < n_nodes; ++i)
        {
            const Real radius = uniform<Real>(gen, Real(0.5), Real(1));
            const Real angle  = uniform<Real>(gen, -pi, pi);
            roots(i)          = std::polar(radius, angle);
        }
        set_random(gen, w_true);
        const Mat<Complex> V =
            mxpfit::VandermondeMatrix<Complex>(n_samples, roots)
                .toDenseMatrix();
        const Vec<Complex> v = V * w_true;
        Vec<T> rhs(n_samples);
        for (Index i = 0; i < n_samples; ++i)
        {
            T noise;
            draw(gen, noise);
            assign_from_complex(rhs(i), v(i));
            rhs(i) += Real(1.0e-3) * noise;
        }
        emit_vandermonde_least_squares<T>(ctx, "random", roots, rhs,
                                          Params<Real>::sinc_eps, 100);
    }

    //
    // --- Inputs taken from the real pipeline: the quasi-Cauchy parameters
    //     arising inside Example 3 (n = 500)
    //
    {
        std::mt19937 gen(3003u);
        const Index n = 500;
        mxpfit::ExponentialSum<T> f(n);
        random_exponential_sum(gen, f);

        // As in BalancedTruncation::compute
        Vec<T> a(n);
        a.array()            = f.weights().sqrt();
        const Vec<T> x       = f.exponents().matrix();
        const Real threshold = Params<Real>::bt_delta * eps * eps;

        const auto rrd =
            emit_quasi_cauchy_rrd<T>(ctx, "example3", a, x, threshold);
        emit_coneigensolver<T>(ctx, "example3", rrd.X, rrd.D);

        const Mat<T> Rt = coneigensolver_jacobi_input<T>(rrd.X, rrd.D);
        emit_jacobi_svd<T>(ctx, "example3", Rt,
                           eps * std::sqrt(Real(Rt.cols())));
    }

    //
    // --- Inputs taken from the real pipeline: the Hankel matrix of Example 1
    //     at N = 256
    //
    {
        std::mt19937 gen(1256u);
        const Index N      = 256;
        const Index L      = N / 2;
        const Index M      = std::min(L, Index(500));
        const Index nr     = L;
        const Index nc     = N - L + 1;
        const Real h       = Real(1) / Real(16);
        const Real fit_eps = Params<Real>::sinc_eps;
        const Vec<T> fvals = sinc_samples<T>(N, h);

        emit_hankel<T>(ctx, "sinc_n256", fvals, nr, nc, gen);

        mxpfit::HankelMatrix<T> matH(nr, nc);
        matH.setCoeffs(fvals);
        const Mat<T> dense = matH.toDenseMatrix();
        emit_lanczos<T>(ctx, "sinc_n256", dense, std::min({nr, nc, M + 5}),
                        fit_eps);

        // Prony roots of these samples, from the fit of sinc(x) itself, so
        // that the real and the complex case share the roots up to the factor
        // exp(ih).
        std::srand(lanczos_seed);
        mxpfit::FastESPRIT<Real> esprit(N, L, M);
        const auto fit =
            esprit.compute(sinc_samples<Real>(N, h), Real(), h, fit_eps);
        const Vec<Complex> roots =
            ((-h * fit.exponents()).exp() * sinc_root_factor(T(), h)).matrix();
        emit_vandermonde_least_squares<T>(
            ctx, "sinc_n256", roots, fvals, fit_eps,
            std::max(Index(100), 5 * roots.size()));
    }
}

//==============================================================================
// End-to-end cases
//==============================================================================

template <typename R, typename ExpSum>
void write_exponential_sum(JsonWriter& w, const ExpSum& f)
{
    w.field("n_terms", as_int(f.size()));
    w.field("exponents", f.exponents());
    w.field("weights", f.weights());
}

// Maximum absolute error of the fit on the sampling grid
template <typename T, typename ExpSum>
RealOf<T> max_abs_error(const Vec<T>& fvals, const ExpSum& fit, RealOf<T> x0,
                        RealOf<T> delta)
{
    using Real = RealOf<T>;
    Real err   = Real();
    for (Index i = 0; i < fvals.size(); ++i)
    {
        T v;
        assign_from_complex(v, fit(x0 + Real(i) * delta));
        err = std::max(err, std::abs(fvals(i) - v));
    }
    return err;
}

template <typename T>
void write_fit_input(JsonWriter& w, const Vec<T>& fvals, Index L, Index M,
                     RealOf<T> x0, RealOf<T> delta, RealOf<T> eps)
{
    w.field("N", as_int(fvals.size()));
    w.field("L", as_int(L));
    w.field("M", as_int(M));
    w.field("x0", x0);
    w.field("delta", delta);
    w.field("eps", eps);
    w.field("samples", fvals);
}

//
// Runs the fast ESPRIT method and writes the `lanczos_start_vector` into the
// currently open `input` object. Returns the fit.
//
template <typename T>
typename mxpfit::FastESPRIT<T>::ResultType
run_fast_esprit(const Vec<T>& fvals, Index L, Index M, RealOf<T> x0,
                RealOf<T> delta, RealOf<T> eps, Vec<T>& start_vector,
                Index& lanczos_rank)
{
    std::srand(lanczos_seed);
    mxpfit::FastESPRIT<T> esprit(fvals.size(), L, M);
    auto fit     = esprit.compute(fvals, x0, delta, eps);
    start_vector = esprit.lanczos().matrixQ().col(0);
    lanczos_rank = esprit.lanczos().rank();
    return fit;
}

//------------------------------------------------------------------------------
// A fit of a sampled analytic function by the fast ESPRIT method
// (Example 1 and the Gaussian)
//------------------------------------------------------------------------------
template <typename R>
void emit_fast_esprit(Context& ctx, const std::string& name,
                      const Vec<R>& fvals, R h, R eps)
{
    const Index N = fvals.size();
    const Index L = N / 2;
    const Index M = std::min(L, Index(500));

    Vec<R> q0;
    Index lanczos_rank;
    const auto fit =
        run_fast_esprit<R>(fvals, L, M, R(), h, eps, q0, lanczos_rank);

    Fixture fixture(ctx, "end_to_end", name, scalar_tag(R()));
    auto& w = fixture.writer();
    w.begin_object("input");
    write_fit_input<R>(w, fvals, L, M, R(), h, eps);
    w.field("lanczos_start_vector", q0);
    w.end_object();
    w.begin_object("output");
    write_exponential_sum<R>(w, fit);
    w.end_object();
    w.begin_object("diagnostics");
    w.field("lanczos_rank", as_int(lanczos_rank));
    w.field("max_abs_error", max_abs_error<R>(fvals, fit, R(), h));
    w.end_object();
}

//------------------------------------------------------------------------------
// Example 2: noisy sampled data, ESPRIT and fast ESPRIT
//------------------------------------------------------------------------------
template <typename R>
void emit_noisy(Context& ctx, Index N, Index n_trial)
{
    using Complex = std::complex<R>;
    using ExpSum  = mxpfit::ExponentialSum<Complex, Complex>;

    static const R pi = R(EIGEN_PI);

    ExpSum orig(5);
    orig.exponent(0) = Complex(R(), -pi / 2);
    orig.exponent(1) = Complex(R(), -pi / 4);
    orig.exponent(2) = Complex();
    orig.exponent(3) = Complex(R(), pi / 4);
    orig.exponent(4) = Complex(R(), pi / 2);
    orig.weight(0)   = Complex(1);
    orig.weight(1)   = Complex(300);
    orig.weight(2)   = Complex(34);
    orig.weight(3)   = Complex(300);
    orig.weight(4)   = Complex(1);

    const Index L           = N / 2;
    const Index M           = orig.size();
    const R x0              = R();
    const R delta           = R(1);
    const R eps             = Params<R>::noisy_eps;
    const R noise_magnitude = R(3);

    std::mt19937 gen(2000u + static_cast<unsigned>(N));

    Vec<R> exact(N);
    for (Index i = 0; i < N; ++i)
    {
        exact(i) = std::real(orig(R(i)));
    }

    for (Index trial = 1; trial <= n_trial; ++trial)
    {
        Vec<R> fvals(N);
        for (Index i = 0; i < N; ++i)
        {
            fvals(i) =
                exact(i) + uniform<R>(gen, -noise_magnitude, noise_magnitude);
        }

        mxpfit::ESPRIT<R> esprit(N, L, M);
        const ExpSum fit_esprit = esprit.compute(fvals, x0, delta, eps);

        Vec<R> q0;
        Index lanczos_rank;
        const ExpSum fit_fast =
            run_fast_esprit<R>(fvals, L, M, x0, delta, eps, q0, lanczos_rank);

        Fixture fixture(ctx, "end_to_end",
                        "esprit_noisy_n" + std::to_string(N) + "_trial" +
                            std::to_string(trial),
                        scalar_tag(R()));
        auto& w = fixture.writer();
        w.begin_object("input");
        write_fit_input<R>(w, fvals, L, M, x0, delta, eps);
        w.field("lanczos_start_vector", q0);
        w.end_object();
        w.begin_object("output");
        w.begin_object("esprit");
        write_exponential_sum<R>(w, fit_esprit);
        w.end_object();
        w.begin_object("fast_esprit");
        write_exponential_sum<R>(w, fit_fast);
        w.end_object();
        w.end_object();
        w.begin_object("diagnostics");
        w.field("noise_magnitude", noise_magnitude);
        w.begin_object("exact");
        write_exponential_sum<R>(w, orig);
        w.end_object();
        w.field("lanczos_rank", as_int(lanczos_rank));
        w.field("max_abs_error_esprit",
                max_abs_error<R>(fvals, fit_esprit, x0, delta));
        w.field("max_abs_error_fast_esprit",
                max_abs_error<R>(fvals, fit_fast, x0, delta));
        w.end_object();
    }
}

//------------------------------------------------------------------------------
// Example 3: balanced truncation of a random exponential sum
//------------------------------------------------------------------------------
template <typename T>
void emit_balanced_truncation(Context& ctx)
{
    using Real = RealOf<T>;

    // The same sum as in the kernel-level cases named `example3`.
    std::mt19937 gen(3003u);
    const Index n = 500;
    mxpfit::ExponentialSum<T> orig(n);
    random_exponential_sum(gen, orig);

    const Real delta = Params<Real>::bt_delta;
    mxpfit::BalancedTruncation<T> truncation;
    const mxpfit::ExponentialSum<T> truncated = truncation.compute(orig, delta);

    // Error on a uniform grid in [0, 100], as cpp/examples/balanced_truncation.cpp
    const Index n_grid = 100001;
    const Real xmax    = Real(100);
    Real max_err       = Real();
    for (Index i = 0; i < n_grid; ++i)
    {
        const Real x = xmax * Real(i) / Real(n_grid - 1);
        max_err      = std::max(max_err, std::abs(orig(x) - truncated(x)));
    }

    Fixture fixture(ctx, "end_to_end", "balanced_truncation", scalar_tag(T()));
    auto& w = fixture.writer();
    w.begin_object("input");
    w.field("threshold", delta);
    write_exponential_sum<Real>(w, orig);
    w.end_object();
    w.begin_object("output");
    write_exponential_sum<Real>(w, truncated);
    w.end_object();
    w.begin_object("diagnostics");
    w.field("grid_xmin", Real());
    w.field("grid_xmax", xmax);
    w.field("grid_size", as_int(n_grid));
    w.field("max_abs_error", max_err);
    w.end_object();
}

//------------------------------------------------------------------------------
// Fits of complex-valued samples by ESPRIT and fast ESPRIT: a sum of three
// exponentials whose exponents are free of conjugate pairs, noise-free
// (`noise_magnitude == 0`) or with complex noise.
//
// A fit that returned the complex conjugates of the exponents would miss the
// samples by the size of the samples; `max_error` guards against freezing
// such a result.
//
// With noise the Lanczos bidiagonalization runs to `M + 5` steps, so the fast
// ESPRIT method truncates the Lanczos subspace to its `M` dominant
// directions before it computes the Prony roots.
//------------------------------------------------------------------------------
template <typename R>
void emit_complex_fits(Context& ctx, const std::string& name, Index N, Index M,
                       R eps, R noise_magnitude, unsigned seed, R max_error)
{
    using Complex = std::complex<R>;
    using ExpSum  = mxpfit::ExponentialSum<Complex, Complex>;

    ExpSum orig(3);
    orig.exponent(0) = Complex(R(0.01), R(0.3));
    orig.exponent(1) = Complex(R(0.05), R(-1.1));
    orig.exponent(2) = Complex(R(0.002), R(2));
    orig.weight(0)   = Complex(R(1), R(0.5));
    orig.weight(1)   = Complex(R(-0.7), R(0.2));
    orig.weight(2)   = Complex(R(0.3), R(-0.4));

    const Index L = N / 2;
    const R x0    = R();
    const R delta = R(1);

    std::mt19937 gen(seed);
    Vec<Complex> fvals(N);
    for (Index i = 0; i < N; ++i)
    {
        fvals(i) = orig(x0 + R(i) * delta);
        if (noise_magnitude > R())
        {
            Complex noise;
            draw(gen, noise);
            fvals(i) += noise_magnitude * noise;
        }
    }

    const std::string suffix = name + "_n" + std::to_string(N);
    const auto check = [&](const std::string& method, const ExpSum& fit) {
        const R err = max_abs_error<Complex>(fvals, fit, x0, delta);
        if (!(err <= max_error))
        {
            std::cerr << "oracle: sanity check failed for " << method << "_"
                      << suffix << ": the fit misses the samples by " << err
                      << ", above " << max_error << '\n';
            std::exit(EXIT_FAILURE);
        }
        return err;
    };
    const auto write_exact = [&](JsonWriter& w) {
        w.field("noise_magnitude", noise_magnitude);
        w.begin_object("exact");
        write_exponential_sum<R>(w, orig);
        w.end_object();
    };

    {
        mxpfit::ESPRIT<Complex> esprit(N, L, M);
        const ExpSum fit = esprit.compute(fvals, x0, delta, eps);
        const R err      = check("esprit", fit);

        Fixture fixture(ctx, "end_to_end", "esprit_" + suffix,
                        scalar_tag(Complex()));
        auto& w = fixture.writer();
        w.begin_object("input");
        write_fit_input<Complex>(w, fvals, L, M, x0, delta, eps);
        w.end_object();
        w.begin_object("output");
        write_exponential_sum<R>(w, fit);
        w.end_object();
        w.begin_object("diagnostics");
        write_exact(w);
        w.field("max_abs_error", err);
        w.end_object();
    }

    {
        Vec<Complex> q0;
        Index lanczos_rank;
        const ExpSum fit = run_fast_esprit<Complex>(fvals, L, M, x0, delta, eps,
                                                    q0, lanczos_rank);
        const R err = check("fast_esprit", fit);

        Fixture fixture(ctx, "end_to_end", "fast_esprit_" + suffix,
                        scalar_tag(Complex()));
        auto& w = fixture.writer();
        w.begin_object("input");
        write_fit_input<Complex>(w, fvals, L, M, x0, delta, eps);
        w.field("lanczos_start_vector", q0);
        w.end_object();
        w.begin_object("output");
        write_exponential_sum<R>(w, fit);
        w.end_object();
        w.begin_object("diagnostics");
        write_exact(w);
        w.field("lanczos_rank", as_int(lanczos_rank));
        w.field("max_abs_error", err);
        w.end_object();
    }
}

//------------------------------------------------------------------------------
// All end-to-end cases for one precision
//------------------------------------------------------------------------------
template <typename R>
void end_to_end_cases(Context& ctx)
{
    // Example 1: sinc(x) on [0, N / 16)
    for (Index N : {1 << 8, 1 << 9, 1 << 10, 1 << 11, 1 << 12})
    {
        const R h = R(1) / R(16);
        emit_fast_esprit<R>(ctx, "fast_esprit_sinc_n" + std::to_string(N),
                            sinc_samples<R>(N, h), h, Params<R>::sinc_eps);
    }

    // Example 2: noisy sampled data
    for (Index N : {1 << 8, 1 << 9, 1 << 10, 1 << 11, 1 << 12})
    {
        emit_noisy<R>(ctx, N, 2);
    }

    // Example 3: balanced truncation, real and complex
    emit_balanced_truncation<R>(ctx);
    emit_balanced_truncation<std::complex<R>>(ctx);

    // Gaussian: f(x) = x^2 exp(-x^2 / 2) on [0, 20)
    {
        const Index N = 2048;
        const R h     = R(20) / R(N);
        Vec<R> fvals(N);
        for (Index i = 0; i < N; ++i)
        {
            const R x = R(i) * h;
            fvals(i)  = x * x * std::exp(-x * x / 2);
        }
        emit_fast_esprit<R>(ctx, "fast_esprit_gaussian", fvals, h,
                            Params<R>::gaussian_eps);
    }

    // Complex-valued samples, noise-free and noisy
    {
        const R eps = Params<R>::complex_eps;
        emit_complex_fits<R>(ctx, "complex", 256, 8, eps, R(), 4256u,
                             R(100) * eps);
        const R noise = R(1.0e-3);
        emit_complex_fits<R>(ctx, "complex_noisy", 1024, 8, eps, noise, 5024u,
                             R(4) * noise);
    }
}

} // namespace

int main(int argc, char** argv)
{
    if (argc < 2)
    {
        std::cerr << "Usage: " << argv[0] << " <output-directory> [<commit>]\n";
        return EXIT_FAILURE;
    }

    Context ctx;
    ctx.out_dir = argv[1];
    ctx.commit  = (argc > 2) ? argv[2] : "unknown";

    make_directory(ctx.out_dir);
    make_directory(ctx.out_dir + "/kernel");
    make_directory(ctx.out_dir + "/end_to_end");

    std::cout << "Kernel-level cases\n";
    kernel_cases<float>(ctx);
    kernel_cases<std::complex<float>>(ctx);
    kernel_cases<double>(ctx);
    kernel_cases<std::complex<double>>(ctx);
    weights_solve_cases<float>(ctx);
    weights_solve_cases<double>(ctx);

    std::cout << "End-to-end cases\n";
    end_to_end_cases<float>(ctx);
    end_to_end_cases<double>(ctx);

    write_manifest(ctx);

    std::cout << ctx.files.size() << " fixtures written to " << ctx.out_dir
              << '\n';
    return EXIT_SUCCESS;
}

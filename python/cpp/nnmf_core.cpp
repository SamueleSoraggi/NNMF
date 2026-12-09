// Multiplicative-update NMF / neighbourhood NMF (generalized KL), ported from the
// RcppArmadillo implementation in https://github.com/ragnhildlaursen/NNMF (src/NMFspatial2.cpp).
//
// Differences in *how* (not what) is computed:
//  * The R package had four near-identical loops (nmfgen, nmfspatial, nmfspatialbatch,
//    nmfspatialbatch2). Batches only make the smoothing kernel block-diagonal, so one sparse
//    row-normalised kernel K covers all spatial cases; random restarts are driven from Python.
//  * The data is a CSR matrix. The multiplicative updates only need X ./ (W H) where X != 0,
//    so each update is a single fused, OpenMP-parallel pass over the non-zeros: O(nnz * k)
//    instead of O(n_obs * n_vars * k), and W H is never materialised. Only the error, which
//    has an offset term over every entry, does a dense pass (every `error_freq` iterations).
#include <nanobind/eigen/dense.h>
#include <nanobind/eigen/sparse.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/tuple.h>

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <cmath>
#include <stdexcept>
#include <tuple>
#include <vector>
#include <algorithm>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace nb = nanobind;
using namespace nb::literals;

using Mat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using Vec = Eigen::VectorXd;
using SpMat = Eigen::SparseMatrix<double, Eigen::RowMajor, int>;
using Result = std::tuple<Mat, Mat, double, Vec, int>;  // weights, signatures, gkl, trace, n_iter

namespace {

constexpr double kFloor = 1e-10;  // clamp used throughout the R package
constexpr double kOffset = 1e-6;  // offset inside the GKL error in the R package

// E: n x k weights. Ht: g x k transposed signatures (row j = gene j), so that
// (E H)_ij = E.row(i) . Ht.row(j) reads two contiguous length-k vectors.
struct Factors {
  Mat E, Ht;
};

// At = (E^T (X ./ EH))^T, g x k (if At != nullptr); B = (X ./ EH) H^T, n x k (if B != nullptr).
// One pass over the non-zeros of X; zero entries contribute nothing to either product.
void ratio_products(const SpMat& X, const Factors& f, Mat* At, Mat* B) {
  const Eigen::Index n = X.rows(), g = X.cols(), k = f.E.cols();
  if (At) At->setZero(g, k);
  if (B) B->resize(n, k);
  const int* indptr = X.outerIndexPtr();
  const int* indices = X.innerIndexPtr();
  const double* values = X.valuePtr();
  const double* E = f.E.data();
  const double* Ht = f.Ht.data();
#pragma omp parallel
  {
    Mat local;
    if (At) local.setZero(g, k);
    std::vector<double> b(k);
#pragma omp for schedule(dynamic, 64) nowait
    for (Eigen::Index i = 0; i < n; ++i) {
      const double* e = E + i * k;
      std::fill(b.begin(), b.end(), 0.0);
      for (int p = indptr[i]; p < indptr[i + 1]; ++p) {
        const double* h = Ht + Eigen::Index(indices[p]) * k;
        double mu = 0;
#pragma omp simd reduction(+ : mu)
        for (Eigen::Index q = 0; q < k; ++q) mu += e[q] * h[q];
        const double r = values[p] / mu;
        if (At) {
          double* a = local.data() + Eigen::Index(indices[p]) * k;
#pragma omp simd
          for (Eigen::Index q = 0; q < k; ++q) a[q] += r * e[q];
        }
        if (B) {
#pragma omp simd
          for (Eigen::Index q = 0; q < k; ++q) b[q] += r * h[q];
        }
      }
      if (B) std::copy(b.begin(), b.end(), B->data() + i * k);
    }
    if (At) {
#pragma omp critical
      *At += local;
    }
  }
}

// sum((y+o)log(y+o)) - sum(y): the data-only part of the GKL, computed once per fit.
double gkl_const(const SpMat& X) {
  const double zeros = double(X.rows()) * double(X.cols()) - double(X.nonZeros());
  double s = zeros * kOffset * std::log(kOffset);
  for (Eigen::Index p = 0; p < X.nonZeros(); ++p) {
    const double y = X.valuePtr()[p];
    s += (y + kOffset) * std::log(y + kOffset) - y;
  }
  return s;
}

// GKL(y, mu) = sum((y+o)(log(y+o) - log(mu+o)) - y + mu) over *all* entries (error() in R).
double gkl(const SpMat& X, const Factors& f, double c) {
  const Eigen::Index n = X.rows();
  const double sum_mu = f.E.colwise().sum().dot(f.Ht.colwise().sum());
  double s = 0;
#pragma omp parallel reduction(+ : s)
  {
    Vec m(X.cols());
#pragma omp for schedule(static)
    for (Eigen::Index i = 0; i < n; ++i) {
      m.noalias() = f.Ht * f.E.row(i).transpose();
      s += kOffset * (m.array() + kOffset).log().sum();
      for (SpMat::InnerIterator it(X, i); it; ++it)  // y_ij > 0 adds y * log(mu + o)
        s += it.value() * std::log(m[it.col()] + kOffset);
    }
  }
  return c - s + sum_mu;
}

void clamp(Mat& A) { A = A.cwiseMax(kFloor); }
void normalize_cols(Mat& A) { A.array().rowwise() /= A.colwise().sum().array(); }

bool converged(double old_err, double new_err, double tol, int t, int error_freq) {
  return (2 * (old_err - new_err) / (0.1 + std::abs(2 * new_err)) < tol) && t > error_freq;
}

Factors init(const SpMat& X, const Mat& E, const Mat& H, int max_iter, int error_freq) {
  if (max_iter < 0 || error_freq < 1)
    throw std::invalid_argument("max_iter must be >= 0 and error_freq >= 1.");
  if (E.rows() != X.rows() || H.cols() != X.cols() || E.cols() != H.rows())
    throw std::invalid_argument("Shapes of data, weights and signatures do not match.");
  return {E, H.transpose()};
}

// Signature update: H .*= E^T (X ./ EH). Rows of H are columns of Ht.
void update_H(const SpMat& X, Factors& f, Mat& At) {
  ratio_products(X, f, &At, nullptr);
  f.Ht.array() *= At.array();
}

// Weight update: E .*= (X ./ EH) H^T (callers clamp).
void update_E(const SpMat& X, Factors& f, Mat& B) {
  ratio_products(X, f, nullptr, &B);
  f.E.array() *= B.array();
}

template <class Step>
Result run(const SpMat& X, Factors f, int max_iter, double tol, int error_freq, Step step) {
  Vec trace(max_iter);
  int n_iter = max_iter;
  double err;
  {
    nb::gil_scoped_release release;
    const double c = gkl_const(X);
    double old_err = gkl(X, f, c);
    Mat At, B;
    for (int t = 0; t < max_iter; ++t) {
      step(f, At, B);
      trace[t] = old_err;
      if (t % error_freq == 0) {
        const double new_err = gkl(X, f, c);
        if (converged(old_err, new_err, tol, t, error_freq)) {
          n_iter = t + 1;
          break;
        }
        old_err = new_err;
      }
    }
    err = gkl(X, f, c);
  }
  return {f.E, f.Ht.transpose(), err, trace.head(n_iter), n_iter};
}

// Plain NMF: nmf1()/nmfgen() of the R package. tol = -inf runs exactly max_iter iterations.
Result nmf_plain(const SpMat& X, const Mat& E, const Mat& H, int max_iter, double tol, int error_freq) {
  return run(X, init(X, E, H, max_iter, error_freq), max_iter, tol, error_freq,
             [&](Factors& f, Mat& At, Mat& B) {
               update_H(X, f, At);
               normalize_cols(f.Ht);  // nmfgen: normalise, then clamp
               clamp(f.Ht);
               update_E(X, f, B);
               clamp(f.E);
             });
}

// Neighbourhood NMF: nmfspatial()/nmfspatialbatch() of the R package.
// K is the row-normalised Gaussian kernel (block-diagonal when there are batches).
Result nmf_spatial(const SpMat& X, const Mat& E, const Mat& H, const SpMat& K, int max_iter, double tol,
                   int error_freq) {
  if (K.rows() != X.rows() || K.cols() != X.rows())
    throw std::invalid_argument("Kernel must be n_obs x n_obs.");
  Result res = run(X, init(X, E, H, max_iter, error_freq), max_iter, tol, error_freq,
                   [&](Factors& f, Mat& At, Mat& B) {
                     update_E(X, f, B);
                     clamp(f.E);
                     update_H(X, f, At);
                     clamp(f.Ht);  // nmfspatial: clamp, then normalise
                     normalize_cols(f.Ht);
                     // weight update, then smooth the weight proportions over neighbours
                     update_E(X, f, B);
                     const Vec s = f.E.rowwise().sum();
                     f.E.array().colwise() /= s.array();
                     f.E = K * f.E;
                     f.E.array().colwise() *= s.array();
                     clamp(f.E);
                     normalize_cols(f.E);
                     update_H(X, f, At);  // unnormalised
                     clamp(f.Ht);
                   });
  // Move the signature scale into the weights so signature rows sum to one (EH unchanged).
  auto& [E_out, H_out, err, trace, n] = res;
  const Vec rsum = H_out.rowwise().sum();
  E_out.array().rowwise() *= rsum.transpose().array();
  H_out.array().colwise() /= rsum.array();
  return res;
}

// One unsmoothed weight update, E .* ((X ./ EH) H^T): the `not_sc` step of the R package.
Mat weight_update(const SpMat& X, const Mat& E, const Mat& H) {
  Factors f = init(X, E, H, 0, 1);
  Mat B;
  {
    nb::gil_scoped_release release;
    update_E(X, f, B);
  }
  return f.E;
}

int n_threads() {
#ifdef _OPENMP
  return omp_get_max_threads();
#else
  return 1;
#endif
}

}  // namespace

NB_MODULE(_core, m) {
  m.doc() = "C++ (Eigen/OpenMP) multiplicative updates for (neighbourhood) NMF on sparse counts.";
  m.def("nmf_plain", &nmf_plain, "data"_a, "weights"_a, "signatures"_a, "max_iter"_a, "tol"_a,
        "error_freq"_a);
  m.def("nmf_spatial", &nmf_spatial, "data"_a, "weights"_a, "signatures"_a, "kernel"_a,
        "max_iter"_a, "tol"_a, "error_freq"_a);
  m.def("weight_update", &weight_update, "data"_a, "weights"_a, "signatures"_a);
  m.def("n_threads", &n_threads, "Threads used by the core (set OMP_NUM_THREADS to change).");
}

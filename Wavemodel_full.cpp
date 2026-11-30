// wavemodel_full.cpp
//
// Object-oriented C++ port of the Wavemodel MCMC.
//   - Three-stratum self-normalised IS likelihood estimator
//     (stratum 1 exact full graph; stratum 2 registering backbones;
//      stratum 3 importance sampling with S->1 boost + CPM auxiliaries).
//   - Correlated pseudo-marginal (CPM) on stratum 3.
//   - Random-walk MH proposals (log-scale) on mu and nu.
//
// Input: plain CSV of binary (0/1) values, no header, no row/column names.
// Dependencies: Eigen (header-only), OpenMP.
//
// Compile:
//   g++ -O3 -fopenmp -I "$HOME/eigen" wavemodel_full.cpp -o wavemodel
// ---------------------------------------------------------------------------

#include <Eigen/Dense>

#include <vector>
#include <random>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <limits>
#include <utility>
#include <functional>
#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <map>
#include <ctime>
#include <iomanip>
#include <stdexcept>
#include <chrono>
#include <queue>
#include <set>

#ifdef _OPENMP
#include <omp.h>
#endif

static constexpr double INF = std::numeric_limits<double>::infinity();

// ===========================================================================
//  Small numeric helpers
// ===========================================================================
static inline double normal_cdf(double z) { return 0.5 * std::erfc(-z * M_SQRT1_2); }

static double logSumExp(const std::vector<double>& x) {
  double m = -INF; for (double v : x) if (v > m) m = v;
  if (std::isinf(m)) return m;
  double s = 0.0; for (double v : x) s += std::exp(v - m);
  return m + std::log(s);
}
static double vecSum(const std::vector<double>& x) {
  return std::accumulate(x.begin(), x.end(), 0.0);
}

// ===========================================================================
//  Random DIRECTED Steiner backbone connecting S to every reachable 1-node,
//  plus a random set of extra directed edges (see original derivation).
// ===========================================================================
static std::vector<std::pair<int,int>>
build_backbone(const Eigen::VectorXi& Data, const Eigen::MatrixXd& G, int S,
               std::mt19937& rng, double extra_frac = 0.1) {
  int m = G.cols();
  auto is_edge = [&](int u, int v) {
    double w = G(u, v); return (w != 0.0) && !std::isinf(w);
  };
  std::uniform_real_distribution<double> u01(0.0, 1.0);

  std::vector<char> inTree(m, 0);
  std::vector<int>  parent(m, -1);
  inTree[S] = 1;

  std::vector<std::pair<int,int>> frontier;
  auto push_frontier = [&](int u) {
    for (int v = 0; v < m; ++v)
      if (!inTree[v] && is_edge(u, v)) frontier.push_back({u, v});
  };
  push_frontier(S);

  while (!frontier.empty()) {
    int idx = std::uniform_int_distribution<int>(0, (int)frontier.size() - 1)(rng);
    auto e = frontier[idx];
    frontier[idx] = frontier.back(); frontier.pop_back();
    if (inTree[e.second]) continue;
    inTree[e.second] = 1;
    parent[e.second] = e.first;
    push_frontier(e.second);
  }

  std::set<std::pair<int,int>> bb;
  for (int i = 0; i < Data.size(); ++i) {
    if (Data[i] == 1 && inTree[i]) {
      int v = i;
      while (v != S && parent[v] != -1) { bb.insert({parent[v], v}); v = parent[v]; }
    }
  }

  if (extra_frac > 0.0) {
    for (int u = 0; u < m; ++u)
      for (int v = 0; v < m; ++v)
        if (u != v && is_edge(u, v) && !bb.count({u, v}) && u01(rng) < extra_frac)
          bb.insert({u, v});
  }

  return {bb.begin(), bb.end()};
}

// ===========================================================================
//  State of the MCMC chain (pseudo-marginal: u_aux is part of the state).
// ===========================================================================
struct State {
  Eigen::MatrixXd D;
  std::vector<int> S;
  double nu;
  double mu;

  std::vector<double> loglik_S;

  Eigen::MatrixXd loglik_M;
  bool loglik_M_valid = false;

  std::vector<double> u_aux;          // CPM auxiliaries (standard normals)
};

struct GraphProposal { Eigen::MatrixXd D; double jac; };

struct StepResult {
  State  state;
  int    mvt;
  double alpha;
  double lkld_step;
  double ess_step     = std::nan("");
  double regfrac_step = std::nan("");
};

// ===========================================================================
//  Pure graph / likelihood routines
// ===========================================================================
static Eigen::VectorXd find_distances(const Eigen::MatrixXd& D, int S) {
  int n = D.cols();
  Eigen::VectorXd dist = Eigen::VectorXd::Constant(n, INF);
  dist[S] = 0.0;
  using P = std::pair<double, int>;
  std::priority_queue<P, std::vector<P>, std::greater<P>> pq;
  pq.push({0.0, S});
  while (!pq.empty()) {
    auto [d, u] = pq.top(); pq.pop();
    if (d > dist[u]) continue;
    for (int v = 0; v < n; ++v) {
      if (u == v) continue;
      double w = D(u, v);
      if (w == 0.0) continue;
      double nd = d + w;
      if (nd < dist[v]) { dist[v] = nd; pq.push({nd, v}); }
    }
  }
  return dist;
}

static std::pair<double, double>
polynoms_computations(const Eigen::VectorXi& Data, const Eigen::VectorXd& dist,
                      int Si, double nu_in) {
  long double nu = (long double)nu_in;
  int n = dist.size();
  std::vector<long double> distemp;
  std::vector<int>         datatemp;
  for (int i = 0; i < n; ++i)
    if (dist[i] != 0 && !std::isinf(dist[i])) {
      distemp.push_back((long double)dist[i]);
      datatemp.push_back(Data[i]);
    }
  int L  = (int)distemp.size();
  int nR = L + 2;

  std::vector<int> ord(L);
  std::iota(ord.begin(), ord.end(), 0);
  std::sort(ord.begin(), ord.end(),
            [&](int a, int b) { return distemp[a] < distemp[b]; });

  std::vector<long double> Rrow(nR, 0.0L), Rnext(nR, 0.0L);
  std::vector<long double> Qrow(nR, 0.0L), Qnext(nR, 0.0L);

  Rrow[0] = 1.0L; Rrow[1] = -1.0L;
  if (Data[Si] == 1) { Qrow[0] = 0.0L; Qrow[1] = 1.0L; }
  else               { Qrow[0] = 1.0L; Qrow[1] = -1.0L; }

  std::vector<long double> boundsR(nR);
  boundsR[0] = 1.0L;
  for (int i = 0; i < L; ++i) boundsR[i + 1] = expl(-nu * distemp[ord[i]]);
  boundsR[nR - 1] = 0.0L;

  std::vector<long double> sval(nR);
  sval[0] = 0.0L;
  for (int i = 0; i < L; ++i) sval[i + 1] = distemp[ord[i]];
  sval[nR - 1] = std::numeric_limits<long double>::infinity();

  long double maxdistData = -INF;
  for (int i = 0; i < n; ++i)
    if (Data[i] == 1 && (long double)dist[i] > maxdistData)
      maxdistData = (long double)dist[i];
  long double boundQ = expl(-nu * maxdistData);

  long double sum_int_R = 0.0L, sum_int_Q = 0.0L;

  auto accumulate_row = [&](int r) {
    long double bLow  = boundsR[r];
    long double bHigh = boundsR[r + 1];
    long double dgap  = sval[r + 1] - sval[r];
    long double accR = 0.0L, accQ = 0.0L;
    for (int kk = 0; kk < nR - 1; ++kk) {
      int p = kk + 1;
      long double em1 = std::isinf((double)dgap)
                      ? -1.0L
                      : expm1l(-(long double)p * nu * dgap);
      long double diff_over_nu = powl(bLow, (long double)p) * em1 / nu;
      accR += ( Rrow[kk + 1] / (long double)p) * diff_over_nu;
      accQ += (-Qrow[kk + 1] / (long double)p) * diff_over_nu;
    }
    sum_int_R += accR;
    if (bHigh < boundQ) sum_int_Q += accQ;
  };

  accumulate_row(0);
  for (int i = 0; i < L; ++i) {
    long double d  = distemp[ord[i]];
    long double fR = -expl(nu * d);
    std::fill(Rnext.begin(), Rnext.end(), 0.0L);
    for (int c = 1; c < nR; ++c) Rnext[c] = Rrow[c - 1] * fR;
    for (int c = 0; c < nR; ++c) Rnext[c] += Rrow[c];

    long double fQ = (1.0L - 2.0L * (datatemp[ord[i]] == 0)) * expl(nu * d);
    std::fill(Qnext.begin(), Qnext.end(), 0.0L);
    for (int c = 1; c < nR; ++c) Qnext[c] = Qrow[c - 1] * fQ;
    if (datatemp[ord[i]] == 0)
      for (int c = 0; c < nR; ++c) Qnext[c] += Qrow[c];

    std::swap(Rrow, Rnext);
    std::swap(Qrow, Qnext);
    accumulate_row(i + 1);
  }
  return { (double)sum_int_R, (double)sum_int_Q };
}

static double lkld_computation_part(const Eigen::VectorXi& Data,
                                    const Eigen::MatrixXd& G, int S, double nu) {
  Eigen::VectorXd dist = find_distances(G, S);
  for (int i = 0; i < Data.size(); ++i)
    if (Data[i] == 1 && std::isinf(dist[i])) return 0.0;
  auto s = polynoms_computations(Data, dist, S, nu);
  double val = s.second / s.first;
  if (!std::isfinite(val) || val <= 0.0) return 0.0;
  return val;
}

static std::pair<double,double>
AK_computation(const Eigen::VectorXi& Data,
               const Eigen::MatrixXd& G, int S, double nu) {
  Eigen::VectorXd dist = find_distances(G, S);
  for (int i = 0; i < Data.size(); ++i)
    if (Data[i] == 1 && std::isinf(dist[i])) return {0.0, 0.0};
  auto s = polynoms_computations(Data, dist, S, nu);
  double K = s.first, A = s.second;
  if (!std::isfinite(K) || K <= 0.0) return {0.0, 0.0};
  if (!std::isfinite(A) || A <  0.0) A = 0.0;
  return {A, K};
}

// ===========================================================================
//  MCMC sampler
// ===========================================================================
class WaveModelMCMC {
public:
  Eigen::MatrixXi Data;
  int    N;
  double is_backbone_frac       = 0.5;
  double is_backbone_extra_frac = 0.1;
  double is_boost               = 5.0;
  double cpm_rho                = 0.99;
  double rw_sd_mu               = 0.15;
  double rw_sd_nu               = 0.15;
  int    ncores;
  double priornu, priormu;
  double lambda_num = 1.0;   // per-edge presence tilt  (Binomial p = λ_num/(1+λ_num))
  double lambda_len = 1.0;   // exponential rate on edge length
  std::function<double(const Eigen::MatrixXd&)> priorgraph;
  std::vector<std::mt19937> rngs;

  WaveModelMCMC(const Eigen::MatrixXi& data, int N_, int ncores_,
                double priornu_, double priormu_,
                std::function<double(const Eigen::MatrixXd&)> pg,
                unsigned seed = 42)
    : Data(data), N(N_), ncores(std::max(1, ncores_)),
      priornu(priornu_), priormu(priormu_), priorgraph(std::move(pg)) {
    rngs.resize(ncores);
    std::seed_seq seq{ seed };
    std::vector<std::uint32_t> seeds(ncores);
    seq.generate(seeds.begin(), seeds.end());
    for (int i = 0; i < ncores; ++i) rngs[i].seed(seeds[i]);
  }

  double unif(std::mt19937& r) { return std::uniform_real_distribution<double>(0, 1)(r); }
  int sample_categorical(std::mt19937& r, const std::vector<double>& w) {
    std::discrete_distribution<int> dd(w.begin(), w.end());
    return dd(r);
  }

  size_t aux_edge_slots() const { return (size_t)Data.cols() * Data.cols(); }
  size_t aux_row_stride() const { return (size_t)N * aux_edge_slots(); }

  // -----------------------------------------------------------------------
  //  Three-stratum self-normalised IS estimator of one data row.
  // -----------------------------------------------------------------------
  double lkld_computation_data_part(const Eigen::VectorXi& row,
                                    const Eigen::MatrixXd& G, int S,
                                    double mu, double nu,
                                    std::mt19937& rng,
                                    const double* u_row,
                                    double* ess = nullptr,
                                    double* regfrac = nullptr) const {
    int m = G.cols();
    const size_t ES = (size_t)m * m;

    std::vector<std::pair<int,int>> edges;
    std::vector<double> logp, log1mp;
    double base = 0.0;
    std::map<std::pair<int,int>, int> edgeIndex;
    for (int i = 0; i < m; ++i)
      for (int j = 0; j < m; ++j)
        if (G(i, j) != 0) {
          double w  = G(i, j);
          double lp = std::isinf(w) ? -1e300 : -mu * w;
          double l1 = std::isinf(w) ? 0.0 : std::log1p(-std::exp(lp));
          edgeIndex[{i, j}] = (int)edges.size();
          edges.push_back({i, j});
          logp.push_back(lp);
          log1mp.push_back(l1);
          base += l1;
        }
    int totalEdge = (int)edges.size();

    // edges on shortest paths from S to the 1-nodes (directed)
    std::vector<char> boostEdge(totalEdge, 0);
    {
      std::vector<double> dS(m, INF);
      dS[S] = 0.0;
      using PD = std::pair<double,int>;
      std::priority_queue<PD, std::vector<PD>, std::greater<PD>> pq;
      pq.push({0.0, S});
      while (!pq.empty()) {
        auto [d, u] = pq.top(); pq.pop();
        if (d > dS[u]) continue;
        for (int v = 0; v < m; ++v) {
          double w = G(u, v);
          if (w == 0.0 || std::isinf(w)) continue;
          if (d + w < dS[v]) { dS[v] = d + w; pq.push({dS[v], v}); }
        }
      }
      const double tol = 1e-9;
      std::vector<char> mark(m, 0);
      std::vector<int> stack;
      for (int i = 0; i < row.size(); ++i)
        if (row[i] == 1 && std::isfinite(dS[i]) && !mark[i]) { mark[i] = 1; stack.push_back(i); }
      while (!stack.empty()) {
        int v = stack.back(); stack.pop_back();
        for (int u = 0; u < m; ++u) {
          double w = G(u, v);
          if (w == 0.0 || std::isinf(w)) continue;
          if (std::isfinite(dS[u]) && std::abs(dS[u] + w - dS[v]) < tol) {
            auto it = edgeIndex.find({u, v});
            if (it != edgeIndex.end()) boostEdge[it->second] = 1;
            if (!mark[u]) { mark[u] = 1; stack.push_back(u); }
          }
        }
      }
    }

    std::uniform_real_distribution<double> u01(0, 1);

    const double c = is_boost;
    std::vector<double> qe(totalEdge), logq(totalEdge), log1mq(totalEdge);
    for (int e = 0; e < totalEdge; ++e) {
      double pe = std::exp(logp[e]);
      double q  = boostEdge[e] ? std::min(1.0, c * pe) : pe;
      qe[e]     = q;
      logq[e]   = (q >= 1.0) ? 0.0 : std::log(q);
      log1mq[e] = (q >= 1.0) ? -INF : std::log1p(-q);
    }

    auto logPrior = [&](const std::vector<char>& mask) {
      double lp = base;
      for (int e = 0; e < totalEdge; ++e) if (mask[e]) lp += logp[e] - log1mp[e];
      return lp;
    };
    auto evalMask = [&](const std::vector<char>& mask) {
      Eigen::MatrixXd Gs = Eigen::MatrixXd::Zero(m, m);
      for (int e = 0; e < totalEdge; ++e)
        if (mask[e]) Gs(edges[e].first, edges[e].second) = G(edges[e].first, edges[e].second);
      return AK_computation(row, Gs, S, nu);
    };

    const std::vector<char> maskE(totalEdge, 1);
    double log_pE = base;
    for (int e = 0; e < totalEdge; ++e) log_pE += logp[e] - log1mp[e];

    // stratum 1 : full graph E (exact)
    auto AKe   = AK_computation(row, G, S, nu);
    double pE  = std::exp(log_pE);
    double num = pE * AKe.first;
    double den = pE * AKe.second;

    // stratum 2 : designated registering patterns (exact weight); M_bb=0 honored
    int M_bb = (is_backbone_frac <= 0.0)
             ? 0
             : std::max(1, (int)std::llround(is_backbone_frac * N));
    std::set<std::vector<char>> Dset;
    for (int b = 0; b < M_bb; ++b) {
      auto bbvec = build_backbone(row, G, S, rng, is_backbone_extra_frac);
      if (bbvec.empty()) continue;
      std::vector<char> mask(totalEdge, 0);
      for (auto& e : bbvec) {
        auto it = edgeIndex.find(e);
        if (it != edgeIndex.end()) mask[it->second] = 1;
      }
      if (mask == maskE) continue;
      if (!Dset.insert(mask).second) continue;
      double w  = std::exp(logPrior(mask));
      auto   ak = evalMask(mask);
      num += w * ak.first;
      den += w * ak.second;
    }

    // stratum 3 : importance sampling on the complement
    double sumA = 0.0, sumK = 0.0, sumWK = 0.0, sumW2 = 0.0;
    long   nReg = 0;
    for (int s = 0; s < N; ++s) {
      std::vector<char> mask(totalEdge, 0);
      double logw = 0.0;
      bool allOn = true;
      for (int e = 0; e < totalEdge; ++e) {
        int a = edges[e].first, b = edges[e].second;
        bool on;
        if (u_row) {
          double z = u_row[(size_t)s * ES + (size_t)a * m + b];
          on = (normal_cdf(z) < qe[e]);
        } else {
          on = (u01(rng) < qe[e]);
        }
        mask[e] = on ? 1 : 0;
        if (on) { logw += logp[e]   - logq[e];   }
        else    { logw += log1mp[e] - log1mq[e]; allOn = false; }
      }
      if (allOn)            continue;
      if (Dset.count(mask)) continue;
      double w  = std::exp(logw);
      auto   ak = evalMask(mask);
      double Ak = ak.first, Kk = ak.second;
      if (Kk > 0.0) ++nReg;
      sumA  += w * Ak;
      sumK  += w * Kk;
      sumWK += w * Kk;
      sumW2 += (w * Kk) * (w * Kk);
    }
    num += sumA / std::max(1, N);
    den += sumK / std::max(1, N);

    if (ess)     *ess     = (sumW2 > 0.0) ? (sumWK * sumWK) / sumW2 : 0.0;
    if (regfrac) *regfrac = (N > 0) ? (double)nReg / (double)N : 0.0;

    if (!(den > 0.0) || !std::isfinite(den)) return -1e6;
    double res = std::log(num > 0 ? num : 1e-300) - std::log(den);
    if (!std::isfinite(res)) return -1e6;
    return std::min(res, 0.0);     // true per-row loglik cannot exceed 0
  }

  // -----------------------------------------------------------------------
  //  Batch helpers (CPM aux threaded through).
  // -----------------------------------------------------------------------
  std::vector<double> loglkld_all_rows(const Eigen::MatrixXd& G,
                                       const std::vector<int>& S,
                                       double mu, double nu,
                                       const std::vector<double>& u_aux,
                                       double* mean_ess = nullptr,
                                       double* mean_regfrac = nullptr) {
    int n = Data.rows();
    const size_t stride = aux_row_stride();
    std::vector<double> out(n), ess(n, std::nan("")), rf(n, std::nan(""));
#pragma omp parallel for num_threads(ncores)
    for (int i = 0; i < n; ++i) {
      int tid = 0;
#ifdef _OPENMP
      tid = omp_get_thread_num();
#endif
      const double* u_row = u_aux.empty() ? nullptr : u_aux.data() + (size_t)i * stride;
      Eigen::VectorXi r = Data.row(i).transpose();
      out[i] = lkld_computation_data_part(r, G, S[i], mu, nu, rngs[tid], u_row, &ess[i], &rf[i]);
    }
    if (mean_ess)     { double s=0; int c=0; for(double e:ess) if(std::isfinite(e)){s+=e;++c;} *mean_ess=(c? s/c:std::nan("")); }
    if (mean_regfrac) { double s=0; int c=0; for(double v:rf ) if(std::isfinite(v)){s+=v;++c;} *mean_regfrac=(c? s/c:std::nan("")); }
    return out;
  }

  Eigen::MatrixXd loglkld_matrix(const Eigen::MatrixXd& G, double mu, double nu,
                                 const std::vector<double>& u_aux,
                                 double* mean_ess = nullptr, double* mean_regfrac = nullptr) {
    int n = Data.rows(), m = Data.cols();
    const size_t stride = aux_row_stride();
    Eigen::MatrixXd M(n, m), Ess(n,m), Rf(n,m);
    Ess.setConstant(std::nan("")); Rf.setConstant(std::nan(""));
#pragma omp parallel for num_threads(ncores)
    for (int y = 0; y < n; ++y) {
      int tid = 0;
#ifdef _OPENMP
      tid = omp_get_thread_num();
#endif
      const double* u_row = u_aux.empty() ? nullptr : u_aux.data() + (size_t)y * stride;
      Eigen::VectorXi r = Data.row(y).transpose();
      for (int x = 0; x < m; ++x) {
        double e=std::nan(""), v=std::nan("");
        M(y,x) = lkld_computation_data_part(r, G, x, mu, nu, rngs[tid], u_row, &e, &v);
        Ess(y,x)=e; Rf(y,x)=v;
      }
    }
    if (mean_ess)     { double s=0; long c=0; for(int y=0;y<n;++y)for(int x=0;x<m;++x) if(std::isfinite(Ess(y,x))){s+=Ess(y,x);++c;} *mean_ess=(c? s/c:std::nan("")); }
    if (mean_regfrac) { double s=0; long c=0; for(int y=0;y<n;++y)for(int x=0;x<m;++x) if(std::isfinite(Rf (y,x))){s+=Rf (y,x);++c;} *mean_regfrac=(c? s/c:std::nan("")); }
    return M;
  }

  // -----------------------------------------------------------------------
  //  Graph moves
  // -----------------------------------------------------------------------
  bool graph_structurally_valid(const Eigen::MatrixXd& D) const {
    int m = D.cols();
    for (int i = 0; i < m; ++i) {
      if (D(i, i) != 0) return false;
      for (int j = 0; j < m; ++j) if (D(i, j) != D(j, i)) return false;
    }
    return true;
  }

  GraphProposal step_graphe_1(const Eigen::MatrixXd& d, std::mt19937& rng) {
    int n = d.cols();
    std::exponential_distribution<double> rexp(1.0);
    Eigen::MatrixXd dp = d;
    double jac = 0.0;
    int i = std::uniform_int_distribution<int>(0, n - 1)(rng);
    std::vector<int> qui;
    for (int j = 0; j < n; ++j) if (d(i, j) != 0) qui.push_back(j);
    auto degree = [&](int v) { int c = 0; for (int k = 0; k < n; ++k) if (d(v, k) != 0) ++c; return c; };

    if ((int)qui.size() < 2) {
      double x = rexp(rng);
      std::vector<int> cand;
      for (int j = 0; j < n; ++j) if (d(i, j) == 0 && j != i) cand.push_back(j);
      int j = cand[std::uniform_int_distribution<int>(0, cand.size() - 1)(rng)];
      double w = rexp(rng);
      dp(i, j) = w; dp(j, i) = w;
      jac = x + std::log((double)(n - 1)) - std::log(2.0);
    } else if ((int)qui.size() > n - 2) {
      std::vector<int> zut;
      for (int q : qui) if (degree(q) > 1) zut.push_back(q);
      if (zut.empty()) return { d, 0.0 };
      int j = zut[std::uniform_int_distribution<int>(0, zut.size() - 1)(rng)];
      jac = std::log((double)n) - d(i, j);
      dp(i, j) = 0; dp(j, i) = 0;
    } else {
      int act = std::uniform_int_distribution<int>(1, 2)(rng);
      if (act == 1) {
        double x = rexp(rng);
        std::vector<int> zeros;
        for (int k = 0; k < n; ++k) if (d(i, k) == 0) zeros.push_back(k);
        int j = zeros[std::uniform_int_distribution<int>(0, zeros.size() - 1)(rng)];
        double w = rexp(rng);
        dp(i, j) = w; dp(j, i) = w;
        int nzeros = (int)zeros.size();
        int newdeg = 0; for (int k = 0; k < n; ++k) if (dp(i, k) != 0) ++newdeg;
        jac = x + std::log((double)(n - nzeros)) - std::log((double)newdeg);
      } else {
        std::vector<int> zut;
        for (int q : qui) if (degree(q) > 1) zut.push_back(q);
        if (zut.empty()) return { d, 0.0 };
        int j = zut[std::uniform_int_distribution<int>(0, zut.size() - 1)(rng)];
        jac = std::log((double)qui.size()) - d(i, j) - std::log((double)qui.size() - 1);
        dp(i, j) = 0; dp(j, i) = 0;
      }
    }
    return { dp, jac };
  }

  GraphProposal step_graphe_2(const Eigen::MatrixXd& d, std::mt19937& rng) {
    int m = d.cols();
    std::vector<std::pair<int, int>> nz;
    for (int i = 0; i < m; ++i) for (int j = 0; j < m; ++j) if (d(i, j) != 0) nz.push_back({ i, j });
    auto e = nz[std::uniform_int_distribution<int>(0, nz.size() - 1)(rng)];
    Eigen::MatrixXd dp = d;
    double w = std::exponential_distribution<double>(1.0)(rng);
    dp(e.first, e.second) = w; dp(e.second, e.first) = w;
    return { dp, 0.0 };
  }

  GraphProposal step_graphe_3(const Eigen::MatrixXd& d, std::mt19937& rng) {
    int m = d.cols();
    std::vector<std::pair<int, int>> nz;
    for (int i = 0; i < m; ++i) for (int j = 0; j < m; ++j) if (d(i, j) != 0) nz.push_back({ i, j });
    auto e = nz[std::uniform_int_distribution<int>(0, nz.size() - 1)(rng)];
    int i1 = e.first, i2 = e.second;
    std::vector<int> cand;
    for (int j = 0; j < m; ++j) if (d(i1, j) == 0 && j != i1) cand.push_back(j);
    if (cand.empty()) return { d, 0.0 };
    int j = cand[std::uniform_int_distribution<int>(0, cand.size() - 1)(rng)];
    Eigen::MatrixXd dp = d;
    double w = d(i1, i2);
    dp(i1, i2) = 0; dp(i2, i1) = 0;
    dp(i1, j) = w; dp(j, i1) = w;
    return { dp, 0.0 };
  }

  std::pair<std::vector<int>, std::vector<double>>
  step_source(const std::vector<int>& S, const Eigen::MatrixXd& d, std::mt19937& rng) {
    int m = d.cols();
    std::vector<std::vector<int>> neigh(m);
    for (int i = 0; i < m; ++i) for (int j = 0; j < m; ++j) if (d(i, j) != 0) neigh[i].push_back(j);
    std::vector<int> Sp(S.size());
    std::vector<double> jac(S.size());
    for (size_t k = 0; k < S.size(); ++k) {
      auto& nb = neigh[S[k]];
      int c = nb[std::uniform_int_distribution<int>(0, nb.size() - 1)(rng)];
      Sp[k]  = c;
      jac[k] = (double)neigh[c].size() / (double)nb.size();
    }
    return { Sp, jac };
  }

  // -----------------------------------------------------------------------
  //  One Gibbs-within-MCMC step (CPM on stratum 3; RW on mu/nu).
  // -----------------------------------------------------------------------
  StepResult gibbstep(const State& st, const std::vector<double>& probas) {
    const Eigen::MatrixXd& D = st.D;
    double nu = st.nu, mu = st.mu;
    const std::vector<int>& Sources = st.S;
    int step = sample_categorical(rngs[0], probas) + 1;
    double ess_step = std::nan(""), regfrac_step = std::nan("");
    int zut = -1;
    State next = st;
    double alpha = -2.0, lkld_step = std::nan("");

    // CPM proposal auxiliaries: u' = rho*u + sqrt(1-rho^2)*eps
    std::vector<double> u_prop = st.u_aux;
    {
      std::normal_distribution<double> gauss(0.0, 1.0);
      const double a  = cpm_rho;
      const double bb = std::sqrt(std::max(0.0, 1.0 - cpm_rho * cpm_rho));
      for (double& x : u_prop) x = a * x + bb * gauss(rngs[0]);
    }

    auto propose = [&](int s) {
      if (s == 1 || s == 4) return step_graphe_1(D, rngs[0]);
      if (s == 2 || s == 5) return step_graphe_2(D, rngs[0]);
      return step_graphe_3(D, rngs[0]);
    };

    if (step >= 1 && step <= 3) {
      GraphProposal V = propose(step);
      if (graph_structurally_valid(V.D)) {
        std::vector<double> VV = loglkld_all_rows(V.D, Sources, mu, nu, u_prop, &ess_step, &regfrac_step);
        double s1 = vecSum(VV);
        double s2 = vecSum(st.loglik_S);
        alpha = -V.jac + (s1 - s2) + priorgraph(V.D) - priorgraph(D);
        lkld_step = s2;
        if (std::log(unif(rngs[0])) < alpha) {
          next.D = V.D; zut = 1; lkld_step = s1;
          next.loglik_S       = VV;
          next.u_aux          = std::move(u_prop);
          next.loglik_M_valid = false;
        }
      } else zut = -10;
    }

    else if (step >= 4 && step <= 6) {
      GraphProposal V = propose(step);
      if (graph_structurally_valid(V.D)) {
        Eigen::MatrixXd M1 = loglkld_matrix(V.D, mu, nu, u_prop, &ess_step, &regfrac_step);
        double s1 = M1.sum();
        double s2;
        if (st.loglik_M_valid) {
          s2 = st.loglik_M.sum();
        } else {
          next.loglik_M = loglkld_matrix(D, mu, nu, st.u_aux);
          next.loglik_M_valid = true;
          s2 = next.loglik_M.sum();
        }
        alpha = (s1 - s2) - V.jac + priorgraph(V.D) - priorgraph(D);
        lkld_step = s2;
        if (std::log(unif(rngs[0])) < alpha) {
          next.D = V.D; zut = 1; lkld_step = s1;
          next.loglik_M       = M1;
          next.loglik_M_valid = true;
          next.u_aux          = std::move(u_prop);
          for (int i = 0; i < (int)Sources.size(); ++i)
            next.loglik_S[i] = M1(i, Sources[i]);
        }
      } else zut = -10;
    }

    else if (step == 7) {
      auto Vp = step_source(Sources, D, rngs[0]);
      int n = (int)Sources.size();
      const size_t stride = aux_row_stride();
      std::vector<double> VV(n);
      double ess_sum = 0.0; int ess_cnt = 0;
      double rf_sum  = 0.0; int rf_cnt  = 0;
      for (int i = 0; i < n; ++i) {
        if (Vp.first[i] == Sources[i]) { VV[i] = st.loglik_S[i]; continue; }
        const double* u_row = u_prop.data() + (size_t)i * stride;
        Eigen::VectorXi r = Data.row(i).transpose();
        double e = std::nan(""), v = std::nan("");
        VV[i] = lkld_computation_data_part(r, D, Vp.first[i], mu, nu, rngs[0], u_row, &e, &v);
        if (std::isfinite(e)) { ess_sum += e; ++ess_cnt; }
        if (std::isfinite(v)) { rf_sum  += v; ++rf_cnt;  }
      }
      if (ess_cnt > 0) ess_step     = ess_sum / ess_cnt;
      if (rf_cnt  > 0) regfrac_step = rf_sum  / rf_cnt;

      for (int i = 0; i < n; ++i) {
        if (Vp.first[i] == Sources[i]) continue;
        double aU = std::log(unif(rngs[0]));
        if (aU <= ((VV[i] - st.loglik_S[i]) + std::log(Vp.second[i]))) {
          next.S[i]        = Vp.first[i];
          next.loglik_S[i] = VV[i];
          std::copy(u_prop.begin() + (size_t)i * stride,
                    u_prop.begin() + (size_t)(i + 1) * stride,
                    next.u_aux.begin() + (size_t)i * stride);
        }
      }
      alpha = -1;
    }

    else if (step == 8) {
      Eigen::MatrixXd M = loglkld_matrix(D, mu, nu, u_prop, &ess_step, &regfrac_step);
      int n = (int)Sources.size();
      for (int y = 0; y < n; ++y) {
        Eigen::VectorXd r = M.row(y);
        double mx = r.maxCoeff();
        std::vector<double> w(r.size());
        for (int x = 0; x < r.size(); ++x) w[x] = std::exp(r[x] - mx);
        int chosen = sample_categorical(rngs[0], w);
        next.S[y]        = chosen;
        next.loglik_S[y] = M(y, chosen);
      }
      next.loglik_M       = M;
      next.loglik_M_valid = true;
      next.u_aux          = std::move(u_prop);
      alpha = -1;
    }

    else if (step == 9) {
      double newnu = nu * std::exp(rw_sd_nu * std::normal_distribution<double>(0.0, 1.0)(rngs[0]));
      std::vector<double> VV = loglkld_all_rows(D, Sources, mu, newnu, u_prop, &ess_step, &regfrac_step);
      double s1 = vecSum(VV);
      double s2 = vecSum(st.loglik_S);
      double lpr  = -priornu * (newnu - nu);
      double ljac = std::log(newnu) - std::log(nu);
      alpha = (s1 - s2) + lpr + ljac;
      lkld_step = s2;
      if (std::log(unif(rngs[0])) <= alpha) {
        next.nu = newnu; zut = 1; lkld_step = s1;
        next.loglik_S       = VV;
        next.u_aux          = std::move(u_prop);
        next.loglik_M_valid = false;
      }
    }

    else if (step == 10) {
      double newmu = mu * std::exp(rw_sd_mu * std::normal_distribution<double>(0.0, 1.0)(rngs[0]));
      std::vector<double> VV = loglkld_all_rows(D, Sources, newmu, nu, u_prop, &ess_step, &regfrac_step);
      double s1 = vecSum(VV);
      double s2 = vecSum(st.loglik_S);
      double lpr  = -priormu * (newmu - mu);
      double ljac = std::log(newmu) - std::log(mu);
      alpha = (s1 - s2) + lpr + ljac;
      lkld_step = s2;
      if (std::log(unif(rngs[0])) <= alpha) {
        next.mu = newmu; zut = 1; lkld_step = s1;
        next.loglik_S       = VV;
        next.u_aux          = std::move(u_prop);
        next.loglik_M_valid = false;
      }
    }

    // --- consistent likelihood reporting across ALL move types -------------
    // next.loglik_S is the n-row cached per-row loglik, maintained by every
    // move. Reporting its sum makes the trace comparable regardless of which
    // move fired (steps 4-6 internally use the n x m matrix sum, ~m x larger).
    double report_lkld = std::nan("");
    if (!next.loglik_S.empty()) report_lkld = vecSum(next.loglik_S);

    StepResult r;
    r.state        = std::move(next);
    r.mvt          = zut * step;
    r.alpha        = alpha;
    r.lkld_step    = report_lkld;
    r.ess_step     = ess_step;
    r.regfrac_step = regfrac_step;
    return r;
  }

  // -----------------------------------------------------------------------
  //  Initialisation and driving loops
  // -----------------------------------------------------------------------
  State init_state() {
    int m = Data.cols(), n = Data.rows();
    std::vector<int> S(n);
    std::uniform_int_distribution<int> us(0, m - 1);
    for (int i = 0; i < n; ++i) S[i] = us(rngs[0]);

    Eigen::MatrixXd D(m, m);
    std::exponential_distribution<double> rexp(1.0);
    for (int i = 0; i < m; ++i)
      for (int j = 0; j < m; ++j) D(i, j) = rexp(rngs[0]);
    for (int i = 0; i < m; ++i) D(i, i) = 0.0;
    for (int i = 0; i < m; ++i)
      for (int j = i + 1; j < m; ++j) D(i, j) = D(j, i);

    double nu = std::exponential_distribution<double>(priornu)(rngs[0]);
    double mu = std::exponential_distribution<double>(priormu)(rngs[0]);

    State s{ D, S, nu, mu, {}, {}, false, {} };

    s.u_aux.resize((size_t)n * aux_row_stride());
    {
      std::normal_distribution<double> gauss(0.0, 1.0);
      for (double& x : s.u_aux) x = gauss(rngs[0]);
    }

    s.loglik_S = loglkld_all_rows(D, S, mu, nu, s.u_aux);
    return s;
  }

  std::vector<State> gibbstot(int Nsteps, const std::vector<double>& probas,
                              std::vector<int>& mvthist,
                              std::vector<double>& histalphas,
                              std::vector<double>& histlkld,
                              std::vector<double>& histess,
                              std::vector<double>& histregfrac,
                              int print_every = 1000) {
    State s = init_state();
    std::vector<State> hist;
    hist.reserve(Nsteps);

    auto t_start = std::chrono::steady_clock::now();

    for (int j = 0; j < Nsteps; ++j) {
      StepResult r = gibbstep(s, probas);
      mvthist.push_back(r.mvt);
      histalphas.push_back(r.alpha);
      histlkld.push_back(r.lkld_step);
      histess.push_back(r.ess_step);
      histregfrac.push_back(r.regfrac_step);

      s = std::move(r.state);
      hist.push_back(s);

      if (print_every > 0 && (j + 1) % print_every == 0) {
        auto t_now     = std::chrono::steady_clock::now();
        double elapsed = std::chrono::duration<double>(t_now - t_start).count();
        double rate    = (j + 1) / elapsed;
        double eta     = (Nsteps - j - 1) / rate;

        int window_start = std::max(0, j + 1 - print_every);
        int naccepted = 0;
        for (int k = window_start; k <= j; ++k)
          if (mvthist[k] > 0) ++naccepted;
        double acc_rate = 100.0 * naccepted / print_every;

        std::cout
          << "[step " << std::setw(7) << (j + 1)
          << " / "    << Nsteps << "]"
          << "  nu = "    << std::fixed << std::setprecision(4) << s.nu
          << "  mu = "    << std::fixed << std::setprecision(4) << s.mu
          << "  lkld = "  << std::setw(10) << std::setprecision(4)
                          << (std::isfinite(r.lkld_step) ? r.lkld_step : 0.0)
          << "  acc = "   << std::setprecision(1) << acc_rate << "%"
          << "  elapsed = " << std::setprecision(1) << elapsed << "s"
          << "  ETA = "   << std::setprecision(1) << eta     << "s"
          << "  ess = "   << std::setprecision(1)
                          << (std::isfinite(r.ess_step) ? r.ess_step : 0.0)
          << "  reg% = "  << std::setprecision(1)
                          << 100.0 * (std::isfinite(r.regfrac_step) ? r.regfrac_step : 0.0)
          << "\n" << std::flush;
      }
    }
    return hist;
  }

  State gibbstotlight(State s, int Nsteps, const std::vector<double>& probas) {
    for (int j = 0; j < Nsteps; ++j) s = gibbstep(s, probas).state;
    return s;
  }

  // -----------------------------------------------------------------------
  //  Data-generating utilities
  // -----------------------------------------------------------------------
  Eigen::MatrixXd generate_graph(int m, double rho, double mu, double cte,
                                 std::mt19937& rng) {
    Eigen::MatrixXd d = Eigen::MatrixXd::Zero(m, m);
    std::vector<int> ord(m); std::iota(ord.begin(), ord.end(), 0);
    std::shuffle(ord.begin(), ord.end(), rng);
    std::exponential_distribution<double> re(mu);
    for (int i = 0; i < m - 1; ++i)
      d(ord[i], ord[i + 1]) = cte + re(rng);
    std::geometric_distribution<int> geo(std::exp(-rho));
    for (int ii = 1; ii < m; ++ii) {
      int g = geo(rng);
      int nsel = ii - std::min(g, ii);
      for (int k = 0; k < nsel; ++k) {
        int j = std::uniform_int_distribution<int>(0, ii - 1)(rng);
        d(j, ii) = cte + re(rng);
      }
    }
    Eigen::MatrixXd sym = d + d.transpose();
    return sym;
  }

  std::pair<Eigen::MatrixXi, std::vector<int>>
  simulation(double mu, double nu, const Eigen::MatrixXd& D, int n,
             double tmax, std::mt19937& rng) {
    int m = D.cols();
    Eigen::MatrixXi X(n, m);
    std::vector<int> S(n);
    std::exponential_distribution<double> reMu(mu);
    for (int i = 0; i < n; ++i) {
      S[i] = std::uniform_int_distribution<int>(0, m - 1)(rng);
      double Ti = std::uniform_real_distribution<double>(0, tmax)(rng);
      Eigen::MatrixXd ditem = D;
      for (int a = 0; a < m; ++a)
        for (int b = 0; b < m; ++b)
          if (reMu(rng) < D(a, b)) ditem(a, b) = INF;
      Eigen::VectorXd dist = find_distances(ditem, S[i]);
      double mn = INF;
      for (int b = 0; b < m; ++b) { double v = dist[b] - Ti; if (v < mn) mn = v; }
      double survprob = std::exp(nu * std::min(mn, 0.0));
      for (int b = 0; b < m; ++b) {
        int present = (dist[b] < Ti) ? 1 : 0;
        int surv    = (unif(rng) < survprob) ? 1 : 0;
        X(i, b) = present & surv;
      }
    }
    return { X, S };
  }
};

// ===========================================================================
//  Export the MCMC output to plain-text files.
// ===========================================================================
void export_output(const std::vector<State>& hist,
                   const std::vector<int>&    mvthist,
                   const std::vector<double>& histalphas,
                   const std::vector<double>& histlkld,
                   const std::vector<double>& histess,
                   const std::vector<double>& histregfrac,
                   const std::string&         outdir  = ".",
                   const std::string&         prefix  = "chain",
                   int                        precision = 10) {
  auto open = [&](const std::string& name) {
    std::ofstream f(outdir + "/" + prefix + "_" + name + ".txt");
    if (!f) throw std::runtime_error("Cannot open file: " + name);
    f << std::setprecision(precision);
    return f;
  };

  const std::size_t Nsteps = hist.size();

  {
    std::ofstream fnu = open("nu");
    std::ofstream fmu = open("mu");
    for (const State& s : hist) { fnu << s.nu << "\n"; fmu << s.mu << "\n"; }
  }
  {
    std::ofstream fs = open("sources");
    for (const State& s : hist) {
      for (std::size_t i = 0; i < s.S.size(); ++i)
        fs << s.S[i] << (i + 1 < s.S.size() ? ' ' : '\n');
      if (s.S.empty()) fs << "\n";
    }
  }
  {
    std::ofstream fg = open("graph");
    if (Nsteps > 0) fg << "# dim " << hist[0].D.rows() << " " << hist[0].D.cols() << "\n";
    for (const State& s : hist) {
      const Eigen::MatrixXd& D = s.D;
      for (int i = 0; i < D.rows(); ++i)
        for (int j = 0; j < D.cols(); ++j)
          fg << D(i, j) << ((i == D.rows() - 1 && j == D.cols() - 1) ? '\n' : ' ');
    }
  }
  { std::ofstream fmvt = open("moves");  for (int v : mvthist)       fmvt << v << "\n"; }
  { std::ofstream fa   = open("alphas"); for (double v : histalphas) fa   << v << "\n"; }
  { std::ofstream fl   = open("lkld");   for (double v : histlkld)   fl   << v << "\n"; }
  { std::ofstream fe   = open("ess");    for (double v : histess)     fe  << (std::isfinite(v) ? v : std::nan("")) << "\n"; }
  { std::ofstream fr   = open("regfrac");for (double v : histregfrac) fr  << (std::isfinite(v) ? v : std::nan("")) << "\n"; }
}

// ===========================================================================
//  Read a plain CSV of binary (0/1) values.
// ===========================================================================
Eigen::MatrixXi read_binary_csv(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("Cannot open " + path);
  auto split = [](const std::string& line) {
    std::vector<std::string> out; std::string cur;
    for (char ch : line) {
      if (ch == ',' || ch == ';' || ch == '\t' || ch == ' ') {
        if (!cur.empty()) { out.push_back(cur); cur.clear(); }
      } else cur.push_back(ch);
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
  };
  std::string line;
  std::vector<std::vector<int>> rows;
  int lineno = 0;
  while (std::getline(f, line)) {
    ++lineno;
    if (line.find_first_not_of(" \t\r\n") == std::string::npos) continue;
    auto cells = split(line);
    std::vector<int> vals; vals.reserve(cells.size());
    for (size_t c = 0; c < cells.size(); ++c) {
      const std::string& s = cells[c];
      if      (s == "0") vals.push_back(0);
      else if (s == "1") vals.push_back(1);
      else throw std::runtime_error("Non-binary value '" + s + "' at line " +
             std::to_string(lineno) + ", column " + std::to_string(c + 1));
    }
    rows.push_back(std::move(vals));
  }
  int n = (int)rows.size();
  if (n == 0) throw std::runtime_error("Empty file: " + path);
  int m = (int)rows[0].size();
  for (int i = 0; i < n; ++i)
    if ((int)rows[i].size() != m)
      throw std::runtime_error("Row " + std::to_string(i + 1) + " has " +
        std::to_string(rows[i].size()) + " values, expected " + std::to_string(m));
  Eigen::MatrixXi M(n, m);
  for (int i = 0; i < n; ++i) for (int j = 0; j < m; ++j) M(i, j) = rows[i][j];
  return M;
}

// ===========================================================================
//  Program configuration + command-line parsing
// ===========================================================================
struct Config {
  std::string datafile;
  std::string name;
  bool        transpose  = false;
  int         nsub       = 200;            // ignored: full data always used
  int         nrep       = 5;
  int         niter      = 30000;
  int         niterfin   = 5000;
  int         Npatterns  = 50;
  int         ncores     = 16;
  double      backbone_frac       = 0.5;
  double      backbone_extra_frac = 0.1;
  double      is_boost            = 5.0;
  double      cpm_rho             = 0.99;
  double      rw_sd_mu            = 0.15;
  double      rw_sd_nu            = 0.15;
  double      priornu    = 1.0 / 0.3;
  double      priormu    = 1.0 / 0.3;
  double lambda_num = 1.0;
  double lambda_len = 1.0;

  std::string prior_graph_name = "exp_0.5";
  unsigned    seed       = 12345;
  std::string outdir     = ".";
  std::vector<double> probas = {1,1,1,10,5,5,0,0.1,0.1,0.1};
};

void export_config(const Config& cfg, const std::string& name,
                   const std::string& outdir, int nsub_actual, int nnodes) {
  std::string path = outdir + "/" + name + "_cfg.txt";
  std::ofstream f(path);
  if (!f) throw std::runtime_error("Cannot open config file: " + path);

  f << "# WaveModel configuration (re-readable with --config)\n";
  f << "# Generated: " << name << "\n\n";
  f << "# --- data ---\n";
  f << "datafile     = " << cfg.datafile << "\n";
  f << "transpose    = " << (cfg.transpose ? "true" : "false") << "\n";
  f << "# nsub ignored: full data always used (" << nsub_actual << " rows)\n";
  f << "nnodes       = " << nnodes << "\n\n";
  f << "# --- MCMC ---\n";
  f << "nrep         = " << cfg.nrep << "\n";
  f << "niter        = " << cfg.niter << "\n";
  f << "niterfin     = " << cfg.niterfin << "\n";
  f << "npatterns    = " << cfg.Npatterns << "\n";
  f << "ncores       = " << cfg.ncores << "\n";
  f << "backbonefrac = " << cfg.backbone_frac << "\n";
  f << "bbextrafrac  = " << cfg.backbone_extra_frac << "\n";
  f << "is_boost     = " << cfg.is_boost << "\n";
  f << "cpm_rho      = " << cfg.cpm_rho << "\n";
  f << "seed         = " << cfg.seed << "\n\n";
  f << "# --- priors ---\n";
  f << std::setprecision(10);
  f << "priornu      = " << cfg.priornu << "\n";
  f << "priormu      = " << cfg.priormu << "\n";
  f << "lambda_num   = " << cfg.lambda_num << "\n";
  f << "lambda_len   = " << cfg.lambda_len << "\n";
  f << "priorname    = " << cfg.prior_graph_name << "\n\n";
  f << "# --- moves ---\n";
  f << "probas       = ";
  for (size_t i = 0; i < cfg.probas.size(); ++i)
    f << cfg.probas[i] << (i + 1 < cfg.probas.size() ? "," : "\n");
  f << "rw_sd_nu     = " << cfg.rw_sd_nu << "\n";
  f << "rw_sd_mu     = " << cfg.rw_sd_mu << "\n\n";
  f << "# --- output ---\n";
  f << "name         = " << cfg.name << "\n";
  f << "outdir       = " << cfg.outdir << "\n";
}

static std::vector<double> parse_doubles(const std::string& s) {
  std::vector<double> v; std::stringstream ss(s); std::string tok;
  while (std::getline(ss, tok, ',')) if (!tok.empty()) v.push_back(std::stod(tok));
  return v;
}

static void print_help(const char* prog) {
  std::cout <<
    "Usage: " << prog << " --datafile PATH [options]\n"
    "  --datafile PATH          input CSV of 0/1 values     (REQUIRED)\n"
    "  --transpose              treat CSV as nodes x records (transpose it)\n"
    "  --nrep N                 number of replicate chains   (default 5)\n"
    "  --niter N                iterations per chain         (default 30000)\n"
    "  --name STR               run label in output filenames\n"
    "  --niterfin N             final iters (SMC)            (default 5000)\n"
    "  --npatterns N            importance-sampling points per row (default 50)\n"
    "  --backbone-frac F        registering patterns, fraction of npatterns (default 0.5; 0 = off)\n"
    "  --backbone-extra-frac F  prob. each non-tree edge added to a backbone (default 0.1)\n"
    "  --is-boost F             stratum-3 S->1 edge-inclusion boost c>=1 (default 5)\n"
    "  --cpm-rho F              correlated-PM correlation in [0,1) (default 0.99)\n"
    "  --rw_sd_mu X             log-scale RW step for mu      (default 0.15)\n"
    "  --rw_sd_nu X             log-scale RW step for nu      (default 0.15)\n"
    "  --ncores N               OpenMP threads               (default 16)\n"
    "  --priornu X              nu prior rate                (default 1/0.3)\n"
    "  --priormu X              mu prior rate                (default 1/0.3)\n"
  "--lambda-num X   per-edge presence tilt (Binomial p = X/(1+X))\n"
  "--lambda-len X   exponential rate on edge length\n"
    "  --priorname STR          label for output filename    (default exp_0.5)\n"
    "  --probas a,b,...,j       10 comma-separated weights\n"
    "  --seed N                 RNG seed                     (default 12345)\n"
    "  --outdir PATH            output directory             (default .)\n"
    "  --config FILE            load parameters from a cfg file (CLI flags override)\n"
    "  --help                   show this message\n";
}

static void read_config_file(const std::string& path, Config& c) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("Cannot open config file: " + path);
  std::string line;
  int lineno = 0;
  while (std::getline(f, line)) {
    ++lineno;
    auto hash = line.find('#');
    if (hash != std::string::npos) line = line.substr(0, hash);
    auto eq = line.find('=');
    if (eq == std::string::npos) continue;
    std::string key = line.substr(0, eq);
    std::string val = line.substr(eq + 1);
    auto trim = [](std::string& s) {
      size_t a = s.find_first_not_of(" \t\r\n");
      size_t b = s.find_last_not_of(" \t\r\n");
      if (a == std::string::npos) { s.clear(); return; }
      s = s.substr(a, b - a + 1);
    };
    trim(key); trim(val);
    if (key.empty() || val.empty()) continue;

    if      (key == "datafile")     c.datafile            = val;
    else if (key == "transpose")    c.transpose           = (val == "true" || val == "1");
    else if (key == "nsub")         c.nsub                = std::stoi(val);  // ignored
    else if (key == "nrep")         c.nrep                = std::stoi(val);
    else if (key == "niter")        c.niter               = std::stoi(val);
    else if (key == "niterfin")     c.niterfin            = std::stoi(val);
    else if (key == "npatterns")    c.Npatterns           = std::stoi(val);
    else if (key == "ncores")       c.ncores              = std::stoi(val);
    else if (key == "backbonefrac") c.backbone_frac       = std::stod(val);
    else if (key == "bbextrafrac")  c.backbone_extra_frac = std::stod(val);
    else if (key == "is_boost")     c.is_boost            = std::stod(val);
    else if (key == "cpm_rho")      c.cpm_rho             = std::stod(val);
    else if (key == "rw_sd_mu")     c.rw_sd_mu            = std::stod(val);
    else if (key == "rw_sd_nu")     c.rw_sd_nu            = std::stod(val);
    else if (key == "priornu")      c.priornu             = std::stod(val);
    else if (key == "priormu")      c.priormu             = std::stod(val);
    else if (key == "lambda_num") c.lambda_num = std::stod(val);
    else if (key == "lambda_len") c.lambda_len = std::stod(val);
    else if (key == "priorname")    c.prior_graph_name    = val;
    else if (key == "probas")       c.probas              = parse_doubles(val);
    else if (key == "seed")         c.seed                = (unsigned)std::stoul(val);
    else if (key == "name")         c.name                = val;
    else if (key == "outdir")       c.outdir              = val;
    else if (key == "nnodes")       { /* informational */ }
    else std::cerr << "Warning: unknown config key '" << key
                   << "' at line " << lineno << " (ignored)\n";
  }
}

static Config parse_args(int argc, char** argv) {
  Config c;
  auto need = [&](int& i) -> std::string {
    if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + argv[i]);
    return argv[++i];
  };

  for (int i = 1; i < argc; ++i)
    if (std::string(argv[i]) == "--config") {
      if (i + 1 >= argc) throw std::runtime_error("missing value for --config");
      read_config_file(argv[i + 1], c);
    }

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if      (a == "--help")       { print_help(argv[0]); std::exit(0); }
    else if (a == "--config")     { ++i; }
    else if (a == "--datafile")   c.datafile   = need(i);
    else if (a == "--transpose")  c.transpose  = true;
    else if (a == "--nsub")       c.nsub       = std::stoi(need(i));  // ignored
    else if (a == "--nrep")       c.nrep       = std::stoi(need(i));
    else if (a == "--niter")      c.niter      = std::stoi(need(i));
    else if (a == "--niterfin")   c.niterfin   = std::stoi(need(i));
    else if (a == "--npatterns")  c.Npatterns  = std::stoi(need(i));
    else if (a == "--ncores")     c.ncores     = std::stoi(need(i));
    else if (a == "--priornu")    c.priornu    = std::stod(need(i));
    else if (a == "--priormu")    c.priormu    = std::stod(need(i));
    else if (a == "--lambda-num") c.lambda_num = std::stod(need(i));
    else if (a == "--lambda-len") c.lambda_len = std::stod(need(i));
    else if (a == "--name")       c.name       = need(i);
    else if (a == "--priorname")  c.prior_graph_name = need(i);
    else if (a == "--probas")     c.probas     = parse_doubles(need(i));
    else if (a == "--seed")       c.seed       = (unsigned)std::stoul(need(i));
    else if (a == "--outdir")     c.outdir     = need(i);
    else if (a == "--backbone-frac")       c.backbone_frac       = std::stod(need(i));
    else if (a == "--backbone-extra-frac") c.backbone_extra_frac = std::stod(need(i));
    else if (a == "--is-boost")            c.is_boost            = std::stod(need(i));
    else if (a == "--cpm-rho")             c.cpm_rho             = std::stod(need(i));
    else if (a == "--rw_sd_mu")            c.rw_sd_mu            = std::stod(need(i));
    else if (a == "--rw_sd_nu")            c.rw_sd_nu            = std::stod(need(i));
    else throw std::runtime_error("unknown option: " + a);
  }

  if (c.datafile.empty()) throw std::runtime_error("--datafile is required");
  if (c.probas.size() != 10)
    throw std::runtime_error("--probas must have exactly 10 comma-separated values");
  return c;
}

// ===========================================================================
//  main
// ===========================================================================
int main(int argc, char** argv) {
  Config cfg;
  try { cfg = parse_args(argc, argv); }
  catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n\n"; print_help(argv[0]); return 1;
  }

  Eigen::MatrixXi Mraw;
  try { Mraw = read_binary_csv(cfg.datafile); }
  catch (const std::exception& e) { std::cerr << "Error reading data: " << e.what() << "\n"; return 1; }
  Eigen::MatrixXi Datafull = cfg.transpose ? Mraw.transpose() : Mraw;

  // Always use the FULL data set, in natural CSV order (no subsample/shuffle).
  Eigen::MatrixXi Data = Datafull;
  int nsub = Data.rows();

  std::vector<double> probas = cfg.probas;
  double tot = std::accumulate(probas.begin(), probas.end(), 0.0);
  for (double& p : probas) p /= tot;

  double lambda_num = cfg.lambda_num;
  double lambda_len = cfg.lambda_len;
  auto prior_graph = [lambda_num, lambda_len](const Eigen::MatrixXd& D) {
    double L = 0.0; int n = 0; int m = D.cols();
    for (int i = 0; i < m; ++i)
      for (int j = i + 1; j < m; ++j)                      // single count
        if (D(i, j) != 0.0 && std::isfinite(D(i, j))) { L += D(i, j); ++n; }
    // normalizer -nmax*log(1+lambda_num) omitted: cancels in MH ratio
    return n * std::log(lambda_num) + n * std::log(lambda_len) - lambda_len * L;
  };


  WaveModelMCMC sampler(Data, cfg.Npatterns, cfg.ncores,
                        cfg.priornu, cfg.priormu, prior_graph, cfg.seed);
  sampler.is_backbone_frac       = cfg.backbone_frac;
  sampler.is_backbone_extra_frac = cfg.backbone_extra_frac;
  sampler.is_boost               = cfg.is_boost;
  sampler.cpm_rho                = cfg.cpm_rho;
  sampler.rw_sd_mu               = cfg.rw_sd_mu;
  sampler.rw_sd_nu               = cfg.rw_sd_nu;

  std::time_t t = std::time(nullptr);
  char buf[64];
  std::strftime(buf, sizeof(buf), "%Y-%m-%d_%H-%M-%S", std::localtime(&t));
  std::string name = (cfg.name.empty() ? "run" : cfg.name)
                   + "_" + std::string(buf)
                   + "_" + std::to_string(cfg.niter)
                   + "_" + cfg.prior_graph_name;

  try {
    export_config(cfg, name, cfg.outdir, nsub, Data.cols());
    std::cout << "Config saved to: " << cfg.outdir << "/" << name << "_cfg.txt\n";
  } catch (const std::exception& e) {
    std::cerr << "Warning: could not write config file: " << e.what() << "\n";
  }

  std::cout << "Running " << cfg.nrep << " replicate(s), " << cfg.niter
            << " iterations, " << nsub << " data rows, " << Data.cols()
            << " nodes, " << cfg.ncores << " threads.\n";

  for (int rep = 0; rep < cfg.nrep; ++rep) {
    std::cout << "=== replicate " << rep << " ===\n";
    std::vector<int>    mvt;
    std::vector<double> alphas, lkld, ess, regfrac;
    auto hist = sampler.gibbstot(cfg.niter, probas, mvt, alphas, lkld, ess, regfrac);
    export_output(hist, mvt, alphas, lkld, ess, regfrac,
                  cfg.outdir, name + "_rep" + std::to_string(rep));
  }

  std::cout << "Done. Output prefix: " << name << "\n";
  return 0;
}

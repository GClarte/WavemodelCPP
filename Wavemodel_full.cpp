// wavemodel_full.cpp
//
// Object-oriented C++ port of the Wavemodel MCMC, with all parameters
// exposed as command-line options.
//
// Input: a plain CSV of binary (0/1) values, no header, no row/column names.
//
// Dependencies: Eigen (header-only), OpenMP.
//
// Compile:
//   g++ -O3 -fopenmp -I "$HOME/eigen" wavemodel_full.cpp -o wavemodel
//
// Run (small test):
//   mkdir -p results
//   ./wavemodel --datafile mydata.csv --nsub 20 --niter 50 --nrep 1 \
//               --ncores 2 --outdir results
//
// Full run:
//   ./wavemodel --datafile mydata.csv --niter 30000 --nrep 5 --ncores 16 \
//               --priornu 3.3333 --priormu 3.3333                        \
//               --priorgraph 0.5 --priorname exp_0.5                     \
//               --probas 1,1,1,10,5,5,0,0.1,0.1,0.1 --outdir results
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

#ifdef _OPENMP
#include <omp.h>
#endif

static constexpr double INF = std::numeric_limits<double>::infinity();

// ===========================================================================
//  State of the MCMC chain
// ===========================================================================
struct State {
  Eigen::MatrixXd D;      // symmetric graph / distance matrix (0 == no edge)
  std::vector<int> S;     // source of each data row (0-indexed)
  double nu;              // survival rate parameter
  double mu;              // disappearance rate parameter
};

// Return value of a graph-proposal move
struct GraphProposal {
  Eigen::MatrixXd D;
  double jac;             // (log) Jacobian / proposal correction
};

// Result of one Gibbs step
struct StepResult {
  State  state;
  int    mvt;             // signed move id (as in the R 'zut*step')
  double alpha;
  double lkld_step;
};

// ===========================================================================
//  Small numeric helpers
// ===========================================================================
static double logSumExp(const std::vector<double>& x) {
  double m = -INF;
  for (double v : x) if (v > m) m = v;
  if (std::isinf(m)) return m;                // all -inf -> -inf ; +inf -> +inf
  double s = 0.0;
  for (double v : x) s += std::exp(v - m);
  return m + std::log(s);
}

static double vecSum(const std::vector<double>& x) {
  return std::accumulate(x.begin(), x.end(), 0.0);
}

// ===========================================================================
//  Pure graph / likelihood routines (no chain state needed)
// ===========================================================================

// Dijkstra shortest paths from source S (directed, 0 == no edge).
static Eigen::VectorXd find_distances(const Eigen::MatrixXd& D, int S) {
  int n = D.cols();
  Eigen::MatrixXd Dt = D;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      if (Dt(i, j) == 0) Dt(i, j) = INF;
      for (int i = 0; i < n; ++i) Dt(i, i) = 0.0;
      
      Eigen::VectorXd dist = Dt.row(S).transpose();
      std::vector<char> visited(n, 0);
      visited[S] = 1;
      for (int it = 1; it < n; ++it) {
        int qui = -1; double best = INF;
        for (int j = 0; j < n; ++j)
          if (!visited[j] && dist[j] < best) { best = dist[j]; qui = j; }
          if (qui == -1) break;
          visited[qui] = 1;
          for (int j = 0; j < n; ++j)
            dist[j] = std::min(dist[j], Dt(qui, j) + dist[qui]);
      }
      return dist;
}

// Returns {sum(int_R), sum(int_Q)} of the polynomial integrals.
static std::pair<double, double>
  polynoms_computations(const Eigen::VectorXi& Data, const Eigen::VectorXd& dist,
                        int Si, double nu) {
    int n = dist.size();
    std::vector<double> distemp;
    std::vector<int>    datatemp;
    for (int i = 0; i < n; ++i)
      if (dist[i] != 0 && !std::isinf(dist[i])) {
        distemp.push_back(dist[i]);
        datatemp.push_back(Data[i]);
      }
      int L    = (int)distemp.size();
      int nrow = L + 1;
      int nR   = L + 2;
      
      Eigen::MatrixXd R = Eigen::MatrixXd::Zero(nrow, nR);
      Eigen::MatrixXd Q = Eigen::MatrixXd::Zero(nrow, nR);
      
      std::vector<int> ord(L);
      std::iota(ord.begin(), ord.end(), 0);
      std::sort(ord.begin(), ord.end(),
                [&](int a, int b) { return distemp[a] < distemp[b]; });
      
      R(0, 0) = 1; R(0, 1) = -1;
      if (Data[Si] == 1) { Q(0, 0) = 0; Q(0, 1) = 1; }
      else               { Q(0, 0) = 1; Q(0, 1) = -1; }
      
      for (int i = 0; i < L; ++i) {
        double d  = distemp[ord[i]];
        double fR = -std::exp(nu * d);
        for (int c = 1; c < nR; ++c) R(i + 1, c) = R(i, c - 1) * fR;
        for (int c = 0; c < nR; ++c) R(i + 1, c) += R(i, c);
        
        double fQ = (1.0 - 2.0 * (datatemp[ord[i]] == 0)) * std::exp(nu * d);
        for (int c = 1; c < nR; ++c) Q(i + 1, c) = Q(i, c - 1) * fQ;
        if (datatemp[ord[i]] == 0)
          for (int c = 0; c < nR; ++c) Q(i + 1, c) += Q(i, c);
      }
      
      std::vector<double> boundsR(nR);
      boundsR[0] = 1.0;
      for (int i = 0; i < L; ++i) boundsR[i + 1] = std::exp(-nu * distemp[ord[i]]);
      boundsR[nR - 1] = 0.0;
      
      double maxdistData = -INF;
      for (int i = 0; i < n; ++i)
        if (Data[i] == 1 && dist[i] > maxdistData) maxdistData = dist[i];
        double boundQ = std::exp(-nu * maxdistData);
        
        double sum_int_R = 0.0, sum_int_Q = 0.0;
        for (int r = 0; r < nrow; ++r) {
          double accR = 0.0, accQ = 0.0;
          double bLow = boundsR[r], bHigh = boundsR[r + 1];
          for (int kk = 0; kk < nR - 1; ++kk) {
            int p = kk + 1;
            double diff = std::pow(bHigh, p) - std::pow(bLow, p);
            double Rbis =  R(r, kk + 1) / (p * nu);   // = -(-R)/j/nu
            double Qbis = -Q(r, kk + 1) / (p * nu);
            accR += Rbis * diff;
            accQ += Qbis * diff;
          }
          sum_int_R += accR;
          if (bHigh < boundQ) sum_int_Q += accQ;
        }
        return { sum_int_R, sum_int_Q };
  }

// Likelihood of a single pattern.
static double lkld_computation_part(const Eigen::VectorXi& Data,
                                    const Eigen::MatrixXd& G, int S, double nu) {
  Eigen::VectorXd dist = find_distances(G, S);
  for (int i = 0; i < Data.size(); ++i)
    if (Data[i] == 1 && std::isinf(dist[i])) return 0.0;
    auto s = polynoms_computations(Data, dist, S, nu);
    return s.second / s.first;      // sum(int_Q) / sum(int_R)
}

// ===========================================================================
//  MCMC sampler
// ===========================================================================
class WaveModelMCMC {
public:
  Eigen::MatrixXi Data;          // n x m binary observations
  int    N;                      // number of importance patterns
  int    ncores;
  double priornu, priormu;
  std::function<double(const Eigen::MatrixXd&)> priorgraph;   // log-prior of a graph
  std::vector<std::mt19937> rngs;   // one RNG per thread
  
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
  
  // -----------------------------------------------------------------------
  //  Pseudo-marginal likelihood of one data row (imports random patterns).
  // -----------------------------------------------------------------------
  double lkld_computation_data_part(const Eigen::VectorXi& row,
                                    const Eigen::MatrixXd& G, int S,
                                    double mu, double nu,
                                    std::mt19937& rng) const {
    int m = G.cols();
    std::vector<std::pair<int, int>> edges;
    double edgeSum = 0.0;
    for (int i = 0; i < m; ++i)
      for (int j = 0; j < m; ++j)
        if (G(i, j) != 0) {
          edges.push_back({ i, j });
          if (!std::isinf(G(i, j))) edgeSum += G(i, j);
        }
        double prob_all  = -mu * edgeSum;
        int    totalEdge = (int)edges.size();
        std::uniform_real_distribution<double> u01(0, 1);
        
        double sumKK = 0.0;
        for (int s = 0; s < N; ++s) {
          Eigen::MatrixXd Gs = Eigen::MatrixXd::Zero(m, m);
          std::vector<std::pair<int, int>> selected;
          for (auto& e : edges) {
            double p = std::exp(-mu * G(e.first, e.second)); // Inf -> 0
            if (u01(rng) < p) {
              Gs(e.first, e.second) = G(e.first, e.second);
              selected.push_back(e);
            }
          }
          if ((int)selected.size() == totalEdge && totalEdge > 0) {
            int idx = std::uniform_int_distribution<int>(0, selected.size() - 1)(rng);
            Gs(selected[idx].first, selected[idx].second) = 0;
          }
          sumKK += lkld_computation_part(row, Gs, S, nu);
        }
        double meanKK = sumKK / N;
        double KKbis  = lkld_computation_part(row, G, S, nu);
        
        double t1 = std::log(meanKK) + std::log1p(-std::exp(prob_all));
        double t2 = prob_all + std::log(KKbis);
        double res = logSumExp({ t1, t2 });
        if (res == 0.0)                       return logSumExp({ std::log(meanKK), t2 });
        if (std::isinf(res) && res > 0)       return 10000.0;
        return res;
  }
  
  // Log-likelihood of every data row for a fixed source vector.
  std::vector<double> loglkld_all_rows(const Eigen::MatrixXd& G,
                                       const std::vector<int>& S,
                                       double mu, double nu) {
    int n = Data.rows();
    std::vector<double> out(n);
#pragma omp parallel for num_threads(ncores)
    for (int i = 0; i < n; ++i) {
      int tid = 0;
#ifdef _OPENMP
      tid = omp_get_thread_num();
#endif
      Eigen::VectorXi row = Data.row(i).transpose();
      out[i] = lkld_computation_data_part(row, G, S[i], mu, nu, rngs[tid]);
    }
    return out;
  }
  
  // Matrix n x m of log-likelihoods for every candidate source.
  Eigen::MatrixXd loglkld_matrix(const Eigen::MatrixXd& G, double mu, double nu) {
    int n = Data.rows(), m = Data.cols();
    Eigen::MatrixXd M(n, m);
#pragma omp parallel for num_threads(ncores)
    for (int y = 0; y < n; ++y) {
      int tid = 0;
#ifdef _OPENMP
      tid = omp_get_thread_num();
#endif
      Eigen::VectorXi row = Data.row(y).transpose();
      for (int x = 0; x < m; ++x)
        M(y, x) = lkld_computation_data_part(row, G, x, mu, nu, rngs[tid]);
    }
    return M;
  }
  
  // -----------------------------------------------------------------------
  //  Graph moves
  // -----------------------------------------------------------------------
  bool test_graph(const Eigen::MatrixXd& D) const {
    int m = D.cols();
    for (int i = 0; i < m; ++i) {
      if (D(i, i) != 0) return false;
      for (int j = 0; j < m; ++j) if (D(i, j) != D(j, i)) return false;
    }
    Eigen::VectorXd dist = find_distances(D, 0);
    for (int i = 0; i < m; ++i) if (std::isinf(dist[i])) return false;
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
    
    if ((int)qui.size() < 2) {                        // must add
      double x = rexp(rng);
      std::vector<int> cand;
      for (int j = 0; j < n; ++j) if (d(i, j) == 0 && j != i) cand.push_back(j);
      int j = cand[std::uniform_int_distribution<int>(0, cand.size() - 1)(rng)];
      double w = rexp(rng);
      dp(i, j) = w; dp(j, i) = w;
      jac = x + std::log((double)(n - 1)) - std::log(2.0);
    } else if ((int)qui.size() > n - 2) {             // must remove
      std::vector<int> zut;
      for (int q : qui) if (degree(q) > 1) zut.push_back(q);
      if (zut.empty()) return { d, 0.0 };
      int j = zut[std::uniform_int_distribution<int>(0, zut.size() - 1)(rng)];
      jac = std::log((double)n) - d(i, j);
      dp(i, j) = 0; dp(j, i) = 0;
    } else {
      int act = std::uniform_int_distribution<int>(1, 2)(rng);
      if (act == 1) {                               // add
        double x = rexp(rng);
        std::vector<int> zeros;
        for (int k = 0; k < n; ++k) if (d(i, k) == 0) zeros.push_back(k);
        int j = zeros[std::uniform_int_distribution<int>(0, zeros.size() - 1)(rng)];
        double w = rexp(rng);
        dp(i, j) = w; dp(j, i) = w;
        int nzeros = (int)zeros.size();
        int newdeg = 0; for (int k = 0; k < n; ++k) if (dp(i, k) != 0) ++newdeg;
        jac = x + std::log((double)(n - nzeros)) - std::log((double)newdeg);
      } else {                                      // remove
        std::vector<int> zut;
        for (int q : qui) if (degree(q) > 1) zut.push_back(q);
        if (zut.empty()) return { d, 0.0 };
        int j = zut[std::uniform_int_distribution<int>(0, zut.size() - 1)(rng)];
        jac = std::log((double)qui.size()) - d(i, j)
          - std::log((double)qui.size() - 1);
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
  
  // Source proposal: pick a random neighbour; returns (proposal, degree-ratio).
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
  //  One Gibbs-within-MCMC step (10 possible moves, chosen from 'probas').
  // -----------------------------------------------------------------------
  StepResult gibbstep(const State& st, const std::vector<double>& probas) {
    const Eigen::MatrixXd& D = st.D;
    double nu = st.nu, mu = st.mu;
    const std::vector<int>& Sources = st.S;
    
    int step = sample_categorical(rngs[0], probas) + 1;   // 1..10
    int zut = -1;
    Eigen::MatrixXd Dfin = D;
    double finnu = nu, finmu = mu, alpha = -2.0, lkld_step = std::nan("");
    std::vector<int> Sourcefin = Sources;
    
    auto propose = [&](int s) {
      if (s == 1 || s == 4) return step_graphe_1(D, rngs[0]);
      if (s == 2 || s == 5) return step_graphe_2(D, rngs[0]);
      return step_graphe_3(D, rngs[0]);
    };
    
    if (step >= 1 && step <= 3) {                     // edge move only
      GraphProposal V = propose(step);
      if (test_graph(V.D)) {
        auto VV  = loglkld_all_rows(V.D, Sources, mu, nu);
        auto VV2 = loglkld_all_rows(D,   Sources, mu, nu);
        double s1 = vecSum(VV), s2 = vecSum(VV2);
        alpha = -V.jac + s1 - s2 + priorgraph(V.D) - priorgraph(D);
        lkld_step = s2;
        if (std::log(unif(rngs[0])) < alpha) { Dfin = V.D; zut = 1; lkld_step = s1; }
      } else zut = -10;
    }
    else if (step >= 4 && step <= 6) {                // joint edge/source score
      GraphProposal V = propose(step);
      if (test_graph(V.D)) {
        Eigen::MatrixXd M1 = loglkld_matrix(V.D, mu, nu);
        Eigen::MatrixXd M2 = loglkld_matrix(D,   mu, nu);
        double s1 = M1.rowwise().sum().sum();
        double s2 = M2.rowwise().sum().sum();
        alpha = -s2 + s1 - V.jac + priorgraph(V.D) - priorgraph(D);
        lkld_step = s2;
        if (std::log(unif(rngs[0])) < alpha) { Dfin = V.D; zut = 1; lkld_step = s1; }
      } else zut = -10;
    }
    else if (step == 7) {                             // MH move on sources
      auto Vp  = step_source(Sources, D, rngs[0]);
      auto VV  = loglkld_all_rows(D, Vp.first, mu, nu);
      auto VV2 = loglkld_all_rows(D, Sources,  mu, nu);
      for (size_t i = 0; i < Sources.size(); ++i) {
        double a = std::log(unif(rngs[0]));
        if (a <= (-VV2[i] + VV[i] + std::log(Vp.second[i])))
          Sourcefin[i] = Vp.first[i];
      }
      alpha = -1;
    }
    else if (step == 8) {                             // Gibbs sample sources
      Eigen::MatrixXd M = loglkld_matrix(D, mu, nu);
      for (size_t y = 0; y < Sources.size(); ++y) {
        Eigen::VectorXd row = M.row(y);
        double mx = row.maxCoeff();
        std::vector<double> w(row.size());
        for (int x = 0; x < row.size(); ++x) w[x] = std::exp(row[x] - mx);
        Sourcefin[y] = sample_categorical(rngs[0], w);
      }
      alpha = -1;
    }
    else if (step == 9) {                             // update nu (prior proposal)
      double newnu = std::exponential_distribution<double>(priornu)(rngs[0]);
      auto VV  = loglkld_all_rows(D, Sources, mu, newnu);
      auto VV2 = loglkld_all_rows(D, Sources, mu, nu);
      alpha = vecSum(VV) - vecSum(VV2);
      if (std::log(unif(rngs[0])) <= alpha) { finnu = newnu; zut = 1; }
    }
    else if (step == 10) {                            // update mu (prior proposal)
      double newmu = std::exponential_distribution<double>(priormu)(rngs[0]);
      auto VV  = loglkld_all_rows(D, Sources, newmu, nu);
      auto VV2 = loglkld_all_rows(D, Sources, mu,    nu);
      alpha = vecSum(VV) - vecSum(VV2);
      if (std::log(unif(rngs[0])) <= alpha) { finmu = newmu; zut = 1; }
    }
    
    StepResult r;
    r.state = State{ Dfin, Sourcefin, finnu, finmu };
    r.mvt = zut * step;
    r.alpha = alpha;
    r.lkld_step = lkld_step;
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
    for (int i = 0; i < m; ++i)                       // symmetrise (copy lower->upper)
      for (int j = i + 1; j < m; ++j) D(i, j) = D(j, i);
    double nu = std::exponential_distribution<double>(priornu)(rngs[0]);
    double mu = std::exponential_distribution<double>(priormu)(rngs[0]);
    return State{ D, S, nu, mu };
  }
  
  std::vector<State> gibbstot(int Nsteps, const std::vector<double>& probas,
                              std::vector<int>& mvthist,
                              std::vector<double>& histalphas,
                              std::vector<double>& histlkld) {
    State s = init_state();
    std::vector<State> hist;
    hist.reserve(Nsteps);
    for (int j = 0; j < Nsteps; ++j) {
      StepResult r = gibbstep(s, probas);
      mvthist.push_back(r.mvt);
      histalphas.push_back(r.alpha);
      histlkld.push_back(r.lkld_step);
      s = r.state;
      hist.push_back(s);
    }
    return hist;
  }
  
  // Lightweight version: only returns the final state (used by SMC).
  State gibbstotlight(State s, int Nsteps, const std::vector<double>& probas) {
    for (int j = 0; j < Nsteps; ++j) s = gibbstep(s, probas).state;
    return s;
  }
  
  // -----------------------------------------------------------------------
  //  Data-generating utilities (generate_graph / simulation)
  // -----------------------------------------------------------------------
  Eigen::MatrixXd generate_graph(int m, double rho, double mu, double cte,
                                 std::mt19937& rng) {
    Eigen::MatrixXd d = Eigen::MatrixXd::Zero(m, m);
    std::vector<int> ord(m); std::iota(ord.begin(), ord.end(), 0);
    std::shuffle(ord.begin(), ord.end(), rng);
    std::exponential_distribution<double> re(mu);
    for (int i = 0; i < m - 1; ++i)                   // spanning path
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
            double survprob = std::exp(nu * std::min(mn, 0.0));   // scalar (as in R)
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
//  Export the MCMC output to a set of plain-text files.
// ===========================================================================
void export_output(const std::vector<State>& hist,
                   const std::vector<int>&    mvthist,
                   const std::vector<double>& histalphas,
                   const std::vector<double>& histlkld,
                   const std::string&         outdir  = ".",
                   const std::string&         prefix  = "chain",
                   int                        precision = 10)
{
  auto open = [&](const std::string& name) {
    std::ofstream f(outdir + "/" + prefix + "_" + name + ".txt");
    if (!f) throw std::runtime_error("Cannot open file: " + name);
    f << std::setprecision(precision);
    return f;
  };
  
  const std::size_t Nsteps = hist.size();
  
  // --- scalar parameter chains: nu and mu ---------------------------------
  {
    std::ofstream fnu = open("nu");
    std::ofstream fmu = open("mu");
    for (const State& s : hist) {
      fnu << s.nu << "\n";
      fmu << s.mu << "\n";
    }
  }
  
  // --- sources: one line per step, space-separated ------------------------
  {
    std::ofstream fs = open("sources");
    for (const State& s : hist) {
      for (std::size_t i = 0; i < s.S.size(); ++i)
        fs << s.S[i] << (i + 1 < s.S.size() ? ' ' : '\n');
      if (s.S.empty()) fs << "\n";
    }
  }
  
  // --- graph: one line per step, D flattened row-major --------------------
  {
    std::ofstream fg = open("graph");
    if (Nsteps > 0) fg << "# dim " << hist[0].D.rows() << " "
                       << hist[0].D.cols() << "\n";
    for (const State& s : hist) {
      const Eigen::MatrixXd& D = s.D;
      for (int i = 0; i < D.rows(); ++i)
        for (int j = 0; j < D.cols(); ++j)
          fg << D(i, j)
             << ((i == D.rows() - 1 && j == D.cols() - 1) ? '\n' : ' ');
    }
  }
  
  // --- diagnostics --------------------------------------------------------
  {
    std::ofstream fmvt = open("moves");
    for (int v : mvthist) fmvt << v << "\n";
  }
  {
    std::ofstream fa = open("alphas");
    for (double v : histalphas) fa << v << "\n";
  }
  {
    std::ofstream fl = open("lkld");
    for (double v : histlkld) fl << v << "\n";
  }
}

// ===========================================================================
//  Read a plain CSV of binary (0/1) values: no header, no row/col names.
//  Separator may be comma, semicolon, tab, or whitespace.
// ===========================================================================
Eigen::MatrixXi read_binary_csv(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("Cannot open " + path);
  
  auto split = [](const std::string& line) {
    std::vector<std::string> out;
    std::string cur;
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
    if (line.find_first_not_of(" \t\r\n") == std::string::npos) continue; // blank
    auto cells = split(line);
    std::vector<int> vals;
    vals.reserve(cells.size());
    for (size_t c = 0; c < cells.size(); ++c) {
      const std::string& s = cells[c];
      if      (s == "0") vals.push_back(0);
      else if (s == "1") vals.push_back(1);
      else throw std::runtime_error(
          "Non-binary value '" + s + "' at line " + std::to_string(lineno) +
            ", column " + std::to_string(c + 1) + " (expected 0 or 1)");
    }
    rows.push_back(std::move(vals));
  }
  
  int n = (int)rows.size();
  if (n == 0) throw std::runtime_error("Empty file: " + path);
  int m = (int)rows[0].size();
  for (int i = 0; i < n; ++i)
    if ((int)rows[i].size() != m)
      throw std::runtime_error("Row " + std::to_string(i + 1) + " has " +
                               std::to_string(rows[i].size()) + " values, expected " +
                               std::to_string(m));
    
    Eigen::MatrixXi M(n, m);
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < m; ++j) M(i, j) = rows[i][j];
    return M;
}

// ===========================================================================
//  Program configuration + command-line parsing
// ===========================================================================
struct Config {
  std::string datafile;                  // REQUIRED (no default)
  bool        transpose  = false;        // set true if CSV is nodes x records
  int         nsub       = 200;          // subsample rows; 0 = all
  int         nrep       = 5;
  int         niter      = 30000;
  int         niterfin   = 5000;         // (SMC only, kept for completeness)
  int         Npatterns  = 50;           // importance-sampling patterns
  int         ncores     = 16;           // OpenMP threads
  double      priornu    = 1.0 / 0.3;
  double      priormu    = 1.0 / 0.3;
  double      prior_graph_coef = 0.5;    // 0.5*sum(D==0)
  std::string prior_graph_name = "exp_0.5";
  unsigned    seed       = 12345;
  std::string outdir     = ".";
  std::vector<double> probas = {1,1,1,10,5,5,0,0.1,0.1,0.1};
};

static std::vector<double> parse_doubles(const std::string& s) {
  std::vector<double> v;
  std::stringstream ss(s);
  std::string tok;
  while (std::getline(ss, tok, ',')) if (!tok.empty()) v.push_back(std::stod(tok));
  return v;
}

static void print_help(const char* prog) {
  std::cout <<
    "Usage: " << prog << " --datafile PATH [options]\n"
    "  --datafile PATH          input CSV of 0/1 values     (REQUIRED)\n"
    "  --transpose              treat CSV as nodes x records (transpose it)\n"
    "  --nsub N                 subsample this many rows     (default 200; 0 = all)\n"
    "  --nrep N                 number of replicate chains   (default 5)\n"
    "  --niter N                iterations per chain         (default 30000)\n"
    "  --niterfin N             final iters (SMC)            (default 5000)\n"
    "  --npatterns N            importance patterns          (default 50)\n"
    "  --ncores N               OpenMP threads               (default 16)\n"
    "  --priornu X              nu prior rate                (default 1/0.3)\n"
    "  --priormu X              mu prior rate                (default 1/0.3)\n"
    "  --priorgraph X           coef in X*sum(D==0)          (default 0.5)\n"
    "  --priorname STR          label for output filename    (default exp_0.5)\n"
    "  --probas a,b,...,j       10 comma-separated weights   (default 1,1,1,10,5,5,0,0.1,0.1,0.1)\n"
    "  --seed N                 RNG seed                     (default 12345)\n"
    "  --outdir PATH            output directory             (default .)\n"
    "  --help                   show this message\n";
}

static Config parse_args(int argc, char** argv) {
  Config c;
  auto need = [&](int& i) -> std::string {
    if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + argv[i]);
    return argv[++i];
  };
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if      (a == "--help")       { print_help(argv[0]); std::exit(0); }
    else if (a == "--datafile")   c.datafile   = need(i);
    else if (a == "--transpose")  c.transpose  = true;
    else if (a == "--nsub")       c.nsub       = std::stoi(need(i));
    else if (a == "--nrep")       c.nrep       = std::stoi(need(i));
    else if (a == "--niter")      c.niter      = std::stoi(need(i));
    else if (a == "--niterfin")   c.niterfin   = std::stoi(need(i));
    else if (a == "--npatterns")  c.Npatterns  = std::stoi(need(i));
    else if (a == "--ncores")     c.ncores     = std::stoi(need(i));
    else if (a == "--priornu")    c.priornu    = std::stod(need(i));
    else if (a == "--priormu")    c.priormu    = std::stod(need(i));
    else if (a == "--priorgraph") c.prior_graph_coef = std::stod(need(i));
    else if (a == "--priorname")  c.prior_graph_name = need(i);
    else if (a == "--probas")     c.probas     = parse_doubles(need(i));
    else if (a == "--seed")       c.seed       = (unsigned)std::stoul(need(i));
    else if (a == "--outdir")     c.outdir     = need(i);
    else throw std::runtime_error("unknown option: " + a);
  }
  if (c.datafile.empty())
    throw std::runtime_error("--datafile is required");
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
    std::cerr << "Error: " << e.what() << "\n\n";
    print_help(argv[0]);
    return 1;
  }
  
  std::mt19937 gen(cfg.seed);
  
  // ---- read + prepare data ----------------------------------------------
  Eigen::MatrixXi Mraw;
  try { Mraw = read_binary_csv(cfg.datafile); }
  catch (const std::exception& e) {
    std::cerr << "Error reading data: " << e.what() << "\n";
    return 1;
  }
  // MCMC wants rows = records (observations), cols = nodes (graph vertices).
  // Use --transpose if your file is stored nodes x records.
  Eigen::MatrixXi Datafull = cfg.transpose ? Mraw.transpose() : Mraw;
  
  int nfull = Datafull.rows();
  int nsub  = (cfg.nsub <= 0) ? nfull : std::min(cfg.nsub, nfull);
  std::vector<int> idx(nfull);
  std::iota(idx.begin(), idx.end(), 0);
  std::shuffle(idx.begin(), idx.end(), gen);
  idx.resize(nsub);
  
  Eigen::MatrixXi Data(nsub, Datafull.cols());
  for (int i = 0; i < nsub; ++i) Data.row(i) = Datafull.row(idx[i]);
  
  // ---- normalise probas --------------------------------------------------
  std::vector<double> probas = cfg.probas;
  double tot = std::accumulate(probas.begin(), probas.end(), 0.0);
  for (double& p : probas) p /= tot;
  
  // ---- prior_graph = coef * sum(D==0) -----------------------------------
  double coef = cfg.prior_graph_coef;
  auto prior_graph = [coef](const Eigen::MatrixXd& D) {
    int zeros = 0;
    for (int i = 0; i < D.rows(); ++i)
      for (int j = 0; j < D.cols(); ++j)
        if (D(i, j) == 0) ++zeros;
        return coef * zeros;
  };
  
  // ---- sampler -----------------------------------------------------------
  WaveModelMCMC sampler(Data, cfg.Npatterns, cfg.ncores,
                        cfg.priornu, cfg.priormu, prior_graph, cfg.seed);
  
  // ---- output name -------------------------------------------------------
  std::time_t t = std::time(nullptr);
  char buf[64];
  std::strftime(buf, sizeof(buf), "%Y-%m-%d_%H-%M-%S", std::localtime(&t));
  std::string name = "run_" + std::string(buf) + "_"
  + std::to_string(cfg.niter) + "_" + cfg.prior_graph_name;
  
  std::cout << "Running " << cfg.nrep << " replicate(s), "
            << cfg.niter << " iterations, " << nsub << " data rows, "
            << Data.cols() << " nodes, " << cfg.ncores << " threads.\n";
  
  for (int rep = 0; rep < cfg.nrep; ++rep) {
    std::cout << "=== replicate " << rep << " ===\n";
    std::vector<int>    mvt;
    std::vector<double> alphas, lkld;
    auto hist = sampler.gibbstot(cfg.niter, probas, mvt, alphas, lkld);
    export_output(hist, mvt, alphas, lkld, cfg.outdir,
                  name + "_rep" + std::to_string(rep));
  }
  
  std::cout << "Done. Output prefix: " << name << "\n";
  return 0;
}

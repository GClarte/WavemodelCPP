// wavemodel_SS.cpp
// ---------------------------------------------------------------------------
//  Generalized Stepping-Stone (GSS, Fan-Wu-Chen-Lewis 2011) estimator of the
//  log marginal likelihood for the WaveModel. Reuses a previous run's saved
//  output (_graph/_mu/_nu/_sources) to fit the reference distribution g(theta).
//
//  The estimator (three-stratum IS, CPM, M_bb=0 honored, cap at 0) is kept
//  IDENTICAL to wavemodel_full.cpp. Only GSS tempering + reference fitting +
//  posterior-sample loading are added.
//
//  Full data is always used, in natural CSV order (matches wavemodel_full.cpp).
//
//  Compile (standalone): g++ -O3 -fopenmp -I "$HOME/eigen" wavemodel_SS.cpp -o wavemodel_SS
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
#include <queue>
#include <set>

#ifdef _OPENMP
#include <omp.h>
#endif

static constexpr double INF = std::numeric_limits<double>::infinity();

// ===========================================================================
//  Numeric helpers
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
//  Backbone (identical to base)
// ===========================================================================
static std::vector<std::pair<int,int>>
build_backbone(const Eigen::VectorXi& Data, const Eigen::MatrixXd& G, int S,
               std::mt19937& rng, double extra_frac = 0.1) {
  int m = G.cols();
  auto is_edge = [&](int u, int v){ double w=G(u,v); return (w!=0.0)&&!std::isinf(w); };
  std::uniform_real_distribution<double> u01(0.0,1.0);
  std::vector<char> inTree(m,0); std::vector<int> parent(m,-1); inTree[S]=1;
  std::vector<std::pair<int,int>> frontier;
  auto push_frontier=[&](int u){ for(int v=0;v<m;++v) if(!inTree[v]&&is_edge(u,v)) frontier.push_back({u,v}); };
  push_frontier(S);
  while(!frontier.empty()){
    int idx=std::uniform_int_distribution<int>(0,(int)frontier.size()-1)(rng);
    auto e=frontier[idx]; frontier[idx]=frontier.back(); frontier.pop_back();
    if(inTree[e.second]) continue;
    inTree[e.second]=1; parent[e.second]=e.first; push_frontier(e.second);
  }
  std::set<std::pair<int,int>> bb;
  for(int i=0;i<Data.size();++i)
    if(Data[i]==1&&inTree[i]){ int v=i; while(v!=S&&parent[v]!=-1){ bb.insert({parent[v],v}); v=parent[v]; } }
  if(extra_frac>0.0)
    for(int u=0;u<m;++u) for(int v=0;v<m;++v)
      if(u!=v&&is_edge(u,v)&&!bb.count({u,v})&&u01(rng)<extra_frac) bb.insert({u,v});
  return {bb.begin(),bb.end()};
}
// ===========================================================================
//  Config + cfg-file reader (mirrors Wavemodel_full.cpp key names)
// ===========================================================================
struct SSConfig {
  // data / run identity
  std::string datafile;
  std::string results_prefix;
  std::string outpath = "gss_stepstone.csv";
  bool        transpose = false;
  int         nrep      = 2;
  int         ncores    = 16;
  int         Npatterns = 50;
  unsigned    seed      = 12345;

  // priors
  double priornu    = 1.0 / 0.3;
  double priormu    = 1.0 / 0.3;
  double lambda_num = 1.0;
  double lambda_len = 1.0;

  // estimator
  double backbone_frac       = 0.5;
  double backbone_extra_frac = 0.1;
  double is_boost            = 5.0;
  double cpm_rho             = 0.99;
  double rw_sd_mu            = 0.15;
  double rw_sd_nu            = 0.15;

  // GSS ladder
  double load_burnin = 0.2;
  double ss_alpha    = 0.3;
  int    ss_rungs    = 30;
  int    ss_nsteps   = 5000;
  int    ss_burnin   = 1000;
  int    ss_thin     = 5;

  std::vector<double> probas = {1,1,1,10,5,5,0,0.1,0.1,0.1};
};

static std::vector<double> parse_doubles(const std::string& s) {
  std::vector<double> v; std::stringstream ss(s); std::string tok;
  while (std::getline(ss, tok, ',')) if (!tok.empty()) v.push_back(std::stod(tok));
  return v;
}

static void read_config_file(const std::string& path, SSConfig& c) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("Cannot open config file: " + path);
  std::string line; int lineno = 0;
  while (std::getline(f, line)) {
    ++lineno;
    auto hash = line.find('#');
    if (hash != std::string::npos) line = line.substr(0, hash);
    auto eq = line.find('=');
    if (eq == std::string::npos) continue;
    std::string key = line.substr(0, eq), val = line.substr(eq + 1);
    auto trim = [](std::string& s) {
      size_t a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n");
      if (a == std::string::npos) { s.clear(); return; }
      s = s.substr(a, b - a + 1);
    };
    trim(key); trim(val);
    if (key.empty() || val.empty()) continue;

    if      (key == "datafile")     c.datafile            = val;
    else if (key == "transpose")    c.transpose           = (val == "true" || val == "1");
    else if (key == "nrep")         c.nrep                = std::stoi(val);
    else if (key == "ncores")       c.ncores              = std::stoi(val);
    else if (key == "npatterns")    c.Npatterns           = std::stoi(val);
    else if (key == "seed")         c.seed                = (unsigned)std::stoul(val);
    else if (key == "priornu")      c.priornu             = std::stod(val);
    else if (key == "priormu")      c.priormu             = std::stod(val);
    else if (key == "lambda_num")   c.lambda_num          = std::stod(val);
    else if (key == "lambda_len")   c.lambda_len          = std::stod(val);
    else if (key == "backbonefrac") c.backbone_frac       = std::stod(val);
    else if (key == "bbextrafrac")  c.backbone_extra_frac = std::stod(val);
    else if (key == "is_boost")     c.is_boost            = std::stod(val);
    else if (key == "cpm_rho")      c.cpm_rho             = std::stod(val);
    else if (key == "rw_sd_mu")     c.rw_sd_mu            = std::stod(val);
    else if (key == "rw_sd_nu")     c.rw_sd_nu            = std::stod(val);
    else if (key == "probas")       c.probas              = parse_doubles(val);
    // SS-specific keys (optional in cfg)
    else if (key == "results_prefix") c.results_prefix    = val;
    else if (key == "out")            c.outpath           = val;
    else if (key == "load_burnin")    c.load_burnin       = std::stod(val);
    else if (key == "ss_alpha")       c.ss_alpha          = std::stod(val);
    else if (key == "ss_rungs")       c.ss_rungs          = std::stoi(val);
    else if (key == "ss_nsteps")      c.ss_nsteps         = std::stoi(val);
    else if (key == "ss_burnin")      c.ss_burnin         = std::stoi(val);
    else if (key == "ss_thin")        c.ss_thin           = std::stoi(val);
    // keys present in the run cfg but irrelevant here: ignore silently
    else if (key == "nsub" || key == "nnodes" || key == "niter" ||
             key == "niterfin" || key == "name" || key == "outdir" ||
             key == "priorname" || key == "priorgraph") { /* ignore */ }
    else std::cerr << "Warning: unknown config key '" << key
                   << "' at line " << lineno << " (ignored)\n";
  }
}

// ===========================================================================
//  State
// ===========================================================================
struct State {
  Eigen::MatrixXd D; std::vector<int> S; double nu, mu;
  std::vector<double> loglik_S;
  Eigen::MatrixXd loglik_M; bool loglik_M_valid=false;
  std::vector<double> u_aux;
};
struct GraphProposal { Eigen::MatrixXd D; double jac; };
struct StepResult { State state; int mvt; double alpha; double lkld_step; };

// ===========================================================================
//  Graph / likelihood (identical to base)
// ===========================================================================
static Eigen::VectorXd find_distances(const Eigen::MatrixXd& D, int S){
  int n=D.cols(); Eigen::VectorXd dist=Eigen::VectorXd::Constant(n,INF); dist[S]=0.0;
  using P=std::pair<double,int>; std::priority_queue<P,std::vector<P>,std::greater<P>> pq; pq.push({0.0,S});
  while(!pq.empty()){ auto[d,u]=pq.top(); pq.pop(); if(d>dist[u]) continue;
    for(int v=0;v<n;++v){ if(u==v) continue; double w=D(u,v); if(w==0.0) continue;
      double nd=d+w; if(nd<dist[v]){ dist[v]=nd; pq.push({nd,v}); } } }
  return dist;
}
static std::pair<double,double>
polynoms_computations(const Eigen::VectorXi& Data, const Eigen::VectorXd& dist, int Si, double nu_in){
  long double nu=(long double)nu_in; int n=dist.size();
  std::vector<long double> distemp; std::vector<int> datatemp;
  for(int i=0;i<n;++i) if(dist[i]!=0&&!std::isinf(dist[i])){ distemp.push_back((long double)dist[i]); datatemp.push_back(Data[i]); }
  int L=(int)distemp.size(), nR=L+2;
  std::vector<int> ord(L); std::iota(ord.begin(),ord.end(),0);
  std::sort(ord.begin(),ord.end(),[&](int a,int b){return distemp[a]<distemp[b];});
  std::vector<long double> Rrow(nR,0.0L),Rnext(nR,0.0L),Qrow(nR,0.0L),Qnext(nR,0.0L);
  Rrow[0]=1.0L; Rrow[1]=-1.0L;
  if(Data[Si]==1){Qrow[0]=0.0L;Qrow[1]=1.0L;} else {Qrow[0]=1.0L;Qrow[1]=-1.0L;}
  std::vector<long double> boundsR(nR); boundsR[0]=1.0L;
  for(int i=0;i<L;++i) boundsR[i+1]=expl(-nu*distemp[ord[i]]); boundsR[nR-1]=0.0L;
  std::vector<long double> sval(nR); sval[0]=0.0L;
  for(int i=0;i<L;++i) sval[i+1]=distemp[ord[i]]; sval[nR-1]=std::numeric_limits<long double>::infinity();
  long double maxdistData=-INF;
  for(int i=0;i<n;++i) if(Data[i]==1&&(long double)dist[i]>maxdistData) maxdistData=(long double)dist[i];
  long double boundQ=expl(-nu*maxdistData);
  long double sum_int_R=0.0L,sum_int_Q=0.0L;
  auto accumulate_row=[&](int r){
    long double bLow=boundsR[r],bHigh=boundsR[r+1],dgap=sval[r+1]-sval[r],accR=0.0L,accQ=0.0L;
    for(int kk=0;kk<nR-1;++kk){ int p=kk+1;
      long double em1=std::isinf((double)dgap)?-1.0L:expm1l(-(long double)p*nu*dgap);
      long double diff_over_nu=powl(bLow,(long double)p)*em1/nu;
      accR+=( Rrow[kk+1]/(long double)p)*diff_over_nu;
      accQ+=(-Qrow[kk+1]/(long double)p)*diff_over_nu; }
    sum_int_R+=accR; if(bHigh<boundQ) sum_int_Q+=accQ;
  };
  accumulate_row(0);
  for(int i=0;i<L;++i){ long double d=distemp[ord[i]],fR=-expl(nu*d);
    std::fill(Rnext.begin(),Rnext.end(),0.0L);
    for(int c=1;c<nR;++c) Rnext[c]=Rrow[c-1]*fR; for(int c=0;c<nR;++c) Rnext[c]+=Rrow[c];
    long double fQ=(1.0L-2.0L*(datatemp[ord[i]]==0))*expl(nu*d);
    std::fill(Qnext.begin(),Qnext.end(),0.0L);
    for(int c=1;c<nR;++c) Qnext[c]=Qrow[c-1]*fQ;
    if(datatemp[ord[i]]==0) for(int c=0;c<nR;++c) Qnext[c]+=Qrow[c];
    std::swap(Rrow,Rnext); std::swap(Qrow,Qnext); accumulate_row(i+1);
  }
  return {(double)sum_int_R,(double)sum_int_Q};
}
static std::pair<double,double>
AK_computation(const Eigen::VectorXi& Data, const Eigen::MatrixXd& G, int S, double nu){
  Eigen::VectorXd dist=find_distances(G,S);
  for(int i=0;i<Data.size();++i) if(Data[i]==1&&std::isinf(dist[i])) return {0.0,0.0};
  auto s=polynoms_computations(Data,dist,S,nu);
  double K=s.first,A=s.second;
  if(!std::isfinite(K)||K<=0.0) return {0.0,0.0};
  if(!std::isfinite(A)||A<0.0) A=0.0;
  return {A,K};
}

// ===========================================================================
//  GSS reference g(theta)
// ===========================================================================
struct Reference {
  // --- mu, nu (unchanged: Gamma fits) ---
  bool active_mu=true, active_nu=true;
  double mu_shape=1,mu_rate=1, nu_shape=1,nu_rate=1;

  // --- sources (unchanged: smoothed categorical) ---
  std::vector<std::vector<double>> src_p;

  // --- graph: bootstrap mixture over stored posterior graphs ---
  std::vector<Eigen::MatrixXd> graphs;   // stored (thinned) posterior graphs
  double eps        = 1e-3;              // edge presence confidence (1-eps on / eps off)
  double w_log_sd   = 0.5;              // log-weight jitter around stored weight
  double w_log_mu0  = 0.0;              // default log-weight (edge present but off in component)
  double w_log_sd0  = 1.0;              // default log-weight sd

  int m=0, n=0;

  static double gamma_logpdf(double x,double k,double rate){
    if(x<=0.0) return -INF;
    return k*std::log(rate)-std::lgamma(k)+(k-1.0)*std::log(x)-rate*x;
  }
  static void fit_gamma(const std::vector<double>& x,double& k,double& rate,bool& active){
    if(x.size()<2){active=false;k=1;rate=1;return;}
    double mean=0; for(double v:x) mean+=v; mean/=x.size();
    double var=0; for(double v:x) var+=(v-mean)*(v-mean); var/=(x.size()-1);
    if(!(var>1e-12)||!(mean>1e-12)){active=false;k=1;rate=1;return;}
    k=mean*mean/var; rate=mean/var; active=true;
  }
  static double lognormal_logpdf(double w,double mu,double sd){
    if(w<=0.0) return -INF;
    double lw=std::log(w), z=(lw-mu)/sd;
    return -lw - std::log(sd) - 0.5*std::log(2.0*M_PI) - 0.5*z*z;
  }

  double log_density(const Eigen::MatrixXd& D,const std::vector<int>& S,
                     double mu,double nu) const {
    double lg=0.0;
    if(active_mu) lg+=gamma_logpdf(mu,mu_shape,mu_rate);
    if(active_nu) lg+=gamma_logpdf(nu,nu_shape,nu_rate);
    for(int r=0;r<n;++r) lg+=std::log(std::max(1e-12,src_p[r][S[r]]));

    // graph mixture: logsumexp over stored graphs
    const int T=(int)graphs.size();
    const double logT = std::log((double)std::max(1,T));
    const double log_eps   = std::log(eps);
    const double log1m_eps = std::log(1.0-eps);
    std::vector<double> comp(T);
    for(int t=0;t<T;++t){
      const Eigen::MatrixXd& Gt = graphs[t];
      double c = -logT;
      for(int i=0;i<m;++i)
        for(int j=i+1;j<m;++j){
          bool gp = (D(i,j)!=0.0);
          bool tp = (Gt(i,j)!=0.0);
          if(gp){
            if(tp) c += log1m_eps + lognormal_logpdf(D(i,j), std::log(Gt(i,j)), w_log_sd);
            else   c += log_eps   + lognormal_logpdf(D(i,j), w_log_mu0, w_log_sd0);
          } else {
            c += tp ? log_eps : log1m_eps;
          }
        }
      comp[t]=c;
    }
    lg += logSumExp(comp);
    return lg;
  }

  void sample(Eigen::MatrixXd& D,std::vector<int>& S,double& mu,double& nu,
              std::mt19937& rng) const {
    std::uniform_real_distribution<double> u01(0,1);
    std::normal_distribution<double> gauss(0.0,1.0);
    auto rg=[&](double k,double rate){ std::gamma_distribution<double> g(k,1.0/rate); return g(rng); };
    if(active_mu) mu=rg(mu_shape,mu_rate);
    if(active_nu) nu=rg(nu_shape,nu_rate);

    const int T=(int)graphs.size();
    int t = std::uniform_int_distribution<int>(0, std::max(0,T-1))(rng);
    const Eigen::MatrixXd& Gt = graphs[t];
    D=Eigen::MatrixXd::Zero(m,m);
    for(int i=0;i<m;++i)
      for(int j=i+1;j<m;++j){
        bool tp = (Gt(i,j)!=0.0);
        double p = tp ? (1.0-eps) : eps;
        if(u01(rng) < p){
          double lw = tp ? (std::log(Gt(i,j)) + w_log_sd*gauss(rng))
                         : (w_log_mu0        + w_log_sd0*gauss(rng));
          double w = std::exp(lw);
          D(i,j)=w; D(j,i)=w;
        }
      }
    S.resize(n);
    for(int r=0;r<n;++r){ std::discrete_distribution<int> dd(src_p[r].begin(),src_p[r].end()); S[r]=dd(rng); }
  }
};


// ===========================================================================
//  MCMC sampler (GSS-aware)
// ===========================================================================
class WaveModelMCMC {
public:
  Eigen::MatrixXi Data; int N;
  double is_backbone_frac=0.5, is_backbone_extra_frac=0.1, is_boost=5.0;
  double cpm_rho=0.99, beta=1.0, rw_sd_mu=0.15, rw_sd_nu=0.15;
  double priornu, priormu,w_prior_rate=1.0;
  double lambda_num = 1.0;   // per-edge presence tilt  (Binomial p = λ_num/(1+λ_num))
  double lambda_len = 1.0;   // exponential rate on edge length
  int ncores;
  const Reference* gss_ref=nullptr;
  std::function<double(const Eigen::MatrixXd&)> priorgraph;
  std::vector<std::mt19937> rngs;

  WaveModelMCMC(const Eigen::MatrixXi& data,int N_,int ncores_,double pn,double pm,
                std::function<double(const Eigen::MatrixXd&)> pg,unsigned seed=42)
    : Data(data),N(N_),ncores(std::max(1,ncores_)),priornu(pn),priormu(pm),priorgraph(std::move(pg)){
    rngs.resize(ncores); std::seed_seq seq{seed};
    std::vector<std::uint32_t> seeds(ncores); seq.generate(seeds.begin(),seeds.end());
    for(int i=0;i<ncores;++i) rngs[i].seed(seeds[i]);
  }
  double unif(std::mt19937& r){ return std::uniform_real_distribution<double>(0,1)(r); }
  int sample_categorical(std::mt19937& r,const std::vector<double>& w){
    std::discrete_distribution<int> dd(w.begin(),w.end()); return dd(r);
  }
  size_t aux_edge_slots() const { return (size_t)Data.cols()*Data.cols(); }
  size_t aux_row_stride() const { return (size_t)N*aux_edge_slots(); }

  double log_prior_full(const Eigen::MatrixXd& D, double mu, double nu) const {
    int m = D.cols();
    const double nmax = m * (m - 1) / 2.0;

    double L = 0.0; int n = 0;
    for (int i = 0; i < m; ++i)
      for (int j = i + 1; j < m; ++j)                      // single count (matches MCMC)
        if (D(i, j) != 0.0 && std::isfinite(D(i, j))) { L += D(i, j); ++n; }

    double lp_graph = n * std::log(lambda_num)
                    + n * std::log(lambda_len)
                    - lambda_len * L
                    - nmax * std::log(1.0 + lambda_num);   // NORMALIZER (absolute logZ)

    double lp = (std::log(priormu) - priormu * mu)
              + (std::log(priornu) - priornu * nu)
              - (double)Data.rows() * std::log((double)m); // sources uniform

    return lp + lp_graph;
  }


  // ---- three-stratum estimator (IDENTICAL to base) --------------------------
  double lkld_computation_data_part(const Eigen::VectorXi& row,const Eigen::MatrixXd& G,int S,
                                    double mu,double nu,std::mt19937& rng,const double* u_row) const{
    int m=G.cols(); const size_t ES=(size_t)m*m;
    std::vector<std::pair<int,int>> edges; std::vector<double> logp,log1mp;
    double base=0.0; std::map<std::pair<int,int>,int> edgeIndex;
    for(int i=0;i<m;++i) for(int j=0;j<m;++j) if(G(i,j)!=0){
      double w=G(i,j),lp=std::isinf(w)?-1e300:-mu*w,l1=std::isinf(w)?0.0:std::log1p(-std::exp(lp));
      edgeIndex[{i,j}]=(int)edges.size(); edges.push_back({i,j}); logp.push_back(lp); log1mp.push_back(l1); base+=l1;
    }
    int totalEdge=(int)edges.size();
    std::vector<char> boostEdge(totalEdge,0);
    { std::vector<double> dS(m,INF); dS[S]=0.0;
      using PD=std::pair<double,int>; std::priority_queue<PD,std::vector<PD>,std::greater<PD>> pq; pq.push({0.0,S});
      while(!pq.empty()){auto[d,u]=pq.top();pq.pop(); if(d>dS[u])continue;
        for(int v=0;v<m;++v){double w=G(u,v); if(w==0.0||std::isinf(w))continue; if(d+w<dS[v]){dS[v]=d+w;pq.push({dS[v],v});}}}
      const double tol=1e-9; std::vector<char> mark(m,0); std::vector<int> stack;
      for(int i=0;i<row.size();++i) if(row[i]==1&&std::isfinite(dS[i])&&!mark[i]){mark[i]=1;stack.push_back(i);}
      while(!stack.empty()){int v=stack.back();stack.pop_back();
        for(int u=0;u<m;++u){double w=G(u,v); if(w==0.0||std::isinf(w))continue;
          if(std::isfinite(dS[u])&&std::abs(dS[u]+w-dS[v])<tol){
            auto it=edgeIndex.find({u,v}); if(it!=edgeIndex.end()) boostEdge[it->second]=1;
            if(!mark[u]){mark[u]=1;stack.push_back(u);}}}}
    }
    std::uniform_real_distribution<double> u01(0,1);
    const double c=is_boost;
    std::vector<double> qe(totalEdge),logq(totalEdge),log1mq(totalEdge);
    for(int e=0;e<totalEdge;++e){ double pe=std::exp(logp[e]),q=boostEdge[e]?std::min(1.0,c*pe):pe;
      qe[e]=q; logq[e]=(q>=1.0)?0.0:std::log(q); log1mq[e]=(q>=1.0)?-INF:std::log1p(-q); }
    auto logPrior=[&](const std::vector<char>& mask){ double lp=base; for(int e=0;e<totalEdge;++e) if(mask[e]) lp+=logp[e]-log1mp[e]; return lp; };
    auto evalMask=[&](const std::vector<char>& mask){ Eigen::MatrixXd Gs=Eigen::MatrixXd::Zero(m,m);
      for(int e=0;e<totalEdge;++e) if(mask[e]) Gs(edges[e].first,edges[e].second)=G(edges[e].first,edges[e].second);
      return AK_computation(row,Gs,S,nu); };
    const std::vector<char> maskE(totalEdge,1);
    double log_pE=base; for(int e=0;e<totalEdge;++e) log_pE+=logp[e]-log1mp[e];
    auto AKe=AK_computation(row,G,S,nu); double pE=std::exp(log_pE);
    double num=pE*AKe.first, den=pE*AKe.second;
    int M_bb=(is_backbone_frac<=0.0)?0:std::max(1,(int)std::llround(is_backbone_frac*N));
    std::set<std::vector<char>> Dset;
    for(int b=0;b<M_bb;++b){ auto bbvec=build_backbone(row,G,S,rng,is_backbone_extra_frac);
      if(bbvec.empty()) continue; std::vector<char> mask(totalEdge,0);
      for(auto& e:bbvec){auto it=edgeIndex.find(e); if(it!=edgeIndex.end()) mask[it->second]=1;}
      if(mask==maskE) continue; if(!Dset.insert(mask).second) continue;
      double w=std::exp(logPrior(mask)); auto ak=evalMask(mask); num+=w*ak.first; den+=w*ak.second; }
    double sumA=0.0,sumK=0.0;
    for(int s=0;s<N;++s){ std::vector<char> mask(totalEdge,0); double logw=0.0; bool allOn=true;
      for(int e=0;e<totalEdge;++e){ int a=edges[e].first,bb=edges[e].second; bool on;
        if(u_row){ double z=u_row[(size_t)s*ES+(size_t)a*m+bb]; on=(normal_cdf(z)<qe[e]); } else on=(u01(rng)<qe[e]);
        mask[e]=on?1:0; if(on) logw+=logp[e]-logq[e]; else {logw+=log1mp[e]-log1mq[e]; allOn=false;} }
      if(allOn) continue; if(Dset.count(mask)) continue;
      double w=std::exp(logw); auto ak=evalMask(mask); sumA+=w*ak.first; sumK+=w*ak.second; }
    num+=sumA/std::max(1,N); den+=sumK/std::max(1,N);
    if(!(den>0.0)||!std::isfinite(den)) return -1e6;
    double res=std::log(num>0?num:1e-300)-std::log(den);
    if(!std::isfinite(res)) return -1e6;
    return std::min(res,0.0);
  }

  std::vector<double> loglkld_all_rows(const Eigen::MatrixXd& G,const std::vector<int>& S,
                                       double mu,double nu,const std::vector<double>& u_aux){
    int n=Data.rows(); const size_t stride=aux_row_stride(); std::vector<double> out(n);
#pragma omp parallel for num_threads(ncores)
    for(int i=0;i<n;++i){ int tid=0;
#ifdef _OPENMP
      tid=omp_get_thread_num();
#endif
      const double* u_row=u_aux.empty()?nullptr:u_aux.data()+(size_t)i*stride;
      Eigen::VectorXi r=Data.row(i).transpose();
      out[i]=lkld_computation_data_part(r,G,S[i],mu,nu,rngs[tid],u_row); }
    return out;
  }
  Eigen::MatrixXd loglkld_matrix(const Eigen::MatrixXd& G,double mu,double nu,const std::vector<double>& u_aux){
    int n=Data.rows(),m=Data.cols(); const size_t stride=aux_row_stride(); Eigen::MatrixXd M(n,m);
#pragma omp parallel for num_threads(ncores)
    for(int y=0;y<n;++y){ int tid=0;
#ifdef _OPENMP
      tid=omp_get_thread_num();
#endif
      const double* u_row=u_aux.empty()?nullptr:u_aux.data()+(size_t)y*stride;
      Eigen::VectorXi r=Data.row(y).transpose();
      for(int x=0;x<m;++x) M(y,x)=lkld_computation_data_part(r,G,x,mu,nu,rngs[tid],u_row); }
    return M;
  }

  bool graph_structurally_valid(const Eigen::MatrixXd& D) const{
    int m=D.cols(); for(int i=0;i<m;++i){ if(D(i,i)!=0) return false; for(int j=0;j<m;++j) if(D(i,j)!=D(j,i)) return false; } return true;
  }
  GraphProposal step_graphe_1(const Eigen::MatrixXd& d,std::mt19937& rng){
    int n=d.cols(); std::exponential_distribution<double> rexp(1.0); Eigen::MatrixXd dp=d; double jac=0.0;
    int i=std::uniform_int_distribution<int>(0,n-1)(rng); std::vector<int> qui;
    for(int j=0;j<n;++j) if(d(i,j)!=0) qui.push_back(j);
    auto degree=[&](int v){int c=0;for(int k=0;k<n;++k) if(d(v,k)!=0)++c;return c;};
    if((int)qui.size()<2){ double x=rexp(rng); std::vector<int> cand;
      for(int j=0;j<n;++j) if(d(i,j)==0&&j!=i) cand.push_back(j);
      int j=cand[std::uniform_int_distribution<int>(0,cand.size()-1)(rng)]; double w=rexp(rng);
      dp(i,j)=w;dp(j,i)=w; jac=x+std::log((double)(n-1))-std::log(2.0);
    } else if((int)qui.size()>n-2){ std::vector<int> zut; for(int q:qui) if(degree(q)>1) zut.push_back(q);
      if(zut.empty()) return {d,0.0}; int j=zut[std::uniform_int_distribution<int>(0,zut.size()-1)(rng)];
      jac=std::log((double)n)-d(i,j); dp(i,j)=0;dp(j,i)=0;
    } else { int act=std::uniform_int_distribution<int>(1,2)(rng);
      if(act==1){ double x=rexp(rng); std::vector<int> zeros; for(int k=0;k<n;++k) if(d(i,k)==0) zeros.push_back(k);
        int j=zeros[std::uniform_int_distribution<int>(0,zeros.size()-1)(rng)]; double w=rexp(rng);
        dp(i,j)=w;dp(j,i)=w; int nz=(int)zeros.size(),nd=0; for(int k=0;k<n;++k) if(dp(i,k)!=0)++nd;
        jac=x+std::log((double)(n-nz))-std::log((double)nd);
      } else { std::vector<int> zut; for(int q:qui) if(degree(q)>1) zut.push_back(q);
        if(zut.empty()) return {d,0.0}; int j=zut[std::uniform_int_distribution<int>(0,zut.size()-1)(rng)];
        jac=std::log((double)qui.size())-d(i,j)-std::log((double)qui.size()-1); dp(i,j)=0;dp(j,i)=0; } }
    return {dp,jac};
  }
  GraphProposal step_graphe_2(const Eigen::MatrixXd& d,std::mt19937& rng){
    int m=d.cols(); std::vector<std::pair<int,int>> nz; for(int i=0;i<m;++i) for(int j=0;j<m;++j) if(d(i,j)!=0) nz.push_back({i,j});
    auto e=nz[std::uniform_int_distribution<int>(0,nz.size()-1)(rng)]; Eigen::MatrixXd dp=d;
    double w=std::exponential_distribution<double>(1.0)(rng); dp(e.first,e.second)=w;dp(e.second,e.first)=w; return {dp,0.0};
  }
  GraphProposal step_graphe_3(const Eigen::MatrixXd& d,std::mt19937& rng){
    int m=d.cols(); std::vector<std::pair<int,int>> nz; for(int i=0;i<m;++i) for(int j=0;j<m;++j) if(d(i,j)!=0) nz.push_back({i,j});
    auto e=nz[std::uniform_int_distribution<int>(0,nz.size()-1)(rng)]; int i1=e.first,i2=e.second; std::vector<int> cand;
    for(int j=0;j<m;++j) if(d(i1,j)==0&&j!=i1) cand.push_back(j); if(cand.empty()) return {d,0.0};
    int j=cand[std::uniform_int_distribution<int>(0,cand.size()-1)(rng)]; Eigen::MatrixXd dp=d; double w=d(i1,i2);
    dp(i1,i2)=0;dp(i2,i1)=0; dp(i1,j)=w;dp(j,i1)=w; return {dp,0.0};
  }
  std::pair<std::vector<int>,std::vector<double>>
  step_source(const std::vector<int>& S,const Eigen::MatrixXd& d,std::mt19937& rng){
    int m=d.cols(); std::vector<std::vector<int>> neigh(m);
    for(int i=0;i<m;++i) for(int j=0;j<m;++j) if(d(i,j)!=0) neigh[i].push_back(j);
    std::vector<int> Sp(S.size()); std::vector<double> jac(S.size());
    for(size_t k=0;k<S.size();++k){ auto& nb=neigh[S[k]];
      int c=nb[std::uniform_int_distribution<int>(0,nb.size()-1)(rng)]; Sp[k]=c; jac[k]=(double)neigh[c].size()/(double)nb.size(); }
    return {Sp,jac};
  }

  StepResult gibbstep(const State& st,const std::vector<double>& probas){
    const Eigen::MatrixXd& D=st.D; double nu=st.nu,mu=st.mu; const std::vector<int>& Sources=st.S;
    int step=sample_categorical(rngs[0],probas)+1; int zut=-1; State next=st;
    double alpha=-2.0,lkld_step=std::nan("");
    std::vector<double> u_prop=st.u_aux;
    { std::normal_distribution<double> gauss(0.0,1.0); const double a=cpm_rho,bb=std::sqrt(std::max(0.0,1.0-cpm_rho*cpm_rho));
      for(double& x:u_prop) x=a*x+bb*gauss(rngs[0]); }
    auto propose=[&](int s){ if(s==1||s==4) return step_graphe_1(D,rngs[0]); if(s==2||s==5) return step_graphe_2(D,rngs[0]); return step_graphe_3(D,rngs[0]); };

    auto gss_graph=[&](double dll,const Eigen::MatrixXd& Dn,double mun,double nun,
                       const Eigen::MatrixXd& Do,double muo,double nuo,
                       const std::vector<int>& Sn,const std::vector<int>& So)->double{
      if(!gss_ref) return beta*dll;
      double lpn=log_prior_full(Dn,mun,nun), lpo=log_prior_full(Do,muo,nuo);
      double lgn=gss_ref->log_density(Dn,Sn,mun,nun), lgo=gss_ref->log_density(Do,So,muo,nuo);
      return beta*(dll+(lpn-lpo))+(1.0-beta)*(lgn-lgo);
    };

    if(step>=1&&step<=3){
      GraphProposal V=propose(step);
      if(graph_structurally_valid(V.D)){
        std::vector<double> VV=loglkld_all_rows(V.D,Sources,mu,nu,u_prop);
        double s1=vecSum(VV),s2=vecSum(st.loglik_S);
        alpha=-V.jac+gss_graph(s1-s2,V.D,mu,nu,D,mu,nu,Sources,Sources);
        if(!gss_ref) alpha+=priorgraph(V.D)-priorgraph(D);
        lkld_step=s2;
        if(std::log(unif(rngs[0]))<alpha){ next.D=V.D;zut=1;lkld_step=s1;
          next.loglik_S=VV; next.u_aux=std::move(u_prop); next.loglik_M_valid=false; }
      } else zut=-10;
    }
    else if(step>=4&&step<=6){
      GraphProposal V=propose(step);
      if(graph_structurally_valid(V.D)){
        Eigen::MatrixXd M1=loglkld_matrix(V.D,mu,nu,u_prop); double s1=M1.sum(); double s2;
        if(st.loglik_M_valid) s2=st.loglik_M.sum();
        else { next.loglik_M=loglkld_matrix(D,mu,nu,st.u_aux); next.loglik_M_valid=true; s2=next.loglik_M.sum(); }
        alpha=-V.jac+gss_graph(s1-s2,V.D,mu,nu,D,mu,nu,Sources,Sources);
        if(!gss_ref) alpha+=priorgraph(V.D)-priorgraph(D);
        lkld_step=s2;
        if(std::log(unif(rngs[0]))<alpha){ next.D=V.D;zut=1;lkld_step=s1;
          next.loglik_M=M1; next.loglik_M_valid=true; next.u_aux=std::move(u_prop);
          for(int i=0;i<(int)Sources.size();++i) next.loglik_S[i]=M1(i,Sources[i]); }
      } else zut=-10;
    }
    else if(step==7){
      auto Vp=step_source(Sources,D,rngs[0]); int n=(int)Sources.size(); const size_t stride=aux_row_stride(); std::vector<double> VV(n);
      for(int i=0;i<n;++i){ if(Vp.first[i]==Sources[i]){VV[i]=st.loglik_S[i];continue;}
        const double* u_row=u_prop.data()+(size_t)i*stride; Eigen::VectorXi r=Data.row(i).transpose();
        VV[i]=lkld_computation_data_part(r,D,Vp.first[i],mu,nu,rngs[0],u_row); }
      for(int i=0;i<n;++i){ if(Vp.first[i]==Sources[i]) continue;
        double dll=VV[i]-st.loglik_S[i], extra=0.0;
        if(gss_ref) extra=(1.0-beta)*( std::log(std::max(1e-12,gss_ref->src_p[i][Vp.first[i]]))
                                     - std::log(std::max(1e-12,gss_ref->src_p[i][Sources[i]])) );
        double aU=std::log(unif(rngs[0]));
        if(aU<=beta*dll+extra+std::log(Vp.second[i])){ next.S[i]=Vp.first[i]; next.loglik_S[i]=VV[i];
          std::copy(u_prop.begin()+(size_t)i*stride,u_prop.begin()+(size_t)(i+1)*stride,next.u_aux.begin()+(size_t)i*stride); } }
      alpha=-1;
    }
    else if(step==8){
      Eigen::MatrixXd M=loglkld_matrix(D,mu,nu,u_prop); int n=(int)Sources.size();
      for(int y=0;y<n;++y){ Eigen::VectorXd r=M.row(y); double mx=r.maxCoeff(); std::vector<double> w(r.size());
        for(int x=0;x<r.size();++x){ double logw=beta*(r[x]-mx);
          if(gss_ref) logw+=(1.0-beta)*std::log(std::max(1e-12,gss_ref->src_p[y][x])); w[x]=std::exp(logw); }
        int chosen=sample_categorical(rngs[0],w); next.S[y]=chosen; next.loglik_S[y]=M(y,chosen); }
      next.loglik_M=M; next.loglik_M_valid=true; next.u_aux=std::move(u_prop); alpha=-1;
    }
    else if(step==9){
      double newnu=nu*std::exp(rw_sd_nu*std::normal_distribution<double>(0.0,1.0)(rngs[0]));
      std::vector<double> VV=loglkld_all_rows(D,Sources,mu,newnu,u_prop);
      double s1=vecSum(VV),s2=vecSum(st.loglik_S), ljac=std::log(newnu)-std::log(nu);
      if(gss_ref){ double lpn=log_prior_full(D,mu,newnu),lpo=log_prior_full(D,mu,nu);
        double lgn=gss_ref->log_density(D,Sources,mu,newnu),lgo=gss_ref->log_density(D,Sources,mu,nu);
        alpha=beta*((s1-s2)+(lpn-lpo))+(1.0-beta)*(lgn-lgo)+ljac;
      } else { double lpr=-priornu*(newnu-nu); alpha=beta*(s1-s2)+lpr+ljac; }
      lkld_step=s2;
      if(std::log(unif(rngs[0]))<=alpha){ next.nu=newnu;zut=1;lkld_step=s1;
        next.loglik_S=VV; next.u_aux=std::move(u_prop); next.loglik_M_valid=false; }
    }
    else if(step==10){
      double newmu=mu*std::exp(rw_sd_mu*std::normal_distribution<double>(0.0,1.0)(rngs[0]));
      std::vector<double> VV=loglkld_all_rows(D,Sources,newmu,nu,u_prop);
      double s1=vecSum(VV),s2=vecSum(st.loglik_S), ljac=std::log(newmu)-std::log(mu);
      if(gss_ref){ double lpn=log_prior_full(D,newmu,nu),lpo=log_prior_full(D,mu,nu);
        double lgn=gss_ref->log_density(D,Sources,newmu,nu),lgo=gss_ref->log_density(D,Sources,mu,nu);
        alpha=beta*((s1-s2)+(lpn-lpo))+(1.0-beta)*(lgn-lgo)+ljac;
      } else { double lpr=-priormu*(newmu-mu); alpha=beta*(s1-s2)+lpr+ljac; }
      lkld_step=s2;
      if(std::log(unif(rngs[0]))<=alpha){ next.mu=newmu;zut=1;lkld_step=s1;
        next.loglik_S=VV; next.u_aux=std::move(u_prop); next.loglik_M_valid=false; }
    }
    StepResult r; r.state=std::move(next); r.mvt=zut*step; r.alpha=alpha; r.lkld_step=lkld_step; return r;
  }

  State init_state(){
    int m=Data.cols(),n=Data.rows(); std::vector<int> S(n);
    std::uniform_int_distribution<int> us(0,m-1); for(int i=0;i<n;++i) S[i]=us(rngs[0]);
    Eigen::MatrixXd D(m,m); std::exponential_distribution<double> rexp(1.0);
    for(int i=0;i<m;++i) for(int j=0;j<m;++j) D(i,j)=rexp(rngs[0]);
    for(int i=0;i<m;++i) D(i,i)=0.0;
    for(int i=0;i<m;++i) for(int j=i+1;j<m;++j) D(i,j)=D(j,i);
    double nu=std::exponential_distribution<double>(priornu)(rngs[0]);
    double mu=std::exponential_distribution<double>(priormu)(rngs[0]);
    State s{D,S,nu,mu,{},{},false,{}};
    s.u_aux.resize((size_t)n*aux_row_stride());
    { std::normal_distribution<double> gauss(0.0,1.0); for(double& x:s.u_aux) x=gauss(rngs[0]); }
    s.loglik_S=loglkld_all_rows(D,S,mu,nu,s.u_aux); return s;
  }
  State init_from_reference(const Reference& ref){
    State s=init_state(); ref.sample(s.D,s.S,s.mu,s.nu,rngs[0]);
    for(int i=0;i<s.D.rows();++i) s.D(i,i)=0.0;
    s.loglik_S=loglkld_all_rows(s.D,s.S,s.mu,s.nu,s.u_aux); s.loglik_M_valid=false; return s;
  }

  // Optional thinning cap on stored graphs (density cost is O(T*m^2) per call).
  int ref_max_graphs = 300;

  Reference fit_reference(const std::vector<State>& post){
    Reference ref; ref.m=Data.cols(); ref.n=Data.rows();
    ref.src_p.assign(ref.n,std::vector<double>(ref.m,1.0));   // Laplace smoothing

    std::vector<double> mus,nus,logw;
    for(const State& s:post){ mus.push_back(s.mu); nus.push_back(s.nu);
      for(int r=0;r<ref.n;++r) ref.src_p[r][s.S[r]]+=1.0;
      for(int i=0;i<ref.m;++i) for(int j=i+1;j<ref.m;++j)
        if(s.D(i,j)!=0.0) logw.push_back(std::log(s.D(i,j)));
    }
    for(int r=0;r<ref.n;++r){ double z=0; for(double v:ref.src_p[r]) z+=v; for(double& v:ref.src_p[r]) v/=z; }

    Reference::fit_gamma(mus,ref.mu_shape,ref.mu_rate,ref.active_mu);
    Reference::fit_gamma(nus,ref.nu_shape,ref.nu_rate,ref.active_nu);

    // default log-weight model (for edges present but off in a component)
    if(logw.size()>=2){
      double mean=0; for(double v:logw) mean+=v; mean/=logw.size();
      double var=0;  for(double v:logw) var+=(v-mean)*(v-mean); var/=(logw.size()-1);
      ref.w_log_mu0=mean; ref.w_log_sd0=std::max(1e-3,std::sqrt(var));
    }

    // store (thinned) posterior graphs as the bootstrap mixture atoms
    int T=(int)post.size();
    int stride=std::max(1, T/std::max(1,ref_max_graphs));
    for(int t=0;t<T;t+=stride) ref.graphs.push_back(post[t].D);

    std::cout<<"[GSS] bootstrap reference: "<<ref.graphs.size()<<" graph atoms (from "<<T
             <<" samples), mu~Gamma("<<ref.mu_shape<<","<<ref.mu_rate
             <<") nu~Gamma("<<ref.nu_shape<<","<<ref.nu_rate
             <<") w_log_sd="<<ref.w_log_sd<<"\n";
    return ref;
  }


  std::vector<double> collect_gss(State start,int nsteps,int burnin,int thin,
                                  const std::vector<double>& probas,const Reference& ref){
    State s=start; std::vector<double> out; out.reserve((nsteps-burnin)/std::max(1,thin)+1);
    for(int j=0;j<nsteps;++j){ s=gibbstep(s,probas).state;
      if(j>=burnin&&((j-burnin)%std::max(1,thin)==0)){
        double ell=vecSum(s.loglik_S), lp=log_prior_full(s.D,s.mu,s.nu), lg=ref.log_density(s.D,s.S,s.mu,s.nu);
        out.push_back(ell+lp-lg); } }
    return out;
  }

  double stepping_stone_gss(const Reference& ref,int K,double ss_alpha,
                            int nsteps,int burnin,int thin,
                            const std::vector<double>& probas,const std::string& outpath){
    std::vector<double> betas(K+1);
    for(int k=0;k<=K;++k) betas[k]=std::pow((double)k/K,1.0/ss_alpha);
    betas[0]=0.0; betas[K]=1.0;
    std::ofstream f(outpath); if(!f) throw std::runtime_error("cannot open "+outpath);
    f<<"k,beta_k,beta_kp1,dbeta,n_samples,log_r_k,cum_logZ\n"; f<<std::setprecision(12);
    this->gss_ref=&ref; double logZ=0.0; State s=init_from_reference(ref);
    for(int k=0;k<K;++k){ double dbeta=betas[k+1]-betas[k]; this->beta=betas[k];
      State start=(k==0)?init_from_reference(ref):s;
      std::vector<double> g=collect_gss(start,nsteps,burnin,thin,probas,ref);
      if(g.empty()){ std::cerr<<"[GSS] rung "<<k<<" empty\n"; continue; }
      std::vector<double> scaled(g.size()); for(size_t i=0;i<g.size();++i) scaled[i]=dbeta*g[i];
      double log_rk=logSumExp(scaled)-std::log((double)g.size()); logZ+=log_rk;
      f<<k<<","<<betas[k]<<","<<betas[k+1]<<","<<dbeta<<","<<g.size()<<","<<log_rk<<","<<logZ<<"\n"<<std::flush;
      std::cout<<"[GSS] rung "<<std::setw(3)<<k<<"  beta="<<std::setw(12)<<betas[k]
               <<"  log r_k="<<std::setw(12)<<log_rk<<"  cum logZ="<<std::setw(12)<<logZ<<"\n"<<std::flush;
      s=start; for(int j=0;j<burnin;++j) s=gibbstep(s,probas).state;
    }
    this->gss_ref=nullptr; this->beta=1.0;
    f<<"# log_evidence = "<<logZ<<"\n"; return logZ;
  }
};

// ===========================================================================
//  I/O
// ===========================================================================
Eigen::MatrixXi read_binary_csv(const std::string& path){
  std::ifstream f(path); if(!f) throw std::runtime_error("Cannot open "+path);
  auto split=[](const std::string& line){ std::vector<std::string> out; std::string cur;
    for(char ch:line){ if(ch==','||ch==';'||ch=='\t'||ch==' '){ if(!cur.empty()){out.push_back(cur);cur.clear();} } else cur.push_back(ch); }
    if(!cur.empty()) out.push_back(cur); return out; };
  std::string line; std::vector<std::vector<int>> rows; int lineno=0;
  while(std::getline(f,line)){ ++lineno; if(line.find_first_not_of(" \t\r\n")==std::string::npos) continue;
    auto cells=split(line); std::vector<int> vals;
    for(size_t c=0;c<cells.size();++c){ const std::string& s=cells[c];
      if(s=="0") vals.push_back(0); else if(s=="1") vals.push_back(1);
      else throw std::runtime_error("Non-binary '"+s+"' line "+std::to_string(lineno)); }
    rows.push_back(std::move(vals)); }
  int n=(int)rows.size(); if(n==0) throw std::runtime_error("Empty file "+path);
  int m=(int)rows[0].size();
  for(int i=0;i<n;++i) if((int)rows[i].size()!=m) throw std::runtime_error("ragged row "+std::to_string(i+1));
  Eigen::MatrixXi M(n,m); for(int i=0;i<n;++i) for(int j=0;j<m;++j) M(i,j)=rows[i][j]; return M;
}

static void load_replicate(const std::string& prefix,int m,int n,double burnin_frac,
                           std::vector<State>& out){
  std::ifstream fg(prefix+"_graph.txt"), fm(prefix+"_mu.txt"),
                fn(prefix+"_nu.txt"),    fs(prefix+"_sources.txt");
  if(!fg||!fm||!fn||!fs){ std::cerr<<"  skip (missing files): "<<prefix<<"\n"; return; }
  std::string line;
  { std::streampos p=fg.tellg(); std::getline(fg,line);
    if(line.empty()||line[0]!='#') fg.seekg(p); }
  std::vector<Eigen::MatrixXd> Ds; std::vector<double> mus,nus; std::vector<std::vector<int>> Ss;
  while(std::getline(fg,line)){ if(line.find_first_not_of(" \t\r\n")==std::string::npos) continue;
    std::istringstream ss(line); std::vector<double> vals; double v; while(ss>>v) vals.push_back(v);
    if((int)vals.size()!=m*m) continue; Eigen::MatrixXd D(m,m);
    for(int i=0;i<m;++i) for(int j=0;j<m;++j) D(i,j)=vals[i*m+j]; Ds.push_back(std::move(D)); }
  { double v; while(fm>>v) mus.push_back(v); } { double v; while(fn>>v) nus.push_back(v); }
  while(std::getline(fs,line)){ if(line.find_first_not_of(" \t\r\n")==std::string::npos) continue;
    std::istringstream ss(line); std::vector<int> s; int v; while(ss>>v) s.push_back(v);
    if((int)s.size()==n) Ss.push_back(std::move(s)); }
  size_t T=std::min({Ds.size(),mus.size(),nus.size(),Ss.size()});
  if(T==0){ std::cerr<<"  skip (no aligned samples): "<<prefix<<"\n"; return; }
  size_t bi=(size_t)std::floor(T*burnin_frac);
  for(size_t t=bi;t<T;++t){ State s; s.D=Ds[t]; s.mu=mus[t]; s.nu=nus[t]; s.S=Ss[t]; out.push_back(std::move(s)); }
  std::cout<<"  loaded "<<(T-bi)<<" samples (burn-in "<<bi<<") from "<<prefix<<"\n";
}

// ===========================================================================
//  main
// ===========================================================================
int main(int argc, char** argv) {
  SSConfig c;

  // First pass: load --config (so CLI flags override it).
  for (int i = 1; i < argc; ++i)
    if (std::string(argv[i]) == "--config") {
      if (i + 1 >= argc) { std::cerr << "missing value for --config\n"; return 1; }
      try { read_config_file(argv[i + 1], c); }
      catch (const std::exception& e) { std::cerr << "Error: " << e.what() << "\n"; return 1; }
    }

  // Second pass: CLI flags override cfg values.
  auto need = [&](int& i) -> std::string {
    if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + argv[i]);
    return argv[++i];
  };
  try {
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      if      (a == "--config")          { ++i; }                  // already handled
      else if (a == "--datafile")        c.datafile       = need(i);
      else if (a == "--results-prefix")  c.results_prefix = need(i);
      else if (a == "--out")             c.outpath        = need(i);
      else if (a == "--transpose")       c.transpose      = true;
      else if (a == "--nrep")            c.nrep           = std::stoi(need(i));
      else if (a == "--ncores")          c.ncores         = std::stoi(need(i));
      else if (a == "--npatterns")       c.Npatterns      = std::stoi(need(i));
      else if (a == "--seed")            c.seed           = (unsigned)std::stoul(need(i));
      else if (a == "--priornu")         c.priornu        = std::stod(need(i));
      else if (a == "--priormu")         c.priormu        = std::stod(need(i));
      else if (a == "--lambda-num")      c.lambda_num     = std::stod(need(i));
      else if (a == "--lambda-len")      c.lambda_len     = std::stod(need(i));
      else if (a == "--backbone-frac")       c.backbone_frac       = std::stod(need(i));
      else if (a == "--backbone-extra-frac") c.backbone_extra_frac = std::stod(need(i));
      else if (a == "--is-boost")        c.is_boost       = std::stod(need(i));
      else if (a == "--cpm-rho")         c.cpm_rho        = std::stod(need(i));
      else if (a == "--rw_sd_mu")        c.rw_sd_mu       = std::stod(need(i));
      else if (a == "--rw_sd_nu")        c.rw_sd_nu       = std::stod(need(i));
      else if (a == "--load-burnin")     c.load_burnin    = std::stod(need(i));
      else if (a == "--ss-rungs")        c.ss_rungs       = std::stoi(need(i));
      else if (a == "--ss-alpha")        c.ss_alpha       = std::stod(need(i));
      else if (a == "--ss-nsteps")       c.ss_nsteps      = std::stoi(need(i));
      else if (a == "--ss-burnin")       c.ss_burnin      = std::stoi(need(i));
      else if (a == "--ss-thin")         c.ss_thin        = std::stoi(need(i));
      else if (a == "--probas")          c.probas         = parse_doubles(need(i));
      else throw std::runtime_error("unknown option: " + a);
    }
  } catch (const std::exception& e) { std::cerr << "Error: " << e.what() << "\n"; return 1; }

  if (c.datafile.empty() || c.results_prefix.empty()) {
    std::cerr << "Usage: " << argv[0]
              << " --config RUN_cfg.txt --datafile F --results-prefix P [options]\n"
              << "  --config reads the run's cfg (priors, lambdas, estimator, probas).\n"
              << "  --results-prefix = run prefix WITHOUT _repK_graph.txt\n";
    return 1;
  }

  Eigen::MatrixXi Mraw = read_binary_csv(c.datafile);
  Eigen::MatrixXi Data = c.transpose ? Mraw.transpose() : Mraw;
  int m = Data.cols(), n = Data.rows();
  std::cout << "Data: " << n << " rows x " << m << " nodes (full data).\n";

  std::vector<double> probas = c.probas;
  double tot = std::accumulate(probas.begin(), probas.end(), 0.0);
  for (double& p : probas) p /= tot;

  auto prior_graph = [ln = c.lambda_num, ll = c.lambda_len](const Eigen::MatrixXd& D) {
    double L = 0.0; int nn = 0; int mm = D.cols();
    for (int i = 0; i < mm; ++i)
      for (int j = i + 1; j < mm; ++j)
        if (D(i, j) != 0.0 && std::isfinite(D(i, j))) { L += D(i, j); ++nn; }
    return nn * std::log(ln) + nn * std::log(ll) - ll * L;
  };

  WaveModelMCMC sampler(Data, c.Npatterns, c.ncores, c.priornu, c.priormu, prior_graph, c.seed);
  sampler.is_backbone_frac       = c.backbone_frac;
  sampler.is_backbone_extra_frac = c.backbone_extra_frac;
  sampler.is_boost               = c.is_boost;
  sampler.cpm_rho                = c.cpm_rho;
  sampler.rw_sd_mu               = c.rw_sd_mu;
  sampler.rw_sd_nu               = c.rw_sd_nu;
  sampler.lambda_num             = c.lambda_num;
  sampler.lambda_len             = c.lambda_len;

  std::cout << "Loading posterior samples to fit reference...\n";
  std::vector<State> post;
  for (int rep = 0; rep < c.nrep; ++rep)
    load_replicate(c.results_prefix + "_rep" + std::to_string(rep), m, n, c.load_burnin, post);
  if (post.empty()) { std::cerr << "No posterior samples loaded.\n"; return 1; }
  std::cout << "Total posterior samples: " << post.size() << "\n";

  Reference ref = sampler.fit_reference(post); post.clear();
  std::cout << "Running GSS: " << c.ss_rungs << " rungs, " << c.ss_nsteps << " steps/rung.\n";
  double logZ = sampler.stepping_stone_gss(ref, c.ss_rungs, c.ss_alpha,
                                           c.ss_nsteps, c.ss_burnin, c.ss_thin, probas, c.outpath);
  std::cout << "\nlog evidence (GSS) = " << std::setprecision(12) << logZ << "\n";
  std::cout << "Per-rung detail: " << c.outpath << "\n";
  return 0;
}


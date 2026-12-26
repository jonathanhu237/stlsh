// Round 33. A copy of consult/r31/order.h (frozen) with one new plan field, the visit order. Visit 0 keeps the
// round 31 storage order. Visit 1 sorts the candidates by (bound, index) and stops at the first bound above the
// current radius: every later candidate has a larger bound and the radius only shrinks, so it would be skipped.
// Inclusion (6) of consult/r31/proof.md holds for any visit order, so the guarantee is unchanged.
// Visit 2 puts the candidates in 1024 buckets of their bound (a counting sort, no comparisons), visits the buckets in
// ascending order and stops at the first bucket whose smallest bound is above the current radius. The bucket index
// never decreases with the bound, so every row of a later bucket has a larger bound.
// Plan field "fuse" 1 counts, looks up and bounds each tile of 65,536 rows while its counts are in cache, keeps the
// warm heap in the same pass, and draws each page's 4-bit uniform from one hash per 16 pages. The scalar reference
// runs the separate passes with the same uniforms, so the checks compare the two.
// Fuse 2 computes the same bounds with less work per row: one lookup in a per-query table of cosines by (count, U),
// no head array when there is no PCA head, one norm array when the residual and full norms are equal (no PCA head),
// and a vector test against the warm heap's top. Fuse 3 also sums each verified distance in four double accumulators
// (the same terms in another order) and prefetches the whole next row.
// Fuse 4 (round 34) is fuse 2 with the four accumulators of fuse 3 and the prefetch of fuse 2 (the first cache line
// of each of the next 32 rows). Fuse 5 adds to fuse 4 a prefetch of every cache line of the row two places ahead.
// Fuse 6 is fuse 4 with early abandoning: after every 64 dimensions the partial sum is compared with the current k-th
// distance, and the row is dropped once the partial sum is larger. Every term is non-negative and rounding is
// monotone, so the full sum would be at least the partial sum and the row could not enter the answer. The answers
// and the verified rows are those of fuse 4 (the scalar reference still sums every dimension).
// Fuse 7 (round 36) screens the rows of the fused pass with 16 bands of the residual norm (rank 0 only): per band and
// count, a lower bound Low of the float Bound over the band's norms and the 16 uniforms gives a count threshold, and a
// row at or above it is skipped without computing its bound. A row is skipped only if a number at most its first bound
// exceeds the radius, so the screen is a deterministic relaxation and costs no level. Fuse 8 is fuse 7 with the early
// abandoning of fuse 6.
// Plan fields s2 and lam (round 36): a second test on rows that pass the first, on the directions with 16 h >= lam
// (all M directions of the bank, not only the t selected ones), with its own table (Table2), its own page uniforms
// (stream 31) and level s2 / 1e6. The miss bound is the sum of the two levels (THEORY.md, section 5).
// Round 42 adds --order-exact 1: exact data-side signs (ExactSigns), the query norm in double for h, s and the
// second-test mask, and a 1e-4 margin on the second table.
// Fuse 9 (round 42) is fuse 8 that also screens with a PCA head (rank > 0). The bands are those of the residual
// norm, the room of a band uses the largest full norm in it, and the thresholds take the head distance pi as 0.
// Bound is nondecreasing in pi (each fma and the final max are monotone), so a row the screen skips has a bound at
// least the threshold for every pi >= 0. Only rows that pass read their head, from a row-major copy, and get the
// exact bound with the same float operations as Head. Rows, bounds, answers and verified rows equal those of the
// dense rank > 0 path; the checks compare them with the scalar reference.
// Included inside the private namespace of stlsh.cc.
namespace order33 {
using std::vector;
using std::string;
using std::pair;
using std::size_t;
using Hit = pair<double,uint32_t>;
using Bytes = vector<uint8_t>;

void Require(bool ok,const char* what) {
  if (!ok) { std::fprintf(stderr,"order test failed at %s\n",what); std::exit(1); }
}
template<class T> void Save(const string& path,const vector<T>& v) {
  std::ofstream out(path,std::ios::binary);
  out.write(reinterpret_cast<const char*>(v.data()),v.size()*sizeof(T));
  out.close();
  Require(bool(out),"write");
}

struct Plan {
  string name, kind;
  int m, t, ppm, warm, pages, byte, fixed, visit=0, fuse=0, kern=0, s2=0, lam=0, pool=0, two=0;
  bool Weighted() const { return kind=="weight" || kind=="conditionalW"; }
  bool Conditional() const { return kind=="conditional" || kind=="conditionalW"; }
  bool Split() const { return kind=="split"; }
  // Round 47 baselines. rank: the sign-count estimate of every row's distance, then the plan.warm rows with the
  // smallest estimate verified (int8 bound first with --q8 1), no test and no guarantee. scan8: the int8 lower bound
  // of every row, then exact distances in bound order until the bound passes the radius (exact k-NN, no signs).
  bool Rank() const { return kind=="rank"; }
  bool Scan8() const { return kind=="scan8"; }
  // Round 50 ablation arms on the path of count, each with its own table (consult/r50/table.cc): ord = the first t
  // directions of the bank and the ordinary sign law (no selection, one law for every bin), hoeff and kl = the
  // selected directions with Hoeffding and KL Chernoff thresholds.
  bool Ord() const { return kind=="ord"; }
  // Round 51: count with a selection depth, the top t of the first m' directions of the bank, on the count tables.
  // depth: m' from the largest cosine of the query with fixed landmark rows (consult/r50/depth), depth<m'>: fixed.
  bool Depth() const { return kind.rfind("depth",0)==0; }
  int FixedDepth() const { return Depth() && kind.size()>5 ? std::stoi(kind.substr(5)) : 0; }
  bool Count() const { return kind=="count" || Ord() || kind=="hoeff" || kind=="kl" || Depth(); }
};

// The direct thresholds store the first score rejected at each grid point.
struct Table {
  int n=0;
  vector<uint16_t> inv, direct;
  void Load(const Args& a,const string& name,int ppm,int maxscore) {
    n=maxscore;
    string path=a.tables+"/"+name+"-"+std::to_string(ppm);
    inv=ReadBin<uint16_t>(path+".bin",512*(n+1)*16);
    if (a.check || a.scalar) direct=ReadBin<uint16_t>(path+".ref",512*801*16);
    Require(*std::max_element(inv.begin(),inv.end())<=800,"grid index");
    // Bin 512 (--wide 1) is for a cut of 2 or more, which happens with more than 2,048 directions: the last bin, but no grid cosine
    // below 0 (index 300) rejects. At a cosine of 0 or more a larger cut only lowers the mismatch probability, so the law of the
    // last bin is an upper bound there, and the answer 300 or more is an upper limit of the cosine at the same level.
    inv.reserve(inv.size()+(n+1)*16);
    for(size_t i=size_t(511)*(n+1)*16,e=size_t(512)*(n+1)*16;i<e;i++) inv.push_back(std::max<uint16_t>(inv[i],300));
    if(!direct.empty()) for(int g=0;g<801;g++) for(int u=0;u<16;u++) direct.push_back(g<300?uint16_t(n+1):direct[(size_t(511)*801+g)*16+u]);
  }
  int Reference(int bin,int score,int u) const {
    if (bin<0) return 800;
    int lo=-1,hi=800;
    while(hi-lo>1) {
      int mid=(lo+hi)/2;
      if(score>=direct[(bin*801+mid)*16+u]) hi=mid;
      else lo=mid;
    }
    return hi;
  }
  int Lookup(int bin,int score,int u) const {
    return bin<0?800:inv[(bin*(n+1)+score)*16+u];
  }
  // Full conditioning integrates no query magnitudes. Form the positive
  // survival recurrence in two buffers with four entries of left padding.
  void Conditional(const vector<double>& h,const vector<int>& v,int ppm,bool check) {
    n=std::accumulate(v.begin(),v.end(),0);
    inv.assign((n+1)*16,800);
    if(check) direct.assign(801*16,n+1);
    int last[16];
    std::fill_n(last,16,n+1);
    vector<double> x(n+6), y(n+6), p(h.size());
    for(int g=0;g<800;g++) {
      const double th=(g-300)/500., mul=th/std::sqrt(2*(1-th*th));
      int j=0;
      for(; j+4<=int(h.size()); j+=4) {
        __m256d z=_mm256_mul_pd(_mm256_loadu_pd(&h[j]),_mm256_set1_pd(mul));
        _mm256_storeu_pd(&p[j],_mm256_mul_pd(_mm256_set1_pd(.5),VEC_ERFC(z)));
      }
      for(;j<int(h.size());j++) p[j]=.5*std::erfc(mul*h[j]);
      double *f=x.data()+4,*d=y.data()+4;
      std::fill_n(x.begin(),5,1.);
      std::fill_n(y.begin(),5,1.);
      int end=0;
      for(int i=0;i<int(h.size());i++) {
        const int a=v[i];
        const double q=std::min(1.,p[i]+1e-14);
        std::fill_n(f+end+1,a,0.);
        end+=a;
#pragma omp simd
        for(int k=1;k<=end;k++) d[k]=(1-q)*f[k]+q*f[k-a];
        std::swap(f,d);
      }
      f[n+1]=0;
      int c=n;
      double budget=ppm*1e-6-1e-9;
      while(c>0 && f[c]<budget) --c;
      for(int u=0;u<16;u++) {
        int bound=c+(((u+1)*f[c]+(15-u)*f[c+1])/16>=budget);
        while(last[u]>bound) inv[16*(--last[u])+u]=g;
        if(check) direct[g*16+u]=last[u];
      }
    }
  }
};

// Round 49: the standard normal upper quantile Phibar^{-1}(p) for 0 < p < 1/2, by bisection on erfc.
inline double NormalUpper(double p) {
  if(p>=0.5) return p==0.5?0.:-NormalUpper(1-p);
  double lo=0,hi=40;
  for(int it=0;it<200;it++) {
    const double mid=(lo+hi)/2;
    if(0.5*std::erfc(mid/std::sqrt(2.))>p) lo=mid; else hi=mid;
  }
  return (lo+hi)/2;
}
// Round 49: the cosine resolution of the selected-sign test at cosine zero (delta method, consult/r48/ood 3.1): the
// count fraction has standard deviation 1 / (2 sqrt t) and slope E[H | H > s] / sqrt(2 pi), with 2 Phibar(s) = t / M.
// Used only to choose the query vector and the stored rank; the test itself uses the exact tables.
inline double SignResolution(int t,int M) {
  const double tail=double(t)/(2.0*M), s=NormalUpper(tail);
  const double eh=std::exp(-s*s/2)/std::sqrt(2*M_PI)/tail;
  return std::sqrt(M_PI/(2.0*t))/eh;
}
struct Cell {
  int begin=0,end=0;
  Index signs;
  vector<double> center, projected;
  Work wk;
};
// Round 42 (--order-exact 1): make the data-side signs those of the double-precision residual. P holds the float
// projections of rows residuals (rows x M, column j at j * rows) from Project. A float dot product of length d with
// one rounded factor differs from the exact one by at most ((d + 1) u + O(u^2)) |g| |w|, u = 2^-24, for any summation
// order with or without fma, so only entries inside (d + 4) u |g| |w| can have the wrong sign. Those are recomputed in
// double from the double residual (error about d 2^-53 |g| |w|) and replaced by +1 or -1. Returns the number of signs
// that changed.
inline long ExactSigns(const float* G,int M,const double* w,const double* wn,int rows,int d,const double* gnorm,
                       float* P) {
  const double u=std::ldexp(1.0,-24)*(d+4)*1.01;
  long changed=0;
  for(int j=0;j<M;j++) {
    const float* g=G+size_t(j)*d;
    for(int i=0;i<rows;i++) {
      float &v=P[size_t(j)*rows+i];
      if(std::abs(double(v))>u*gnorm[j]*wn[i]) continue;
      const double* x=w+size_t(i)*d;
      double e=0;
      for(int k=0;k<d;k++) e+=double(g[k])*x[k];
      const float sv=e>=0?1.f:-1.f;
      changed+=(sv>=0)!=(v>=0);
      v=sv;
    }
  }
  return changed;
}

// Round 78: words between the counters that every tile uses. Without them the counters lie a multiple of 8 KB apart, in the same
// sets of the first-level cache, and more than eight of them (t > 255) push each other out.
#ifndef STLSH_PAD
#define STLSH_PAD 24
#endif
constexpr long kPad=STLSH_PAD;
#ifndef STLSH_APART
#define STLSH_APART 0  // 1: every tile keeps its own counters, as in the diagnostic pass
#endif
struct Data {
  Index ix;
  vector<Cell> cells;
  vector<float> norm, head, full;
  long fixed_signs=0;  // data-side signs changed by ExactSigns (round 42)
  vector<vector<Hit>> truth;  // calibration: the true first order_calib neighbours of each query (distance, ID)
  vector<float> headrow;  // the head in row order (row i at i * pr), read by the screened pass of fuse 9
  vector<uint64_t> suffix;
  Bytes packed;
  vector<double> low,width;
  vector<float> raw;
  vector<uint32_t> pos;  // storage position of each original row
  // Round 51: landmark rows for the selection depth, drawn with a fixed seed that does not depend on the bank, as unit
  // vectors of x - mu (the frame of the stored signs), one after the other.
  vector<double> land;
  int nland=0;
  void Landmarks(int L) {
    if(nland) return;
    const int n=ix.n, d=ix.d;
    vector<uint32_t> ids(n);
    std::iota(ids.begin(),ids.end(),0u);
    std::mt19937_64 rng(0x4c414e444d41524bull);
    L=std::min(L,n);
    for(int i=0;i<L;i++) std::swap(ids[i],ids[i+int(rng()%uint64_t(n-i))]);
    for(int i=0;i<L;i++) {
      const float* row=raw.data()+size_t(ids[i])*d;
      vector<double> v(d);
      double v2=0;
      for(int j=0;j<d;j++) { v[j]=double(row[j])-ix.mu[j]; v2+=v[j]*v[j]; }
      if(!(v2>0)) continue;
      const double inv=1/std::sqrt(v2);
      for(int j=0;j<d;j++) land.push_back(v[j]*inv);
      nland++;
    }
    Require(nland>0,"landmarks");
  }
  // Magnitude bits |g_j . w_x| >= tau |w_x| of each row for the 2,048 directions, row order, for the two-bit test.
  vector<uint64_t> magbuf;
  uint64_t* rowmag=nullptr;
  void RowMags(double tau) { RowMagsImpl(tau); }
  // The first min(M, 2048) signs of each row in row order (rsw words per row), for the second test (plan field s2).
  vector<uint64_t> rowbuf;
  uint64_t* rowsig=nullptr;  // 64-byte aligned, rsw words per row (4 cache lines at M = 2048)
  int rsw=0;
  void RowSigns() {
    if(rowsig) return;
    const auto &s=cells.front().signs;
    const int n=ix.n, M=std::min(ix.M,2048);
    Require(M%64==0,"row sign width");
    rsw=M/64;
    rowbuf.assign(size_t(n)*rsw+8,0);
    rowsig=rowbuf.data();
    while(reinterpret_cast<uintptr_t>(rowsig)%64) rowsig++;
    uint64_t* out=rowsig;
#pragma omp parallel for schedule(static)
    for(long w=0;w<s.nw;w++)
      for(int j=0;j<M;j++) {
        uint64_t bits=s.planes[size_t(j)*s.nw+w];
        while(bits) {
          const long r=64*w+__builtin_ctzll(bits);
          if(r<n) out[size_t(r)*rsw+j/64]|=1ull<<(j%64);
          bits&=bits-1;
        }
      }
  }
  // Round 45 (--q8 1): an int8 copy of each row in row order. With v = x - mu and s = max_j |v_j| / 127, row p stores
  // c = round(v / s) (cstride bytes, zero padded) and {s, e, sum c^2}, where e >= ||v - s c||. Query::Lower8 turns it
  // into a lower bound on the distance that never exceeds the true one, so a row it removes could not be an answer.
  // Round 74 (--terms 1): the three numbers lie in the last 16 bytes of the row itself, in its zero padding if they fit there, or
  // else in one more cache line. A row visited on its own then needs no line from a second array.
  struct Meta8 { float s, e; int32_t c2, pad; };
  vector<int8_t> codebuf;
  int8_t* codes=nullptr;  // 64-byte aligned
  int cstride=0, cwidth=0;  // bytes from row to row, and the bytes that the dot product reads
  vector<Meta8> meta8;    // --terms 0
  bool inrow=true;        // --terms, set by Build
  const char* terms=nullptr;
  size_t tstep=0;
  const Meta8& Terms(int p) const { return *reinterpret_cast<const Meta8*>(terms+size_t(p)*tstep); }
  double Mu(int j) const { return ix.mu.empty()?0.:ix.mu[j]; }
  void RowCodes() {
    if(codes) return;
    const int n=ix.n, d=ix.d;
    cwidth=(d+31)/32*32;
    cstride=(d+(inrow?int(sizeof(Meta8)):0)+63)/64*64;
    Require(long(cwidth)*127*32767/16<(1L<<31),"int8 copy width");
    codebuf.assign(size_t(n)*cstride+64,0);
    codes=codebuf.data();
    while(reinterpret_cast<uintptr_t>(codes)%64) codes++;
    if(inrow) { terms=reinterpret_cast<const char*>(codes)+cstride-sizeof(Meta8); tstep=cstride; }
    else { meta8.assign(n,Meta8{0,0,0,0}); terms=reinterpret_cast<const char*>(meta8.data()); tstep=sizeof(Meta8); }
#pragma omp parallel for schedule(static)
    for(int p=0;p<n;p++) {
      const float* row=raw.data()+size_t(ix.perm[p])*d;
      double m=0,v2=0;
      for(int j=0;j<d;j++) {
        const double v=double(row[j])-Mu(j);
        m=std::max(m,std::abs(v));
        v2+=v*v;
      }
      const float sc=float(m/127);
      int8_t* c=codes+size_t(p)*cstride;
      double e2=0;
      long c2=0;
      for(int j=0;j<d;j++) {
        const double v=double(row[j])-Mu(j);
        const long k=sc>0?std::max(-127L,std::min(127L,std::lrint(v/double(sc)))):0;
        c[j]=int8_t(k);
        const double r=v-double(sc)*double(k);
        e2+=r*r;
        c2+=k*k;
      }
      // Round the error norm up: the relative 1e-6 covers the rounding of e2, the 1e-7 |v| that of v itself.
      const double e=std::sqrt(e2)*(1+1e-6)+1e-7*std::sqrt(v2);
      float ef=float(e);
      if(double(ef)<e) ef=std::nextafter(ef,std::numeric_limits<float>::infinity());
      const_cast<Meta8&>(Terms(p))=Meta8{sc,ef,int32_t(c2),0};
    }
  }
  // Round 74 (plan field t = 0): the pilot sample, S rows drawn with the seed of the landmarks (which are its first rows), by
  // their numbers in base.bin, so that the sample does not depend on the directions. Their int8 copies lie one after the other.
  vector<int8_t> pilotbuf;
  int8_t* pilot=nullptr;
  vector<Meta8> pilotmeta;
  vector<float> pilotlen;  // the length of the residual that the signs belong to
  void Pilot(int S) {
    if(pilot) return;
    RowCodes();
    const int n=ix.n;
    vector<uint32_t> ids(n);
    std::iota(ids.begin(),ids.end(),0u);
    std::mt19937_64 rng(0x4c414e444d41524bull);
    S=std::min(S,n);
    pilotbuf.assign(size_t(S)*cstride+64,0);
    pilot=pilotbuf.data();
    while(reinterpret_cast<uintptr_t>(pilot)%64) pilot++;
    vector<int> at(n);
    for(int p=0;p<n;p++) at[ix.perm[p]]=p;
    for(int i=0;i<S;i++) {
      std::swap(ids[i],ids[i+int(rng()%uint64_t(n-i))]);
      const int p=at[ids[i]];
      std::memcpy(pilot+size_t(i)*cstride,codes+size_t(p)*cstride,cstride);
      pilotmeta.push_back(Terms(p));
      pilotlen.push_back(norm[p]);
    }
  }
  void RowMagsImpl(double tau) {
    if(rowmag) return;
    RowSigns();
    auto &x=ix;
    auto &c=cells.front();
    const int n=x.n, d=x.d, M=2048, B=1024, nb=(n+B-1)/B;
    Require(x.pr==0 && x.G.size()>=size_t(M)*d && c.begin==0 && c.end==n,"two-bit inputs");
    magbuf.assign(size_t(n)*32+8,0);
    rowmag=magbuf.data();
    while(reinterpret_cast<uintptr_t>(rowmag)%64) rowmag++;
    uint64_t* out=rowmag;
    long bad=0;
    // The same residuals and projections as Build, so the signs match the planes bit for bit.
#pragma omp parallel for schedule(dynamic) reduction(+:bad)
    for(int bi=0;bi<nb;bi++) {
      const int b0=bi*B, rows=std::min(B,n-b0);
      vector<float> res(size_t(rows)*d), pro(size_t(rows)*M);
      vector<double> centered(d),y,w,lim(rows);
      for(int i=0;i<rows;i++) {
        auto row=raw.data()+size_t(x.perm[b0+i])*d;
        double f2=0;
        for(int j=0;j<d;j++) {
          centered[j]=row[j]-c.center[j];
          f2+=centered[j]*centered[j];
        }
        QueryResidual(x,centered,y,w);
        std::copy(w.begin(),w.end(),res.begin()+size_t(i)*d);
        lim[i]=tau*std::sqrt(f2);
      }
      Project(x.G.data(),M,res.data(),rows,d,pro.data());
      for(int i=0;i<rows;i++) {
        uint64_t* o=out+size_t(b0+i)*32;
        const uint64_t* sg=rowsig+size_t(b0+i)*rsw;
        for(int j=0;j<M;j++) {
          const float v=pro[size_t(j)*rows+i];
          if(std::abs(double(v))>=lim[i]) o[j/64]|=1ull<<(j%64);
          if(((sg[j/64]>>(j%64))&1ull)!=uint64_t(v>=0)) bad++;
        }
      }
    }
    Require(bad==0,"two-bit signs agree with the planes");
  }
  int stride=0;
  bool same=false;  // no PCA head and norm == full bit for bit, so the bounds can read one array
  double rank_time=0,share=0;
  // Sixteen equal-population bands of the row norm with the smallest and largest norm of each band, an exact
  // full-data quantity used by the screened pass (fuse 7 and 8).
  vector<uint8_t> band;
  float bandlo[16]={}, bandhi[16]={}, fullhi[16]={};
  void Bands(int n) {
    vector<float> s(norm.begin(),norm.begin()+n);
    std::sort(s.begin(),s.end());
    float edge[15];
    for(int j=1;j<16;j++) edge[j-1]=s[size_t(j)*n/16];
    band.assign(stride+16,0);
    for(int k=0;k<16;k++) { bandlo[k]=std::numeric_limits<float>::infinity(); bandhi[k]=fullhi[k]=0; }
    for(int i=0;i<n;i++) {
      const int k=int(std::upper_bound(edge,edge+15,norm[i])-edge);
      band[i]=uint8_t(k);
      bandlo[k]=std::min(bandlo[k],norm[i]);
      bandhi[k]=std::max(bandhi[k],norm[i]);
      fullhi[k]=std::max(fullhi[k],full[i]);  // equal to bandhi without a head (norm == full)
    }
    for(int k=0;k<16;k++) if(bandlo[k]>bandhi[k]) bandlo[k]=bandhi[k]=fullhi[k]=0;
  }
  // Round 74 (--direct): the test compares the count of a row with the threshold of its group and drops the row or not, without
  // a bound of its own. kGroups groups of equal size by the row norm, and one uniform on 0..15 per row, drawn once from the
  // number of the row in the input, with a stream of its own: it does not depend on the directions or on the storage order.
  static constexpr int kGroups=64;
  double gmax=0;  // the largest norm of a direction
  vector<uint8_t> group,unif;
  float grouplo[kGroups]={}, grouphi[kGroups]={}, groupfull[kGroups]={};
  void Groups(const Args& a,int n) {
    vector<float> s(norm.begin(),norm.begin()+n);
    std::sort(s.begin(),s.end());
    float edge[kGroups-1];
    for(int j=1;j<kGroups;j++) edge[j-1]=s[size_t(j)*n/kGroups];
    group.assign(stride+32,0);
    unif.assign(stride+32,0);
    for(int k=0;k<kGroups;k++) { grouplo[k]=std::numeric_limits<float>::infinity(); grouphi[k]=groupfull[k]=0; }
    const uint64_t seed=StreamSeed(a.seed,kStreamRowU);
    for(int i=0;i<n;i++) {
      const int k=int(std::upper_bound(edge,edge+kGroups-1,norm[i])-edge);
      group[i]=uint8_t(k);
      unif[i]=a.uniforms?uint8_t(Mix64(seed+0x9E3779B97F4A7C15ull*(uint64_t(ix.perm[i])+1))>>60):15;
      grouplo[k]=std::min(grouplo[k],norm[i]);
      grouphi[k]=std::max(grouphi[k],norm[i]);
      groupfull[k]=std::max(groupfull[k],full[i]);
    }
    for(int k=0;k<kGroups;k++) if(grouplo[k]>grouphi[k]) grouplo[k]=grouphi[k]=groupfull[k]=0;
  }
  // Round 49 (--shift, consult/r48/ood): the bottom subspace of the full-base covariance. bH holds brank rows of d
  // doubles, the eigenvectors of the brank smallest eigenvalues, bmuH = H mu. Per row in storage order: bu = H v (brank
  // floats) and vmu = v . mu (float), v = x - mu. Per norm band: the extrema of v . mu, of s = a^2 + 2 v . mu (a the
  // stored norm), the largest |v . mu| and the largest ||u|| (rounded up). sigrho is the cosine resolution of the test
  // at the reference count 192, bvar the variance rule's rank, bmean_a and bmean_e the full-data means of a and ||u||.
  // Round 52: bue holds ||u|| per row (from the float u, rounded up to a float) for the margin of ShiftPi.
  int brank=0, bvar=0;
  double sigrho=0, bmean_a=0, bmean_e=0, mu2=0, bshare=0, bsec=0;
  vector<double> bH, bmuH;
  vector<float> bu, vmu, bue;
  double vmulo[16]={}, vmuhi[16]={}, slo[16]={}, shi[16]={}, ehi[16]={}, vmuabs[16]={};
  void Bottom(const Args& a) {
    auto &x=ix;
    const int n=x.n,d=x.d;
    Require(cells.size()==1 && x.pr==0 && a.cells.empty() && !band.empty() && !x.mu.empty(),"shift inputs");
    Require(x.M>=192,"shift needs M >= 192 (the reference count of the rank rule)");
    {
      double nmax=0,m2=0;
      for(int p=0;p<n;p++) nmax=std::max(nmax,double(full[p]));
      for(int j=0;j<d;j++) m2+=x.mu[j]*x.mu[j];
      Require(nmax<1e15 && std::sqrt(m2)<1e15,"data scale (the float bounds need norms well inside float range)");
    }
    auto start=Clock::now();
    // Covariance of the centered rows in double: 32 fixed chunks, each over tiles of 128 transposed rows, summed in
    // chunk order, so the result does not depend on the thread count.
    const int K=32,T=128;
    vector<double> acc(size_t(K)*d*d,0.);
#pragma omp parallel for schedule(dynamic)
    for(int k=0;k<K;k++) {
      const int r0=int(long(n)*k/K), r1=int(long(n)*(k+1)/K);
      double* C=acc.data()+size_t(k)*d*d;
      vector<double> tile(size_t(d)*T);
      for(int b=r0;b<r1;b+=T) {
        const int m=std::min(T,r1-b);
        for(int i=0;i<m;i++) {
          const float* row=raw.data()+size_t(b+i)*d;
          for(int j=0;j<d;j++) tile[size_t(j)*T+i]=double(row[j])-x.mu[j];
        }
        for(int j=0;j<d;j++) {
          const double* tj=&tile[size_t(j)*T];
          for(int l=j;l<d;l++) {
            const double* tl=&tile[size_t(l)*T];
            double s=0;
#pragma omp simd reduction(+:s)
            for(int i=0;i<m;i++) s+=tj[i]*tl[i];
            C[size_t(j)*d+l]+=s;
          }
        }
      }
    }
    vector<double> cov(size_t(d)*d,0.);
    for(int k=0;k<K;k++)
      for(int j=0;j<d;j++)
        for(int l=j;l<d;l++) cov[size_t(j)*d+l]+=acc[size_t(k)*d*d+size_t(j)*d+l];
    acc=vector<double>();
    for(int j=0;j<d;j++)
      for(int l=j;l<d;l++) { cov[size_t(j)*d+l]/=n; cov[size_t(l)*d+j]=cov[size_t(j)*d+l]; }
    // Eigenvalues in ascending order, eigenvector of lam[j] in column j of vec (d x d, row major).
    vector<double> lam(d), vec(size_t(d)*d);
#ifdef SIGN_SEARCH_EIGEN
    {
      Eigen::Map<const Eigen::MatrixXd> cm(cov.data(),d,d);
      Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(cm);
      Require(es.info()==Eigen::Success,"covariance eigen");
      for(int j=0;j<d;j++) {
        lam[j]=es.eigenvalues()[j];
        for(int i=0;i<d;i++) vec[size_t(i)*d+j]=es.eigenvectors()(i,j);
      }
    }
#else
    {
      vector<double> w,U;
      JacobiEigen(cov,d,w,U);  // descending, eigenvectors in the columns of U
      for(int j=0;j<d;j++) {
        lam[j]=w[d-1-j];
        for(int i=0;i<d;i++) vec[size_t(i)*d+j]=U[size_t(i)*d+(d-1-j)];
      }
    }
#endif
    // The cosine resolution of the test at cosine zero for the reference count t = 192 of the M directions (delta
    // method): sigma = sqrt(pi / (2 t)) / E[H | H > s] with 2 Phibar(s) = t / M.
    sigrho=SignResolution(192,x.M);
    double tr=0;
    for(double v:lam) tr+=std::max(0.,v);
    double cum=0;
    bvar=0;
    if(tr>0)
      for(int j=0;j<d;j++) {
        cum+=std::max(0.,lam[j]);
        if(cum<=sigrho*sigrho*tr) bvar=j+1;
        else break;
      }
    // The stored rank: the largest of 1, 2, 4, 8 (one AVX2 register of floats) within the variance rule, else 0.
    brank=0;
    if(a.shift_rank>=0) brank=a.shift_rank;
    else for(int r:{1,2,4,8}) if(r<=bvar && r<d) brank=r;
    Require((brank==0 || brank==1 || brank==2 || brank==4 || brank==8) && brank<d,"shift rank");
    double part=0;
    for(int j=0;j<brank;j++) part+=std::max(0.,lam[j]);
    bshare=tr>0?part/tr:0;
    bH.assign(size_t(brank)*d,0.);
    bmuH.assign(brank,0.);
    for(int j=0;j<brank;j++)
      for(int i=0;i<d;i++) {
        bH[size_t(j)*d+i]=vec[size_t(i)*d+j];
        bmuH[j]+=vec[size_t(i)*d+j]*x.mu[i];
      }
    mu2=0;
    for(int i=0;i<d;i++) mu2+=x.mu[i]*x.mu[i];
    bu.assign(size_t(n)*brank,0.f);
    vmu.assign(n,0.f);
    bue.assign(brank?n:0,0.f);
    vector<double> erow(n);
#pragma omp parallel for schedule(static)
    for(int p=0;p<n;p++) {
      const float* row=raw.data()+size_t(x.perm[p])*d;
      double vm=0,u[8]={};
      for(int i=0;i<d;i++) {
        const double v=double(row[i])-x.mu[i];
        vm+=v*x.mu[i];
        for(int j=0;j<brank;j++) u[j]+=v*bH[size_t(j)*d+i];
      }
      vmu[p]=float(vm);
      double e2=0;
      for(int j=0;j<brank;j++) {
        const float f=float(u[j]);
        bu[size_t(p)*brank+j]=f;
        e2+=double(f)*f;
      }
      erow[p]=std::sqrt(e2);
      if(brank) {
        float f=float(erow[p]);
        if(double(f)<erow[p]) f=std::nextafter(f,std::numeric_limits<float>::infinity());
        bue[p]=f;
      }
    }
    for(int k=0;k<16;k++) {
      vmulo[k]=slo[k]=std::numeric_limits<double>::infinity();
      vmuhi[k]=shi[k]=-std::numeric_limits<double>::infinity();
      ehi[k]=vmuabs[k]=0;
    }
    double sa=0,se=0;
    for(int p=0;p<n;p++) {
      const int k=band[p];
      const double vm=vmu[p], na=norm[p], sv=na*na+2*vm;
      vmulo[k]=std::min(vmulo[k],vm); vmuhi[k]=std::max(vmuhi[k],vm);
      slo[k]=std::min(slo[k],sv); shi[k]=std::max(shi[k],sv);
      ehi[k]=std::max(ehi[k],erow[p]*(1+1e-6)); vmuabs[k]=std::max(vmuabs[k],std::abs(vm));
      sa+=na; se+=erow[p];
    }
    for(int k=0;k<16;k++) if(vmulo[k]>vmuhi[k]) vmulo[k]=vmuhi[k]=slo[k]=shi[k]=0;
    bmean_a=sa/n; bmean_e=se/n;
    bsec=Sec(start,Clock::now());
  }

  void Basis(const Args& a) {
    Index &x=ix;
    x.X.resize(raw.size());
#pragma omp parallel for schedule(static)
    for(int i=0;i<x.n;i++)
      for(int j=0;j<x.d;j++)
        x.X[size_t(i)*x.d+j]=raw[size_t(x.perm[i])*x.d+j]-float(x.mu[j]);
    for(int r:{4,8,16}) {
      if (r>=x.d) continue;
      double energy=0;
      int it=0;
      auto start=Clock::now();
      auto basis=PcaBasis(x,r,&energy,&it);
      auto seconds=Sec(start,Clock::now());
      Save(a.basis+std::to_string(r),basis);
      std::printf("{\"rank\":%d,\"iterations\":%d,\"seconds\":%.8f,\"energy\":%.15g}\n",r,it,seconds,energy);
    }
  }

  // Row i of the base file is stored at position rank[i].
  void Store(vector<uint32_t> rank) {
    const int n=ix.n;
    ix.perm.assign(n,UINT32_MAX);
    for(int i=0;i<n;i++) {
      Require(rank[i]<unsigned(n) && ix.perm[rank[i]]==UINT32_MAX,"permutation");
      ix.perm[rank[i]]=i;
    }
    pos=std::move(rank);
  }
  // Round 74 (--rank sign): the rows are sorted by their first 64 signs. Rows that share the first signs are closer to
  // each other than two random rows on average, so the candidates of a query come in runs and the search reads memory in
  // longer stretches. The rows that share a uniform now depend on the directions, but the uniforms do not: given the
  // directions, the uniform of every row is still uniform, which is all that the proof uses (THEORY.md).
  vector<uint32_t> SignOrder() const {
    const int n=ix.n,d=ix.d,bits=std::min(64,ix.M);
    vector<pair<uint64_t,uint32_t>> key(n);
#pragma omp parallel for schedule(dynamic)
    for(int b=0;b<n;b+=1024) {
      const int rows=std::min(n-b,1024);
      vector<float> res(size_t(rows)*d),pro(size_t(rows)*bits);
      for(int i=0;i<rows;i++)
        for(int j=0;j<d;j++) res[size_t(i)*d+j]=float(double(raw[size_t(b+i)*d+j])-ix.mu[j]);
      Project(ix.G.data(),bits,res.data(),rows,d,pro.data());
      for(int i=0;i<rows;i++) {
        uint64_t k=0;
        for(int j=0;j<bits;j++) k=2*k+(pro[size_t(j)*rows+i]>=0);
        key[b+i]={k,uint32_t(b+i)};
      }
    }
    std::sort(key.begin(),key.end());
    vector<uint32_t> rank(n);
    for(int p=0;p<n;p++) rank[key[p].second]=uint32_t(p);
    return rank;
  }
  void Build(const Args& a,vector<float>& base,int n,int d) {
    auto &x=ix;
    raw.swap(base);
    x.n=n; x.d=d; x.pr=a.pca; x.M=a.M;
    inrow=a.terms;
    x.vpp=a.page/(4*d);
    Require(x.vpp>0 && a.pca<d && a.k>0 && !a.screen && !a.jl && !a.lists &&
            a.ladder.empty() && a.cs==vector<double>{1} && a.order_passes>=1,"settings");
    x.npages=(n+x.vpp-1)/x.vpp;
    Require(a.rank!="sign" || a.cells.empty(),"--rank sign with --cells");
    if(a.rank!="sign") Store(ReadBin<uint32_t>(a.rank,n));  // else SignOrder, once the directions are drawn
    x.mu.resize(d);
    if(a.center!="0") {
      for(int i=0;i<n;i++)
        for(int j=0;j<d;j++) x.mu[j]+=raw[size_t(i)*d+j];
      for(auto &v:x.mu) v/=n;
    }
    if(a.order=="basis") {  // no directions here, and the basis does not depend on the order
      if(a.rank=="sign") { vector<uint32_t> same(n); std::iota(same.begin(),same.end(),0u); Store(std::move(same)); }
      Basis(a);
      return;
    }
    if(x.pr) x.V=ReadBin<double>(a.basis+std::to_string(x.pr),d*x.pr);
    if(a.cells.empty()) {
      cells.resize(1);
      cells[0].center=x.mu;
      cells[0].end=n;
    } else {
      int k=std::max(1,int(std::lround(n/1000.)));
      auto ctr=ReadBin<float>(a.cells+".cent",size_t(k)*d);
      auto cuts=ReadBin<int32_t>(a.cells+".cuts",k+1);
      Require(cuts[0]==0 && cuts.back()==n && std::is_sorted(cuts.begin(),cuts.end()),"cell cover");
      for(int i=0;i<k;i++) if(cuts[i]!=cuts[i+1]) {
        cells.emplace_back();
        auto &c=cells.back();
        c.begin=cuts[i]; c.end=cuts[i+1];
        c.center.assign(ctr.begin()+size_t(i)*d,ctr.begin()+size_t(i+1)*d);
      }
    }
    x.G.resize(size_t(x.M)*d);
    std::mt19937_64 rng(StreamSeed(a.seed,kStreamBank));
    std::normal_distribution<float> normal(0.f,1.f);
    for(auto &v:x.G) v=normal(rng);
    if(!a.savebank.empty()) Save(a.savebank,x.G);
    if(a.rank=="sign") Store(SignOrder());
    stride=(n+7)/8*8;
    norm.resize(stride);
    full.resize(stride);
    head.resize(size_t(stride)*x.pr);
    for(auto &c:cells) {
      auto &s=c.signs;
      s.n=c.end-c.begin;
      s.nw=(s.n+63)/64;
      s.plane_bytes=(s.n+7)/8;
      s.planes.resize(s.nw*x.M);
      c.wk.sl.resize((s.nw+kPad)*kNbit);
      c.wk.cnt.resize(s.nw*64);
      if(!a.cells.empty()) {
        vector<double> y,z;
        QueryResidual(x,c.center,y,z);
        c.projected.resize(x.M);
        for(int i=0;i<x.M;i++) c.projected[i]=QueryDot(&x.G[size_t(i)*d],z.data(),d);
      }
    }
    // Norms of the directions for ExactSigns, rounded up.
    vector<double> gnorm(a.order_exact?x.M:0);
    for(int j=0;j<int(gnorm.size());j++) {
      double s2=0;
      for(int k=0;k<d;k++) s2+=double(x.G[size_t(j)*d+k])*x.G[size_t(j)*d+k];
      gnorm[j]=std::sqrt(s2)*(1+1e-9);
      gmax=std::max(gmax,gnorm[j]);
    }
    long fixed=0;
    // Compute each cell in independent groups of 1024 rows.
    vector<pair<int,int>> tiles;
    for(int i=0;i<int(cells.size());i++)
      for(int p=cells[i].begin;p<cells[i].end;p+=1024) tiles.emplace_back(i,p);
#pragma omp parallel for schedule(dynamic) reduction(+:fixed)
    for(int z=0;z<int(tiles.size());z++) {
      auto [idx,b]=tiles[z];
      auto &c=cells[idx];
      auto &s=c.signs;
      int rows=std::min(c.end-b,1024);
      vector<float> res(size_t(rows)*d), pro(size_t(rows)*x.M);
      vector<double> centered(d),y,w,wd(a.order_exact?size_t(rows)*d:0),wn(rows);
      for(int i=0;i<rows;i++) {
        auto p=b+i;
        auto row=raw.data()+size_t(x.perm[p])*d;
        double f2=0;
        for(int j=0;j<d;j++) {
          centered[j]=row[j]-c.center[j];
          f2+=centered[j]*centered[j];
        }
        full[p]=std::sqrt(f2);
        norm[p]=QueryResidual(x,centered,y,w);
        for(int j=0;j<x.pr;j++) head[j*stride+p]=y[j];
        std::copy(w.begin(),w.end(),res.begin()+size_t(i)*d);
        if(a.order_exact) {
          std::copy(w.begin(),w.end(),wd.begin()+size_t(i)*d);
          double s2=0;
          for(double v:w) s2+=v*v;
          wn[i]=std::sqrt(s2);
        }
      }
      Project(x.G.data(),x.M,res.data(),rows,d,pro.data());
      if(a.order_exact) fixed+=ExactSigns(x.G.data(),x.M,wd.data(),wn.data(),rows,d,gnorm.data(),pro.data());
      for(int j=0;j<x.M;j++)
        for(int w=0;w<rows;w+=64) {
          uint64_t bits=0;
          for(int k=0;k<std::min(rows-w,64);k++)
            bits|=uint64_t(pro[j*rows+w+k]>=0) << k;
          s.planes[j*s.nw+(b-c.begin+w)/64]=bits;
        }
    }
    fixed_signs=fixed;
    x.amax=*std::max_element(full.begin(),full.end());
    if(cells.size()==1) Bands(n);
    if(a.direct && cells.size()==1) Groups(a,n);
    headrow.resize(size_t(n)*x.pr);
    for(int i=0;i<n;i++)
      for(int j=0;j<x.pr;j++) headrow[size_t(i)*x.pr+j]=head[j*stride+i];
    // Keep the suffix in row order for the split control.
    if(x.M>=768 && cells.size()==1) {
      auto &s=cells.front().signs;
      suffix.resize(4*n);
#pragma omp parallel for schedule(static)
      for(int p=0;p<n;p++)
        for(int j=0;j<256;j++)
          suffix[4*p+j/64]|=((s.planes[(j+512)*s.nw+p/64]>>(p%64))&1ull)<<(j%64);
    }
    packed.resize(head.size());
    for(int j=0;j<x.pr;j++) {
      auto row=&head[j*stride];
      auto mm=std::minmax_element(row,row+n);
      double l=*mm.first, w=(double(*mm.second)-l)/256;
      low.push_back(l); width.push_back(w);
      for(int i=0;i<n;i++) {
        int code=w>0?std::min(255,int((row[i]-l)/w)):0;
        packed[j*stride+i]=code;
        Require(l+w*code<=double(row[i])+1e-12*(1+x.amax) &&
                l+w*(code+1)>=double(row[i])-1e-12*(1+x.amax),"head interval");
      }
    }
    same=x.pr==0 && std::memcmp(norm.data(),full.data(),sizeof(float)*n)==0;
    if(a.shift) Bottom(a);  // round 49: part of the index, so its time counts in build_s
    if(a.q8) RowCodes();  // round 46: part of the index, so its time counts in build_s
  }
};

inline int Weight(double h) { return 1+(h>=1)+(h>=1.5)+(h>=2); }
inline int Bin(double s) { return s>=0 && s<2 ? int(s*256) : -1; }
inline float Cosine(int g) {
  // A larger cosine weakens the lower bound.
  return g==800?1.f:std::nextafter(float((g-300)/500.),1.f);
}
constexpr uint64_t kGolden=0x9E3779B97F4A7C15ull;
// The 4-bit uniform of a page: round 31 hashes every page, fused plans take 4 bits of one hash per 16 pages.
inline int PageU(uint64_t useed,int p,bool fixed,bool fuse) {
  if(fixed) return 15;
  if(fuse) return int((Mix64(useed+kGolden*(uint64_t(p/16)+1))>>(4*(p%16)))&15);
  return int(PageV(useed,p)>>49);
}
// Round 74 (--fproj): g . z in single precision, four sums of eight lanes. The error is at most (d / 32 + 8) 6e-8 |g| |z|. Values
// within it of the cut between the directions that count and the others are computed again in double precision (Search).
inline double ProjectF(const float* g,const float* z,int d) {
  int j=0;
  double tail=0;
#ifdef __AVX2__
  __m256 s0=_mm256_setzero_ps(),s1=s0,s2=s0,s3=s0;
  for(;j+32<=d;j+=32) {
    s0=_mm256_fmadd_ps(_mm256_loadu_ps(g+j),_mm256_loadu_ps(z+j),s0);
    s1=_mm256_fmadd_ps(_mm256_loadu_ps(g+j+8),_mm256_loadu_ps(z+j+8),s1);
    s2=_mm256_fmadd_ps(_mm256_loadu_ps(g+j+16),_mm256_loadu_ps(z+j+16),s2);
    s3=_mm256_fmadd_ps(_mm256_loadu_ps(g+j+24),_mm256_loadu_ps(z+j+24),s3);
  }
  s0=_mm256_add_ps(_mm256_add_ps(s0,s1),_mm256_add_ps(s2,s3));
  alignas(32) float lane[8];
  _mm256_store_ps(lane,s0);
  for(float v:lane) tail+=v;
#endif
  for(;j<d;j++) tail+=double(g[j])*z[j];
  return tail;
}
// Squared distance of a float row to a query given in double, in four double accumulators of four lanes each.
inline double Distance4(const float* row,const double* q,int d) {
  int j=0;
  double tail=0;
#ifdef __AVX2__
  __m256d s0=_mm256_setzero_pd(),s1=s0,s2=s0,s3=s0;
  for(;j+16<=d;j+=16) {
    const __m256 a=_mm256_loadu_ps(row+j),b=_mm256_loadu_ps(row+j+8);
    const __m256d d0=_mm256_sub_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(a)),_mm256_loadu_pd(q+j));
    const __m256d d1=_mm256_sub_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(a,1)),_mm256_loadu_pd(q+j+4));
    const __m256d d2=_mm256_sub_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(b)),_mm256_loadu_pd(q+j+8));
    const __m256d d3=_mm256_sub_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(b,1)),_mm256_loadu_pd(q+j+12));
    s0=_mm256_fmadd_pd(d0,d0,s0);
    s1=_mm256_fmadd_pd(d1,d1,s1);
    s2=_mm256_fmadd_pd(d2,d2,s2);
    s3=_mm256_fmadd_pd(d3,d3,s3);
  }
  alignas(32) double lane[4];
  _mm256_store_pd(lane,_mm256_add_pd(_mm256_add_pd(s0,s1),_mm256_add_pd(s2,s3)));
  tail=(lane[0]+lane[1])+(lane[2]+lane[3]);
#endif
  for(;j<d;j++) {
    const double v=double(row[j])-q[j];
    tail+=v*v;
  }
  return tail;
}
// Distance4 that stops once the partial sum, combined in the same order as the full sum, exceeds limit. Returns the
// full sum, or a partial sum larger than limit.
inline double Distance4Cut(const float* row,const double* q,int d,double limit,bool& cut) {
  int j=0;
  double tail=0;
  cut=false;
#ifdef __AVX2__
  __m256d s0=_mm256_setzero_pd(),s1=s0,s2=s0,s3=s0;
  alignas(32) double lane[4];
  for(;j+16<=d;j+=16) {
    const __m256 a=_mm256_loadu_ps(row+j),b=_mm256_loadu_ps(row+j+8);
    const __m256d d0=_mm256_sub_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(a)),_mm256_loadu_pd(q+j));
    const __m256d d1=_mm256_sub_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(a,1)),_mm256_loadu_pd(q+j+4));
    const __m256d d2=_mm256_sub_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(b)),_mm256_loadu_pd(q+j+8));
    const __m256d d3=_mm256_sub_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(b,1)),_mm256_loadu_pd(q+j+12));
    s0=_mm256_fmadd_pd(d0,d0,s0);
    s1=_mm256_fmadd_pd(d1,d1,s1);
    s2=_mm256_fmadd_pd(d2,d2,s2);
    s3=_mm256_fmadd_pd(d3,d3,s3);
    if(((j+16)&63)==0 && j+16<d) {
      _mm256_store_pd(lane,_mm256_add_pd(_mm256_add_pd(s0,s1),_mm256_add_pd(s2,s3)));
      const double part=(lane[0]+lane[1])+(lane[2]+lane[3]);
      if(part>limit) { cut=true; return part; }
    }
  }
  _mm256_store_pd(lane,_mm256_add_pd(_mm256_add_pd(s0,s1),_mm256_add_pd(s2,s3)));
  tail=(lane[0]+lane[1])+(lane[2]+lane[3]);
#endif
  for(;j<d;j++) {
    const double v=double(row[j])-q[j];
    tail+=v*v;
  }
  return tail;
}
// Round 45: the dot product of an int8 row copy and a 16-bit query copy, exact in integers. len is a multiple of 64.
inline long Dot8Ref(const int8_t* c,const int16_t* k,int len) {
  long s=0;
  for(int j=0;j<len;j++) s+=long(c[j])*k[j];
  return s;
}
inline long Dot8(const int8_t* c,const int16_t* k,int len) {
#ifdef __AVX2__
  __m256i s0=_mm256_setzero_si256(),s1=s0;
  for(int j=0;j<len;j+=32) {
    const __m256i a0=_mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(c+j)));
    const __m256i a1=_mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(c+j+16)));
    s0=_mm256_add_epi32(s0,_mm256_madd_epi16(a0,_mm256_loadu_si256(reinterpret_cast<const __m256i*>(k+j))));
    s1=_mm256_add_epi32(s1,_mm256_madd_epi16(a1,_mm256_loadu_si256(reinterpret_cast<const __m256i*>(k+j+16))));
  }
  // The lanes are widened before they are added, so the sum is exact.
  const auto wide=[](__m256i v) {
    return _mm256_add_epi64(_mm256_cvtepi32_epi64(_mm256_castsi256_si128(v)),_mm256_cvtepi32_epi64(_mm256_extracti128_si256(v,1)));
  };
  const __m256i w=_mm256_add_epi64(wide(s0),wide(s1));
  const __m128i h=_mm_add_epi64(_mm256_castsi256_si128(w),_mm256_extracti128_si256(w,1));
  return long(_mm_cvtsi128_si64(h)+_mm_extract_epi64(h,1));
#else
  return Dot8Ref(c,k,len);
#endif
}
#ifdef __AVX2__
// One round of the 8 x 8 bit transpose inside every byte: bit r + S of a trades places with bit r of b.
template<int S> inline void Exchange(__m256i& a,__m256i& b,__m256i m) {
  const __m256i x=_mm256_and_si256(_mm256_xor_si256(_mm256_srli_epi16(a,S),b),m);
  b=_mm256_xor_si256(b,x);
  a=_mm256_xor_si256(a,_mm256_slli_epi16(x,S));
}
// TransposeRange for eight counter bits, 256 rows per step: bit r of byte i of plane b is bit b of the count of row
// 8 i + r. Three rounds of exchanges make byte i of register r the count of row 8 i + r, and three rounds of byte
// unpacking put the counts in row order. Gives exactly the counts of TransposeRange (kern bit 0).
inline void TransposeRange8(const Index& ix,Work& wk,long w_begin,long w_end) {
  const __m256i m1=_mm256_set1_epi8(0x55),m2=_mm256_set1_epi8(0x33),m4=_mm256_set1_epi8(0x0f);
  long w=w_begin;
  for(;w+4<=w_end;w+=4) {
    __m256i x0,x1,x2,x3,x4,x5,x6,x7;
    auto ld=[&](int b) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&wk.sl[size_t(b)*ix.nw+w])); };
    x0=ld(0); x1=ld(1); x2=ld(2); x3=ld(3); x4=ld(4); x5=ld(5); x6=ld(6); x7=ld(7);
    Exchange<1>(x0,x1,m1); Exchange<1>(x2,x3,m1); Exchange<1>(x4,x5,m1); Exchange<1>(x6,x7,m1);
    Exchange<2>(x0,x2,m2); Exchange<2>(x1,x3,m2); Exchange<2>(x4,x6,m2); Exchange<2>(x5,x7,m2);
    Exchange<4>(x0,x4,m4); Exchange<4>(x1,x5,m4); Exchange<4>(x2,x6,m4); Exchange<4>(x3,x7,m4);
    // in each 128-bit lane: pairs, quads, then eight bytes of one i
    const __m256i a0=_mm256_unpacklo_epi8(x0,x1),a1=_mm256_unpackhi_epi8(x0,x1);
    const __m256i a2=_mm256_unpacklo_epi8(x2,x3),a3=_mm256_unpackhi_epi8(x2,x3);
    const __m256i a4=_mm256_unpacklo_epi8(x4,x5),a5=_mm256_unpackhi_epi8(x4,x5);
    const __m256i a6=_mm256_unpacklo_epi8(x6,x7),a7=_mm256_unpackhi_epi8(x6,x7);
    const __m256i b0=_mm256_unpacklo_epi16(a0,a2),b1=_mm256_unpackhi_epi16(a0,a2);
    const __m256i b2=_mm256_unpacklo_epi16(a1,a3),b3=_mm256_unpackhi_epi16(a1,a3);
    const __m256i b4=_mm256_unpacklo_epi16(a4,a6),b5=_mm256_unpackhi_epi16(a4,a6);
    const __m256i b6=_mm256_unpacklo_epi16(a5,a7),b7=_mm256_unpackhi_epi16(a5,a7);
    const __m256i c[8]={_mm256_unpacklo_epi32(b0,b4),_mm256_unpackhi_epi32(b0,b4),
                        _mm256_unpacklo_epi32(b1,b5),_mm256_unpackhi_epi32(b1,b5),
                        _mm256_unpacklo_epi32(b2,b6),_mm256_unpackhi_epi32(b2,b6),
                        _mm256_unpacklo_epi32(b3,b7),_mm256_unpackhi_epi32(b3,b7)};
    // c[k] holds rows 16 k to 16 k + 15 in its low lane and rows 128 + 16 k on in its high lane
    uint16_t* out=&wk.cnt[size_t(w)*64];
    for(int k=0;k<8;k++) {
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(out+16*k),_mm256_cvtepu8_epi16(_mm256_castsi256_si128(c[k])));
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(out+128+16*k),
                          _mm256_cvtepu8_epi16(_mm256_extracti128_si256(c[k],1)));
    }
  }
  if(w<w_end) TransposeRange(ix,wk,8,w,w_end);
}
// Adds the counter bits from the ninth on to counts that hold the first eight.
inline void TransposeHigh(const Index& ix,Work& wk,int nbits,long w_begin,long w_end) {
  const __m256i each=_mm256_setr_epi16(1,2,4,8,16,32,64,128,256,512,1024,2048,4096,8192,16384,short(-32768));
  for(int b=8;b<nbits;b++) {
    const __m256i value=_mm256_set1_epi16(short(1<<b));
    for(long w=w_begin;w<w_end;w++) {
      const uint64_t bits=wk.sl[size_t(b)*ix.nw+w];
      if(!bits) continue;
      for(int g=0;g<4;g++) {
        __m256i* out=reinterpret_cast<__m256i*>(&wk.cnt[size_t(w)*64+16*g]);
        const __m256i on=_mm256_cmpeq_epi16(_mm256_and_si256(_mm256_set1_epi16(short(bits>>(16*g))),each),each);
        _mm256_storeu_si256(out,_mm256_or_si256(_mm256_loadu_si256(out),_mm256_and_si256(on,value)));
      }
    }
  }
}
#endif
// Round 74: the counts of tw x 64 rows as bytes, capped at 254, from the bit-sliced counters C of a tile. The screen compares them with
// thresholds capped at 255, so a threshold above 254 lets every row pass, and a smaller one decides as the full count does.
inline void ByteCounts(uint64_t* const* C,int nbits,long tw,uint8_t* out) {
  long w=0;
#ifdef __AVX2__
  const __m256i m1=_mm256_set1_epi8(0x55),m2=_mm256_set1_epi8(0x33),m4=_mm256_set1_epi8(0x0f),cap=_mm256_set1_epi8(char(254));
  for(;w+4<=tw;w+=4) {
    auto ld=[&](int b) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(C[b]+w)); };
    __m256i x[8],over=_mm256_setzero_si256();
    for(int b=8;b<nbits;b++) over=_mm256_or_si256(over,ld(b));
    for(int b=0;b<8;b++) x[b]=b<nbits?_mm256_or_si256(ld(b),over):_mm256_setzero_si256();
    for(int b=0;b<8;b+=2) Exchange<1>(x[b],x[b+1],m1);
    Exchange<2>(x[0],x[2],m2); Exchange<2>(x[1],x[3],m2); Exchange<2>(x[4],x[6],m2); Exchange<2>(x[5],x[7],m2);
    for(int b=0;b<4;b++) Exchange<4>(x[b],x[b+4],m4);
    // The unpacking of TransposeRange8: c[k] holds rows 16 k on in its low lane and rows 128 + 16 k on in its high lane.
    __m256i a[8],b[8];
    for(int k=0;k<4;k++) { a[2*k]=_mm256_unpacklo_epi8(x[2*k],x[2*k+1]); a[2*k+1]=_mm256_unpackhi_epi8(x[2*k],x[2*k+1]); }
    for(int k=0;k<8;k+=4) {
      b[k]=_mm256_unpacklo_epi16(a[k],a[k+2]); b[k+1]=_mm256_unpackhi_epi16(a[k],a[k+2]);
      b[k+2]=_mm256_unpacklo_epi16(a[k+1],a[k+3]); b[k+3]=_mm256_unpackhi_epi16(a[k+1],a[k+3]);
    }
    for(int k=0;k<4;k++) {
      const __m256i c0=_mm256_unpacklo_epi32(b[k],b[k+4]), c1=_mm256_unpackhi_epi32(b[k],b[k+4]);
      auto st=[&](int at,__m256i v) { _mm256_storeu_si256(reinterpret_cast<__m256i*>(out+w*64+at),_mm256_min_epu8(v,cap)); };
      st(32*k,_mm256_permute2x128_si256(c0,c1,0x20));
      st(128+32*k,_mm256_permute2x128_si256(c0,c1,0x31));
    }
  }
#endif
  for(;w<tw;w++)
    for(int i=0;i<64;i++) {
      int c=0;
      for(int b=0;b<nbits;b++) c+=int((C[b][w]>>i)&1)<<b;
      out[w*64+i]=uint8_t(std::min(c,254));
    }
}
// AddPlanes of stlsh.cc with prev = 0, zeroing the counters per tile and calling tile(begin, end) on the rows of
// each tile once its counts are in wk.cnt. kern bit 1 adds eight planes to the low counter bits in one pass, bit 0
// uses TransposeRange8. Both give the same counts as the plain kernel. With bytes, the counts go there as bytes instead (ByteCounts),
// and every tile uses the same counters, which then stay in the cache, unless keep asks for all of them.
template<class F> void AddPlanesFused(const Index& ix,Work& wk,const vector<int>& sel,
                                      const vector<uint64_t>& qmask,int t,int nbits,F&& tile,int kern=0,
                                      uint8_t* bytes=nullptr,bool keep=false) {
  constexpr long T=kTileWords;
  alignas(64) uint64_t B0[T],B1[T],B2[T],B3[T],K[T];
  for(long w0=0;w0<ix.nw;w0+=T) {
    const long tw=std::min(T,ix.nw-w0);
    uint64_t* C[kNbit];
    for(int b=0;b<nbits;++b) {
      C[b]=&wk.sl[bytes && !keep && !STLSH_APART?size_t(b)*(std::min(T,ix.nw)+kPad):size_t(b)*ix.nw+w0];
      std::memset(C[b],0,sizeof(uint64_t)*tw);
    }
    int s=0;
    for(;s+8<=t;s+=8) {
      const uint64_t* P[8];
      uint64_t Q[8];
      for(int i=0;i<8;++i) {
        P[i]=&ix.planes[size_t(sel[s+i])*ix.nw+w0];
        Q[i]=qmask[sel[s+i]];
      }
      const uint64_t *p0=P[0],*p1=P[1],*p2=P[2],*p3=P[3],*p4=P[4],*p5=P[5],*p6=P[6],*p7=P[7];
      const uint64_t q0=Q[0],q1=Q[1],q2=Q[2],q3=Q[3],q4=Q[4],q5=Q[5],q6=Q[6],q7=Q[7];
      if((kern&2) && nbits>=8) {
        // c0 + 2 c1 + 4 c2 + the eight mismatches = c0' + 2 c1' + 4 c2' + 8 k with seven full adders, then k is
        // carried into bits 3 to nbits - 1. More than eight bits (t > 255) are a second version of the same loop.
        auto add=[&](auto wide) {
        uint64_t* __restrict c0=C[0];
        uint64_t* __restrict c1=C[1];
        uint64_t* __restrict c2=C[2];
        uint64_t* __restrict c3=C[3];
        uint64_t* __restrict c4=C[4];
        uint64_t* __restrict c5=C[5];
        uint64_t* __restrict c6=C[6];
        uint64_t* __restrict c7=C[7];
        long w=0;
#ifdef __AVX2__
        {
          const __m256i Q0=_mm256_set1_epi64x(q0),Q1=_mm256_set1_epi64x(q1),Q2=_mm256_set1_epi64x(q2),
                        Q3=_mm256_set1_epi64x(q3),Q4=_mm256_set1_epi64x(q4),Q5=_mm256_set1_epi64x(q5),
                        Q6=_mm256_set1_epi64x(q6),Q7=_mm256_set1_epi64x(q7);
          auto ld=[&](const uint64_t* x) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x+w)); };
          auto st=[&](uint64_t* x,__m256i v) { _mm256_storeu_si256(reinterpret_cast<__m256i*>(x+w),v); };
          auto fa=[](__m256i a,__m256i b,__m256i c,__m256i& sum,__m256i& carry) {
            const __m256i u=_mm256_xor_si256(a,b);
            sum=_mm256_xor_si256(u,c);
            carry=_mm256_or_si256(_mm256_and_si256(a,b),_mm256_and_si256(u,c));
          };
          for(;w+4<=tw;w+=4) {
            __m256i s1,k1,s2,k2,s3,k3,n0,k4,s5,k5,n1,k6,n2,k,v;
            fa(_mm256_xor_si256(ld(p0),Q0),_mm256_xor_si256(ld(p1),Q1),_mm256_xor_si256(ld(p2),Q2),s1,k1);
            fa(_mm256_xor_si256(ld(p3),Q3),_mm256_xor_si256(ld(p4),Q4),_mm256_xor_si256(ld(p5),Q5),s2,k2);
            fa(_mm256_xor_si256(ld(p6),Q6),_mm256_xor_si256(ld(p7),Q7),ld(c0),s3,k3);
            fa(s1,s2,s3,n0,k4);
            fa(k1,k2,k3,s5,k5);
            fa(k4,ld(c1),s5,n1,k6);
            fa(k5,k6,ld(c2),n2,k);
            st(c0,n0); st(c1,n1); st(c2,n2);
            v=ld(c3); st(c3,_mm256_xor_si256(v,k)); k=_mm256_and_si256(k,v);
            v=ld(c4); st(c4,_mm256_xor_si256(v,k)); k=_mm256_and_si256(k,v);
            v=ld(c5); st(c5,_mm256_xor_si256(v,k)); k=_mm256_and_si256(k,v);
            v=ld(c6); st(c6,_mm256_xor_si256(v,k)); k=_mm256_and_si256(k,v);
            v=ld(c7); st(c7,_mm256_xor_si256(v,k));
            if constexpr(decltype(wide)::value) {
              k=_mm256_and_si256(k,v);
              for(int b=8;b<nbits;b++) { v=ld(C[b]); st(C[b],_mm256_xor_si256(v,k)); k=_mm256_and_si256(k,v); }
            }
          }
        }
#endif
        for(;w<tw;++w) {
          uint64_t s1,k1,s2,k2,s3,k3,n0,k4,s5,k5,n1,k6,n2,k;
          Fa(p0[w]^q0,p1[w]^q1,p2[w]^q2,s1,k1);
          Fa(p3[w]^q3,p4[w]^q4,p5[w]^q5,s2,k2);
          Fa(p6[w]^q6,p7[w]^q7,c0[w],s3,k3);
          Fa(s1,s2,s3,n0,k4);
          Fa(k1,k2,k3,s5,k5);
          Fa(k4,c1[w],s5,n1,k6);
          Fa(k5,k6,c2[w],n2,k);
          c0[w]=n0; c1[w]=n1; c2[w]=n2;
          uint64_t v;
          v=c3[w]; c3[w]=v^k; k&=v;
          v=c4[w]; c4[w]=v^k; k&=v;
          v=c5[w]; c5[w]=v^k; k&=v;
          v=c6[w]; c6[w]=v^k; k&=v;
          v=c7[w]; c7[w]=v^k; k&=v;
          for(int b=8;b<nbits;b++) { v=C[b][w]; C[b][w]=v^k; k&=v; }
        }
        };
        if(nbits>8) add(std::true_type{});
        else add(std::false_type{});
        continue;
      }
      for(long w=0;w<tw;++w) {
        uint64_t sa,ca,sb,cb,sc,cc,se,ce;
        Fa(p0[w]^q0,p1[w]^q1,p2[w]^q2,sa,ca);
        Fa(p3[w]^q3,p4[w]^q4,p5[w]^q5,sb,cb);
        Fa(sa,sb,p6[w]^q6,sc,cc);
        const uint64_t x7=p7[w]^q7;
        const uint64_t cd=sc&x7;
        B0[w]=sc^x7;
        Fa(ca,cb,cc,se,ce);
        const uint64_t cf=se&cd;
        B1[w]=se^cd;
        B2[w]=ce^cf;
        B3[w]=ce&cf;
      }
      {
        uint64_t* c=C[0];
        for(long w=0;w<tw;++w) { const uint64_t v=c[w]; K[w]=v&B0[w]; c[w]=v^B0[w]; }
      }
      const uint64_t* Bs[3]={B1,B2,B3};
      for(int b=1;b<4;++b) {
        uint64_t* c=C[b];
        const uint64_t* x=Bs[b-1];
        for(long w=0;w<tw;++w) {
          uint64_t sm,kk;
          Fa(c[w],x[w],K[w],sm,kk);
          c[w]=sm;
          K[w]=kk;
        }
      }
      for(int b=4;b<nbits;++b) {
        uint64_t* c=C[b];
        for(long w=0;w<tw;++w) { const uint64_t v=c[w]; c[w]=v^K[w]; K[w]=v&K[w]; }
      }
    }
    for(;s<t;++s) {
      const uint64_t* pl=&ix.planes[size_t(sel[s])*ix.nw+w0];
      const uint64_t m=qmask[sel[s]];
      for(long w=0;w<tw;++w) K[w]=pl[w]^m;
      for(int b=0;b<nbits;++b) {
        uint64_t* c=C[b];
        for(long w=0;w<tw;++w) { const uint64_t v=c[w]; c[w]=v^K[w]; K[w]=v&K[w]; }
      }
    }
    if(bytes) ByteCounts(C,nbits,tw,bytes+w0*64);
    else
#ifdef __AVX2__
    if((kern&1) && nbits>=8) {
      TransposeRange8(ix,wk,w0,w0+tw);
      TransposeHigh(ix,wk,nbits,w0,w0+tw);
    } else
#endif
      TransposeRange(ix,wk,nbits,w0,w0+tw);
    tile(int(w0*64),int(std::min<long>(ix.n,(w0+tw)*64)));
  }
}
// norms is |x - mu|^2 + |q - mu|^2, and 8e-6 norms is taken off for the rounding. Every multiplication that meets an addition is
// written as an fma, so all copies of this function round alike whatever the compiler would contract.
inline float Bound(float a,float b,float pi,float theta,float norms) {
  // Enclose a by adjacent relative endpoints and clip the quadratic minimum.
  const float lo=a*.999999f,hi=a*1.000001f;
  const float v=std::min(hi,std::max(lo,b*theta));
  const float value=std::fma(-2*v,b*theta,std::fma(v,v,std::fma(b,b,pi)));
  return std::max(0.f,std::fma(-8e-6f,norms,value));
}

struct Result {
  double ms=0, warm2=0, phase[8]={};
  double part[5]={};  // visit 3, diagnostic only: screening, bounds, listing, int8 and exact distances, the rest (ms)
  long checked=0,pages=0,index=0,equal=0,excluded=0,second=0,cand=0,cut=0;
  long heads=0;  // rows whose bound the screened pass computed (with a head: rows that read their head)
  long q8=0,q8cut=0;  // round 45: rows whose int8 lower bound was computed, and rows it removed
  long q8w=0;  // round 47: rows of the warm pool ordered by their int8 bound
  int shr=-1;  // round 49: rank of the query vector (-1 without --shift)
  double shg=0;  // round 49: its mean shift gamma
  // Diagnostic only: rows whose bound at the warm radius stays at most the radius when the cosine uses U = 15
  // and the row norm is replaced by [0, inf) (free), its band of 8 or 32 norm quantiles, or itself (u15).
  long sfree=-1,sband8=-1,sband32=-1,su15=-1;
  vector<int> hist, tc;  // ablation record: histogram of the mismatch counts and the counts of the answer rows
  // Calibration (--order-calib): one character per true neighbour in order, '1' if its first (e1) or second (e2)
  // bound exceeds its own squared distance, the events of inclusion (7) in THEORY.md.
  string e1, e2;
  // Ablation (--order-calib k or more): rows whose bound is at most the true k-th squared distance r_k^2, all rows
  // with the query's own directions, uniforms and tables (nstar), and how many of the true k neighbours they hold.
  long nstar=-1, rstar=-1;
  int depth=-1;  // round 51: the selection depth m' of the query, and the largest landmark cosine (depth plans)
  double lmax=-1;
  int t=0;  // round 74: the number of directions that this query chose, 0 when the plan sets it
  long whole=0;  // round 74: blocks of 1,024 rows read whole
  double guess=0,expect=0;  // the squared radius and the number of passing rows that it was chosen for
  vector<Hit> top;
  vector<int> trace;
};
struct Query {
  Data& data;
  const Args& a;
  const Plan& plan;
  Table mix;
  // The tables of one number of directions t. depth is the depth m' at each grid cosine (round 51, index 0 to 800).
  struct Law { int t=0; int m=0; Table tab; vector<int> depth; double sigma=0; };  // m: the t strongest come from the first m directions (round 81)
  vector<Law> laws;         // one, or the values that a query may choose from (round 74, plan field t = 0)
  vector<double> near8,room8;  // round 78: the cosines of the first pilot rows, the landmarks, from their int8 copies, and the largest error of each
  vector<double> tailfit;   // round 74: the weights of the smallest pilot distances in the estimate of the radius
  vector<float> phi;        // the normal distribution function in steps of 1/64 from -8 to 8
  vector<float> bounds,pi,theta,qhead;
  vector<uint16_t> counts;
  vector<uint8_t> bytebuf;    // round 74: the counts as bytes (ByteCounts), 64-byte aligned from cnt8 on
  uint8_t* cnt8=nullptr;
  // Round 74 (--direct). The evidence of a row in sixteenths of a mismatch is 16 count + 15 - u, u its uniform: the bound of the
  // test on the cosine does not increase with it (steptheta takes the largest over all larger values). step[k] is the
  // smallest evidence at which every row of group k has a bound above the radius, so a row is dropped at step[k] or more.
  vector<float> steptheta;
  uint16_t step[Data::kGroups]={};
  bool bytes=false;           // whether this query screens on them
  vector<char> entire;  // round 74, visit 3: the blocks of 1,024 rows that the last fast run read whole, for the scalar reference
  Bytes uniform,seen;
  vector<int> warm, candidates;
  vector<double> b,guard;
  uint64_t bits[4]={};
  int splitbin=-1;
  static constexpr int kBuckets=1024;
  vector<int> order, bstart;
  vector<int> list;      // round 74, visit 3: rows waiting for their int8 bound
  vector<int> turn,kept;  // round 74, visit 3: the first rows of the blocks, in the order in which the sweep reads them, and the passing rows per block
  vector<float> lows;    // and their bounds
  vector<float> sample;  // and the bounds of a sample of the rows
  vector<uint64_t> keys;  // the first rows to visit, by bound
  vector<float> bmin, thtab;
  vector<double> qd;
  vector<int16_t> qk;  // round 45: 16-bit copy t k of q - mu (Lower8)
  vector<double> lawp;  // round 47, rank plans: mismatch probability of one selected sign by norm bin and grid cosine
  double qt=0,qk2=0,qe=0;
  vector<float> theta15, lo8, hi8, lo32, hi32;
  float thmax[1025];
  // Round 49 (--shift): the query vector z = (q - gamma mu) - H^T t of the test, its rank shr (0 or the stored rank),
  // gamma, shb = ||z||, shK0 = ||q - mu||^2 - ||z||^2, t and ||t||, ||q|| (consult/r48/ood, equation 1). The squared
  // distance of row x is a^2 + ||q - mu||^2 + 2 (1 - gamma) v.mu - 2 u.t - 2 v.z with u = H v, so the bound is the
  // usual a^2 + b^2 + pi - 2 a b theta with b = ||z|| and pi = shK0 + 2 (1 - gamma) v.mu - 2 u.t (ShiftPi).
  bool shifted=false;
  int shr=0;
  double shg=1,shb=0,shK0=0,shtn=0,shq=0;
  double sht[8]={};
  // Round 52: ShiftMargin is linear in (a, |v.mu|, ||u||, |u.t|) for a given query; its coefficients are set once per
  // query (ShiftSetup) instead of on every row, and shAl = 2 (1 - gamma).
  double shAl=0,shM0=0,shMa=0,shMv=0,shMe=0,shMc=0;
  vector<double> shz;
  // Choose the rank (0 or the stored rank) and gamma before any sign is read: gamma minimizes ||z|| for the rank, and
  // the rank minimizes J = c a ||z|| + e ||t|| (c = the test's resolution times the normal quantile of the level, a and
  // e the full-data means of ||v|| and ||u||). Replaces z (the vector the bank projects) and returns ||z||.
  double ShiftSetup(const float* q,vector<double>& z) {
    const auto &x=data.ix;
    const int d=x.d, rb=data.brank;
    shifted=true;
    double qm=0,w2=0,q2=0;
    for(int j=0;j<d;j++) {
      const double v=q[j], w=v-x.mu[j];
      qm+=v*x.mu[j]; q2+=v*v; w2+=w*w;
    }
    shq=std::sqrt(q2);
    Require(shq<1e15,"query scale (the float bounds need norms well inside float range)");
    double g0=data.mu2>0?qm/data.mu2:0.;
    if(!(std::abs(g0)<=1e6)) g0=1;  // a near-zero mean: keep the unshifted residual (pi = 0)
    double n0=0;
    for(int j=0;j<d;j++) { const double v=double(q[j])-g0*x.mu[j]; n0+=v*v; }
    n0=std::sqrt(n0);
    bool use=false;
    double gb=0,tb[8]={},tn=0,nb=0;
    if(rb && a.shift>=2) {
      // gamma = (P q . P mu) / ||P mu||^2 with P the projection off H, from the projected vectors themselves.
      for(int r=0;r<rb;r++) {
        double h=0;
        for(int j=0;j<d;j++) h+=data.bH[size_t(r)*d+j]*q[j];
        tb[r]=h;
      }
      double num=0,den=0;
      for(int j=0;j<d;j++) {
        double pq=q[j],pm=x.mu[j];
        for(int r=0;r<rb;r++) { pq-=data.bH[size_t(r)*d+j]*tb[r]; pm-=data.bH[size_t(r)*d+j]*data.bmuH[r]; }
        num+=pq*pm; den+=pm*pm;
      }
      gb=data.mu2>0 && den>1e-24*data.mu2?num/den:0.;
      for(int r=0;r<rb;r++) { tb[r]-=gb*data.bmuH[r]; tn+=tb[r]*tb[r]; }
      tn=std::sqrt(tn);
      for(int j=0;j<d;j++) {
        double v=double(q[j])-gb*x.mu[j];
        for(int r=0;r<rb;r++) v-=data.bH[size_t(r)*d+j]*tb[r];
        nb+=v*v;
      }
      nb=std::sqrt(nb);
      const double c=NormalUpper(plan.ppm/1e6)*SignResolution(plan.t,plan.m);
      use=std::abs(gb)<=1e6 && (a.shift==3 || c*data.bmean_a*nb+data.bmean_e*tn<c*data.bmean_a*n0);
    }
    if(a.shift==4 && !use) {
      // Round 52: the rule of --shift 2 without the mean-only option. When it does not pick the bottom subspace the
      // query runs exactly as with --shift 0: z stays the residual q - mu and no row term is read.
      shifted=false; shr=0; shg=1; shtn=0;
      for(int r=0;r<8;r++) sht[r]=0;
      return std::sqrt(w2);
    }
    shr=use?rb:0; shg=use?gb:g0; shtn=use?tn:0;
    for(int r=0;r<8;r++) sht[r]=use&&r<rb?tb[r]:0.;
    double b2=0;
    z.assign(d,0.);
    for(int j=0;j<d;j++) {
      double v=double(q[j])-shg*x.mu[j];
      for(int r=0;r<shr;r++) v-=data.bH[size_t(r)*d+j]*sht[r];
      z[j]=v; b2+=v*v;
    }
    shb=std::sqrt(b2);
    shK0=w2-b2;
    shz=z;
    const double g1=std::abs(1-shg), m=std::sqrt(data.mu2);
    shAl=2*(1-shg);
    shM0=2e-12*g1+2e-12*shtn+1e-6*(std::abs(shK0)+shb*shb);
    shMv=4e-6*g1; shMe=2e-6*shtn; shMc=2e-6;
    shMa=1e-12*(shq+std::abs(shg)*m+shtn+1)+1e-11*(g1*m+shtn);
    return shb;
  }
  // The row term pi of the shifted bound, less a margin for the float storage of v.mu and u (relative 2^-24), the
  // double arithmetic of z (at most 1e-12 of its terms) and the float arithmetic of Bound on pi and b^2 (1e-6 of their
  // size), rounded down to a float.
  // The terms, with g1 = |1 - gamma|: 2 g1 (1e-6 vm + 1e-12) + 2 (1e-6 e + 1e-12) ||t|| + 1e-6 (|K0| + 2 g1 vm + 2 c +
  // b^2) + 1e-12 a (||q|| + |gamma| ||mu|| + ||t|| + 1) + 1e-11 a (g1 ||mu|| + ||t||), the last for d u_d ||v|| ||mu||
  // and ||v|| ||t|| with d up to 5408. Round 52 collects them into the coefficients of ShiftSetup; the regrouping
  // changes the margin by a relative 1e-15 at most, far inside its slack (1e-6 against the 2^-24 it covers).
  double ShiftMargin(double a,double vm,double e,double c) const {
    return shM0+shMa*a+shMv*vm+shMe*e+shMc*c;
  }
  // The largest float at most x (x finite): float(x) rounded to nearest, then one step down if it is above x.
  static float FloatDown(double x) {
    float f=float(x);
    if(double(f)>x) {
      uint32_t b;
      std::memcpy(&b,&f,4);
      if(f==0.f) b=0x80000001u;                 // -0 or +0: the negative subnormal next to zero
      else if(f>0.f) b--;                        // positive: one ulp toward zero
      else b++;                                  // negative: one ulp away from zero
      std::memcpy(&f,&b,4);
    }
    return f;
  }
  float ShiftPi(int i) const {
    const double vm=data.vmu[i];
    double c=0,e=0;
    if(shr) {
      const float* u=data.bu.data()+size_t(i)*data.brank;
      for(int r=0;r<shr;r++) c+=double(u[r])*sht[r];
      e=data.bue[i];  // ||u|| rounded up: the margin only grows
    }
    const double v=shK0+shAl*vm-2*c;
    return FloatDown(v-ShiftMargin(data.norm[i],std::abs(vm),e,std::abs(c)));
  }
  // A lower bound over norm band k of b^2 + pi + the minimum over v in [lo, hi] of v^2 - 2 v p (p = b theta), for the
  // pi of ShiftPi. The larger of two bounds: the norm and v.mu bounded separately, and with s = a^2 + 2 v.mu (narrow
  // when the raw norms are equal) the row part a^2 + 2 (1 - gamma) v.mu = gamma a^2 + (1 - gamma) s.
  double ShiftLow(int k,double b,double th,double lo,double hi) const {
    const double g1=1-shg, p=b*th, E=data.ehi[k], vabs=data.vmuabs[k];
    // The float rounding of pi (down to a float) and of the fma chain of Bound, both proportional to the size of pi.
    const double margin=ShiftMargin(hi,vabs,E,E*shtn);
    const double P=std::abs(shK0)+2*std::abs(g1)*vabs+2*E*shtn+margin;
    const double rest=b*b+shK0-2*E*shtn-margin-1e-6*P;
    const double v=std::min(hi,std::max(lo,p));
    const double sep=v*v-2*v*p+2*g1*(g1>=0?data.vmulo[k]:data.vmuhi[k]);
    double quad;
    if(shg>0) { const double u=std::min(hi,std::max(lo,p/shg)); quad=shg*u*u-2*u*p; }
    else quad=std::min(shg*lo*lo-2*lo*p,shg*hi*hi-2*hi*p);
    // v^2 - a^2 for v in the row's float norm interval [a * .999999f, a * 1.000001f] is below 2.146e-6 a^2 in size
    // for normal floats (rounding of the endpoints included), times |1 - gamma|.
    const double joint=quad-2.5e-6*hi*hi*std::max(1.,std::abs(g1))-2e-6*hi*b+g1*(g1>=0?data.slo[k]:data.shi[k]);
    return std::max(sep,joint)+rest;
  }
  // Second test (plan field s2): the mismatch count of the first m signs (m = 512 to 2,048, the plan's m) whose query
  // projection h = |g . w_q| / b is at least lam / 16 (all of them when lam = 0). Over the bank it is Binomial(m, q(rho))
  // for a row at cosine
  // rho, with q = 2 int_lam^inf phi(h) Phi(-rho h / sqrt(1 - rho^2)) dh, which is arccos(rho) / pi at lam = 0.
  // tab2[16 c + u] is the first grid cosine (Cosine(g)) rejected at level s2 / 1e6 by the randomized upper tail
  // P = Pr(C > c) + (u + 1) / 16 Pr(C = c), or 1 if none is rejected.
  vector<float> tab2;
  uint64_t qsig[32], qsel[32], qlow[32], qhigh[32];  // two-bit groups: h < .375 (low), .375 <= h < 1.125 (qsel), h >= 1.125
  vector<int> s2cut;  // rows the second test excluded in this query (diagnostic runs only)
  void Table2() {
    const int M=plan.two?plan.two:plan.m;
    // Round 42 (--order-exact 1): margin 1e-4 instead of 1e-6. The long double Simpson tail has a measured relative
    // error of at most 4e-7 at the rejection boundary (README, round 42), so 1e-4 covers it with room.
    const double level=plan.s2/1e6*(1-(a.order_exact?1e-4:1e-6));
    const long double pi=3.14159265358979323846264338327950288L;
    // The grid: step .002 on [-.6, .8), step .00025 on [.8, 1). A stronger test needs the finer steps near one.
    vector<long double> grid;
    for(int g=0;g<700;g++) grid.push_back(-.6L+g*.002L);
    for(int g=0;g<800;g++) grid.push_back(.8L+g*.00025L);
    auto Phi=[&](long double z) { return 0.5L*std::erfc(-z/std::sqrt(2.L)); };
    auto simpson=[&](auto f,long double lo,long double hi,int steps) {
      const long double step=(hi-lo)/steps;
      long double acc=0;
      for(int i=0;i<=steps;i++) acc+=f(lo+i*step)*(i==0 || i==steps?1:(i%2?4:2));
      return acc*step/3;
    };
    auto prob=[&](long double th) {
      if(plan.two) {
        // Two-bit failure probability of one direction with tau = .75, decreasing in th for th >= .5
        const long double tau=.75L, sd=std::sqrt(1-th*th);
        auto phi=[&](long double h) { return std::exp(-h*h/2)/std::sqrt(2*pi); };
        const long double low=simpson([&](long double h) {
          return phi(h)*(Phi((-tau-th*h)/sd)+Phi((th*h-tau)/sd)); },0.L,tau/2,1000);
        const long double mid=simpson([&](long double h) { return phi(h)*Phi(-th*h/sd); },tau/2,1.5L*tau,2000);
        const long double high=simpson([&](long double h) { return phi(h)*Phi((tau-th*h)/sd); },1.5L*tau,1.5L*tau+14,4000);
        return 2*(low+mid+high);
      }
      if(plan.lam==0) return std::acos(th)/pi;
      // Simpson on [lam, lam + 14] with 4,000 steps; the tail beyond is below phi(14)
      const long double lam=plan.lam/16.L, sd=std::sqrt(1-th*th), step=14.L/4000;
      long double acc=0;
      for(int i=0;i<=4000;i++) {
        const long double h=lam+i*step;
        const long double f=std::exp(-h*h/2)/std::sqrt(2*pi)*0.5L*std::erfc(th*h/(sd*std::sqrt(2.L)));
        acc+=f*(i==0 || i==4000?1:(i%2?4:2));
      }
      return 2*acc*step/3;
    };
    vector<long double> lg(M+1),pmf(M+1),sf(M+1);
    for(int c=0;c<=M;c++) lg[c]=std::lgamma((long double)c+1);
    vector<int> first(size_t(M+1)*16,-1);
    for(int g=int(grid.size())-1;g>=0;g--) {
      if(plan.two && grid[g]<.5L) break;  // the two-bit law is monotone only from .5 up
      const long double q=prob(grid[g]), lq=std::log(q), lr=std::log1p(-q);
      for(int c=0;c<=M;c++) pmf[c]=std::exp(lg[M]-lg[c]-lg[M-c]+c*lq+(M-c)*lr);
      long double tail=0;
      for(int c=M;c>=0;c--) { sf[c]=tail; tail+=pmf[c]; }
      for(int c=0;c<=M;c++)
        for(int u=0;u<16;u++)
          if(sf[c]+(u+1)/16.L*pmf[c]<level) first[16*c+u]=g;
    }
    // first[] holds the smallest rejected grid point, because P decreases in the cosine; round it up to a float
    tab2.assign(size_t(M+1)*16,1.f);
    for(size_t k=0;k<first.size();k++)
      if(first[k]>=0) tab2[k]=std::nextafter(float(grid[first[k]]),1.f);
  }
  uint16_t thrH[16], thrW[16];
  vector<uint8_t> band8, band32;
  double dbn=0, dfq=0;
  Query(Data& d,const Args& args,const Plan& p):data(d),a(args),plan(p) {
    Require(!p.fuse || (args.cells.empty() && d.cells.size()==1 && d.cells.front().begin==0),"fuse cells");
    auto &x=data.ix;
    Require((p.Count() || p.kind=="weight" || p.Conditional() || p.Split() || p.Rank() || p.Scan8()) &&
            p.t<=p.m && p.m<=x.M && p.ppm>0 && p.ppm<1000000 && (p.t>0 || (p.Count() && args.q8 && p.fuse>=7 && !args.ts.empty())) &&
            (p.warm>=a.k || (p.warm==0 && p.visit==3 && a.first>0)) &&
            (p.t==0 || p.t>=64) && p.t<=1024 && p.t%8==0 &&
            (!p.Split() || (p.t==96 && p.m==512 && x.M>=768 && a.cells.empty())) &&
            (p.kind!="weight" || p.t==192),"plan");
    Require((!p.Rank() || (args.check==0 && p.fuse>=2 && !p.s2 && !p.pool && d.cells.size()==1)) &&
            (!p.Scan8() || (args.q8 && d.cells.size()==1)) && (!p.pool || p.s2 || args.q8),"baseline plan");
    if(p.Rank()) {
      // The law of one selected sign (table.cc Params, p first of 7 doubles) for each norm bin and grid cosine.
      auto law=ReadBin<double>(args.tables+"/enclosures.f64",size_t(512)*801*7);
      lawp.resize(size_t(512)*801);
      for(size_t i=0;i<lawp.size();i++) lawp[i]=law[7*i];
      for(int g=0;g<801;g++) lawp.push_back(lawp[size_t(511)*801+g]);  // bin 512, see Table::Load
    }
    Require(!(args.all>0) || (args.direct==1 && args.first>0),"--all looks at the sample of the opening by bound");
    if(p.t) laws.push_back(Law{p.t,p.m,{},{},0});
    else {
      std::istringstream list(args.ts);
      for(string v;std::getline(list,v,',');) {
        const size_t at=v.find(':');  // t, or t:m with its own number of directions
        laws.push_back(Law{std::stoi(v),at==string::npos?p.m:std::stoi(v.substr(at+1)),{},{},0});
        Require(laws.back().m>=laws.back().t && laws.back().m<=p.m,"directions of a value of t");
      }
      Require(std::is_sorted(laws.begin(),laws.end(),[](const Law& u,const Law& v) { return u.t<=v.t; }) &&
              laws.front().t>=64 && laws.back().t<=std::min(1024,p.m),"values of t");
      d.Pilot(args.pilot);
      Fit(d.pilotmeta.size());
    }
    int tmax=0;
    for(Law& l:laws) {
      tmax=std::max(tmax,l.t);
      l.sigma=SignResolution(l.t,l.m);
      if(!p.Conditional()) l.tab.Load(a,p.Split()?"first":p.Weighted()?"weight":(p.Count() && !p.Depth()?p.kind:"count")+std::to_string(l.t),
                                      p.ppm,p.Weighted()?4*l.t:l.t);
    }
    if(p.Split()) mix.Load(a,"mix",p.ppm,448);
    if(p.Depth()) {
      Require(d.cells.size()==1 && args.cells.empty() && x.pr==0 && !p.s2 &&
              (!p.FixedDepth() || (p.FixedDepth()>=p.t && p.FixedDepth()<=p.m)),"depth setting");
      if(!p.FixedDepth()) {
        d.Landmarks(192);
        if(laws.size()>1 && d.nland==192 && args.pilot>=192) { near8.assign(192,0); room8.assign(192,0); }
        for(Law& l:laws) {
          const string path=args.tables+"/depth"+std::to_string(l.t)+"-"+std::to_string(p.ppm)+".txt";
          FILE* f=std::fopen(path.c_str(),"r");
          Require(f!=nullptr,"depth table");
          int v;
          while(std::fscanf(f,"%d",&v)==1) l.depth.push_back(v);
          std::fclose(f);
          Require(l.depth.size()==801 && *std::min_element(l.depth.begin(),l.depth.end())>=l.t,"depth table size");
        }
      }
    }
    bounds.resize(d.stride); pi.resize(d.stride); theta.resize(d.stride);
    counts.resize(d.stride);
    if(p.fuse>=7 && a.bytes && d.cells.size()==1) {
      bytebuf.assign(size_t(d.cells.front().signs.nw)*64+64,0);
      cnt8=bytebuf.data();
      while(reinterpret_cast<uintptr_t>(cnt8)%64) cnt8++;
    }
    uniform.resize(d.stride);
    seen.resize(x.n);
    warm.reserve(p.warm+1);
    candidates.reserve(x.n);
    order.reserve(x.n);
    thtab.resize(size_t(tmax+1)*16);
    if(p.s2) {
      Require(p.m>=512 && p.m<=2048 && p.m%64==0 && x.M>=p.m && (!p.two || p.m==2048) && d.cells.size()==1 &&
              args.cells.empty(),"s2 setting");
      d.RowSigns();
      if(p.two) d.RowMags(.75);
      Table2();
    }
    qd.resize(x.d);
    if(args.q8) {
      Require(d.cells.size()==1 && args.cells.empty(),"q8 setting");
      d.RowCodes();
      qk.assign(d.cstride,0);
    }
    bstart.resize(kBuckets+1); bmin.resize(kBuckets);
    b.resize(d.cells.size()); guard.resize(b.size());
  }

  // Round 74: how many directions the query counts on, the sample size of the test, from the pilot sample. For n rows with
  // squared distances spread like a normal variable near their lower end, the k-th smallest is the k / n quantile. The line
  // through the smallest S / 16 of the S pilot distances against their normal scores, taken at that quantile, is a weighted
  // sum of those distances. Fit computes the weights.
  void Fit(size_t S) {
    const int m=std::max(8,int(S/16));
    vector<double> u(m);
    double mean=0,var=0;
    for(int l=0;l<m;l++) { u[l]=-NormalUpper((l+.625)/(double(S)+.25)); mean+=u[l]/m; }
    for(double v:u) var+=(v-mean)*(v-mean);
    const double at=-NormalUpper(std::min(.5,double(a.k)/data.ix.n));
    tailfit.resize(m);
    for(int l=0;l<m;l++) tailfit[l]=1./m+(at-mean)*(u[l]-mean)/var;
    phi.resize(1025);
    for(int i=0;i<=1024;i++) phi[i]=float(.5*std::erfc((8-i/64.)*std::sqrt(.5)));
  }
  // The t for which the query costs the least: 4 m d bytes of directions and n t / 8 bytes of signs, read in order, and the int8 copy of every row that passes. A
  // byte of a row read on its own costs --order-rho bytes read in order, but all rows together cost no more than reading them
  // in order when blocks are read whole (--dense). A row at
  // squared distance D passes with probability about Phi(z - (D - R^2) / (2 |w_x| |w_q| sigma_t)), w the residuals, z the normal quantile of
  // 1 - alpha and sigma_t the resolution of the test. The estimate of R^2 serves this choice only. It is never a radius of the search.
  int Choose(double bnd,Result& r) {
    const int S=int(data.pilotmeta.size()), m=int(tailfit.size()), n=data.ix.n;
    vector<float> dist(S),low;
    for(int l=0;l<S;l++) {
      const auto &e=data.pilotmeta[l];
      const double s=e.s, dot=s*qt*double(Dot8(data.pilot+size_t(l)*data.cstride,qk.data(),data.cwidth));
      dist[l]=float(s*s*double(e.c2)-2*dot+qt*qt*qk2);
      if(l<int(near8.size())) {
        const double len=data.pilotlen[l];
        near8[l]=dot/(len*bnd);
        room8[l]=(e.e/len+(1+e.e/len)*qe/bnd)*(1+1e-5)+1e-6;
      }
    }
    low=dist;
    std::nth_element(low.begin(),low.begin()+(m-1),low.end());
    std::sort(low.begin(),low.begin()+m);
    double r2=0;
    for(int l=0;l<m;l++) r2+=tailfit[l]*double(low[l]);
    const float R2=float(std::max(r2,0.));
    r.guess=R2;
    int best=0;
    double least=kInf;
    for(size_t i=0;i<laws.size();i++) {
      const float z=float(NormalUpper(plan.ppm/1e6)), c=float(1/(2*bnd*laws[i].sigma));
      double pass=0;
      for(int l=0;l<S;l++) {
        const float v=(z-(dist[l]-R2)*c/data.pilotlen[l]+8)*64;
        pass+=phi[v>0?(v<1024?int(v+.5f):1024):0];
      }
      const double share=a.order_rho*pass/S;
      const double bytes=4.*laws[i].m*data.ix.d+double(n)*laws[i].t/8+double(n)*(a.dense>0 || a.all>0?std::min(share,1.):share)*data.cstride;
      if(bytes<least) { least=bytes; best=int(i); r.expect=n*pass/S; }
    }
    return best;
  }
  void Count(Cell& c,const vector<int>& sel,const vector<double>& h,
             const vector<uint64_t>& mask,bool scalar) {
    auto &s=c.signs;
    if(scalar) {
      for(int i=0;i<s.n;i++) {
        int score=0;
        for(int j:sel) {
          bool mismatch=((s.planes[j*s.nw+i/64]^mask[j])>>(i%64))&1;
          if(mismatch) score+=plan.Weighted()?Weight(h[j]):1;
        }
        counts[c.begin+i]=score;
      }
      return;
    }
    auto &wk=c.wk;
    auto group=[&](const vector<int>& ids,int weight) {
      if(ids.empty()) return;
      std::fill(wk.sl.begin(),wk.sl.end(),0);
      int cols=4;
      while((1<<cols)<=int(ids.size())) cols++;
      AddPlanes(s,wk,ids,mask,0,ids.size(),cols);
      auto dst=counts.data()+c.begin;
      if(!plan.Weighted()) std::copy_n(wk.cnt.begin(),s.n,dst);
      else for(int i=0;i<s.n;i++) dst[i]+=weight*wk.cnt[i];
    };
    if(!plan.Weighted()) group(sel,1);
    else {
      vector<int> groups[5];
      for(int j:sel) groups[Weight(h[j])].push_back(j);
      std::fill(counts.begin()+c.begin,counts.begin()+c.end,0);
      for(int k=1;k<=4;k++) group(groups[k],k);
    }
  }

  void Head(const Cell& c,const vector<double>& y,bool scalar) {
    int stride=data.stride;
    std::fill(pi.begin()+c.begin,pi.begin()+c.end,0);
    for(int j=0;j<int(y.size());j++) {
      float q=y[j];
      if(plan.byte) {
        double l=data.low[j],w=data.width[j];
        for(int i=c.begin;i<c.end;i++) {
          double left=l+w*data.packed[j*stride+i];
          float diff=std::max(0.,std::max(left-y[j],y[j]-(left+w)));
          pi[i]=std::fma(diff,diff,pi[i]);
        }
      } else if(scalar) {
        for(int i=c.begin;i<c.end;i++) {
          float diff=data.head[j*stride+i]-q;
          pi[i]=std::fma(diff,diff,pi[i]);
        }
      } else {
        int i=c.begin;
#ifdef __AVX2__
        for(;i+8<=c.end;i+=8) {
          auto v=_mm256_sub_ps(_mm256_loadu_ps(&data.head[j*stride+i]),_mm256_set1_ps(q));
          _mm256_storeu_ps(&pi[i],_mm256_fmadd_ps(v,v,_mm256_loadu_ps(&pi[i])));
        }
#endif
        for(;i<c.end;i++) {
          float diff=data.head[j*stride+i]-q;
          pi[i]=std::fma(diff,diff,pi[i]);
        }
      }
    }
  }

  // Diagnostic: quantile bands of the row norms with the exact smallest and largest norm of each band.
  void Bands(int k,vector<uint8_t>& band,vector<float>& lo,vector<float>& hi) {
    if(!band.empty()) return;
    const int n=data.ix.n;
    vector<float> sorted(data.norm.begin(),data.norm.begin()+n);
    std::sort(sorted.begin(),sorted.end());
    vector<float> edge(k-1);
    for(int j=1;j<k;j++) edge[j-1]=sorted[size_t(j)*n/k];
    band.resize(n);
    lo.assign(k,std::numeric_limits<float>::infinity());
    hi.assign(k,0.f);
    for(int i=0;i<n;i++) {
      const float v=data.norm[i];
      const int j=int(std::upper_bound(edge.begin(),edge.end(),v)-edge.begin());
      band[i]=uint8_t(j);
      lo[j]=std::min(lo[j],v);
      hi[j]=std::max(hi[j],v);
    }
  }
  void Survivors(Result& r) {
    Bands(8,band8,lo8,hi8);
    Bands(32,band32,lo32,hi32);
    const int n=data.ix.n;
    const double b=dbn,R2=r.warm2;
    long fr=0,b8=0,b32=0,u15=0;
    for(int i=0;i<n;i++) {
      const double th=theta15[i],f=data.full[i],room=8e-6*(f*f+dfq*dfq);
      auto low=[&](double l,double h) {
        const double v=std::min(h,std::max(l,b*th));
        return v*v+b*b-2*v*b*th-room;
      };
      fr+=low(0,std::numeric_limits<double>::infinity())<=R2;
      b8+=low(lo8[band8[i]],hi8[band8[i]])<=R2;
      b32+=low(lo32[band32[i]],hi32[band32[i]])<=R2;
      u15+=low(data.norm[i],data.norm[i])<=R2;
    }
    r.sfree=fr; r.sband8=b8; r.sband32=b32; r.su15=u15;
  }
  // Screened pass (fuse 7 and 8). Low(k, ...) is at most the float Bound of every row of norm band k at a count
  // whose largest table cosine over the uniforms is th: the norm is minimized over the band (with the relative
  // clipping of Bound), the room is maximized, and 1e-6 (v^2 + b^2) covers the float rounding of Bound.
  double Low(int k,double b,double fq,double th) const {
    const double lo=double(data.bandlo[k])*.999999*(1-1e-7), hi=double(data.bandhi[k])*1.000001*(1+1e-7);
    const double p=b*th, v=std::min(hi,std::max(lo,p));
    const double room=8e-6*(double(data.fullhi[k])*data.fullhi[k]+fq*fq)*(1+1e-5);
    if(shifted) {
      // Squared norms near the subnormal range need an absolute rounding allowance: do not screen such a band.
      if(data.bandlo[k]<1e-18f) return -std::numeric_limits<double>::infinity();
      return ShiftLow(k,b,th,lo,hi)-room-1e-6*(hi*hi+b*b);
    }
    return v*v+b*b-2*v*p-room-1e-6*(hi*hi+b*b);
  }
  // Low for a group of --direct, without a shift.
  double GroupLow(int k,double b,double fq,double th) const {
    const double lo=double(data.grouplo[k])*.999999*(1-1e-7), hi=double(data.grouphi[k])*1.000001*(1+1e-7);
    const double p=b*th, v=std::min(hi,std::max(lo,p));
    return v*v+b*b-2*v*p-8e-6*(double(data.groupfull[k])*data.groupfull[k]+fq*fq)*(1+1e-5)-1e-6*(hi*hi+b*b);
  }
  // step at the squared radius x. For a smaller radius than before the thresholds only move down.
  void Steps(double x,int t,double b,double fq,bool fresh) {
    for(int k=0;k<Data::kGroups;k++) {
      auto above=[&](int e) { return GroupLow(k,b,fq,steptheta[e])>x; };
      int hi=fresh?16*(t+1):step[k];
      if(fresh)
        for(int lo=0;lo<hi;) { const int mid=(lo+hi)/2; if(above(mid)) hi=mid; else lo=mid+1; }
      else while(hi>0 && above(hi-1)) hi--;
      step[k]=uint16_t(hi);
    }
  }
  // The rows of [r0, r1) that the test keeps, as a callback per 32 rows with one bit per row (none if no row stays). A count above 254
  // is read as 254, for which more rows stay.
  template<class F> void TestBits(int r0,int r1,F&& f) const {
    alignas(32) uint8_t top[Data::kGroups],part[Data::kGroups];  // keep: count < top, or count == top and u > part
    for(int k=0;k<Data::kGroups;k++) {
      const int e=std::min<int>(step[k],16*255);  // beyond it every count up to 254 stays, but never 255: that row is done
      top[k]=uint8_t(e>>4);
      part[k]=uint8_t(15-(e&15));
    }
    const uint8_t *g=data.group.data(), *u=data.unif.data();
    int i=r0;
#ifdef __AVX2__
    __m256i T[4],P[4];
    for(int j=0;j<4;j++) {
      T[j]=_mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(top+16*j)));
      P[j]=_mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(part+16*j)));
    }
    for(;i+32<=r1;i+=32) {
      const __m256i cv=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(cnt8+i));
      const __m256i gv=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(g+i));
      const __m256i b4=_mm256_slli_epi16(gv,3), b5=_mm256_slli_epi16(gv,2);  // bits 4 and 5 of the group as sign bits
      auto look=[&](const __m256i* v) {
        return _mm256_blendv_epi8(_mm256_blendv_epi8(_mm256_shuffle_epi8(v[0],gv),_mm256_shuffle_epi8(v[1],gv),b4),
                                  _mm256_blendv_epi8(_mm256_shuffle_epi8(v[2],gv),_mm256_shuffle_epi8(v[3],gv),b4),b5);
      };
      const __m256i tv=look(T);
      const __m256i at=_mm256_cmpeq_epi8(_mm256_min_epu8(cv,tv),cv);  // count <= top
      if(_mm256_testz_si256(at,at)) continue;
      const __m256i more=_mm256_cmpgt_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(u+i)),look(P));
      unsigned bits=unsigned(_mm256_movemask_epi8(_mm256_andnot_si256(_mm256_andnot_si256(more,_mm256_cmpeq_epi8(cv,tv)),at)));
      if(bits) f(i,bits);
    }
#endif
    for(;i<r1;i++) if(cnt8[i]<top[g[i]] || (cnt8[i]==top[g[i]] && u[i]>part[g[i]])) f(i,1u);
  }
  template<class F> void Test(int r0,int r1,F&& f) const {
    TestBits(r0,r1,[&](int i,unsigned bits) {
      for(;bits;bits&=bits-1) f(i+__builtin_ctz(bits));
    });
  }
  int Passing(int r0,int r1) const {  // how many rows stay
    int m=0;
    TestBits(r0,r1,[&](int,unsigned bits) { m+=__builtin_popcount(bits); });
    return m;
  }
  int RowU(int i,uint64_t useed) const {
    if(plan.fixed) return 15;
    return a.direct?data.unif[i]:PageU(useed,i/data.ix.vpp,false,true);
  }
  // thr[k]: the smallest count whose band bound reaches x (at least x, or above x if strict), t+1 if none. The
  // bound is nondecreasing in the count because thmax is nonincreasing (checked per query).
  void Thresholds(double x,bool strict,int t,double b,double fq,uint16_t* thr) const {
    for(int k=0;k<16;k++) {
      auto ok=[&](int c) { const double v=Low(k,b,fq,thmax[c]); return strict?v>x:v>=x; };
      if(!ok(t)) { thr[k]=uint16_t(t+1); continue; }
      int lo=0,hi=t;
      while(lo<hi) { const int mid=(lo+hi)/2; if(ok(mid)) hi=mid; else lo=mid+1; }
      thr[k]=uint16_t(lo);
    }
  }
  // As Thresholds with strict = false for a smaller x: thresholds can only move down.
  void Lower(double x,int t,double b,double fq,uint16_t* thr) const {
    for(int k=0;k<16;k++)
      while(thr[k]>0 && Low(k,b,fq,thmax[thr[k]-1])>=x) thr[k]--;
  }
  // The bound of the dense fused pass for row i, with the page uniform of this row only. With a head (fuse 9) it
  // computes the head distance of row i as Head does (same order, same float operations) and stores it in pi[i].
  float RowBound(int i,float bn,float query,uint64_t useed) {
    const int u=RowU(i,useed);
    const int pr=data.ix.pr;
    float h=0.f;
    if(pr) {
      const float* row=data.headrow.data()+size_t(i)*pr;
      for(int j=0;j<pr;j++) {
        const float diff=row[j]-qhead[j];
        h=std::fma(diff,diff,h);
      }
      pi[i]=h;
    } else if(shifted) {
      h=ShiftPi(i);
      pi[i]=h;
    }
    const float f=data.full[i];  // equal to norm[i] without a head
    const float norms=std::fma(f,f,query*query);
    return Bound(data.norm[i],bn,h,thtab[16*(bytes?cnt8[i]:data.cells.front().wk.cnt[i])+u],norms);
  }
  // Round 74: RowBound for m <= 1024 rows in increasing order, without a head or a shift, the same floats. The rows come
  // from the screening, so the loads are scattered and only the arithmetic is vectorized.
  void RowBounds(const int* rows,int m,float bn,float query,uint64_t useed,float* out) const {
    const int vpp=data.ix.vpp;
    const uint16_t* cnt=data.cells.front().wk.cnt.data();
    const float* A=data.norm.data();
    const float* F=data.same?A:data.full.data();
    const float* T=thtab.data();
    float len[1024],full[1024],th[1024];
    int end=0,group=-1;
    unsigned u=15;
    uint64_t hv=~0ull;
    for(int i=0;i<m;i++) {
      const int row=rows[i];
      if(row>=end) {
        const int page=row/vpp;
        end=(page+1)*vpp;
        if(!plan.fixed && page/16!=group) {
          group=page/16;
          hv=Mix64(useed+kGolden*(uint64_t(group)+1));
        }
        u=unsigned(hv>>(4*(page%16)))&15;
      }
      if(a.direct) u=unsigned(RowU(row,useed));
      len[i]=A[row];
      full[i]=F[row];
      th[i]=T[16*(bytes?cnt8[row]:cnt[row])+u];
    }
#pragma omp simd
    for(int i=0;i<m;i++) out[i]=Bound(len[i],bn,0.f,th[i],std::fma(full[i],full[i],query*query));
  }
  // Round 45: a lower bound on the squared distance of row p from its int8 copy. ||x - q|| = ||v - w|| is at least
  // ||s c - t k|| - e - qe, and ||s c - t k||^2 = s^2 sum c^2 - 2 s t (c . k) + t^2 sum k^2 with the dot product exact
  // in integers. room covers the rounding of the double arithmetic, so the bound stays below the true distance.
  double Lower8(int p,bool scalar) const {
    const int8_t* c=data.codes+size_t(p)*data.cstride;
    const auto &m=data.Terms(p);
    const long dot=scalar?Dot8Ref(c,qk.data(),data.cwidth):Dot8(c,qk.data(),data.cwidth);
    const double s=m.s, a=s*s*double(m.c2), b=2*s*qt*double(dot), z=qt*qt*qk2;
    const double room=1e-9*(a+std::abs(b)+z);
    const double l=std::sqrt(std::max(0.,a-b+z-room))*(1-1e-12)-double(m.e)-qe;
    return l>0?l*l*(1-1e-12):0.;
  }
  // Round 74: whether the int8 bound of row p exceeds a radius, decided without the square root of Lower8. The
  // distance is at least ||s c - t k|| - e - qe, so it exceeds R if ||s c - t k||^2 > (R + e + qe)^2. root is the
  // radius rounded up, and the factors cover the rounding of the double arithmetic.
  bool Above8(int p,bool scalar,double root) const {
    const int8_t* c=data.codes+size_t(p)*data.cstride;
    const auto &m=data.Terms(p);
    const long dot=scalar?Dot8Ref(c,qk.data(),data.cwidth):Dot8(c,qk.data(),data.cwidth);
    const double s=m.s, a=s*s*double(m.c2), b=2*s*qt*double(dot), z=qt*qt*qk2, w=root+double(m.e)+qe;
    return a-b+z-1e-9*(a+std::abs(b)+z)>w*w*(1+1e-12);
  }
  // Rows of [r0, r1) whose count is below their band's threshold, as a callback per row.
  template<class F> void Screen(const uint16_t* thr,int r0,int r1,F&& f) const {
    if(bytes) Screen8(cnt8,data.band.data(),thr,r0,r1,f);
    else Screen16(data.cells.front().wk.cnt.data(),data.band.data(),thr,r0,r1,f);
  }
  template<class F> static void Screen8(const uint8_t* cnt,const uint8_t* band,const uint16_t* thr,int r0,int r1,F&& f) {
    alignas(16) uint8_t low[16];
    for(int k=0;k<16;k++) low[k]=uint8_t(std::min<int>(thr[k],255));
    int i=r0;
#ifdef __AVX2__
    const __m256i lt=_mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(low)));
    for(;i+32<=r1;i+=32) {
      const __m256i cv=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(cnt+i));
      const __m256i tv=_mm256_shuffle_epi8(lt,_mm256_loadu_si256(reinterpret_cast<const __m256i*>(band+i)));
      unsigned bits=~unsigned(_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_max_epu8(cv,tv),cv)));
      while(bits) {
        f(i+__builtin_ctz(bits));
        bits&=bits-1;
      }
    }
#endif
    for(;i<r1;i++) if(cnt[i]<low[band[i]]) f(i);
  }
  template<class F> static void Screen16(const uint16_t* cnt,const uint8_t* band,const uint16_t* thr,int r0,int r1,F&& f) {
    int i=r0;
#ifdef __AVX2__
    alignas(16) uint8_t low[16],high[16];  // the bytes of the thresholds, looked up by band
    for(int k=0;k<16;k++) low[k]=uint8_t(thr[k]&255), high[k]=uint8_t(thr[k]>>8);
    const __m128i lt=_mm_load_si128(reinterpret_cast<const __m128i*>(low)), ht=_mm_load_si128(reinterpret_cast<const __m128i*>(high));
    for(;i+16<=r1;i+=16) {
      const __m256i cv=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(cnt+i));
      const __m128i bv=_mm_loadu_si128(reinterpret_cast<const __m128i*>(band+i));
      const __m128i lv=_mm_shuffle_epi8(lt,bv), hv=_mm_shuffle_epi8(ht,bv);
      const __m256i tv=_mm256_set_m128i(_mm_unpackhi_epi8(lv,hv),_mm_unpacklo_epi8(lv,hv));
      unsigned bits=unsigned(_mm256_movemask_epi8(_mm256_cmpgt_epi16(tv,cv)));
      while(bits) {
        f(i+__builtin_ctz(bits)/2);
        bits&=bits-1;
        bits&=bits-1;
      }
    }
#endif
    for(;i<r1;i++) if(cnt[i]<thr[band[i]]) f(i);
  }
  template<bool diagnostic> Result Search(const float* q,int qi,bool scalar,bool reverse=false) {
    auto start=Clock::now(),tick=start;
    Result r;
    auto split=[&](int k) {
      if constexpr(diagnostic) {
        auto now=Clock::now();
        r.phase[k]+=1e3*Sec(tick,now);
        tick=now;
      }
    };
    auto &x=data.ix;
    const int n=x.n,d=x.d,m=plan.m;
    const bool ivf=!a.cells.empty();
    uint64_t useed=StreamSeed(a.seed,kStreamPageU,qi);
    uint64_t second=StreamSeed(a.seed,31,qi);
    std::fill(seen.begin(),seen.end(),0);
    vector<double> qc(d),y,z;
    for(int j=0;j<d;j++) qc[j]=double(q[j])-(ivf?0:x.mu[j]);
    if(a.q8) {
      // Round 45: the 16-bit copy t k of w = q - mu and the norm of its error, rounded up as for the rows.
      double m=0,w2=0,e2=0;
      for(int j=0;j<d;j++) {
        const double w=double(q[j])-data.Mu(j);
        m=std::max(m,std::abs(w));
        w2+=w*w;
      }
      qt=m/32767;
      long k2=0;
      for(int j=0;j<d;j++) {
        const double w=double(q[j])-data.Mu(j);
        const long k=qt>0?std::max(-32767L,std::min(32767L,std::lrint(w/qt))):0;
        qk[j]=int16_t(k);
        const double res=w-qt*double(k);
        e2+=res*res;
        k2+=k*k;
      }
      qk2=double(k2);
      qe=std::sqrt(e2)*(1+1e-6)+1e-7*std::sqrt(w2);
    }
    if(plan.Scan8()) {
      // Baseline: exact k-NN from the int8 copy alone, one pass in storage order. After the first k rows, a row is verified
      // only if its int8 lower bound is at most the k-th smallest distance so far, so the answer is exact. The pass reads the
      // memory from front to back, and the hardware fetches it faster than software prefetching does (membw74.cc).
      for(int j=0;j<d;j++) qd[j]=q[j];
      double root=kInf;
      for(int p=0;p<n;p++) {
        const bool full=int(r.top.size())==a.k;
        if(full && Above8(p,scalar,root)) continue;
        seen[p]=1;
        ++r.checked;
        const uint32_t id=x.perm[p];
        bool cut=false;
        const double dist=Distance4Cut(data.raw.data()+size_t(id)*d,qd.data(),d,full?r.top.front().first:kInf,cut);
        r.cut+=cut;
        const Hit hit{dist,id};
        if(full) {
          if(hit>=r.top.front()) continue;
          std::pop_heap(r.top.begin(),r.top.end());
          r.top.pop_back();
        }
        r.top.push_back(hit);
        std::push_heap(r.top.begin(),r.top.end());
        if(int(r.top.size())==a.k) root=std::sqrt(r.top.front().first)*(1+1e-12);
      }
      r.q8=n;
      r.q8cut=n-r.checked;
      std::sort_heap(r.top.begin(),r.top.end());
      split(7);
      r.ms=Sec(start,Clock::now())*1000;
      return r;
    }
    const double zn=QueryResidual(x,qc,y,z);
    // The number of directions t is fixed here, before anything that depends on the directions is read.
    Law& law=laws[laws.size()>1 && zn>0?Choose(zn,r):0];
    Table& tab=law.tab;
    const int t=law.t;
    if(laws.size()>1) r.t=t;
    if(a.shift) {
      Require(!ivf && x.pr==0 && data.cells.size()==1 && !plan.Split() && !plan.two,"shift plan");
      ShiftSetup(q,z);  // round 49: the bank projects the shifted query vector
      r.shr=shr; r.shg=shg;
    }
    vector<double> projection(m),h(m);
    // Round 51: the selection depth. It depends on the query and the landmarks only, never on the bank, so the count
    // of the top t of the first span directions keeps its binomial law given the cutoff (consult/r50/depth, 3.4).
    int span=law.m;
    if(plan.Depth()) {
      span=plan.FixedDepth();
      if(!span) {
        double z2=0,best=0;
        for(int j=0;j<d;j++) z2+=z[j]*z[j];
        const double zb=std::sqrt(z2);
        // Round 54: the landmark sums are vectorized like QueryDot (round 53 measured about 0.6 ns per multiply-add
        // with the scalar loop, 0.6 ms a query on P53). Only the order of the additions changes, so the cosine moves
        // in its last bits, and the depth, which rounds 500 times the cosine, is checked to be the same on every query.
        // Round 78: a query that chose its t has the int8 products of the landmarks, the first rows of the pilot sample. A landmark whose
        // cosine is below another one's for certain is not read, so the largest cosine and the depth stay the same.
        double least=-kInf;
        const bool known=laws.size()>1 && zn>0 && !scalar && int(near8.size())==data.nland;
        if(known) for(int i=0;i<data.nland;i++) least=std::max(least,near8[i]-room8[i]);
        if(zb>0)
          for(int i=0;i<data.nland;i++) {
            if(known && near8[i]+room8[i]<least) continue;
            const double* u=&data.land[size_t(i)*d];
            double s=0;
#pragma omp simd reduction(+ : s)
            for(int j=0;j<d;j++) s+=u[j]*z[j];
            best=std::max(best,s/zb);
          }
        best=std::min(best,1.);
        span=law.depth[300+int(std::lround(500*best))];
        r.lmax=best;
      }
      span=std::clamp(span,t,law.m);
      r.depth=span;
    }
    // Round 74 (--fproj): only the directions within the depth, in single precision. haze bounds the error of h. A projection that may
    // lie on the wrong side of the cut or of zero is computed again in double precision, so the directions, their signs and the
    // cutoff are those of the double-precision path, which the scalar reference takes.
    const bool single=a.fproj && a.order_exact && !scalar && !plan.Split() && !plan.s2 && !ivf && !plan.Ord();
    const int used=single?span:m;
    double haze=0;
    if(single) {
      vector<float> zf(z.begin(),z.end());
      for(int j=0;j<used;j++) projection[j]=ProjectF(&x.G[size_t(j)*d],zf.data(),d);
      haze=(d/32.+8)*6e-8*data.gmax;
      if constexpr(diagnostic) if(zn>0 && qi<a.check)
        for(int j=0;j<used;j++) Require(std::abs(projection[j]-QueryDot(&x.G[size_t(j)*d],z.data(),d))<=haze*zn,"single precision projection");
    } else for(int j=0;j<m;j++) projection[j]=QueryDot(&x.G[size_t(j)*d],z.data(),d);
    if(plan.Split()) {
      std::fill_n(bits,4,0ull);
      for(int j=0;j<256;j++)
        if(QueryDot(&x.G[size_t(j+512)*d],z.data(),d)>=0) bits[j/64]|=1ull<<(j%64);
    }
    split(0);
    const bool fused=plan.fuse && !scalar;
    // Round 74: the baseline without a test, with the visit of the design (ranked below).
    const bool ranked=plan.Rank() && plan.visit==3;
    Require(!ranked || (a.direct && a.q8 && x.pr==0 && data.same && !a.shift && t<=448),"rank plan with visit 3");
    bool screen=fused && plan.fuse>=7 && !reverse && !ivf && (!plan.Rank() || ranked) && (x.pr==0?data.same:plan.fuse>=9 && !plan.Split()) &&
                !data.band.empty() && t<=1024 && data.cells.size()==1;
    if(!fused)
      for(int p=0,i=0;p<x.npages;p++) {
        int u=PageU(useed,p,plan.fixed,plan.fuse);
        int end=std::min(n,i+x.vpp);
        for(;i<end;i++) uniform[i]=a.direct?RowU(i,useed):u;
      }
    // Round 74: visit 3 with the test alone. The scalar reference makes the same decisions row by row.
    const bool direct=a.direct && plan.visit==3 && !plan.fixed && !reverse && x.pr==0 && data.same && !shifted && a.q8 && t<=448;
    bool warmed=false;
    float cosines[801];
    for(int i=0;i<=800;i++) cosines[i]=Cosine(i);
    auto less=[&](int i,int j) { return bounds[i]==bounds[j]?i<j:bounds[i]<bounds[j]; };
    warm.clear();
    // With a pool, the warm heap keeps the pool's size and the second test picks the rows to verify from it.
    const int want=ranked?0:std::min(plan.pool?plan.pool:plan.warm,n);
    vector<int> sel;
    vector<uint64_t> mask(m);
    for(auto &c:data.cells) {
      double q2=0;
      for(int j=0;j<d;j++) {
        qc[j]=double(q[j])-c.center[j];
        q2+=qc[j]*qc[j];
      }
      double bnd=QueryResidual(x,qc,y,z);
      if(shifted) bnd=shb;  // round 49: the norm of the projected vector
      const float bn=float(bnd);  // the bounds use the float norm (the room covers it)
      const double bh=a.order_exact?bnd:double(bn);  // h, s and the second-test mask (round 42: double)
      qhead.resize(x.pr);
      for(int j=0;j<x.pr;j++) qhead[j]=float(y[j]);  // as Head: float q = y[j]
      double fq=std::sqrt(q2);
      if(plan.Split()) { b[0]=bn; guard[0]=fq; }
      for(int j=0;j<used;j++) {
        double v=projection[j]-(ivf?c.projected[j]:0);
        h[j]=bh>0?std::abs(v)/bh:0;
        mask[j]=v>=0?~0ull:0;
      }
      if(plan.s2) {
        for(int w=0;w<32;w++) qsig[w]=qsel[w]=qlow[w]=qhigh[w]=0;
        for(int j=0;j<m;j++) {
          qsig[j/64]|=(mask[j]&1ull)<<(j%64);
          const uint64_t bit=1ull<<(j%64);
          if(plan.two) {
            if(j>=plan.two) continue;
            if(h[j]<.375) qlow[j/64]|=bit;
            else if(h[j]<1.125) qsel[j/64]|=bit;
            else qhigh[j/64]|=bit;
          } else if(plan.lam==0 || 16*h[j]>=plan.lam) qsel[j/64]|=bit;
        }
      }
      sel.resize(span);
      std::iota(sel.begin(),sel.end(),0);
      auto larger=[&](int i,int j) { return h[i]==h[j]?i<j:h[i]>h[j]; };
      if(plan.Ord()) {}  // the first t directions, chosen before the query
      else if(scalar) std::sort(sel.begin(),sel.end(),larger);
      else if(t<span) std::nth_element(sel.begin(),sel.begin()+t,sel.end(),larger);
      double cut=t==span||plan.Ord()?0:h[sel[t]];
      if(single && bh>0) {
        const double near=cut;
        vector<int> tie;  // directions whose single-precision value lies within twice the error of the cut
        int above=0;
        for(int j=0;j<used;j++) {
          const bool close=t<span && std::abs(h[j]-near)<=2*haze;
          if(!close && h[j]>haze) { if(t<span && h[j]>near) sel[above++]=j; continue; }
          const double v=QueryDot(&x.G[size_t(j)*d],z.data(),d);
          const bool over=!close && h[j]>near;
          h[j]=std::abs(v)/bh;
          mask[j]=v>=0?~0ull:0;
          if(close) tie.push_back(j);
          else if(t<span && over) sel[above++]=j;
        }
        if(t<span) {
          std::sort(tie.begin(),tie.end(),larger);
          Require(above<=t && above+int(tie.size())>t,"the cut of the directions");
          for(int i=above;i<t;i++) sel[i]=tie[i-above];
          cut=h[tie[t-above]];
        }
      }
      int bin=plan.Ord()?0:Bin(t==span?0:cut);
      if(a.wide && !plan.Ord() && t<span && cut>=2) bin=512;
      sel.resize(t);
      std::sort(sel.begin(),sel.end());
      if constexpr(diagnostic) if(single && bh>0 && qi<a.check) {
        vector<double> v(used),g(used);
        vector<int> all(used);
        for(int j=0;j<used;j++) { v[j]=QueryDot(&x.G[size_t(j)*d],z.data(),d); g[j]=std::abs(v[j])/bh; all[j]=j; }
        std::sort(all.begin(),all.end(),[&](int i,int j) { return g[i]==g[j]?i<j:g[i]>g[j]; });
        Require(t==span || cut==g[all[t]],"the cut in single precision");
        all.resize(t);
        std::sort(all.begin(),all.end());
        for(int i=0;i<t;i++) Require(sel[i]==all[i] && mask[sel[i]]==(v[all[i]]>=0?~0ull:0),"the directions in single precision");
      }
      if(plan.Split()) splitbin=bin;
      split(1);
      dbn=bn; dfq=float(fq);  // every path, the scalar second test included
      if(direct) {
        const uint16_t* inv=bin<0?nullptr:tab.inv.data()+size_t(bin)*(tab.n+1)*16;
        const int last=16*(t+1)-1;
        steptheta.resize(last+1);
        float most=-2;
        for(int e=last;e>=0;e--) {
          most=std::max(most,inv?cosines[inv[16*(e>>4)+15-(e&15)]]:1.f);
          steptheta[e]=most;
        }
      }
      if(fused) {
        const float query=fq;
        const uint16_t* inv=bin<0?nullptr:tab.inv.data()+size_t(bin)*(tab.n+1)*16;
        auto &wk=c.wk;
        int cols=4;
        while((1<<cols)<=t) cols++;
        if(plan.fuse>=2)
          for(int k=0;k<=t*16+15;k++) thtab[k]=inv?cosines[inv[k]]:1.f;
        if(plan.Rank()) {
          // Round 47 baseline: the estimate of the residual cosine from the count C, the first grid cosine whose
          // mismatch probability is at most C / t (the law decreases along the grid), for every page uniform.
          // The bound formula then gives the estimated squared distance a^2 + b^2 - 2 a b cos.
          for(int k=0;k<=t;k++) {
            int g=800;
            if(bin>=0) {
              g=0;
              while(g<800 && lawp[size_t(bin)*801+g]>double(k)/t) g++;
            }
            for(int u=0;u<16;u++) thtab[16*k+u]=cosines[g];
          }
          if(direct) for(int e=16*(t+1)-1;e>=0;e--) steptheta[e]=thtab[e];
        }
        if(screen) {
          for(int k=0;k<=t;k++) thmax[k]=*std::max_element(&thtab[16*k],&thtab[16*k]+16);
          for(int k=1;k<=t;k++) if(thmax[k]>thmax[k-1]) screen=false;
        }
        if(x.pr && !screen) Head(c,y,scalar);  // fuse 9 reads the head of the rows that pass the screen only
        if(shifted && !screen) for(int i=c.begin;i<c.end;i++) pi[i]=ShiftPi(i);  // round 49: dense row terms
        dbn=bn; dfq=query;
        auto exact=[&](int i) { return RowBound(i,bn,query,useed); };
        float lastH=kInf;
        bytes=screen && cnt8 && t<=448;
        AddPlanesFused(c.signs,wk,sel,mask,t,cols,[&](int r0,int r1) {
          if constexpr(diagnostic) if(plan.kern && qi<a.check && !bytes) {
            // The fast kernels must give every row the mismatch count of its selected signs.
            const auto &g=c.signs;
            for(int i=r0;i<r1;i++) {
              int want_count=0;
              for(int s=0;s<t;s++) want_count+=int(((g.planes[size_t(sel[s])*g.nw+i/64]^mask[sel[s]])>>(i%64))&1);
              Require(wk.cnt[i]==want_count,"fast kernel count");
            }
          }
          if(screen) {
            if constexpr(diagnostic) if(!bytes) for(int i=r0;i<r1;i++) counts[i]=wk.cnt[i];
            if(want==0) return;
            int i=r0;
            for(;i<r1 && int(warm.size())<want;i++) {
              ++r.heads;
              bounds[i]=exact(i);
              warm.push_back(i);
              std::push_heap(warm.begin(),warm.end(),less);
            }
            if(i>=r1) return;
            float top=bounds[warm.front()];
            for(int b0=i;b0<r1;b0+=1024) {
              if(top<lastH) {
                if(lastH==kInf) Thresholds(top,false,t,bn,query,thrH);
                else Lower(top,t,bn,query,thrH);
                lastH=top;
              }
              Screen(thrH,b0,std::min(r1,b0+1024),[&](int j) {
                ++r.heads;
                const float v=exact(j);
                bounds[j]=v;
                if(v>=top) return;
                std::pop_heap(warm.begin(),warm.end(),less);
                warm.pop_back();
                warm.push_back(j);
                std::push_heap(warm.begin(),warm.end(),less);
                top=bounds[warm.front()];
              });
            }
            return;
          }
          // the tile's uniforms, one hash per 16 pages
          for(int row=r0,p=r0/x.vpp;row<r1;) {
            const uint64_t hv=plan.fixed?~0ull:Mix64(useed+kGolden*(uint64_t(p/16)+1));
            for(int k=p%16;k<16 && row<r1;k++,p++) {
              const uint8_t u=(hv>>(4*k))&15;
              const int end=std::min(r1,(p+1)*x.vpp);
              for(;row<end;row++) uniform[row]=a.direct?RowU(row,useed):u;
            }
          }
          const uint16_t* cnt=wk.cnt.data();
          if(plan.fuse>=2) {
            const float* A=data.norm.data();
            const float* F=data.same?A:data.full.data();
            const float* T=thtab.data();
            const uint8_t* U=uniform.data();
            float* out=bounds.data();
            if(x.pr==0 && !shifted) {
#pragma omp simd
              for(int i=r0;i<r1;i++) {
                const float f=F[i];
                const float norms=std::fma(f,f,query*query);
                out[i]=Bound(A[i],bn,0.f,T[16*cnt[i]+U[i]],norms);
              }
            } else {
#pragma omp simd
              for(int i=r0;i<r1;i++) {
                const float f=F[i];
                const float norms=std::fma(f,f,query*query);
                out[i]=Bound(A[i],bn,pi[i],T[16*cnt[i]+U[i]],norms);
              }
            }
          } else {
#pragma omp simd
            for(int i=r0;i<r1;i++) {
              const float th=inv?cosines[inv[16*cnt[i]+uniform[i]]]:1.f;
              const float f=data.full[i];
              const float norms=std::fma(f,f,query*query);
              bounds[i]=Bound(data.norm[i],bn,pi[i],th,norms);
            }
          }
          if constexpr(diagnostic) {
            if(theta15.empty()) theta15.resize(theta.size());
            for(int i=r0;i<r1;i++) {
              counts[i]=cnt[i];
              theta[i]=inv?cosines[inv[16*cnt[i]+uniform[i]]]:1.f;
              theta15[i]=inv?cosines[inv[16*cnt[i]+15]]:1.f;
            }
            dbn=bn; dfq=query;
          }
          if(want==0) return;
          int i=r0;
          for(;i<r1 && int(warm.size())<want;i++) {
            warm.push_back(i);
            std::push_heap(warm.begin(),warm.end(),less);
          }
          if(i<r1) {
            float top=bounds[warm.front()];
#ifdef __AVX2__
            if(plan.fuse>=2)
              for(;i+8<=r1;i+=8) {
                // lanes below the top at the start of the block; the top only falls inside it
                unsigned lanes=_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(&bounds[i]),
                                                                _mm256_set1_ps(top),_CMP_LT_OQ));
                while(lanes) {
                  const int j=i+__builtin_ctz(lanes);
                  lanes&=lanes-1;
                  if(bounds[j]>=top) continue;
                  std::pop_heap(warm.begin(),warm.end(),less);
                  warm.pop_back();
                  warm.push_back(j);
                  std::push_heap(warm.begin(),warm.end(),less);
                  top=bounds[warm.front()];
                }
              }
#endif
            for(;i<r1;i++) {
              if(bounds[i]>=top) continue;
              std::pop_heap(warm.begin(),warm.end(),less);
              warm.pop_back();
              warm.push_back(i);
              std::push_heap(warm.begin(),warm.end(),less);
              top=bounds[warm.front()];
            }
          }
        },plan.kern,bytes?cnt8:nullptr,diagnostic);
        warmed=true;
        split(2);
        split(4);
        if constexpr(diagnostic) r.index=PlanePages(c.signs,sel,t,a.page);
        continue;
      }
      Count(c,sel,h,mask,scalar);
      split(2);
      Head(c,y,scalar);
      if(shifted) for(int i=c.begin;i<c.end;i++) pi[i]=ShiftPi(i);  // round 49: dense row terms
      split(3);
      if(plan.Conditional()) {
        vector<double> sh;
        vector<int> v;
        for(int j:sel) { sh.push_back(h[j]); v.push_back(plan.Weighted()?Weight(h[j]):1); }
        tab.Conditional(sh,v,plan.ppm,scalar);
        bin=0;
      }
      if(scalar) {
        for(int i=c.begin;i<c.end;i++) {
          int g=tab.Reference(bin,counts[i],uniform[i]);
          Require(g==tab.Lookup(bin,counts[i],uniform[i]),"direct cutoff");
          theta[i]=cosines[g];
        }
      } else if(bin<0) std::fill(theta.begin()+c.begin,theta.begin()+c.end,1.f);
      else {
        auto slice=tab.inv.data()+bin*(tab.n+1)*16;
        for(int i=c.begin;i<c.end;i++)
          theta[i]=cosines[slice[16*counts[i]+uniform[i]]];
      }
      const float query=fq;
      auto evaluate=[&](int i) {
        float f=data.full[i];
        float norms=std::fma(f,f,query*query);
        float v=Bound(data.norm[i],bn,pi[i],theta[i],norms);
        if(ivf) {
          float diff=f-query;
          v=std::max(v,std::fma(-8e-6f,norms,diff*diff));
        }
        bounds[i]=v;
      };
      if(scalar) {
        for(int i=c.begin;i<c.end;i++) evaluate(i);
      } else {
#pragma omp simd
        for(int i=c.begin;i<c.end;i++) evaluate(i);
      }
      split(4);
      if constexpr(diagnostic) {
        if(!ivf) r.index=PlanePages(c.signs,sel,t,a.page);
        else r.index+=(c.signs.nw*8*t+a.page-1)/a.page;
      }
    }
    if constexpr(diagnostic) {
      r.index+=(8L*n+a.page-1)/a.page;
      r.index+=(long(n)*x.pr*(plan.byte?1:4)+a.page-1)/a.page;
    }
    r.top.reserve(a.k);
    auto radius=[&] { return int(r.top.size())==a.k?r.top.front().first:kInf; };
    // The scalar reference sums the distances the same way, so the checks compare equal values.
    const bool fastd=plan.fuse>=3, fast=(plan.fuse==3 || plan.fuse==5) && !scalar;
    const bool early=(plan.fuse==6 || plan.fuse==8 || plan.fuse==9) && !scalar;
    const int lead=plan.fuse==5?2:1;
    if(fastd) for(int j=0;j<d;j++) qd[j]=q[j];
    auto ahead=[&](int p) {
      if(fast) {
        const char* row=reinterpret_cast<const char*>(data.raw.data()+size_t(x.perm[p])*d);
        for(size_t o=0;o<sizeof(float)*size_t(d);o+=64) __builtin_prefetch(row+o,0,3);
      }
    };
    auto verify=[&](int p) {
      if(seen[p]) return;
      int lo=plan.pages?p/x.vpp*x.vpp:p;
      int hi=plan.pages?std::min(n,lo+x.vpp):p+1;
      r.pages++;
      for(int i=lo;i<hi;i++) {
        seen[i]=1;
        ++r.checked;
        uint32_t id=x.perm[i];
        const float* row=data.raw.data()+size_t(id)*d;
        double dist=0;
        if(early) {
          bool cut;
          dist=Distance4Cut(row,qd.data(),d,int(r.top.size())==a.k?r.top.front().first:kInf,cut);
          r.cut+=cut;
        } else if(fastd) dist=Distance4(row,qd.data(),d);
        else {
#pragma omp simd reduction(+:dist)
          for(int j=0;j<d;j++) {
            double v=double(row[j])-q[j];
            dist+=v*v;
          }
        }
        Hit hit{dist,id};
        if(int(r.top.size())==a.k) {
          if(hit>=r.top.front()) continue;
          std::pop_heap(r.top.begin(),r.top.end());
          r.top.pop_back();
        }
        r.top.push_back(hit);
        std::push_heap(r.top.begin(),r.top.end());
      }
    };
    if(!warmed && want>0)
      for(int i=0;i<n;i++) {
        if(int(warm.size())==want) {
          if(bounds[i]>=bounds[warm.front()]) continue;
          std::pop_heap(warm.begin(),warm.end(),less);
          warm.pop_back();
        }
        warm.push_back(i);
        std::push_heap(warm.begin(),warm.end(),less);
      }
    auto stage2=[&](int p) {
      const uint64_t* rs=data.rowsig+size_t(p)*data.rsw;
      int c=0;
      if(plan.two) {
        const uint64_t* rm=data.rowmag+size_t(p)*32;
        for(int w=0;w<plan.two/64;w++) {
          const uint64_t mis=rs[w]^qsig[w], large=rm[w];
          c+=__builtin_popcountll((qlow[w]&large)|(qsel[w]&mis)|(qhigh[w]&(mis|~large)));
        }
      } else
        for(int w=0;w<plan.m/64;w++) c+=__builtin_popcountll((rs[w]^qsig[w])&qsel[w]);
      const int pg=p/x.vpp;
      const int u=int((Mix64(second+kGolden*(uint64_t(pg/16)+1))>>(4*(pg%16)))&15);
      // With a PCA head the signs are those of the residuals, and the law of the count holds for the residual
      // cosine because g is Gaussian on the whole space. The bound then adds the head distance, as in stage 1.
      const float f=data.norm[p], ff=data.same?f:data.full[p], fq=float(dfq);
      return Bound(f,float(dbn),x.pr||shifted?pi[p]:0.f,tab2[16*c+u],std::fma(ff,ff,fq*fq));
    };
    if constexpr(diagnostic) s2cut.clear();
    std::sort_heap(warm.begin(),warm.end(),less);
    if(plan.pool) {
      // Order the pool by the larger of the two bounds and verify the best plan.warm rows. This changes only
      // which rows are verified first, so it costs no level.
      vector<std::pair<float,int>> key;
      key.reserve(warm.size());
      for(int p:warm) {
        if(plan.s2) {
          r.second++;
          key.push_back({std::max(bounds[p],stage2(p)),p});
        } else {
          // Round 47: without a second test the int8 bound orders the pool. Only the order changes.
          r.q8w++;
          key.push_back({std::max(bounds[p],float(Lower8(p,scalar))),p});
        }
      }
      std::sort(key.begin(),key.end());
      warm.clear();
      for(int i=0;i<std::min(plan.warm,int(key.size()));i++) warm.push_back(key[i].second);
    }
    if(plan.Rank() && !ranked) {
      // Round 47 baseline: verify the plan.warm rows with the smallest estimate, nearest estimate first, skipping a
      // row whose int8 bound is above the radius. Nothing else is verified.
      for(int p:warm) {
        if(a.q8) {
          r.q8++;
          if(Lower8(p,scalar)>radius()) { r.q8cut++; continue; }
        }
        verify(p);
      }
      r.warm2=radius();
      r.cand=warm.size();
      std::sort_heap(r.top.begin(),r.top.end());
      split(7);
      r.ms=Sec(start,Clock::now())*1000;
      return r;
    }
    for(int p:warm) verify(p);
    Require(ranked || r.checked>=std::min(plan.warm,n),"distinct warm points");
    r.warm2=radius();
    split(5);
    candidates.clear();
    const bool sweeps=plan.visit==3 && !reverse;
    if(sweeps) {}  // the rows are taken in storage order below
    else if(screen) {
      Thresholds(r.warm2,true,t,dbn,dfq,thrW);
      const float bq=float(dbn),fq=float(dfq);
      Screen(thrW,0,n,[&](int j) {
        ++r.heads;
        const float v=RowBound(j,bq,fq,useed);
        bounds[j]=v;
        if(v<=r.warm2) candidates.push_back(j);
      });
    } else if(scalar || reverse) {
      for(int i=0;i<n;i++) if(bounds[i]<=r.warm2) candidates.push_back(i);
    } else {
      int i=0;
#ifdef __AVX2__
      // Use the next float above the radius and refine every survivor.
      __m256 ceiling=_mm256_set1_ps(std::nextafter(float(r.warm2),float(kInf)));
      for(;i+8<=n;i+=8) {
        auto v=_mm256_loadu_ps(&bounds[i]);
        unsigned lanes=_mm256_movemask_ps(_mm256_cmp_ps(v,ceiling,_CMP_LE_OQ));
        while(lanes) {
          int j=i+__builtin_ctz(lanes);
          if(bounds[j]<=r.warm2) candidates.push_back(j);
          lanes&=lanes-1;
        }
      }
#endif
      for(;i<n;i++) if(bounds[i]<=r.warm2) candidates.push_back(i);
    }
    r.cand=candidates.size();
    if constexpr(diagnostic) if(fused && plan.fuse==2 && !ivf && x.pr==0 && !reverse && !shifted) Survivors(r);
    const bool ascending=plan.visit==1 && !reverse;
    if(plan.visit==1) std::sort(candidates.begin(),candidates.end(),less);
    if(reverse) std::reverse(candidates.begin(),candidates.end());
    const bool buckets=plan.visit==2 && !reverse;
    // Round 44 (--p6 N, N > 0): when more than 2 N rows pass, sort only the lowest buckets that hold at least N rows,
    // visit them, and then sort only the rows of the higher buckets whose bound is still at most the radius. Such a
    // dropped row has a bound above a radius that only shrinks, so the full sort would have skipped it in the visit as
    // well. Every bucket keeps its rows in index order, so the visit and all its tests are those of the full sort.
    int k1=kBuckets-1;
    // A tiny radius would overflow the float scale: then the keys are computed in double.
    const double sd=buckets && r.warm2>0?double(kBuckets)/r.warm2:0.;
    const bool finite=sd<=double(std::numeric_limits<float>::max());
    const float scale=finite?float(sd):0.f;
    auto key=[&](int p) {
      if(finite) return std::min(kBuckets-1,int(bounds[p]*scale));
      return int(std::clamp(double(bounds[p])/r.warm2*kBuckets,0.,double(kBuckets-1)));
    };
    if(buckets) {
      // Counting sort by bucket of the bound. The bucket index never decreases with the bound.
      std::fill(bstart.begin(),bstart.end(),0);
      std::fill(bmin.begin(),bmin.end(),kInf);
      for(int p:candidates) {
        int k=key(p);
        bstart[k+1]++;
        bmin[k]=std::min(bmin[k],bounds[p]);
      }
      for(int k=0;k<kBuckets;k++) bstart[k+1]+=bstart[k];
      if(a.p6>0 && bstart[kBuckets]>2*a.p6) {
        k1=0;
        while(bstart[k1+1]<a.p6) k1++;
      }
      order.resize(candidates.size());
      if(k1==kBuckets-1) for(int p:candidates) order[bstart[key(p)]++]=p;
      else {
        // Scatter the low buckets and keep the other rows, in index order, at the front of candidates.
        int w=0;
        for(int p:candidates) { const int k=key(p); if(k<=k1) order[bstart[k]++]=p; else candidates[w++]=p; }
        candidates.resize(w);
      }
      for(int k=kBuckets;k>0;k--) bstart[k]=bstart[k-1];
      bstart[0]=0;
      if(k1==kBuckets-1) candidates.swap(order);
    }
    split(6);
    bool stop=false;
    // Second test (plan field s2) on a row about to be verified: the mismatch count on the directions with
    // 16 h >= lam, with the page uniform of the second stream. A true neighbor fails it with probability at most s2 / 1e6 (union bound).
    // One bucket of arr, rows [b, e). False when its smallest bound is above the radius: the visit stops there.
    auto bucket=[&](const vector<int>& arr,int k,int b,int e) {
      if(b==e) return true;
      if(k>=0 && bmin[k]>radius()) return false;
      for(int i=b;i<e;) {
        // slots counts the rows that pass the sign tests, so a row the int8 bound removes still takes its place in
        // the batch: the radius is read at the same rows as without --q8, and every other decision stays the same.
        int ids[32],size=0,slots=0;
        double rr=radius();
        const double root=std::sqrt(rr)*(1+1e-12);
        for(;slots<32 && i<e;i++) {
          int p=arr[i];
          if(plan.s2 && i+a.pf_sig<e) {
            const char* ahead=reinterpret_cast<const char*>(data.rowsig+size_t(arr[i+a.pf_sig])*data.rsw);
            for(int l=0;l<plan.m/512;l++) __builtin_prefetch(ahead+64*l,0,1);
            if(plan.two) {
              const char* mag=reinterpret_cast<const char*>(data.rowmag+size_t(arr[i+a.pf_sig])*32);
              for(int l=0;l<plan.two/512;l++) __builtin_prefetch(mag+64*l,0,1);
            }
          }
          if(a.q8 && a.look8 && i+a.pf_sig<e) {
            const int pa=arr[i+a.pf_sig];
            const char* code=reinterpret_cast<const char*>(data.codes+size_t(pa)*data.cstride);
            for(int l=0;l<data.cstride;l+=64) __builtin_prefetch(code+l,0,1);
            __builtin_prefetch(&data.Terms(pa),0,1);
          }
          if(seen[p] || bounds[p]>rr) continue;
          if(plan.s2) {
            r.second++;
            const float l2=stage2(p);
            if(l2>rr) {
              bounds[p]=std::max(bounds[p],l2);
              if constexpr(diagnostic) s2cut.push_back(p);
              continue;
            }
          }
          slots++;
          if(a.q8 && a.look8) {
            // Round 45: a row whose int8 lower bound exceeds the radius cannot enter the answer, so skip its full row.
            r.q8++;
            if(sweeps?Above8(p,scalar,root):Lower8(p,scalar)>rr) {
              r.q8cut++;
              if(sweeps) seen[p]=2;  // dropped for good: the second sweep must not look at it again
              continue;
            }
          }
          ids[size++]=p;
          if(!scalar && a.pf_row) {
            // Round 44: the row is about to be verified, so fetch all of it while the rest of the batch is tested.
            const char* row=reinterpret_cast<const char*>(data.raw.data()+size_t(x.perm[p])*d);
            for(size_t o=0;o<sizeof(float)*size_t(d);o+=64) __builtin_prefetch(row+o,0,3);
          } else if(!scalar && plan.fuse!=3) __builtin_prefetch(data.raw.data()+size_t(x.perm[p])*d,0,1);
        }
        if(fast) for(int j=0;j<std::min(lead,size);j++) ahead(ids[j]);
        for(int j=0;j<size;j++) {
          if(fast && j+lead<size) ahead(ids[j+lead]);
          verify(ids[j]);
        }
      }
      return true;
    };
    if(sweeps) {
      // Round 74 (visit 3): the candidates are not sorted. The rows with the smallest bounds, about n / first of them, are
      // visited first to bring the radius down. Their cutoff is a quantile of the bounds of 4,096 rows spread evenly over
      // the storage order. Then one sweep in storage order visits every other row whose bound is at most the radius, which
      // keeps shrinking. A row is left out only when its bound or its int8 bound exceeds a radius, and the radius is always
      // the k-th smallest of distances already computed, so the order does not enter the guarantee (THEORY.md, step 8).
      const float bq=float(dbn),fq=float(dfq);
      const bool packed=screen && x.pr==0 && !shifted && !scalar;
      // The fast loop below. It makes the same decisions as the general one (bucket), which the scalar reference uses.
      const bool lean=direct || (packed && a.q8 && !plan.s2 && a.pf_lines>0);
      if(direct && !scalar) {
        Require(packed && bytes,"the one-step test needs the counts as bytes");
        for(int p:warm) cnt8[p]=255;  // no threshold keeps this count: these rows are done
      }
      // --direct: whether the test keeps row i, for the scalar reference.
      auto keeps=[&](int i) { return !seen[i] && 16*std::min<int>(counts[i],254)+15-int(data.unif[i])<step[data.group[i]]; };
      const int block=a.block;
      int some[1024];
      float low[1024];
      // Rows in storage order whose bound is at most hi and the radius, without those verified or dropped before.
      auto mark=Clock::now();
      auto lap=[&](int k) {
        if constexpr(diagnostic) {
          auto now=Clock::now();
          r.part[k]+=1e3*Sec(mark,now);
          mark=now;
        }
      };
      // Round 74: where many rows of a block pass, all of its rows get their int8 bound, in order and without prefetching,
      // since a row costs several times less in order than on its own. More rows than needed never cost an answer.
      auto every=[&](int b0,int b1) {
        r.whole++;
        for(int p=b0;p<b1;) {
          int ids[32],size=0,slots=0;
          const double root=std::sqrt(radius())*(1+1e-12);
          for(;slots<32 && p<b1;p++) {
            if(seen[p]) continue;
            slots++;
            if(a.look8 && Above8(p,scalar,root)) { seen[p]=2; continue; }
            ids[size++]=p;
            __builtin_prefetch(data.raw.data()+size_t(x.perm[p])*d,0,1);
          }
          if(a.look8) r.q8+=slots;
          r.q8cut+=slots-size;
          for(int j=0;j<size;j++) verify(ids[j]);
        }
      };
      if(!scalar || a.scalar) entire.assign(size_t(n)/block+1,0);
      auto sweep=[&](double hi,auto&& flush) {
        const bool dense=a.dense>0 && hi==kInf;
        double at=-1;
        turn.clear();
        for(int b0=0;b0<n;b0+=block) turn.push_back(b0);
        if(direct && a.blocks && hi==kInf) {
          // The blocks where most rows pass at the opening's radius come first. They hold most of the near rows, so the radius
          // falls early and fewer rows of the other blocks pass. The order does not enter the guarantee.
          at=radius();
          Steps(at,t,dbn,dfq,true);
          int first[1026]={};  // a counting sort: more passing rows first, blocks with as many rows stay in storage order
          kept.clear();
          for(const int b0:turn) {
            int m=0;
            const int b1=std::min(n,b0+block);
            if(scalar) for(int i=b0;i<b1;i++) m+=keeps(i);
            else m=Passing(b0,b1);
            kept.push_back(m);
            first[1025-m]++;
          }
          for(int m=0;m<1025;m++) first[m+1]+=first[m];
          for(int b=0;b<int(kept.size());b++) turn[first[1024-kept[b]]++]=b*block;
          lap(4);
        }
        for(const int b0:turn) {
          const int b1=std::min(n,b0+block);
          const double rr=std::min(hi,radius());
          if(direct) {
            // One comparison per row. Whether the radius fell inside the block does not matter: a larger radius keeps more rows.
            lap(4);
            if(rr!=at) Steps(rr,t,dbn,dfq,at<0 || at==kInf);
            at=rr;
            int m=0;
            if(scalar) { for(int i=b0;i<b1;i++) if(keeps(i)) some[m++]=i; }
            else Test(b0,b1,[&](int j) { some[m++]=j; });
            r.heads+=m;
            lap(0);
            if constexpr(diagnostic) if(qi<a.check) {
              // Every row that the test drops has a bound of its own above the radius.
              int next=0;
              for(int i=b0;i<b1;i++) {
                if(next<m && some[next]==i) { next++; continue; }
                if(!seen[i]) Require((scalar?bounds[i]:RowBound(i,bq,fq,useed))>rr,"the test drops a row that its bound keeps");
              }
            }
            if(dense && m>a.dense*(b1-b0)) entire[b0/block]=1;
            else list.insert(list.end(),some,some+m);
          } else if(screen) {
            if(rr!=at) Thresholds(rr,true,t,dbn,dfq,thrW);
            at=rr;
            int m=0;
            lap(4);
            Screen(thrW,b0,b1,[&](int j) { some[m++]=j; });
            r.heads+=m;
            lap(0);
            if(dense && m>a.dense*(b1-b0)) entire[b0/block]=1;
            else {
              if(packed) RowBounds(some,m,bq,fq,useed,low);
              else for(int i=0;i<m;i++) low[i]=RowBound(some[i],bq,fq,useed);
              lap(1);
              if(lean) {
                // Without branches: half of the rows may pass, in no pattern.
                size_t w=list.size();
                list.resize(w+m); lows.resize(w+m);
                int* to=list.data();
                float* lo=lows.data();
                for(int i=0;i<m;i++) {
                  const int row=some[i];
                  to[w]=row;
                  lo[w]=low[i];
                  w+=size_t((low[i]<=rr) & (seen[row]==0));
                }
                list.resize(w); lows.resize(w);
              } else
                for(int i=0;i<m;i++) {
                  bounds[some[i]]=low[i];
                  if(low[i]<=rr && !seen[some[i]]) list.push_back(some[i]);
                }
              lap(2);
            }
          } else {
            const size_t before=list.size();
            int i=b0;
#ifdef __AVX2__
            if(!scalar) {
              const __m256 ceiling=_mm256_set1_ps(std::nextafter(float(rr),float(kInf)));
              for(;i+8<=b1;i+=8) {
                unsigned lanes=_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(&bounds[i]),ceiling,_CMP_LE_OQ));
                while(lanes) {
                  const int j=i+__builtin_ctz(lanes);
                  if(bounds[j]<=rr && !seen[j]) list.push_back(j);
                  lanes&=lanes-1;
                }
              }
            }
#endif
            for(;i<b1;i++) if(bounds[i]<=rr && !seen[i]) list.push_back(i);
            if(dense && (!scalar || a.scalar) && double(list.size()-before)>a.dense*(b1-b0)) entire[b0/block]=1;
            if(dense && entire[b0/block]) list.resize(before);
          }
          if(dense && entire[b0/block]) {
            if(!list.empty()) flush();
            every(b0,b1);
            lap(3);
          } else if(list.size()>=256) { flush(); lap(3); }
        }
      };
      const int fetched=std::min(64*a.pf_lines,data.cstride);
      auto fetch=[&](int p) {
        if(!a.look8) {  // the row itself, as far as its first partial sum
          for(int l=0;l<std::min(4,(4*d+63)/64);l++) __builtin_prefetch(reinterpret_cast<const char*>(data.raw.data()+size_t(x.perm[p])*d)+64*l,0,3);
          return;
        }
        const char* code=reinterpret_cast<const char*>(data.codes+size_t(p)*data.cstride);
        for(int l=0;l<fetched;l+=64) __builtin_prefetch(code+l,0,3);
        if(!data.inrow || fetched<data.cstride) __builtin_prefetch(&data.Terms(p),0,3);
      };
      auto visit=[&] {
        const int m=int(list.size());
        r.cand+=m;
        if(!lean) bucket(list,-1,0,m);
        else {
          for(int i=0;i<std::min(a.pf_sig,m);i++) fetch(list[i]);
          for(int i=0;i<m;) {
            int ids[32],size=0,slots=0;
            const double rr=radius(), root=std::sqrt(rr)*(1+1e-12);
            for(;slots<32 && i<m;i++) {
              if(i+a.pf_sig<m) fetch(list[i+a.pf_sig]);
              if(!direct && lows[i]>rr) continue;
              const int p=list[i];
              slots++;
              if(a.look8 && Above8(p,scalar,root)) { r.q8cut++; seen[p]=2; continue; }
              ids[size++]=p;
              __builtin_prefetch(data.raw.data()+size_t(x.perm[p])*d,0,1);
            }
            if(a.look8) r.q8+=slots;
            for(int j=0;j<size;j++) verify(ids[j]);
          }
        }
        list.clear();
        lows.clear();
      };
      list.clear();
      lows.clear();
      if(ranked) {
        // The plan.warm rows with the smallest estimated distance and no others. steptheta holds the estimated cosine of a
        // count, so Steps and Test find the rows whose estimate may be below a cutoff, a quantile of up to 16,384 rows. Then the
        // estimate of every such row decides. The best 4 k are visited first, the others in storage order, both as in the design.
        const size_t K=std::min(plan.warm,n);
        const int len=std::min(64,n), runs=std::max(1,std::min(256,n/len));
        int ids[256];
        sample.clear();
        for(int j=0;j<runs;j++) {
          const int from=runs>1?int(long(n-len)*j/(runs-1)):0;
          for(int i=0;i<len;i++) ids[i]=from+i;
          RowBounds(ids,len,bq,fq,useed,low);
          sample.insert(sample.end(),low,low+len);
        }
        const double due=double(K)*double(sample.size())/n;  // so many of the sampled rows are among the K best
        for(double more=1;;more*=2) {
          const size_t at=std::min(sample.size(),size_t(more*(due+4*std::sqrt(due)))+5);
          std::nth_element(sample.begin(),sample.begin()+(at-1),sample.end());
          const float cutoff=at==sample.size()?std::numeric_limits<float>::max():sample[at-1];
          Steps(cutoff,t,dbn,dfq,true);
          list.clear(); lows.clear();
          for(int b0=0;b0<n;b0+=1024) {
            int m=0;
            Test(b0,std::min(n,b0+1024),[&](int j) { some[m++]=j; });
            RowBounds(some,m,bq,fq,useed,low);
            for(int i=0;i<m;i++) if(low[i]<=cutoff) { list.push_back(some[i]); lows.push_back(low[i]); }
          }
          if(list.size()>=K || at==sample.size()) break;
        }
        r.heads=long(list.size());
        const vector<int> rows=list;
        const vector<float> est=lows;
        const size_t size=std::min(K,rows.size()), open=std::min<size_t>(4*a.k,size);
        std::nth_element(lows.begin(),lows.begin()+(size-1),lows.end());
        const float e2=lows[size-1];  // the largest estimate among the K best, and among the best 4 k
        std::nth_element(lows.begin(),lows.begin()+(open-1),lows.begin()+size);
        const float e1=lows[open-1];
        list.clear();
        for(size_t i=0;i<rows.size();i++) if(est[i]<=e1 && list.size()<open) { list.push_back(rows[i]); cnt8[rows[i]]=255; }
        visit();
        for(size_t i=0,left=size-open;i<rows.size() && left>0;i++) if(est[i]<=e2 && cnt8[rows[i]]<255) { list.push_back(rows[i]); left--; }
        visit();
        lap(3);
        r.warm2=radius();
        std::sort_heap(r.top.begin(),r.top.end());
        split(7);
        r.ms=Sec(start,Clock::now())*1000;
        return r;
      }
      if(direct && a.direct>1 && a.first>0) {
        // The opening: the rows with the fewest mismatches, at least about n / first of them, or 4 k if that is more. Their
        // cutoff comes from up to 256 runs of 256 rows, spread evenly over the storage order.
        const int len=std::min(256,n), runs=std::max(1,std::min(256,n/len));
        const long goal=std::max(1L,long(std::ceil(double(len)*runs*std::max(1./a.first,4.*a.k/n))));
        auto count=[&](int i) { return scalar?std::min<int>(counts[i],254):int(cnt8[i]); };
        auto below=[&](int c) {  // sampled rows with at most c mismatches
          long m=0;
          for(int j=0;j<runs;j++) {
            const int from=runs>1?int(long(n-len)*j/(runs-1)):0;
            int i=from;
#ifdef __AVX2__
            if(!scalar && len==256) {
              const __m256i cv=_mm256_set1_epi8(char(c));
              __m256i sum=_mm256_setzero_si256();
              for(;i<from+256;i+=32) {
                const __m256i v=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(cnt8+i));
                sum=_mm256_sub_epi8(sum,_mm256_cmpeq_epi8(_mm256_min_epu8(v,cv),v));
              }
              alignas(32) uint64_t lane[4];
              _mm256_store_si256(reinterpret_cast<__m256i*>(lane),_mm256_sad_epu8(sum,_mm256_setzero_si256()));
              m+=long(lane[0]+lane[1]+lane[2]+lane[3]);
            }
#endif
            for(;i<from+len;i++) m+=count(i)<=c;
          }
          return m;
        };
        int lo=0,hi=254;
        while(lo<hi) { const int mid=(lo+hi)/2; if(below(mid)>=goal) hi=mid; else lo=mid+1; }
        int i=0;
#ifdef __AVX2__
        if(!scalar) {
          const __m256i cv=_mm256_set1_epi8(char(lo));
          for(;i+32<=n;i+=32) {
            const __m256i v=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(cnt8+i));
            unsigned bits=unsigned(_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_min_epu8(v,cv),v)));
            while(bits) { list.push_back(i+__builtin_ctz(bits)); bits&=bits-1; }
          }
        }
#endif
        for(;i<n;i++) if(count(i)<=lo && !(scalar && seen[i])) list.push_back(i);
        if(!scalar) for(int p:list) cnt8[p]=255;
        lap(4);
        visit();
        lap(3);
      } else if(a.first>0) {
        const int step=std::max(1,n/4096);
        sample.clear();
        for(int i=step/2;i<n;i+=step) sample.push_back(screen?RowBound(i,bq,fq,useed):bounds[i]);
        // Without warm rows these rows must fill the answer, so there are at least about 4 k of them.
        const double share=std::max(1./a.first,want==0?4.*a.k/n:0.);
        const int take=std::clamp(int(double(sample.size())*share+.999999),1,int(sample.size()));
        long pass=0;
        for(float v:sample) pass+=v<=r.warm2;
        // With warm rows, a sweep of its own pays only when many more rows pass at their radius.
        if(want==0 || pass>=4*take) {
          std::nth_element(sample.begin(),sample.begin()+take-1,sample.end());
          if(direct) {
            // The opening rows in storage order: their first distances differ, the radius after all of them does not.
            sweep(sample[take-1],[] {});
            if(!scalar) for(int p:list) cnt8[p]=255;
          } else if(want==0) {
            sweep(sample[take-1],[] {});
            // Smallest bound first. The bits of a nonnegative float are in its order.
            keys.clear();
            for(size_t i=0;i<list.size();i++) {
              const float v=lean?lows[i]:std::max(bounds[list[i]],0.f);  // Bound never returns less than 0
              uint32_t w;
              std::memcpy(&w,&v,4);
              keys.push_back(uint64_t(w)<<32|uint32_t(list[i]));
            }
            std::sort(keys.begin(),keys.end());
            for(size_t i=0;i<keys.size();i++) {
              const uint32_t w=uint32_t(keys[i]>>32);
              list[i]=int(uint32_t(keys[i]));
              if(lean) std::memcpy(&lows[i],&w,4);
            }
          } else sweep(sample[take-1],visit);
          lap(4);
          visit();
          lap(3);
        }
      }
      if(want==0) r.warm2=radius();
      // Round 78: when more than the share --all of the sampled rows passes at the radius of the opening, every other row is read in
      // order without the test. Reading more rows never costs an answer, so this choice may depend on the directions.
      long pass=0;
      if(a.all>0) for(float v:sample) pass+=v<=r.warm2;
      if(a.all>0 && double(pass)>a.all*double(sample.size())) every(0,n);
      else {
        sweep(kInf,visit);
        visit();
      }
      lap(3);
    }
    if(buckets) {
      const vector<int>& arr=k1==kBuckets-1?candidates:order;
      bool go=true;
      for(int k=0;go && k<=k1;k++) go=bucket(arr,k,bstart[k],bstart[k+1]);
      if(go && k1<kBuckets-1) {
        // The higher buckets: only rows whose bound is at most the radius now. A row of the low buckets that the
        // second test raised has a bound above an earlier radius, so it is not taken again.
        const double r1=radius();
        const int n1=bstart[k1+1];
        std::fill(bstart.begin()+k1+2,bstart.end(),0);
        int w=0;
        for(int p:candidates) if(!(bounds[p]>r1)) { bstart[key(p)+1]++; candidates[w++]=p; }
        candidates.resize(w);
        for(int k=k1+1;k<kBuckets;k++) bstart[k+1]+=bstart[k];
        for(int p:candidates) order[bstart[key(p)]++]=p;
        for(int k=kBuckets;k>k1+1;k--) bstart[k]=bstart[k-1];
        bstart[k1+1]=n1;
        for(int k=k1+1;go && k<kBuckets;k++) go=bucket(order,k,bstart[k],bstart[k+1]);
      }
    }
    if(buckets) stop=true;
    for(int i=0;i<int(candidates.size()) && !stop;) {
      int ids[32],size=0,slots=0;
      double rr=radius();
      for(;slots<32 && i<int(candidates.size());i++) {
        int p=candidates[i];
        if(seen[p]) continue;
        if(bounds[p]>rr) {
          if(ascending) { stop=true; break; }
          continue;
        }
        if(plan.Split()) {
          int y=0;
          for(int j=0;j<4;j++) y+=__builtin_popcountll(data.suffix[4*p+j]^bits[j]);
          int u=PageV(second,p/x.vpp)>>49;
          int score=2*counts[p]+y;
          int g=scalar?mix.Reference(splitbin,score,u):mix.Lookup(splitbin,score,u);
          float f=data.full[p],fq=guard[0];
          float limit=Bound(data.norm[p],b[0],pi[p],Cosine(g),std::fma(f,f,fq*fq));
          bounds[p]=std::max(bounds[p],limit);
          r.second++;
          if(limit>rr) continue;
        }
        slots++;
        if(a.q8) {
          r.q8++;
          if(Lower8(p,scalar)>rr) { r.q8cut++; continue; }
        }
        ids[size++]=p;
        if(!scalar) __builtin_prefetch(data.raw.data()+size_t(x.perm[p])*d,0,1);
      }
      for(int j=0;j<size;j++) verify(ids[j]);
    }
    std::sort_heap(r.top.begin(),r.top.end());
    split(7);
    r.ms=Sec(start,Clock::now())*1000;
    if constexpr(diagnostic) if(bytes) {
      // The checks below use the full counts.
      auto &c=data.cells.front();
      int cols=4;
      while((1<<cols)<=t) cols++;
      TransposeRange(c.signs,c.wk,cols,0,c.signs.nw);
      for(int i=0;i<n;i++) {
        counts[i]=c.wk.cnt[i];
        Require(cnt8[i]==std::min<int>(counts[i],254) || (direct && cnt8[i]==255 && seen[i]),"byte count");
      }
      if(qi<a.check)
        for(int i=0;i<n;i++) {
          int want_count=0;
          for(int l=0;l<t;l++) want_count+=int(((c.signs.planes[size_t(sel[l])*c.signs.nw+i/64]^mask[sel[l]])>>(i%64))&1);
          Require(counts[i]==want_count,"fast kernel count");
        }
      bytes=false;
    }
    if constexpr(diagnostic) if(fused && plan.kind=="count" && plan.fuse==2 && plan.kern==0 && plan.ppm==1000 && !ivf) {
      // For the Hamming ranking ablation: rows sorted by mismatch count alone, what rank do the answers have.
      const uint16_t* cnt=data.cells.front().wk.cnt.data();
      r.hist.assign(t+1,0);
      for(int i=0;i<n;i++) r.hist[cnt[i]]++;
      for(auto &h:r.top) r.tc.push_back(cnt[data.pos[h.second]]);
    }
    if constexpr(diagnostic) if(shifted && qi<a.check) {
      // Round 49 diagnostic, for every 61st row. The reference sums are compensated (error-free products by fma and
      // two-sums), independent of the plain double sums of Bottom and ShiftSetup, with error bounds of a few units
      // of 2^-53 of the sum of absolute products. Checks: (i) the stored norm lies well inside Bound's norm interval;
      // (ii) the identity |x - q|^2 = a^2 + ||w||^2 + 2 (1 - gamma) v.mu - 2 u.t - 2 v.z, with the reconstruction
      // residual of z and t accounted for; (iii) ShiftPi is at most the exact pi; (iv) Bound at an upper enclosure of
      // the true cosine, and at the smallest table grid cosine above it, is at most the squared distance.
      struct Acc {
        double s=0,c=0,abs=0;
        void add(double x,double y) {
          const double p=x*y, e=std::fma(x,y,-p), t=s+p, z=t-s;
          c+=(s-(t-z))+(p-z)+e; s=t; abs+=std::abs(p);
        }
        double v() const { return s+c; }
        double err() const { return 2.3e-16*std::abs(s+c)+1e-30+4e-25*abs; }
      };
      const double u=1.12e-16;
      const int rb=data.brank;
      Acc W2,Z2;
      double dl2=0,dsc=0;
      for(int j=0;j<d;j++) {
        const double w=double(q[j])-x.mu[j];
        W2.add(w,w); Z2.add(shz[j],shz[j]);
        double ht=0;
        for(int r=0;r<shr;r++) ht+=data.bH[size_t(r)*d+j]*sht[r];
        const double y=double(q[j])-shg*x.mu[j], dl=y-(shz[j]+ht);
        dl2+=dl*dl;
        dsc+=std::pow(std::abs(double(q[j]))+std::abs(shg*x.mu[j])+std::abs(shz[j])+std::abs(ht),2);
      }
      const double w2=W2.v(), z2=Z2.v(), delta=std::sqrt(dl2)+8*u*std::sqrt(dsc);
      Require(std::abs(shb*shb-z2)<=(d+4)*u*z2+1e-30,"shift norm of z");  // shb is a plain sum of d squares
      const float fq=float(std::sqrt(w2)), bq=float(shb);
      for(int i=0;i<n;i+=61) {
        const float* row=data.raw.data()+size_t(x.perm[i])*d;
        Acc A2,VM,VZ,DD,U[8];
        for(int j=0;j<d;j++) {
          const double v=double(row[j])-x.mu[j], e=double(row[j])-double(q[j]);
          A2.add(v,v); VM.add(v,x.mu[j]); VZ.add(v,shz[j]); DD.add(e,e);
          for(int r=0;r<rb;r++) U[r].add(data.bH[size_t(r)*d+j],v);
        }
        const double a2=A2.v(), vm=VM.v(), vz=VZ.v(), dd=DD.v(), an=std::sqrt(a2);
        double ut=0,uterr=0;
        for(int r=0;r<shr;r++) { ut+=U[r].v()*sht[r]; uterr+=(U[r].err()+u*std::abs(U[r].v()))*std::abs(sht[r]); }
        // The subtraction v = x - mu adds at most u |v_j| per coordinate: u |v.mu| terms, bounded via the abs sums.
        const double g1=1-shg;
        const double pe=w2-z2+2*g1*vm-2*ut;
        const double pt=W2.err()+Z2.err()+2*std::abs(g1)*(VM.err()+u*VM.abs)+2*uterr+4*u*std::abs(pe);
        Require(std::abs(double(data.norm[i])-an)<=9e-7*an+1e-30,"shift stored norm");
        const double lhs=a2+w2+2*g1*vm-2*ut-2*vz;
        const double it=pt+A2.err()+u*A2.abs+2*(VZ.err()+u*VZ.abs)+DD.err()+u*DD.abs+2*an*delta+
                        8*u*(a2+w2+2*std::abs(g1*vm)+2*std::abs(ut)+2*std::abs(vz)+dd);
        Require(std::abs(lhs-dd)<=it,"shift identity");
        Require(double(ShiftPi(i))<=pe+pt,"shift pi");
        const float f=data.full[i];
        const float norms=std::fma(f,f,fq*fq);
        if(an>0 && z2>0) {
          const double cs=std::min(1.,vz/(an*std::sqrt(z2))+1e-11);
          float th=float(cs);
          if(double(th)<cs) th=std::nextafter(th,2.f);
          th=std::min(th,1.f);
          Require(double(Bound(data.norm[i],bq,ShiftPi(i),th,norms))<=dd*(1+1e-12)+1e-30,"shift bound");
          int g=0;
          while(g<800 && double(Cosine(g))<cs) g++;
          if(double(Cosine(g))>=cs)
            Require(double(Bound(data.norm[i],bq,ShiftPi(i),Cosine(g),norms))<=dd*(1+1e-12)+1e-30,"shift bound at the grid");
        }
      }
    }
    if constexpr(diagnostic) {
      if(screen) {
        // Dense bounds for the checks below, and every row skipped at the warm radius must lie above it.
        const uint16_t* cnt=data.cells.front().wk.cnt.data();
        const float bq=float(dbn),fq=float(dfq);
        if(sweeps) Thresholds(r.warm2,true,t,dbn,dfq,thrW);  // visit 3 used it for other radii
        for(int i=0;i<n;i++) {
          const float v=RowBound(i,bq,fq,useed);
          if(!direct && cnt[i]>=thrW[data.band[i]]) Require(v>r.warm2,"screen at the warm radius");
          bounds[i]=v;
        }
        for(int p:s2cut) bounds[p]=std::max(bounds[p],stage2(p));
      }
      if(a.check || scalar) {
        Require(int(r.top.size())==a.k,"short answer");
        for(int i=0;i<n;i++) {
          if(seen[i]==1) r.trace.push_back(i);
          else Require(bounds[i]>r.top.back().first || (plan.s2 && stage2(i)>r.top.back().first) ||
                       (a.q8 && Lower8(i,true)>r.top.back().first),"dropped survivor");
          r.equal+=bounds[i]==r.top.back().first;
        }
        r.excluded=n-r.checked;
      }
    }
    if constexpr(diagnostic) if(a.order_calib>0 && !scalar && !reverse) {
      // Round 42 calibration. The true first order_calib neighbours in the code's own order (Distance4 of the float
      // row and the double query, ties by ID), and for each whether its first bound (RowBound, the value every
      // fused path compares) and its second bound exceed its own squared distance. THEORY.md bounds the rate of
      // each event by alpha1 and alpha2 for every neighbour, whatever the search did.
      Require(plan.Count() && plan.fuse>=2 && !ivf && data.cells.size()==1,"calibration inputs");
      if(int(data.truth.size())<=qi) data.truth.resize(qi+1);
      auto &tr=data.truth[qi];
      if(tr.empty()) {
        vector<double> qq(d);
        for(int j=0;j<d;j++) qq[j]=q[j];
        vector<Hit> all(n);
        for(int i=0;i<n;i++) all[i]={Distance4(data.raw.data()+size_t(x.perm[i])*d,qq.data(),d),x.perm[i]};
        const int kc=std::min(a.order_calib,n);
        std::partial_sort(all.begin(),all.begin()+kc,all.end());
        tr.assign(all.begin(),all.begin()+kc);
      }
      const float bq=float(dbn),fq=float(dfq);
      for(auto &h:tr) {
        const int p=int(data.pos[h.second]);
        r.e1.push_back(RowBound(p,bq,fq,useed)>h.first?'1':'0');  // also sets pi[p] with a head, for stage2
        if(plan.s2) r.e2.push_back(stage2(p)>h.first?'1':'0');
      }
      if(int(tr.size())>=a.k) {
        // The power of the test alone, free of the warm radius, the pool and the visit order: the rows it keeps at
        // the true k-th radius (equality kept), and the true neighbours among them.
        const double R2=tr[a.k-1].first;
        long ns=0,rs=0;
        for(int i=0;i<n;i++) ns+=double(RowBound(i,bq,fq,useed))<=R2;
        for(int j=0;j<a.k;j++) rs+=double(RowBound(int(data.pos[tr[j].second]),bq,fq,useed))<=R2;
        r.nstar=ns; r.rstar=rs;
      }
    }
    return r;
  }
};

void Fixtures() {
  Require(Bin(0)==0 && Bin(2)==-1 && Bin(-.1)==-1 && Bin(1./256)==1,"bin endpoints");
  Require(Bound(1,1,0,1,0)==0 && Bound(0,2,1,-.5,0)==5,"zero norms");
  Require(Bound(1,1,0,Cosine(600),0)<=.8 && Bound(1,1,0,Cosine(0),0)>3,"strict comparison");
  Require(Hit{1,7}<Hit{1,12},"tie");
  vector<int> w{0,0,1,1,2};
  std::sort(w.begin(),w.end());
  Require(std::unique(w.begin(),w.end())-w.begin()==3,"duplicate IDs");
}

int Run(const Args& a,vector<float>& base,const vector<float>& queries,int n,int d,int nq) {
  Fixtures();
  Data data;
  auto start=Clock::now();
  data.Build(a,base,n,d);
  if(a.order=="basis") return 0;
  double build=Sec(start,Clock::now());
  omp_set_num_threads(1);
  std::ifstream in(a.order);
  FILE *out=a.out=="-"?stdout:std::fopen(a.out.c_str(),"w");
  Require(out && in.good(),"plan file");
  std::fprintf(out,"{\"build_s\":%.9g,\"n\":%d,\"d\":%d,\"seed\":%llu,\"rank\":%d,\"cells\":%zu,"
               "\"exact\":%d,\"fixed_signs\":%ld,\"pf_sig\":%d,\"pf_row\":%d,\"p6\":%d,\"q8\":%d,"
               "\"shift\":%d,\"brank\":%d,\"bvar\":%d,\"bshare\":%.6g,\"bsec\":%.6g,\"sigrho\":%.8g}\n",
               build,n,d,(unsigned long long)a.seed,a.pca,data.cells.size(),a.order_exact,data.fixed_signs,a.pf_sig,a.pf_row,a.p6,
               a.q8,a.shift,data.brank,data.bvar,data.bshare,data.bsec,data.sigrho);
  Plan p;
  int lines=0;
  string line;
  while(std::getline(in,line)) {
    std::istringstream row(line);
    Require(bool(row>>p.name>>p.kind>>p.m>>p.t>>p.ppm>>p.warm>>p.pages>>p.byte>>p.fixed),"plan row");
    p.visit=0; p.fuse=0; p.kern=0; p.s2=0; p.lam=0; p.pool=0; p.two=0;
    if(!(row>>std::ws).eof()) Require(bool(row>>p.visit) && p.visit>=0 && p.visit<=3,"plan visit");
    if(!(row>>std::ws).eof()) Require(bool(row>>p.fuse) && p.fuse>=0 && p.fuse<=9,"plan fuse");
    if(!(row>>std::ws).eof()) Require(bool(row>>p.kern) && p.kern>=0 && p.kern<=3 && p.fuse>0,"plan kern");
    // Round 47: s2 = 0 (no second test) is allowed so that a pool can follow it; the pool then needs --q8 1.
    if(!(row>>std::ws).eof()) Require(bool(row>>p.s2) && p.s2>=0 && p.s2<1000000 && p.fuse>=2,"plan s2");
    if(!(row>>std::ws).eof()) Require(bool(row>>p.lam) && p.lam>=0 && p.lam<=32 && (p.s2>0 || p.lam==0),"plan lam");
    if(!(row>>std::ws).eof()) Require(bool(row>>p.pool) && (p.pool==0 || p.pool>p.warm) && (p.s2>0 || a.q8),
                                      "plan pool");
    if(!(row>>std::ws).eof()) Require(bool(row>>p.two) && (p.two==1024 || p.two==2048) && p.s2>0,"plan two");
    Require((row>>std::ws).eof(),"plan row end");
    Require((p.visit==0 && p.fuse==0) || p.Count() || p.Rank(),"visit and fuse need count");
    Require(p.visit!=3 || (a.q8 && p.s2==0 && p.pool==0 && p.pages==0 && p.fuse>=2 && (!p.Rank() || a.direct)),"visit 3 needs the plain int8 visit");
    Require(p.fuse>=0 && p.fuse<=9,"fuse value");
    ++lines;
    Query search(data,a,p);
    vector<Result> diagnostics;
    for(int qi=0;qi<nq;qi++) {
      const float* q=queries.data()+size_t(qi)*d;
      auto got=search.Search<true>(q,qi,a.scalar);
      if(qi<a.check) {
        auto bounds=search.bounds;
        auto counts=search.counts;
        auto ref=search.Search<true>(q,qi,true);
        Require(counts==search.counts && bounds==search.bounds && ref.trace==got.trace &&
                ref.top==got.top && ref.warm2==got.warm2,"scalar comparison");
        auto reverse=search.Search<true>(q,qi,false,true);
        auto slow=search.Search<true>(q,qi,true,true);
        Require(reverse.trace==slow.trace && reverse.top==slow.top,"reverse comparison");
        if(reverse.top!=got.top) std::fprintf(stderr,"order effect %s query %d\n",p.name.c_str(),qi);
      }
      diagnostics.push_back(std::move(got));
    }
    for(int rep=0;rep<a.order_passes;rep++) {
      vector<Result> rows;
      rows.reserve(nq);
      for(int qi=0;qi<nq;qi++)
        rows.push_back(search.Search<false>(queries.data()+size_t(qi)*d,qi,a.scalar));
      for(int qi=0;qi<nq;qi++) {
        const auto &r=rows[qi], &v=diagnostics[qi];
        Require(r.top==v.top && r.checked==v.checked && r.warm2==v.warm2,"repeat");
        std::fprintf(out,"{\"plan\":\"%s\",\"rep\":%d,\"q\":%d,\"ms\":%.9g,\"checked\":%ld,"
                     "\"raw\":%ld,\"index\":%ld,\"second\":%ld,\"cut\":%ld,\"heads\":%ld,\"warm2\":%.15g,"
                     "\"q8\":%ld,\"q8cut\":%ld,\"ids\":[",
                     p.name.c_str(),rep,qi,r.ms,r.checked,r.pages,v.index,r.second,r.cut,r.heads,r.warm2,r.q8,r.q8cut);
        for(int i=0;i<a.k;i++) std::fprintf(out,"%s%u",i?",":"",r.top[i].second);
        std::fprintf(out,"]");
        if(rep==0) {
          std::fprintf(out,",\"equal\":%ld,\"excluded\":%ld,\"cand\":%ld,\"q8w\":%ld,\"phase\":[",v.equal,v.excluded,
                       v.cand,v.q8w);
          for(int i=0;i<8;i++) std::fprintf(out,"%s%.9g",i?",":"",v.phase[i]);
          std::fprintf(out,"],\"part\":[");
          for(int i=0;i<5;i++) std::fprintf(out,"%s%.6g",i?",":"",v.part[i]);
          std::fprintf(out,"]");
          if(v.sfree>=0) std::fprintf(out,",\"surv\":[%ld,%ld,%ld,%ld]",v.sfree,v.sband8,v.sband32,v.su15);
          if(v.shr>=0) std::fprintf(out,",\"shr\":%d,\"shg\":%.6g",v.shr,v.shg);
          if(!v.e1.empty()) std::fprintf(out,",\"e1\":\"%s\",\"e2\":\"%s\"",v.e1.c_str(),v.e2.c_str());
          if(v.nstar>=0) std::fprintf(out,",\"nstar\":%ld,\"rstar\":%ld",v.nstar,v.rstar);
          if(v.depth>=0) std::fprintf(out,",\"depth\":%d,\"lmax\":%.6g",v.depth,v.lmax);
          if(v.whole) std::fprintf(out,",\"whole\":%ld",v.whole);
          if(v.t) std::fprintf(out,",\"t\":%d,\"guess\":%.6g,\"expect\":%.6g",v.t,v.guess,v.expect);
          for(auto [key,vec]:{std::pair<const char*,const vector<int>*>{"hist",&v.hist},{"tc",&v.tc}}) if(!vec->empty()) {
            std::fprintf(out,",\"%s\":[",key);
            for(size_t i=0;i<vec->size();i++) std::fprintf(out,"%s%d",i?",":"",(*vec)[i]);
            std::fprintf(out,"]");
          }
        }
        std::fprintf(out,"}\n");
      }
    }
    std::fflush(out);
  }
  Require(lines>0,"empty plan");
  return std::fclose(out)!=0;
}
} // namespace order33

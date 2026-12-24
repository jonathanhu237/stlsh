// Round 31. Included inside the private namespace of stlsh.cc.
namespace order31 {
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
  int m, t, ppm, warm, pages, byte, fixed;
  bool Weighted() const { return kind=="weight" || kind=="conditionalW"; }
  bool Conditional() const { return kind=="conditional" || kind=="conditionalW"; }
  bool Split() const { return kind=="split"; }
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

struct Cell {
  int begin=0,end=0;
  Index signs;
  vector<double> center, projected;
  Work wk;
};
struct Data {
  Index ix;
  vector<Cell> cells;
  vector<float> norm, head, full;
  vector<uint64_t> suffix;
  Bytes packed;
  vector<double> low,width;
  vector<float> raw;
  int stride=0;
  double rank_time=0,share=0;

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

  void Build(const Args& a,vector<float>& base,int n,int d) {
    auto &x=ix;
    raw.swap(base);
    x.n=n; x.d=d; x.pr=a.pca; x.M=a.M;
    x.vpp=a.page/(4*d);
    Require(x.vpp>0 && a.pca<d && a.k>0 && !a.screen && !a.jl && !a.lists &&
            a.ladder.empty() && a.cs==vector<double>{1} && a.order_passes>=1,"settings");
    x.npages=(n+x.vpp-1)/x.vpp;
    x.perm.assign(n,UINT32_MAX);
    auto rank=ReadBin<uint32_t>(a.rank,n);
    for(int i=0;i<n;i++) {
      Require(rank[i]<unsigned(n) && x.perm[rank[i]]==UINT32_MAX,"permutation");
      x.perm[rank[i]]=i;
    }
    x.mu.resize(d);
    if(a.center!="0") {
      for(int i=0;i<n;i++)
        for(int j=0;j<d;j++) x.mu[j]+=raw[size_t(i)*d+j];
      for(auto &v:x.mu) v/=n;
    }
    if(a.order=="basis") { Basis(a); return; }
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
      c.wk.sl.resize(s.nw*kNbit);
      c.wk.cnt.resize(s.nw*64);
      if(!a.cells.empty()) {
        vector<double> y,z;
        QueryResidual(x,c.center,y,z);
        c.projected.resize(x.M);
        for(int i=0;i<x.M;i++) c.projected[i]=QueryDot(&x.G[size_t(i)*d],z.data(),d);
      }
    }
    // Compute each cell in independent groups of 1024 rows.
    vector<pair<int,int>> tiles;
    for(int i=0;i<int(cells.size());i++)
      for(int p=cells[i].begin;p<cells[i].end;p+=1024) tiles.emplace_back(i,p);
#pragma omp parallel for schedule(dynamic)
    for(int z=0;z<int(tiles.size());z++) {
      auto [idx,b]=tiles[z];
      auto &c=cells[idx];
      auto &s=c.signs;
      int rows=std::min(c.end-b,1024);
      vector<float> res(size_t(rows)*d), pro(size_t(rows)*x.M);
      vector<double> centered(d),y,w;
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
      }
      Project(x.G.data(),x.M,res.data(),rows,d,pro.data());
      for(int j=0;j<x.M;j++)
        for(int w=0;w<rows;w+=64) {
          uint64_t bits=0;
          for(int k=0;k<std::min(rows-w,64);k++)
            bits|=uint64_t(pro[j*rows+w+k]>=0) << k;
          s.planes[j*s.nw+(b-c.begin+w)/64]=bits;
        }
    }
    x.amax=*std::max_element(full.begin(),full.end());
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
  }
};

inline int Weight(double h) { return 1+(h>=1)+(h>=1.5)+(h>=2); }
inline int Bin(double s) { return s>=0 && s<2 ? int(s*256) : -1; }
inline float Cosine(int g) {
  // A larger cosine weakens the lower bound.
  return g==800?1.f:std::nextafter(float((g-300)/500.),1.f);
}
inline float Bound(float a,float b,float pi,float theta,float room) {
  // Enclose a by adjacent relative endpoints and clip the quadratic minimum.
  const float lo=a*.999999f,hi=a*1.000001f;
  const float v=std::min(hi,std::max(lo,b*theta));
  const float value=std::fma(-2*v,b*theta,std::fma(v,v,std::fma(b,b,pi)));
  return std::max(0.f,value-room);
}

struct Result {
  double ms=0, warm2=0, phase[8]={};
  long checked=0,pages=0,index=0,equal=0,excluded=0,second=0;
  vector<Hit> top;
  vector<int> trace;
};
struct Query {
  Data& data;
  const Args& a;
  const Plan& plan;
  Table tab, mix;
  vector<float> bounds,pi,theta;
  vector<uint16_t> counts;
  Bytes uniform,seen;
  vector<int> warm, candidates;
  vector<double> b,guard;
  uint64_t bits[4]={};
  int splitbin=-1;
  Query(Data& d,const Args& args,const Plan& p):data(d),a(args),plan(p) {
    auto &x=data.ix;
    Require((p.kind=="count" || p.kind=="weight" || p.Conditional() || p.Split()) &&
            p.t>0 && p.t<=p.m && p.m<=x.M && p.ppm>0 && p.ppm<1000000 && p.warm>=a.k &&
            (p.t==96 || p.t==192 || p.t==384) &&
            (!p.Split() || (p.t==96 && p.m==512 && x.M>=768 && a.cells.empty())) &&
            (p.kind!="weight" || p.t==192),"plan");
    if(!p.Conditional()) tab.Load(a,p.Split()?"first":p.Weighted()?"weight":"count"+std::to_string(p.t),
                                p.ppm,p.Weighted()?4*p.t:p.t);
    if(p.Split()) mix.Load(a,"mix",p.ppm,448);
    bounds.resize(d.stride); pi.resize(d.stride); theta.resize(d.stride);
    counts.resize(d.stride);
    uniform.resize(d.stride);
    seen.resize(x.n);
    warm.reserve(p.warm+1);
    candidates.reserve(x.n);
    b.resize(d.cells.size()); guard.resize(b.size());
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
    const int n=x.n,d=x.d,m=plan.m,t=plan.t;
    const bool ivf=!a.cells.empty();
    uint64_t useed=StreamSeed(a.seed,kStreamPageU,qi);
    uint64_t second=StreamSeed(a.seed,31,qi);
    std::fill(seen.begin(),seen.end(),0);
    vector<double> qc(d),y,z;
    for(int j=0;j<d;j++) qc[j]=double(q[j])-(ivf?0:x.mu[j]);
    QueryResidual(x,qc,y,z);
    vector<double> projection(m),h(m);
    for(int j=0;j<m;j++) projection[j]=QueryDot(&x.G[size_t(j)*d],z.data(),d);
    if(plan.Split()) {
      std::fill_n(bits,4,0ull);
      for(int j=0;j<256;j++)
        if(QueryDot(&x.G[size_t(j+512)*d],z.data(),d)>=0) bits[j/64]|=1ull<<(j%64);
    }
    split(0);
    for(int p=0,i=0;p<x.npages;p++) {
      int u=plan.fixed?15:int(PageV(useed,p)>>49);
      int end=std::min(n,i+x.vpp);
      for(;i<end;i++) uniform[i]=u;
    }
    vector<int> sel;
    vector<uint64_t> mask(m);
    for(auto &c:data.cells) {
      double q2=0;
      for(int j=0;j<d;j++) {
        qc[j]=double(q[j])-c.center[j];
        q2+=qc[j]*qc[j];
      }
      const float bn=QueryResidual(x,qc,y,z);
      double fq=std::sqrt(q2);
      if(plan.Split()) { b[0]=bn; guard[0]=fq; }
      for(int j=0;j<m;j++) {
        double v=projection[j]-(ivf?c.projected[j]:0);
        h[j]=bn>0?std::abs(v)/bn:0;
        mask[j]=v>=0?~0ull:0;
      }
      sel.resize(m);
      std::iota(sel.begin(),sel.end(),0);
      auto larger=[&](int i,int j) { return h[i]==h[j]?i<j:h[i]>h[j]; };
      if(scalar) std::sort(sel.begin(),sel.end(),larger);
      else if(t<m) std::nth_element(sel.begin(),sel.begin()+t,sel.end(),larger);
      int bin=Bin(t==m?0:h[sel[t]]);
      sel.resize(t);
      std::sort(sel.begin(),sel.end());
      if(plan.Split()) splitbin=bin;
      split(1);
      Count(c,sel,h,mask,scalar);
      split(2);
      Head(c,y,scalar);
      split(3);
      if(plan.Conditional()) {
        vector<double> sh;
        vector<int> v;
        for(int j:sel) { sh.push_back(h[j]); v.push_back(plan.Weighted()?Weight(h[j]):1); }
        tab.Conditional(sh,v,plan.ppm,scalar);
        bin=0;
      }
      float cosines[801];
      for(int i=0;i<=800;i++) cosines[i]=Cosine(i);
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
        float room=8e-6f*std::fma(f,f,query*query);
        float v=Bound(data.norm[i],bn,pi[i],theta[i],room);
        if(ivf) {
          float diff=f-query;
          v=std::max(v,std::fma(diff,diff,-room));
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
#pragma omp simd reduction(+:dist)
        for(int j=0;j<d;j++) {
          double v=double(row[j])-q[j];
          dist+=v*v;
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
    auto less=[&](int i,int j) { return bounds[i]==bounds[j]?i<j:bounds[i]<bounds[j]; };
    warm.clear();
    int want=std::min(plan.warm,n);
    for(int i=0;i<n;i++) {
      if(int(warm.size())==want) {
        if(bounds[i]>=bounds[warm.front()]) continue;
        std::pop_heap(warm.begin(),warm.end(),less);
        warm.pop_back();
      }
      warm.push_back(i);
      std::push_heap(warm.begin(),warm.end(),less);
    }
    std::sort_heap(warm.begin(),warm.end(),less);
    for(int p:warm) verify(p);
    Require(r.checked>=want,"distinct warm points");
    r.warm2=radius();
    split(5);
    candidates.clear();
    if(scalar || reverse) {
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
    if(reverse) std::reverse(candidates.begin(),candidates.end());
    split(6);
    for(int i=0;i<int(candidates.size());) {
      int ids[32],size=0;
      double rr=radius();
      for(;size<32 && i<int(candidates.size());i++) {
        int p=candidates[i];
        if(seen[p] || bounds[p]>rr) continue;
        if(plan.Split()) {
          int y=0;
          for(int j=0;j<4;j++) y+=__builtin_popcountll(data.suffix[4*p+j]^bits[j]);
          int u=PageV(second,p/x.vpp)>>49;
          int score=2*counts[p]+y;
          int g=scalar?mix.Reference(splitbin,score,u):mix.Lookup(splitbin,score,u);
          float f=data.full[p],fq=guard[0];
          float limit=Bound(data.norm[p],b[0],pi[p],Cosine(g),8e-6f*std::fma(f,f,fq*fq));
          bounds[p]=std::max(bounds[p],limit);
          r.second++;
          if(limit>rr) continue;
        }
        ids[size++]=p;
        if(!scalar) __builtin_prefetch(data.raw.data()+size_t(x.perm[p])*d,0,1);
      }
      for(int j=0;j<size;j++) verify(ids[j]);
    }
    std::sort_heap(r.top.begin(),r.top.end());
    split(7);
    r.ms=Sec(start,Clock::now())*1000;
    if constexpr(diagnostic) {
      if(a.check || scalar) {
        Require(int(r.top.size())==a.k,"short answer");
        for(int i=0;i<n;i++) {
          if(seen[i]) r.trace.push_back(i);
          else Require(bounds[i]>r.top.back().first,"dropped survivor");
          r.equal+=bounds[i]==r.top.back().first;
        }
        r.excluded=n-r.checked;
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
  std::fprintf(out,"{\"build_s\":%.9g,\"n\":%d,\"d\":%d,\"seed\":%llu,\"rank\":%d,\"cells\":%zu}\n",
               build,n,d,(unsigned long long)a.seed,a.pca,data.cells.size());
  Plan p;
  int lines=0;
  string line;
  while(std::getline(in,line)) {
    std::istringstream row(line);
    Require(bool(row>>p.name>>p.kind>>p.m>>p.t>>p.ppm>>p.warm>>p.pages>>p.byte>>p.fixed)
            && (row>>std::ws).eof(),"plan row");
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
                     "\"raw\":%ld,\"index\":%ld,\"second\":%ld,\"warm2\":%.15g,\"ids\":[",
                     p.name.c_str(),rep,qi,r.ms,r.checked,r.pages,v.index,r.second,r.warm2);
        for(int i=0;i<a.k;i++) std::fprintf(out,"%s%u",i?",":"",r.top[i].second);
        std::fprintf(out,"]");
        if(rep==0) {
          std::fprintf(out,",\"equal\":%ld,\"excluded\":%ld,\"phase\":[",v.equal,v.excluded);
          for(int i=0;i<8;i++) std::fprintf(out,"%s%.9g",i?",":"",v.phase[i]);
          std::fprintf(out,"]");
        }
        std::fprintf(out,"}\n");
      }
    }
    std::fflush(out);
  }
  Require(lines>0,"empty plan");
  return std::fclose(out)!=0;
}
} // namespace order31

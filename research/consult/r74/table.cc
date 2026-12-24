// Offline tables. Run inside the C++ image, which ships MPFR with GCC, or link the MPFR shared library directly.
// Round 50 (ablation) adds three laws with the same layout as count192, for the arms of the decisive ablation:
//   ord192    the first 192 directions of the bank, the ordinary sign law Bin(192, arccos(theta) / pi), randomized
//   hoeff192  the selected 192 directions, reject when C / t > p + sqrt(log(1 / alpha) / (2 t)), not randomized
//   kl192     the selected 192 directions, reject when C / t > p and t D(C / t || p) > log(1 / alpha), not randomized
// with p the stored upper enclosure of the selected-sign law at the cutoff bin and grid cosine. Both bounds hold for
// every mismatch probability at most p (stochastic order), so the enclosure keeps them valid.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <string>
#include <vector>
#include <omp.h>
#if __has_include(<mpfr.h>)
#include <mpfr.h>
#else
// The GCC runtime image can have the MPFR shared library without its headers.
// Only pointers to opaque MPFR numbers cross this interface.
extern "C" {
void mpfr_init2(void*, long);
void mpfr_clear(void*);
int mpfr_set_si(void*,long,int);
int mpfr_const_pi(void*,int);
int mpfr_sqrt(void*,const void*,int);
int mpfr_acos(void*,const void*,int);
int mpfr_erfc(void*,const void*,int);
int mpfr_exp(void*,const void*,int);
int mpfr_mul(void*,const void*,const void*,int);
int mpfr_div(void*,const void*,const void*,int);
double mpfr_get_d(const void*,int);
}
#define MPFR_RNDD 3
#define MPFR_RNDU 2
#endif
using namespace std;
using Time = chrono::steady_clock;
constexpr int B = 512, G = 801, U = 16, mesh = 2048;
constexpr double allowance = 1e-9;
constexpr int cuts[] = {0, 256, 384, 512};
constexpr auto dn = MPFR_RNDD, up = MPFR_RNDU;
struct Real {
#if __has_include(<mpfr.h>)
  mpfr_t x;
#else
  alignas(16) unsigned char x[128];
#endif
  Real(long a=0) { mpfr_init2(x,80); set(a); }
  Real(const Real&)=delete;
  void set(long a) { mpfr_set_si(x,a,dn); }
  ~Real() { mpfr_clear(x); }
};
void require(bool ok) { if(!ok) abort(); }
double upper(double a) { return nextafter(a, INFINITY); }
double lower(double a) { return nextafter(a, -INFINITY); }
double dyadic(double p) {
  return min(1.,ceil(max(0.,p)*0x1p40)*0x1p-40);
}
struct Params {
  double p, suffix, w[5];
};
vector<Params> law(B*G);
double normal[mesh*2+1], denom[B+1];

void constants() {
  Real a,b,c,pi,two(2);
  mpfr_const_pi(pi.x,up);
  mpfr_mul(a.x,two.x,pi.x,up);
  mpfr_sqrt(a.x,a.x,up);
  Real scale(2L*mesh*mesh);
  for(long i=0;i<=mesh*2;i++) {
    b.set(-i*i);
    mpfr_div(b.x,b.x,scale.x,dn);
    mpfr_exp(b.x,b.x,dn);
    mpfr_div(c.x,b.x,a.x,dn);
    normal[i]=mpfr_get_d(c.x,dn);
  }
  mpfr_sqrt(a.x,two.x,dn);
  Real width(256);
  for(int i=0;i<=B;i++) {
    b.set(i);
    mpfr_div(b.x,b.x,width.x,up);
    mpfr_div(b.x,b.x,a.x,up);
    mpfr_erfc(b.x,b.x,dn);
    denom[i]=mpfr_get_d(b.x,dn)*.5;
  }
}

void integrate(int g) {
  int n=g-300;
  if(g==800) {
    for(int i=0;i<B;i++) law[i*G+g].w[0]=1;
    return;
  }
  Real a(n),b(500),p,pi,h,scale(mesh);
  mpfr_div(p.x,a.x,b.x,dn);
  mpfr_acos(p.x,p.x,up);
  mpfr_const_pi(pi.x,dn);
  mpfr_div(p.x,p.x,pi.x,up);
  const double suffix=mpfr_get_d(p.x,up);
  b.set(2L*(500*500-n*n));
  mpfr_sqrt(b.x,b.x,n<0?up:dn);
  mpfr_div(a.x,a.x,b.x,up);
  mpfr_div(a.x,a.x,scale.x,up);
  double num[B+1], sum=0, prev=normal[0]*.5;
  num[0]=suffix*.5;
  // The product rule in (14) bounds the error for every prefix up to 2.
  constexpr double guard=1.3e-10;
  for(int i=1;i<=2*mesh;i++) {
    h.set(i);
    mpfr_mul(p.x,a.x,h.x,up);
    mpfr_erfc(p.x,p.x,dn);
    double f=max(0.,lower(mpfr_get_d(p.x,dn)*.5*normal[i]));
    sum=lower(sum+((i&1)?4:1)*f);
    if(!(i&1)) {
      sum=lower(sum+prev);
      prev=f;
      if(i%(mesh/256)==0) {
        double integral=lower(sum/(3*mesh));
        num[i/(mesh/256)]=upper(upper(num[0]-integral)+guard);
      }
    }
  }
  for(int i=0;i<B;i++) {
    auto &r=law[i*G+g];
    int e=i+(g<300);
    r.p=dyadic(upper(num[e]/denom[e]));
    r.suffix=dyadic(suffix);
    double last=1;
    for(int j=0;j<4;j++) {
      double s=min(last,dyadic(upper(num[max(i,cuts[j])]/denom[i+1])));
      r.w[j]=last-s;
      last=s;
    }
    r.w[4]=last;
  }
}
template<class T> using Poly=vector<T>;
template<class T> Poly<T> product(const Poly<T>& a,const Poly<T>& b) {
  Poly<T> c(a.size()+b.size()-1);
  for(size_t i=0;i<a.size();i++) {
    if(a[i]==0) continue;
    for(size_t j=0;j<b.size();j++) c[i+j]+=a[i]*b[j];
  }
  return c;
}
Poly<double> power(Poly<double> a,int n) {
  Poly<double> b{1};
  while(n) {
    if(n&1) b=product(b,a);
    n/=2;
    if(n) a=product(a,a);
  }
  return b;
}
// Independent binomial coefficients by ratios, starting at the mode.
using Wide=long double;
Poly<Wide> binomial(Wide p,int n,int step=1) {
  int m=min(n,int((n+1)*p));
  Poly<Wide> q(step*n+1);
  q[step*m]=1;
  for(int i=m;i>0;i--) q[step*(i-1)]=q[step*i]*i*(1-p)/((n-i+1)*p);
  for(int i=m;i<n;i++) q[step*(i+1)]=q[step*i]*(n-i)*p/((i+1)*(1-p));
  Wide z=0;
  for(Wide x:q) z+=x;
  for(auto &x:q) x/=z;
  return q;
}
Poly<Wide> weighted(const double* p) {
  // Independently form 3 terms by enumeration, then use 6 squarings.
  Poly<Wide> b(13);
  for(int i=0;i<5;i++) for(int j=0;j<5;j++) for(int k=0;k<5;k++)
    b[i+j+k]+=Wide(p[i])*p[j]*p[k];
  for(int i=0;i<6;i++) b=product(b,b);
  return b;
}
struct Budget {
  int ppm;
  double scale;
  double alpha() const { return ppm*scale/1e6; }
};
// The first count that a concentration rule rejects at mismatch probability p (n + 1: none). Conservative rounding:
// log(1 / alpha) and the Hoeffding margin are rounded up, the KL exponent is reduced by a relative 1e-12.
int Concentration(bool kl,double p,int t,double a) {
  const double L=upper(log(upper(1/a)));
  if(!kl) {
    const double m=upper(sqrt(upper(L/(2*t))));
    const double x=upper(upper(p+m)*t);
    return int(min(double(t+1),floor(x)+1));
  }
  for(int c=0;c<=t;c++) {
    const Wide q=Wide(c)/t, P=p;
    if(q<=P) continue;
    Wide D=q*logl(q/P);
    if(q<1) D+=(1-q)*logl((1-q)/(1-P));
    if(Wide(t)*D*(1-1e-12L)-1e-12L>Wide(L)) return c;
  }
  return t+1;
}
void table(const string &dir,string name,int t,vector<Budget> levels) {
  const bool w=name=="weight", mix=name=="mix";
  const bool ord=name.rfind("ord",0)==0, hoeff=name.rfind("hoeff",0)==0, kl=name.rfind("kl",0)==0;
  const int n=mix?448:(w?768:t), A=levels.size();
  auto start=Time::now();
  vector<vector<uint16_t>> inv(A,vector<uint16_t>(B*(n+1)*U,800));
  vector<vector<uint16_t>> direct(A,vector<uint16_t>(B*G*U,n+1));
  double diff=0, slack=1;
  long long audits=0, boundary=0;
#pragma omp parallel for schedule(dynamic) reduction(max:diff) reduction(min:slack) reduction(+:audits,boundary)
  for(int b=0;b<B;b++) {
    vector<int> edge(A*U,n+1);
    for(int g=0;g<G;g++) {
      auto &r=law[b*G+g];
      Poly<double> q;
      Poly<Wide> z;
      if(w) {
        q=power(Poly<double>(r.w,r.w+5),192);
        z=weighted(r.w);
      } else if(mix) {
        q=product(power({1-r.p,0,r.p},96),power({1-r.suffix,r.suffix},256));
        z=product(binomial(r.p,96,2),binomial(r.suffix,256));
      } else if(ord) {
        q=power({1-r.suffix,r.suffix},t);
        z=binomial(r.suffix,t);
      } else {
        q=power({1-r.p,r.p},t);
        z=binomial(r.p,t);
      }
      q.push_back(0); z.push_back(0);
      for(int i=n;i>=0;i--) {
        q[i]+=q[i+1]; z[i]+=z[i+1];
        diff=max(diff,double(abs(q[i]-z[i])));
      }
      require(abs(q[0]-1)<1e-11 && abs(z[0]-1)<1e-14);
      for(int l=0;l<A;l++) {
        double a=levels[l].alpha();
        if(hoeff || kl) {
          // Deterministic: every uniform gets the same first rejected count. Audit it against the exact tail of the
          // enclosed law, which the bound must dominate: the tail at the first rejected count is below alpha.
          const int first=Concentration(kl,r.p,t,a);
          if(first<=n) require(z[first]<a);
          for(int u=1;u<=U;u++) {
            int &last=edge[l*U+u-1];
            while(last>first) inv[l][(b*(n+1)+ --last)*U+u-1]=g;
            direct[l][(b*G+g)*U+u-1]=last;
            audits++;
          }
          continue;
        }
        int c=n;
        while(c>=0 && q[c]+allowance<a) --c;
        for(int u=1;u<=U;u++) {
          auto tail=[&](int k) { return q[k+1]*(1-u/16.)+q[k]*(u/16.); };
          auto audit=[&](int k) { return z[k+1]*(1-u/16.L)+z[k]*(u/16.L); };
          int first=c+(tail(c)+allowance>=a);
          // Check both sides of every direct threshold, including empty tails.
          if(first<=n) {
            require(audit(first)<a && tail(first)+allowance<a);
            slack=min(slack,double(a-audit(first)));
          }
          if(first) {
            require(tail(first-1)+allowance>=a && audit(first-1)+allowance+1e-12L>=a);
            if(audit(first-1)<a) boundary++;
          }
          audits++;
          // A previous crossing stays valid by stochastic ordering in cosine.
          int &last=edge[l*U+u-1];
          while(last>first) inv[l][(b*(n+1)+ --last)*U+u-1]=g;
          direct[l][(b*G+g)*U+u-1]=last;
        }
      }
    }
    for(int l=0;l<A;l++) for(int c=0;c<=n;c++) for(int u=0;u<U;u++) {
      int g=inv[l][(b*(n+1)+c)*U+u];
      auto passed=[&](int j) { return direct[l][(b*G+j)*U+u]<=c; };
      require((g==800 || passed(g)) && (g==0 || !passed(g-1)));
    }
  }
  require(diff<1e-11);
  for(int l=0;l<A;l++) {
    auto prefix=dir+"/"+name+"-"+to_string(levels[l].ppm);
    auto dump=[&](string ext,const vector<uint16_t>& v) {
      ofstream f(prefix+ext,ios::binary);
      f.write((const char*)v.data(),2*v.size());
      f.close(); require(bool(f));
    };
    dump(".bin",inv[l]); dump(".ref",direct[l]);
  }
  printf("{\"law\":\"%s\",\"seconds\":%.6f,\"budgets\":%d,\"bytes_each\":%zu,\"checked\":%lld,"
         "\"conservative_boundaries\":%lld,\"max_tail_gap\":%.10g,\"min_slack\":%.10g}\n",
         name.c_str(),chrono::duration<double>(Time::now()-start).count(),A,inv[0].size()*2,
         audits,boundary,diff,slack);
  fflush(stdout);
}
int main(int argc,char **argv) {
  require(argc>=2 && numeric_limits<Wide>::digits>=64);
  auto start=Time::now();
  constants();
#pragma omp parallel for schedule(dynamic)
  for(int g=0;g<G;g++) integrate(g);
  string dir=argv[1];
  ofstream f(dir+"/enclosures.f64",ios::binary);
  f.write((char*)law.data(),sizeof(Params)*law.size());
  f.close(); require(bool(f));
  printf("{\"law\":\"integrals\",\"seconds\":%.6f,\"guard\":1.3e-10,\"tail_guard\":1e-9}\n",
         chrono::duration<double>(Time::now()-start).count());
  fflush(stdout);
// Round 74: the count law for other numbers of directions, table <folder> [t or law ...]. count192 must match round 36 byte for byte.
  vector<Budget> levels={{50000,1},{20000,1},{10000,1},{5000,1},{3000,1},{1000,1}};
  // An argument is a number of directions (the count law) or a law of round 50 with its number: ord384, hoeff384, kl384.
  vector<string> names(argv+2,argv+argc);
  if(names.empty()) names={"128","256","512"};
  for(string name:names) {
    size_t at=name.find_first_of("0123456789");
    require(at!=string::npos);
    table(dir,at?name:"count"+name,stoi(name.substr(at)),levels);
  }
}

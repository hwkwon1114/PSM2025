#ifndef SHELL_NATIVE_CORE_HPP
#define SHELL_NATIVE_CORE_HPP

// Native L-BFGS warmup and shifted sparse-Newton solver engine.
// L-BFGS recurrence and line search follow external/hlbfgs (Yang Liu, 2009-2010);
// upstream kernels and their attribution are retained.
// Sequential use only: upstream MCSRCH uses static scratch variables.
#include "Factorization.hpp"
#include "HLBFGS.h"
#include "LineSearch.h"
#define SHELL_NATIVE_LOCAL_DIHEDRAL 1
#include <nlohmann/json.hpp>
#include <chrono>
#include <functional>
#include <numeric>
#include <stdexcept>

namespace ShellNativeHybrid
{
using Vec=Eigen::VectorXd;
using Sparse=Eigen::SparseMatrix<double>;
using Json=nlohmann::json;

struct Value { double energy; Vec gradient; };
struct Problem
{
    virtual ~Problem()=default;
    virtual int size() const=0;
    virtual std::string identity() const=0;
    // A successful evaluation leaves any mutable working geometry at x.
    virtual Value evaluate(const Vec& x)=0;
    virtual double evaluateEnergy(const Vec& x) { return evaluate(x).energy; }
    virtual Sparse hessian(const Vec& x)=0;
    virtual std::shared_ptr<NativeNewtonSymbolicCache> symbolicCache() const { return nullptr; }
    virtual void setSymbolicCache(std::shared_ptr<NativeNewtonSymbolicCache>) {}
    virtual Vec scales() const { return Vec::Ones(size()); }
    virtual double energyReference() const { return 1; }
    virtual std::vector<int> freeDofs(const Vec&,const Vec&) const
    { std::vector<int> ids(size()); std::iota(ids.begin(),ids.end(),0); return ids; }
    // Restore physical state/cache without an extra counted energy evaluation.
    virtual void restore(const Vec&) {}
};

struct Config
{
    std::string method="native_lbfgs", implementationId="native-hybrid-v1";
    std::string newtonBackend="cholmod",dependencyIdentity,hessianAssembly="triplets";
    bool reuseNewtonSymbolic=false, guardedHessianReuse=false;
    bool refineLinearSolve=false; // Opt-in residual correction and shift recovery.
    int hessianThreads=1;
    int memory=10, maxAttempts=10000, maxEvaluations=100000, maxHessians=10000;
    int maxLineEvaluations=30, maxShiftAttempts=16;
    double seconds=270, tolerance=5e-14, physicalGate=1e-13;
    double c1=1e-4, pivotFloor=1e-12, linearTolerance=1e-8;
    Json json() const
    { Json j={{"method",method},{"implementationId",implementationId},{"newtonBackend",newtonBackend},{"dependencyIdentity",dependencyIdentity},{"hessianAssembly",hessianAssembly},{"memory",memory},{"maxAttempts",maxAttempts},
        {"maxEvaluations",maxEvaluations},{"maxHessians",maxHessians},
        {"maxLineEvaluations",maxLineEvaluations},{"maxShiftAttempts",maxShiftAttempts},
        {"seconds",seconds},{"tolerance",tolerance},{"physicalGate",physicalGate},{"c1",c1},
        {"pivotFloor",pivotFloor},{"linearTolerance",linearTolerance}};
      if(refineLinearSolve)j["refineLinearSolve"]=true;
      if(reuseNewtonSymbolic)j["reuseNewtonSymbolic"]=true;
      if(guardedHessianReuse)j["guardedHessianReuse"]=true;
      if(hessianThreads!=1)j["hessianThreads"]=hessianThreads;
      return j; }
    void validate() const
    {
        if(implementationId.empty())throw std::invalid_argument("missing implementation identity");
        if(hessianThreads<1 || (hessianThreads!=1 && hessianAssembly!="local_dihedral_csc"))
            throw std::invalid_argument("parallel assembly requires local-dihedral Hessian and positive threads");
#ifndef _OPENMP
        if(hessianThreads!=1)throw std::invalid_argument("parallel Hessian requires OpenMP");
#endif
        if((reuseNewtonSymbolic || guardedHessianReuse) && method!="sparse_newton")throw std::invalid_argument("reuse requires Newton");
        if(hessianAssembly!="triplets" && hessianAssembly!="local_dihedral_csc")
            throw std::invalid_argument("unknown Hessian assembly");
#ifndef SHELL_NATIVE_LOCAL_DIHEDRAL
        if(hessianAssembly=="local_dihedral_csc")throw std::invalid_argument("local-dihedral Hessian not enabled");
#endif
        if(newtonBackend!="cholmod")throw std::invalid_argument("only CHOLMOD Newton backend is supported");
#ifndef NONCONVEX_WITH_CHOLMOD
        throw std::invalid_argument("CHOLMOD support not enabled");
#endif
        if(dependencyIdentity.empty())throw std::invalid_argument("missing runtime dependency identity");
        if(method!="native_lbfgs" && method!="sparse_newton")
            throw std::invalid_argument("unknown solver method");
        if(memory<1 || maxAttempts<1 || maxEvaluations<1 || maxHessians<1 || maxLineEvaluations<1 ||
           maxShiftAttempts<1) throw std::invalid_argument("invalid integer budget");
        for(double v:{seconds,tolerance,physicalGate,c1,pivotFloor,linearTolerance})
            if(!std::isfinite(v) || v<=0) throw std::invalid_argument("invalid positive control");
        if(tolerance>physicalGate || c1>=0.5)
            throw std::invalid_argument("inconsistent solver controls");
        if(method=="native_lbfgs" && (memory!=10 || c1!=1e-4))
            throw std::invalid_argument("native L-BFGS profile parameters are fixed");
    }
};

inline Json pack(const Vec& v)
{ std::vector<double> a(v.size()); for(int i=0;i<v.size();++i)a[i]=v[i]; return a; }

inline std::string checksum(const std::string& bytes)
{
    uint64_t h=14695981039346656037ull;
    for(unsigned char c:bytes){h^=c;h*=1099511628211ull;}
    return std::to_string(h);
}

struct State
{
    std::string status="ready", error, problemId, recipeId, scaleId;
    bool initialized=false, bestValid=false, cacheValid=false, boundary=true;
    int attempts=0, iterations=0, evaluations=0, hessians=0, hvps=0, ring=0;
    int lbfgsStartIteration=0;
    int hessianReuseAge=0;
    double elapsed=0, energy=0, previousEnergy=0, bestEnergy=0, lastAlpha=1, lastShift=0;
    Vec x,g,previousX,previousG,bestX;
    std::vector<double> s,y,rho,diagonal;
    std::vector<int> free;
    Sparse A;
    Json trace=Json::array();
};

inline void validateState(const State& s,int n,const Config& c)
{
    if(s.problemId.empty() || s.recipeId!=c.json().dump() || s.scaleId.empty())
        throw std::invalid_argument("state identity/recipe mismatch");
    if((c.guardedHessianReuse && s.hessianReuseAge!=(s.cacheValid?1:0)) ||
       (!c.guardedHessianReuse && s.hessianReuseAge!=0))
        throw std::invalid_argument("invalid Hessian reuse age/cache state");
    if(!s.boundary)throw std::invalid_argument("state is inside an active step");
    for(const Vec* v:{&s.x,&s.g,&s.previousX,&s.previousG,&s.bestX})
        if(v->size()!=n || !v->allFinite()) throw std::invalid_argument("state vector dimension or finiteness error");
    if(s.attempts<0 || s.iterations<0 || s.iterations>s.attempts || s.lbfgsStartIteration<0 ||
       s.lbfgsStartIteration>s.iterations || s.evaluations<0 || s.hessians<0 ||
       s.hvps<0 || s.ring<0 || s.ring>=c.memory || !s.trace.is_array())
        throw std::invalid_argument("invalid state counters");
    for(double v:{s.elapsed,s.energy,s.previousEnergy,s.bestEnergy,s.lastAlpha,s.lastShift})
        if(!std::isfinite(v))throw std::invalid_argument("nonfinite state scalar");
    if(s.elapsed<0 || s.lastAlpha<=0 || s.lastShift<0)throw std::invalid_argument("invalid state control");
    const bool lb=c.method=="native_lbfgs";
    if(s.s.size()!=size_t(lb?n*c.memory:0) || s.y.size()!=s.s.size() ||
       s.rho.size()!=size_t(lb?c.memory:0) || s.diagonal.size()!=size_t(lb?n:0))
        throw std::invalid_argument("invalid L-BFGS memory dimensions");
    for(const auto* v:{&s.s,&s.y,&s.rho,&s.diagonal})
        for(double val:*v)if(!std::isfinite(val))throw std::invalid_argument("nonfinite L-BFGS memory value");
    for(double d:s.diagonal)if(d<=0)throw std::invalid_argument("nonpositive L-BFGS diagonal");
    std::vector<char> seen(n,0);
    for(int i:s.free){if(i<0 || i>=n || seen[i])throw std::invalid_argument("invalid free-DOF map");seen[i]=1;}
    if(s.cacheValid && (s.A.rows()!=int(s.free.size()) || s.A.cols()!=s.A.rows() || s.free.empty()))
        throw std::invalid_argument("invalid Hessian cache");
}

struct ResourceFloor
{
    double elapsed=0;
    int evaluations=0, hessians=0, attempts=0, hvps=0;
    bool cellCompleted=false;
};
inline ResourceFloor resources(const State& s)
{return {s.elapsed,s.evaluations,s.hessians,s.attempts,s.hvps,s.status!="ready"};}

class Engine
{
    struct Stop { std::string reason; };
    Problem& problem;
    Config config;
    State s;
    Vec S;
    double E0,lastClock;
    std::function<double()> clock;
    std::shared_ptr<NativeNewtonSymbolicCache> symbolicCache;
    // Process-local reduced-Hessian CSC map. Reused only when the full Hessian
    // CSC pattern and restricted-DOF list are identical.
    struct ReducedHessianPatternCache
    {
        struct EntryMap { int h; int r; int c; int t; };
        int rows=0, cols=0;
        std::vector<int> hOuter, hInner, freeDofs, diagOffsets;
        Sparse templateA, diff;
        std::vector<EntryMap> entries;
        std::vector<double> raw;
        bool valid=false;
    } modelPatternCache;
    void sync()
    {
        const double now=clock();
        if(!std::isfinite(now) || now<lastClock)throw std::runtime_error("nonmonotonic clock");
        s.elapsed+=now-lastClock;lastClock=now;
    }
    void timeCheck(){sync();if(s.elapsed>=config.seconds)throw Stop{"time_cap"};}
    Value evaluate(const Vec& x,Json& row)
    {
        timeCheck(); if(s.evaluations>=config.maxEvaluations)throw Stop{"evaluation_cap"};
        ++s.evaluations;
        if(!x.allFinite())throw Stop{"nonfinite_trial"};
        const double start=clock();Value v=problem.evaluate(x);
        row["energy_gradient_seconds"]=row.value("energy_gradient_seconds",0.)+(clock()-start);
        timeCheck();
        if(!std::isfinite(v.energy) || v.gradient.size()!=problem.size() || !v.gradient.allFinite() ||
           !std::isfinite(v.gradient.norm()))throw Stop{"invalid_evaluator"};
        return v;
    }
    double evaluateEnergy(const Vec& x,Json& row)
    {
        timeCheck(); if(s.evaluations>=config.maxEvaluations)throw Stop{"evaluation_cap"};
        ++s.evaluations;
        if(!x.allFinite())throw Stop{"nonfinite_trial"};
        const double start=clock();const double e=problem.evaluateEnergy(x);
        row["energy_only_seconds"]=row.value("energy_only_seconds",0.)+(clock()-start);
        timeCheck();
        if(!std::isfinite(e))throw Stop{"invalid_evaluator"};
        return e;
    }
    void best()
    {
        if(s.g.norm()<=config.physicalGate && (!s.bestValid || s.energy<s.bestEnergy))
        {s.bestValid=true;s.bestEnergy=s.energy;s.bestX=s.x;}
    }
    void verifyStop(Json& row)
    {
        if(s.g.norm()>config.tolerance)return;
        const Value v=evaluate(s.x,row);
        s.energy=v.energy;s.g=v.gradient;
        s.status=s.g.norm()<=config.tolerance?"gradient_target":"verification_failed";
        if(s.status=="verification_failed")s.bestValid=false;else best();
    }
    void invalidateModel(){s.cacheValid=false;s.A.resize(0,0);s.free.clear();s.hessianReuseAge=0;}
    void model(Json& row)
    {
        if(config.guardedHessianReuse && s.cacheValid){
            const double begin=clock();const auto currentFree=problem.freeDofs(s.x,S);timeCheck();
            row["reuse_guard_seconds"]=clock()-begin;
            if(s.hessianReuseAge!=1 || currentFree!=s.free){
                row["hessian_refresh_reason"]="age_or_restricted_dofs_changed";invalidateModel();
            }
        }
        row["model_cache_hit"]=s.cacheValid;
        if(s.cacheValid)return;
        timeCheck(); if(s.hessians>=config.maxHessians)throw Stop{"hessian_cap"};
        ++s.hessians;const double assemblyStartClock=clock();const Sparse H=problem.hessian(s.x);
        row["hessian_assembly_seconds"]=clock()-assemblyStartClock;
        if(config.hessianThreads!=1)row["hessian_threads"]=config.hessianThreads;
        timeCheck();
        const int n=problem.size();
        if(H.rows()!=n || H.cols()!=n)throw Stop{"invalid_hessian"};
        const double gaugeStart=clock();s.free=problem.freeDofs(s.x,S);
        row["gauge_seconds"]=clock()-gaugeStart;
        const double assemblyStart=clock();
        if(s.free.empty())throw Stop{"no_free_dofs"};
        const bool canUsePatternCache = modelPatternCache.valid && H.isCompressed() &&
            H.rows()==modelPatternCache.rows && H.cols()==modelPatternCache.cols &&
            H.nonZeros()==int(modelPatternCache.hInner.size()) &&
            s.free==modelPatternCache.freeDofs &&
            std::equal(modelPatternCache.hOuter.begin(),modelPatternCache.hOuter.end(),H.outerIndexPtr()) &&
            std::equal(modelPatternCache.hInner.begin(),modelPatternCache.hInner.end(),H.innerIndexPtr());
        if(canUsePatternCache)
        {
            auto& pc=modelPatternCache;
            const double* const Hval=H.valuePtr();
            const int hNnz=H.nonZeros();
            for(int k=0;k<hNnz;++k)if(!std::isfinite(Hval[k]))throw Stop{"invalid_hessian"};
            const size_t m=pc.entries.size();
            for(size_t k=0;k<m;++k)
            {
                const auto& e=pc.entries[k];
                const double a=Hval[e.h]*S[e.r]*S[e.c]/E0;
                if(!std::isfinite(a))throw Stop{"invalid_hessian"};
                pc.raw[k]=a;
            }
            s.A=pc.templateA;std::copy(pc.raw.begin(),pc.raw.end(),s.A.valuePtr());
            row["reduced_assembly_seconds"]=clock()-assemblyStart;
            const double symmetryStart=clock();
            double* const d=pc.diff.valuePtr();
            for(size_t k=0;k<m;++k)d[k]=pc.raw[k]-pc.raw[size_t(pc.entries[k].t)];
            if(pc.diff.norm()>1e-10*s.A.norm())throw Stop{"asymmetric_hessian"};
            double* const a=s.A.valuePtr();
            for(size_t k=0;k<m;++k)a[k]=0.5*(pc.raw[k]+pc.raw[size_t(pc.entries[k].t)]);
            s.cacheValid=true;
            row["symmetry_seconds"]=clock()-symmetryStart;row["model_nnz"]=s.A.nonZeros();
            return;
        }
        std::vector<int> map(n,-1);
        for(size_t j=0;j<s.free.size();++j)
        {const int i=s.free[j];if(i<0 || i>=n || map[i]>=0)throw Stop{"invalid_gauge"};map[i]=j;}
        std::vector<Eigen::Triplet<double>> t;t.reserve(H.nonZeros());
        for(int j=0;j<H.outerSize();++j)for(Sparse::InnerIterator it(H,j);it;++it)
        {
            if(!std::isfinite(it.value()))throw Stop{"invalid_hessian"};
            if(map[it.row()]>=0 && map[it.col()]>=0)
            {
                const double a=it.value()*S[it.row()]*S[it.col()]/E0;
                if(!std::isfinite(a))throw Stop{"invalid_hessian"};
                t.emplace_back(map[it.row()],map[it.col()],a);
            }
        }
        s.A.resize(s.free.size(),s.free.size());s.A.setFromTriplets(t.begin(),t.end());
        row["reduced_assembly_seconds"]=clock()-assemblyStart;
        const double symmetryStart=clock();
        const Sparse trans=s.A.transpose(); const Sparse diff=s.A-trans;
        if(diff.norm()>1e-10*s.A.norm())throw Stop{"asymmetric_hessian"};
        s.A=0.5*(s.A+trans);s.cacheValid=true;
        row["symmetry_seconds"]=clock()-symmetryStart;row["model_nnz"]=s.A.nonZeros();
        modelPatternCache.valid=false;
        if(H.isCompressed() && int(t.size())==s.A.nonZeros())
        {
            const int* const hOuter=H.outerIndexPtr();
            const int* const hInner=H.innerIndexPtr();
            const int* const aOuter=s.A.outerIndexPtr();
            const int* const aInner=s.A.innerIndexPtr();
            std::vector<ReducedHessianPatternCache::EntryMap> mapped(s.A.nonZeros());
            std::vector<int> diagOffsets(size_t(s.A.cols()),-1);
            bool allFound=true;
            for(int col=0;col<s.A.cols() && allFound;++col)
            {
                const int origCol=s.free[size_t(col)];
                for(int k=aOuter[col];k<aOuter[col+1];++k)
                {
                    const int rowIdx=aInner[k];
                    if(rowIdx==col)diagOffsets[size_t(col)]=k;
                    const int origRow=s.free[size_t(rowIdx)];
                    const auto b1=hInner+hOuter[origCol],e1=hInner+hOuter[origCol+1];
                    const auto it1=std::lower_bound(b1,e1,origRow);
                    const auto b2=aInner+aOuter[rowIdx],e2=aInner+aOuter[rowIdx+1];
                    const auto it2=std::lower_bound(b2,e2,col);
                    if(it1==e1 || *it1!=origRow || it2==e2 || *it2!=col){allFound=false;break;}
                    mapped[size_t(k)]={int(it1-hInner),origRow,origCol,int(it2-aInner)};
                }
                if(diagOffsets[size_t(col)]<0)allFound=false;
            }
            if(allFound)
            {
                modelPatternCache.rows=H.rows();modelPatternCache.cols=H.cols();
                modelPatternCache.hOuter.assign(hOuter,hOuter+H.cols()+1);
                modelPatternCache.hInner.assign(hInner,hInner+H.nonZeros());
                modelPatternCache.freeDofs=s.free;
                modelPatternCache.diagOffsets=std::move(diagOffsets);
                modelPatternCache.templateA=s.A;modelPatternCache.diff=s.A;
                modelPatternCache.entries=std::move(mapped);
                modelPatternCache.raw.assign(size_t(s.A.nonZeros()),0.0);
                modelPatternCache.valid=true;
            }
        }
    }
    double curvatureScale() const
    {
        double scale=1e-12;
        for(int j=0;j<s.A.outerSize();++j)for(Sparse::InnerIterator it(s.A,j);it;++it)
            scale=std::max(scale,std::abs(it.value()));
        return scale;
    }
    Vec scaledGradient() const { return S.cwiseProduct(s.g)/E0; }
    Vec reducedGradient() const
    {Vec b(s.free.size());for(size_t j=0;j<s.free.size();++j)b[j]=S[s.free[j]]*s.g[s.free[j]]/E0;return b;}
    Vec expand(const Vec& reduced) const
    {Vec p=Vec::Zero(problem.size());for(size_t j=0;j<s.free.size();++j)p[s.free[j]]=reduced[j];return p;}
    Vec lbfgsDirection()
    {
        const int n=problem.size(),m=config.memory,iter=s.iterations-s.lbfgsStartIteration,cur=s.ring;
        Vec p=-s.g; std::vector<double> alpha(m,0);
        if(iter>0)
        {
            const int start=cur*n;
            for(int i=0;i<n;++i){s.s[start+i]=s.x[i]-s.previousX[i];s.y[start+i]=s.g[i]-s.previousG[i];}
            const double ys=HLBFGS_DDOT(n,s.y.data()+start,s.s.data()+start);
            if(!(ys>0) || !std::isfinite(ys))throw Stop{"lbfgs_curvature_failure"};
            s.rho[cur]=1.0/ys;
            double a=1.0/(1+s.rho[cur]*(6*(s.previousEnergy-s.energy)+3*(
                HLBFGS_DDOT(n,s.g.data(),s.s.data()+start)+HLBFGS_DDOT(n,s.previousG.data(),s.s.data()+start))));
            if(a<0.01)a=0.01;else if(a>100)a=100;
            if(!std::isfinite(a))throw Stop{"lbfgs_curvature_failure"};
            s.rho[cur]*=a;
            const int bound=iter>m?m-1:iter-1;
            HLBFGS_UPDATE_First_Step(n,m,p.data(),s.s.data(),s.y.data(),s.rho.data(),alpha.data(),bound,cur,iter);
            int info[20];double params[20];INIT_HLBFGS(params,info);info[2]=iter;info[3]=1;info[12]=1;
            HLBFGS_UPDATE_Hessian(nullptr,n,m,p.data(),s.s.data(),s.y.data(),cur,s.diagonal.data(),info);
            for(double d:s.diagonal)if(!std::isfinite(d) || d<=0)throw Stop{"lbfgs_curvature_failure"};
            HLBFGS_UPDATE_Second_Step(n,m,p.data(),s.s.data(),s.y.data(),s.rho.data(),alpha.data(),bound,cur,iter);
            s.ring=(cur+1)%m;
        }
        return p;
    }
    void commit(const Vec& x,const Value& v,const bool retainHessian=false)
    {
        s.previousX=s.x;s.previousG=s.g;s.previousEnergy=s.energy;
        s.x=x;s.g=v.gradient;s.energy=v.energy;++s.iterations;
        if(retainHessian)s.hessianReuseAge=1;else invalidateModel();
        best();
    }
    void wolfe(const Vec& p,Json& row)
    {
        if(!p.allFinite() || !std::isfinite(p.norm()))throw Stop{"invalid_direction"};
        Vec u=s.x; Vec gh=s.g;
        const double slope=gh.dot(p);
        if(!std::isfinite(slope) || slope>=0)throw Stop{"non_descent"};
        Value accepted;
        double f=s.energy/E0,alpha=(s.iterations==s.lbfgsStartIteration?1.0/HLBFGS_DNRM2(problem.size(),s.g.data()):1.0);
        int n=problem.size(),info=0,nfev=0,keep[20]={};double rkeep[40]={};
        double c1=config.c1,c2=0.9,xtol=1e-16,stpmin=1e-20,stpmax=1e20;
        int maxfev=20;
        Vec wa=Vec::Zero(n),direction=p;
        for(int guard=0;guard<2*maxfev+4;++guard)
        {
            timeCheck();
            MCSRCH(&n,u.data(),&f,gh.data(),direction.data(),&alpha,&c1,&c2,&xtol,&stpmin,&stpmax,
                   &maxfev,&info,&nfev,wa.data(),keep,rkeep,nullptr);
            if(info==-1)
            {
                accepted=evaluate(u,row);f=accepted.energy/E0;gh=S.cwiseProduct(accepted.gradient)/E0;
                row["trials"].push_back({{"alpha",alpha},{"energy",accepted.energy},{"gradient_norm",accepted.gradient.norm()}});
            }
            else
            {
                row["line_search_info"]=info;row["alpha"]=alpha;
                if(info!=1 || row["trials"].empty())throw Stop{"line_search_failed"};
                commit(u,accepted);return;
            }
        }
        throw Stop{"line_search_failed"};
    }
    void newton(Json& row)
    {
        const double modelStart=clock();model(row);row["model_seconds"]=clock()-modelStart;
        const bool stale=config.guardedHessianReuse && s.hessianReuseAge==1;
        if(config.guardedHessianReuse)row["hessian_reused"]=stale;
        const Vec b=reducedGradient();const double scale=curvatureScale();
        Sparse B=s.A;const Vec diagonal=s.A.diagonal();
        const int* diagPtr=nullptr;
        std::vector<int> fallbackDiagOffsets;
        if(modelPatternCache.valid && B.isCompressed() &&
           B.rows()==int(modelPatternCache.diagOffsets.size()) &&
           B.nonZeros()==modelPatternCache.templateA.nonZeros())
        {
            diagPtr=modelPatternCache.diagOffsets.data();
            double* const bVal=B.valuePtr();
            for(int i=0;i<B.rows();++i)bVal[diagPtr[i]]=diagonal[i];
        }
        else
        {
            for(int i=0;i<B.rows();++i)B.coeffRef(i,i)=diagonal[i];
            B.makeCompressed();
            fallbackDiagOffsets.resize(size_t(B.rows()));
            const int* const bOuter=B.outerIndexPtr();
            const int* const bInner=B.innerIndexPtr();
            for(int i=0;i<B.rows();++i)
            {
                const auto it=std::lower_bound(bInner+bOuter[i],bInner+bOuter[i+1],i);
                fallbackDiagOffsets[size_t(i)]=int(it-bInner);
            }
            diagPtr=fallbackDiagOffsets.data();
        }
        NativeNewtonFactorization* selected=nullptr;
        row["factorization_backend"]="cholmod_supernodal_external_eigen_amd";
        timeCheck();const double symbolicStart=clock();bool analyzed=true;
        if(!symbolicCache || symbolicCache->getBackend()!=config.newtonBackend)
        {
            symbolicCache=std::make_shared<NativeNewtonSymbolicCache>(config.newtonBackend);
            problem.setSymbolicCache(symbolicCache);
        }
        analyzed=symbolicCache->prepare(B,s.free);selected=&symbolicCache->get();
        NativeNewtonFactorization& factor=*selected;
        row["symbolic_seconds"]=clock()-symbolicStart;row["symbolic_analyses"]=analyzed?1:0;
        row["symbolic_cache_hit"]=!analyzed;
        row["numerical_factorizations"]=0;row["factorization_seconds"]=0.;timeCheck();
        double shift=0.0;
        if(s.lastShift>0.0)
        {
            shift=(s.lastAlpha==1.0)
                ?std::max(0.0,0.2*s.lastShift)
                :std::max(1e-8*scale,0.5*s.lastShift);
            if(shift<1e-9*scale)shift=0.0;
        }
        Vec y;bool solved=false;
        for(int attempt=0;attempt<config.maxShiftAttempts;++attempt)
        {
            if(!std::isfinite(shift))break;
            timeCheck();
            double* const bVal=B.valuePtr();
            for(int i=0;i<B.rows();++i)bVal[diagPtr[i]]=diagonal[i]+shift;
            const double factorStart=clock();factor.factorize(B);
            const double factorSeconds=clock()-factorStart;
            const bool acceptable=factor.acceptable(config.pivotFloor*scale);
            row["numerical_factorizations"]=attempt+1;
            row["factorization_seconds"]=row["factorization_seconds"].get<double>()+factorSeconds;
            row["factorization_trials"].push_back({{"shift",shift},{"seconds",factorSeconds},
                {"completed",factor.successful()},{"pivot_gate_passed",acceptable}});
            timeCheck();
            if(acceptable)
            {
                const double solveStart=clock();y=factor.solve(-b);
                row["solve_seconds"]=clock()-solveStart;timeCheck();
                double residual=(B*y+b).norm()/std::max(b.norm(),1e-300);
                if(config.refineLinearSolve && factor.successful() && y.allFinite() &&
                   std::isfinite(residual) && residual>config.linearTolerance)
                {
                    const Vec correction=factor.solve(-(B*y+b));timeCheck();
                    const Vec refined=y+correction;
                    const double improved=(B*refined+b).norm()/std::max(b.norm(),1e-300);
                    row["factorization_trials"].back()["residual_before_refinement"]=residual;
                    row["factorization_trials"].back()["residual_after_refinement"]=improved;
                    if(factor.successful() && refined.allFinite() && std::isfinite(improved) && improved<residual)
                    {y=refined;residual=improved;}
                }
                row["linear_residual"]=residual;
                if(!factor.successful() || !y.allFinite() || !std::isfinite(residual) || residual>config.linearTolerance)
                {
                    if(!config.refineLinearSolve)throw Stop{"linear_solve_failed"};
                    row["factorization_trials"].back()["linear_solve_rejected"]=true;
                    shift=(shift==0.0)?(1e-6*scale):(8.0*shift);
                    continue;
                }
                row["factor_stored_values"]=factor.storedValues();
                row["factor_column_square_proxy"]=factor.columnSquareWorkProxy();
                solved=true;break;
            }
            shift=(shift==0.0)?(1e-6*scale):(8.0*shift);
        }
        if(!solved)throw Stop{"regularization_failed"};
        s.lastShift=shift;row["shift"]=shift;
        const Vec p=S.cwiseProduct(expand(y)); const double slope=s.g.dot(p);
        if(!std::isfinite(slope) || slope>=0 || !p.allFinite())throw Stop{"non_descent"};
        for(int trial=0;trial<config.maxLineEvaluations;++trial)
        {
            const double alpha=std::ldexp(1.0,-trial);const Vec x=s.x+alpha*p;
            const double eTrial=evaluateEnergy(x,row);
            if(eTrial<s.energy && eTrial<=s.energy+config.c1*alpha*slope)
            {
                const Value v=evaluate(x,row);
                row["trials"].push_back({{"alpha",alpha},{"energy",v.energy},{"gradient_norm",v.gradient.norm()}});
                if(v.energy<s.energy && v.energy<=s.energy+config.c1*alpha*slope)
                {
                    row["alpha"]=alpha;
                    s.lastAlpha=alpha;
                    const bool retain=config.guardedHessianReuse && !stale && shift==0 && alpha==1;
                    commit(x,v,retain);return;
                }
            }
            else
            {
                row["trials"].push_back({{"alpha",alpha},{"energy",eTrial},{"energy_only",true}});
            }
            if(stale){
                problem.restore(s.x);invalidateModel();row["accepted"]=false;
                row["hessian_refresh_reason"]="stale_full_step_rejected";return;
            }
        }
        throw Stop{"line_search_failed"};
    }
public:
    static double wallClock()
    {return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
    Engine(Problem& p,const Config& c,const Vec& initial,std::function<double()> timer=wallClock)
      :problem(p),config(c),clock(std::move(timer))
    {
        config.validate();if(initial.size()!=p.size() || p.size()<1 || !initial.allFinite() || p.identity().empty())
            throw std::invalid_argument("invalid initial state or identity");
        S=c.method=="native_lbfgs"?Vec::Ones(p.size()):p.scales();E0=c.method=="native_lbfgs"?1:p.energyReference();
        if(S.size()!=p.size() || !S.allFinite() || S.minCoeff()<=0 || !std::isfinite(E0) || E0<=0)
            throw std::invalid_argument("invalid problem scales");
        s.x=initial;s.g=s.previousX=s.previousG=s.bestX=Vec::Zero(p.size());
        lastClock=clock();
        s.problemId=p.identity();s.recipeId=c.json().dump();
        s.scaleId=checksum(Json({{"scales",pack(p.scales())},{"energyReference",p.energyReference()}}).dump());
        symbolicCache=problem.symbolicCache();
        if(c.method=="native_lbfgs")
        {s.s.assign(p.size()*c.memory,0);s.y=s.s;s.rho.assign(c.memory,0);s.diagonal.assign(p.size(),1);}
    }
    Engine(Problem& p,const Config& c,const State& saved,std::function<double()> timer=wallClock)
      :Engine(p,c,saved.x,std::move(timer))
    {
        if(saved.problemId!=s.problemId || saved.recipeId!=s.recipeId || saved.scaleId!=s.scaleId)
            throw std::invalid_argument("direct resume identity/recipe mismatch");
        validateState(saved,p.size(),c);
        s=saved;
        problem.restore(s.x);
    }
    const State& state() const{return s;}
    void chargeElapsed(double cumulative)
    {
        if(!s.boundary || !std::isfinite(cumulative) || cumulative<0)
            throw std::invalid_argument("invalid boundary elapsed floor");
        sync();s.elapsed=std::max(s.elapsed,cumulative);
        if(s.status=="ready")
        {
            if(s.elapsed>=config.seconds)s.status="time_cap";
            else if(s.attempts>=config.maxAttempts)s.status="iteration_cap";
            else if(s.evaluations>=config.maxEvaluations)s.status="evaluation_cap";
            else if(s.hessians>=config.maxHessians)s.status="hessian_cap";
        }
    }
    void chargeResources(const ResourceFloor& floor)
    {
        if(!s.boundary || floor.cellCompleted || !std::isfinite(floor.elapsed) || floor.elapsed<0 ||
           floor.attempts<0 || floor.evaluations<0 || floor.hessians<0 || floor.hvps<0)
            throw std::invalid_argument("invalid live resource floor");
        s.attempts=std::max(s.attempts,floor.attempts);
        s.evaluations=std::max(s.evaluations,floor.evaluations);
        s.hessians=std::max(s.hessians,floor.hessians);s.hvps=std::max(s.hvps,floor.hvps);
        chargeElapsed(floor.elapsed);
    }
    void boundaryFailure(const std::string& reason,const std::string& error="")
    {
        const bool allowTransition = s.status=="ready" || s.status==reason ||
            s.status=="regularization_failed" || s.status=="line_search_failed" ||
            s.status=="linear_solve_failed" || s.status=="non_descent";
        if(!s.boundary || !allowTransition || reason.empty() || reason=="ready" || reason=="gradient_target")
            throw std::invalid_argument("invalid live failure propagation");
        s.status=reason;if(!error.empty())s.error=error;
    }
    State snapshot()
    {if(!s.boundary)throw std::logic_error("snapshot requested inside active step");chargeElapsed(s.elapsed);return s;}
    bool step()
    {
        if(s.status!="ready")return false;
        if(!s.boundary)throw std::logic_error("reentrant optimizer step");
        s.boundary=false;
        Json row={{"attempt",s.attempts+1},{"trials",Json::array()}};
        try
        {
            timeCheck();
            if(!s.initialized)
            {const Value v=evaluate(s.x,row);s.energy=v.energy;s.g=v.gradient;s.initialized=true;best();}
            verifyStop(row);
            if(s.status!="ready")
            {
                sync();s.boundary=true;
                if(config.guardedHessianReuse)invalidateModel();
                row["initial_stop"]=true;row["status"]=s.status;row["energy"]=s.energy;
                row["gradient_norm"]=s.g.norm();row["evaluations"]=s.evaluations;row["elapsed"]=s.elapsed;
                s.trace.push_back(row);return false;
            }
            if(s.attempts>=config.maxAttempts)throw Stop{"iteration_cap"};
            ++s.attempts;row["base_energy"]=s.energy;row["base_gradient_norm"]=s.g.norm();
            if(config.method=="native_lbfgs")
            {
                const double start=clock();const Vec direction=lbfgsDirection();
                row["lbfgs_direction_seconds"]=clock()-start;wolfe(direction,row);
            }
            else
            {
                newton(row);
            }
            row["energy"]=s.energy;row["gradient_norm"]=s.g.norm();row["iterations"]=s.iterations;
            if(!row.contains("accepted"))row["accepted"]=true;
            verifyStop(row);timeCheck();
        }
        catch(const Stop& e){s.status=e.reason;row["failure"]=e.reason;}
        catch(const std::exception& e){s.status="evaluator_exception";s.error=e.what();row["failure"]=s.error;}
        if(s.status!="ready" && s.status!="gradient_target")problem.restore(s.x);
        if(config.guardedHessianReuse && s.status!="ready")invalidateModel();
        sync();s.boundary=true;row["status"]=s.status;row["evaluations"]=s.evaluations;row["elapsed"]=s.elapsed;
        s.trace.push_back(row);return s.status=="ready";
    }
};
}
#endif

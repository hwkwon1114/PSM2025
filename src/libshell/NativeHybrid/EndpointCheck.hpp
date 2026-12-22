#ifndef SHELL_NATIVE_ENDPOINT_CHECK_HPP
#define SHELL_NATIVE_ENDPOINT_CHECK_HPP

#include "ShellEquilibriumSolver.hpp"
#include "Factorization.hpp"
#include <Eigen/SparseCholesky>
#include <Eigen/QR>
#include <limits>
#include <memory>

// Sparse coordinate-gauge second-order curvature check at a converged endpoint.
// Selects rank(R) coordinate conditions transverse to admissible rigid modes R
// and checks positive pivots of the reduced Hessian via SimplicialLDLT.
namespace ShellNativeEndpointCheck
{
struct Report
{
    std::string status = "invalid_input";
    std::vector<int> gaugeDofs, freeDofs;
    double minPivot = std::numeric_limits<double>::quiet_NaN();
    double maxAbsDiagonal = std::numeric_limits<double>::quiet_NaN();
    double decrement = std::numeric_limits<double>::quiet_NaN();
    double predictedEnergyDrop = std::numeric_limits<double>::quiet_NaN();
    double relativeSolveResidual = std::numeric_limits<double>::quiet_NaN();
    Eigen::VectorXd correction;
};

// Diagonal-scaled, absolute-floor-regularized residual and decrement acceptance criterion.
// Evaluates ||Ay+b|| / (||b|| + maxAbsDiagonal*||y|| + 1e-16) <= 1e-6 and dotVal >= -1e-12*(||b||*||y|| + 1e-20).
inline std::string evaluateSolveAcceptance(
    const double residualNorm,
    const double bNorm,
    const double yNorm,
    const double maxAbsDiagonal,
    const double dotVal,
    double& relativeSolveResidual,
    double& decrementSquared)
{
    const double denom = bNorm + maxAbsDiagonal * yNorm + 1e-16;
    if(!std::isfinite(denom) || denom <= 0.0)
    {
        relativeSolveResidual = std::numeric_limits<double>::quiet_NaN();
        decrementSquared = 0.0;
        return "linear_solve_unresolved";
    }
    relativeSolveResidual = residualNorm / denom;
    if(!std::isfinite(dotVal) || dotVal < -1e-12 * (bNorm * yNorm + 1e-20))
    {
        decrementSquared = 0.0;
        return "linear_solve_unresolved";
    }
    decrementSquared = std::max(0.0, dotVal);
    if(!std::isfinite(relativeSolveResidual) || relativeSolveResidual > 1e-6)
    {
        return "linear_solve_unresolved";
    }
    return "accepted";
}

inline bool buildReducedSystem(
    const Eigen::SparseMatrix<double>& H,
    const Eigen::VectorXd& g,
    const Eigen::VectorXd& scales,
    const double energyReference,
    const std::vector<int>& freeDofs,
    const std::vector<int>& reduced,
    Eigen::SparseMatrix<double>& A,
    Eigen::VectorXd& b,
    double& maxAbsDiagonal,
    std::string& status)
{
    const int m=static_cast<int>(freeDofs.size());
    if(m<=0){status="no_free_dofs";return false;}
    for(int j=0;j<H.outerSize();++j)
        for(Eigen::SparseMatrix<double>::InnerIterator it(H,j);it;++it)
            if(!std::isfinite(it.value())){status="invalid_input";return false;}
    std::vector<Eigen::Triplet<double>> entries;
    entries.reserve(H.nonZeros());
    for(int j=0;j<H.outerSize();++j)
        for(Eigen::SparseMatrix<double>::InnerIterator it(H,j);it;++it)
            if(reduced[it.row()]>=0 && reduced[it.col()]>=0)
                entries.emplace_back(reduced[it.row()],reduced[it.col()],
                    it.value()*scales[it.row()]*scales[it.col()]/energyReference);
    A.resize(m,m);
    A.setFromTriplets(entries.begin(),entries.end());
    b.resize(m);
    for(int i=0;i<m;++i) b[i]=scales[freeDofs[i]]*g[freeDofs[i]]/energyReference;
    if(!b.allFinite()){status="invalid_input";return false;}
    for(int j=0;j<A.outerSize();++j)
        for(Eigen::SparseMatrix<double>::InnerIterator it(A,j);it;++it)
            if(!std::isfinite(it.value())){status="invalid_input";return false;}
    const Eigen::SparseMatrix<double> asym=A-Eigen::SparseMatrix<double>(A.transpose());
    if(asym.norm()>1e-10*A.norm()){status="asymmetric_hessian";return false;}
    A=0.5*(A+Eigen::SparseMatrix<double>(A.transpose()));
    A.makeCompressed();
    maxAbsDiagonal=A.diagonal().cwiseAbs().maxCoeff();
    return true;
}

inline bool acceptSolution(
    const Eigen::VectorXd& y,
    const Eigen::SparseMatrix<double>& A,
    const Eigen::VectorXd& b,
    const int n,
    const std::vector<int>& freeDofs,
    const Eigen::VectorXd& scales,
    const double energyReference,
    const double maxAbsDiagonal,
    Report& out)
{
    if(!y.allFinite()){out.status="linear_solve_unresolved";return false;}
    double decrementSquared=0.0;
    const std::string solveStatus=evaluateSolveAcceptance(
        (A*y+b).norm(),b.norm(),y.norm(),maxAbsDiagonal,-b.dot(y),
        out.relativeSolveResidual,decrementSquared);
    if(solveStatus!="accepted"){out.status=solveStatus;return false;}
    out.correction=Eigen::VectorXd::Zero(n);
    for(size_t i=0;i<freeDofs.size();++i)
        out.correction[freeDofs[i]]=scales[freeDofs[i]]*y[i];
    out.decrement=std::sqrt(decrementSquared);
    out.predictedEnergyDrop=0.5*energyReference*decrementSquared;
    if(!out.correction.allFinite() || !std::isfinite(out.predictedEnergyDrop))
    {out.status="linear_solve_unresolved";return false;}
    out.status="positive_pivots";
    return true;
}

inline Report inspect(const Eigen::SparseMatrix<double>& H, const Eigen::VectorXd& g,
                      const Eigen::VectorXd& scales,
                      const ShellEquilibrium::RigidModeProjector& projector,
                      const double energyReference)
{
    Report out;
    const int n=g.size();
    if(n<=0 || H.rows()!=n || H.cols()!=n || scales.size()!=n || projector.nDofs()!=n ||
       !g.allFinite() || !scales.allFinite() || scales.minCoeff()<=0 ||
       !std::isfinite(energyReference) || energyReference<=0) return out;

    std::vector<char> fixed=projector.mask();
    const int k=projector.numberOfRigidModes();
    if(k>0)
    {
        const Eigen::MatrixXd R=scales.cwiseInverse().asDiagonal()*projector.basis();
        Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(R.transpose());
        qr.setThreshold(1e-10);
        if(qr.rank()!=k) { out.status="unresolved_rigid_gauge"; return out; }
        for(int j=0;j<k;++j)
        {
            const int i=qr.colsPermutation().indices()[j];
            if(fixed[i]) { out.status="unresolved_rigid_gauge"; return out; }
            fixed[i]=1; out.gaugeDofs.push_back(i);
        }
    }
    std::vector<int> reduced(n,-1);
    for(int i=0;i<n;++i) if(!fixed[i])
    { reduced[i]=static_cast<int>(out.freeDofs.size()); out.freeDofs.push_back(i); }
    Eigen::SparseMatrix<double> A;
    Eigen::VectorXd b;
    if(!buildReducedSystem(H,g,scales,energyReference,out.freeDofs,reduced,A,b,out.maxAbsDiagonal,out.status))
        return out;
    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver;
    solver.compute(A);
    if(solver.info()!=Eigen::Success || !solver.vectorD().allFinite())
    { out.status="factorization_unresolved"; return out; }
    out.minPivot=solver.vectorD().minCoeff();
    const double floor=1e-12*out.maxAbsDiagonal;
    if(out.minPivot < -floor) { out.status="indefinite"; return out; }
    if(out.minPivot <= floor) { out.status="unresolved_curvature"; return out; }
    const Eigen::VectorXd y=solver.solve(-b);
    if(solver.info()!=Eigen::Success)
    { out.status="linear_solve_unresolved"; return out; }
    acceptSolution(y,A,b,n,out.freeDofs,scales,energyReference,out.maxAbsDiagonal,out);
    return out;
}

// Fast unshifted positive-definiteness check reusing a cached supernodal CHOLMOD
// factorization and validated transverse gauge free-DOF list. Falls back cleanly
// to SimplicialLDLT inspect() whenever CHOLMOD is unavailable, uncached pattern
// fails, or curvature is not strictly positive definite.
inline Report inspectWithCache(const Eigen::SparseMatrix<double>& H, const Eigen::VectorXd& g,
                               const Eigen::VectorXd& scales,
                               const ShellEquilibrium::RigidModeProjector& projector,
                               const double energyReference,
                               const std::vector<int>& gaugeFreeDofs,
                               const std::shared_ptr<ShellNativeHybrid::NativeNewtonSymbolicCache>& cache)
{
#ifdef NONCONVEX_WITH_CHOLMOD
    if(cache && cache->getBackend()=="cholmod" && !gaugeFreeDofs.empty())
    {
        Report out;
        const int n=g.size();
        if(n<=0 || H.rows()!=n || H.cols()!=n || scales.size()!=n || projector.nDofs()!=n ||
           !g.allFinite() || !scales.allFinite() || scales.minCoeff()<=0 ||
           !std::isfinite(energyReference) || energyReference<=0) return out;
        const auto& mask=projector.mask();
        const int expectedFree=n-projector.numberOfConstrainedDofs()-projector.numberOfRigidModes();
        if(int(gaugeFreeDofs.size())==expectedFree && expectedFree>0)
        {
            std::vector<int> reduced(n,-1), gaugeDofs;
            bool validFree=true;
            for(int i=0;i<expectedFree;++i)
            {
                const int idx=gaugeFreeDofs[i];
                if(idx<0 || idx>=n || mask[idx] || reduced[idx]>=0){validFree=false;break;}
                reduced[idx]=i;
            }
            if(validFree)
            {
                for(int i=0;i<n;++i)
                    if(!mask[i] && reduced[i]<0) gaugeDofs.push_back(i);
                validFree=(int(gaugeDofs.size())==projector.numberOfRigidModes());
            }
            if(validFree)
            {
                Eigen::SparseMatrix<double> A;
                Eigen::VectorXd b;
                if(!buildReducedSystem(H,g,scales,energyReference,gaugeFreeDofs,reduced,A,b,out.maxAbsDiagonal,out.status))
                    return out;
                const double floor=1e-12*out.maxAbsDiagonal;
                if(std::isfinite(floor) && floor>0.0)
                {
                    try
                    {
                        cache->prepare(A,gaugeFreeDofs);
                        auto& factor=cache->get();
                        factor.factorize(A);
                        if(factor.successful() && factor.acceptable(floor))
                        {
                            const Eigen::VectorXd y=factor.solve(-b);
                            if(factor.successful() &&
                               acceptSolution(y,A,b,n,gaugeFreeDofs,scales,energyReference,out.maxAbsDiagonal,out))
                            {
                                out.gaugeDofs=std::move(gaugeDofs);
                                out.freeDofs=gaugeFreeDofs;
                                out.minPivot=factor.minPivot();
                                return out;
                            }
                        }
                    }
                    catch(const std::exception&)
                    {
                        // Fall through to exact SimplicialLDLT inspection below.
                    }
                }
            }
        }
    }
#else
    (void)gaugeFreeDofs;
    (void)cache;
#endif
    return inspect(H,g,scales,projector,energyReference);
}
}
#endif

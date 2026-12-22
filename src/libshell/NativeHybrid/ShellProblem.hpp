#ifndef SHELL_NATIVE_SHELLPROBLEM_HPP
#define SHELL_NATIVE_SHELLPROBLEM_HPP
#include "Core.hpp"
#include "Hessian.hpp"
#include "ShellEquilibriumSolver.hpp"
#include <Eigen/LU>
#include <Eigen/QR>
#include <memory>

namespace ShellNativeHybrid
{
// Adapter binding a bilayer discrete-shell mesh and energy operator to the
// native hybrid equilibrium solver. Rest targets and constraints remain fixed
// within a solve; refreshTargets() updates the objective identity and
// invalidates cached layer metrics while preserving CSC/symbolic topology.
template<class Mesh,class Energy>
class ShellProblem final : public Problem
{
    Mesh& mesh;
    Energy& energy;
    std::unique_ptr<NativeHybridHessian_Bilayer<Mesh>> localDihedralAd;
    std::shared_ptr<NativeNewtonSymbolicCache> symbolicCache_;
    std::string id;
    Vec scale, fixed, restArea;
    std::vector<char> mask;
    std::vector<int> cachedGaugeDofs_;
    std::vector<int> cachedFreeDofs_;
    std::vector<int> activeRigidModes_;
    std::array<double,6> restModeNorms_{{1,1,1,1,1,1}};
    Eigen::MatrixXd restRigidCoeffs_; // activeModes x k nullspace coefficients
    bool cachedGaugeValid_=false;
    double reference;

    Eigen::MatrixXd rawRigidRowsAt(const Vec& x,const std::vector<int>& dofs) const
    {
        const int nv=mesh.getNumberOfVertices();
        const int nCols=static_cast<int>(activeRigidModes_.size());
        const int nRows=static_cast<int>(dofs.size());
        const Eigen::Map<const Eigen::MatrixXd> V(x.data(),nv,3);
        const Eigen::Vector3d c=V.colwise().mean();
        Eigen::MatrixXd rows=Eigen::MatrixXd::Zero(nRows,nCols);
        for(int r=0;r<nRows;++r)
        {
            const int dof=dofs[r];
            if(dof>=3*nv) continue; // edge director DOF has zero rigid-mode component
            const int coord=dof/nv;
            const int v=dof-coord*nv;
            const double dx=V(v,0)-c(0),dy=V(v,1)-c(1),dz=V(v,2)-c(2);
            double raw[6]={0,0,0,0,0,0};
            if(coord==0){raw[0]=1.0;raw[4]= dz;raw[5]=-dy;}
            else if(coord==1){raw[1]=1.0;raw[3]=-dz;raw[5]= dx;}
            else {raw[2]=1.0;raw[3]= dy;raw[4]=-dx;}
            for(int j=0;j<nCols;++j)
            {
                const int m=activeRigidModes_[j];
                rows(r,j)=raw[m]/restModeNorms_[m];
            }
        }
        return rows;
    }

    bool cachedGaugeWellConditioned(const Vec& x,const Vec& S) const
    {
        const int k=static_cast<int>(cachedGaugeDofs_.size());
        if(k==0) return true;
        for(int idx:cachedGaugeDofs_)
            if(idx<0 || idx>=size() || mask[idx]) return false;
        Eigen::MatrixXd B=rawRigidRowsAt(x,cachedGaugeDofs_)*restRigidCoeffs_; // k x k
        for(int r=0;r<k;++r) B.row(r)/=S[cachedGaugeDofs_[r]];
        Eigen::FullPivLU<Eigen::MatrixXd> lu(B.transpose());
        lu.setThreshold(1e-10);
        if(!lu.isInvertible() || lu.rank()!=k) return false;
        const Eigen::VectorXd diagU=lu.matrixLU().diagonal().cwiseAbs();
        const double maxU=diagU.maxCoeff(), minU=diagU.minCoeff();
        return std::isfinite(minU) && std::isfinite(maxU) && maxU>0.0 && minU>1e-8*maxU;
    }

    std::vector<int> computeGaugeFreeDofs(const Vec& x,const Vec& S,bool cacheFromRest)
    {
        const int n=size(), nv=mesh.getNumberOfVertices();
        const ShellEquilibrium::RigidModeProjector P(
            Eigen::Map<const Eigen::MatrixXd>(x.data(),nv,3),
            mesh.getNumberOfEdges(),mask);
        std::vector<char> fixedMask=mask;
        const int k=P.numberOfRigidModes();
        std::vector<int> chosenGauge;
        if(k)
        {
            const Eigen::MatrixXd R=S.cwiseInverse().asDiagonal()*P.basis();
            Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(R.transpose());qr.setThreshold(1e-10);
            if(qr.rank()!=k)throw std::runtime_error("rank deficient rigid gauge");
            chosenGauge.reserve(k);
            for(int j=0;j<k;++j)
            {
                const int i=qr.colsPermutation().indices()[j];
                if(fixedMask[i])throw std::runtime_error("gauge selected physical constraint");
                fixedMask[i]=1;
                chosenGauge.push_back(i);
            }
        }
        std::vector<int> ids;
        ids.reserve(n-k);
        for(int i=0;i<n;++i)if(!fixedMask[i])ids.push_back(i);
        if(cacheFromRest)
        {
            cachedGaugeDofs_=std::move(chosenGauge);
            cachedFreeDofs_=ids;
            activeRigidModes_.clear();
            restModeNorms_.fill(1.0);
            restRigidCoeffs_.resize(0,0);
            cachedGaugeValid_=false;
            if(!cachedGaugeDofs_.empty())
            {
                const Eigen::Map<const Eigen::MatrixXd> X(x.data(),nv,3);
                const Eigen::Vector3d c=X.colwise().mean();
                Eigen::MatrixXd raw=Eigen::MatrixXd::Zero(n,6);
                for(int i=0;i<nv;++i)
                {
                    const double dx=X(i,0)-c(0),dy=X(i,1)-c(1),dz=X(i,2)-c(2);
                    raw(0*nv+i,0)=1.0;raw(1*nv+i,1)=1.0;raw(2*nv+i,2)=1.0;
                    raw(1*nv+i,3)=-dz;raw(2*nv+i,3)= dy;
                    raw(0*nv+i,4)= dz;raw(2*nv+i,4)=-dx;
                    raw(0*nv+i,5)=-dy;raw(1*nv+i,5)= dx;
                }
                for(int col=0;col<6;++col)
                {
                    const double norm=raw.col(col).norm();
                    if(norm>0.0){restModeNorms_[col]=norm;activeRigidModes_.push_back(col);}
                }
                const int nModes=static_cast<int>(activeRigidModes_.size());
                Eigen::MatrixXd modes(n,nModes);
                for(int j=0;j<nModes;++j) modes.col(j)=raw.col(activeRigidModes_[j])/restModeNorms_[activeRigidModes_[j]];
                int nConstrained=0;
                for(int i=0;i<n;++i) if(mask[i]) ++nConstrained;
                if(nConstrained==0)
                {
                    restRigidCoeffs_=Eigen::MatrixXd::Identity(nModes,nModes);
                }
                else
                {
                    Eigen::MatrixXd cRows(nConstrained,nModes);
                    int r=0;
                    for(int i=0;i<n;++i) if(mask[i]) cRows.row(r++)=modes.row(i);
                    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(cRows.transpose()*cRows);
                    if(es.info()!=Eigen::Success)
                        throw std::runtime_error("rigid-mode Gram eigensolve failed during gauge setup");
                    Eigen::MatrixXd coeffs(nModes,nModes);
                    int kept=0;
                    for(int col=0;col<nModes;++col)
                        if(es.eigenvalues()(col)<=1e-12) coeffs.col(kept++)=es.eigenvectors().col(col);
                    coeffs.conservativeResize(nModes,kept);
                    restRigidCoeffs_=std::move(coeffs);
                }
                cachedGaugeValid_=(restRigidCoeffs_.cols()==static_cast<Eigen::Index>(cachedGaugeDofs_.size()) &&
                                   cachedGaugeWellConditioned(x,S));
            }
        }
        return ids;
    }
    std::vector<int> computeGaugeFreeDofs(const Vec& x,const Vec& S) const
    {
        return const_cast<ShellProblem*>(this)->computeGaugeFreeDofs(x,S,false);
    }
public:
    ShellProblem(Mesh& m,Energy& e,double young,double nu,double h,std::string identity,
                 std::string assembly="local_dihedral_csc",int assemblyThreads=1)
        :mesh(m),energy(e),id(std::move(identity))
    {
        if(assemblyThreads<1 || (assemblyThreads!=1 && assembly!="local_dihedral_csc"))
            throw std::invalid_argument("parallel shell assembly requires local-dihedral Hessian and positive threads");
        if(assembly!="triplets" && assembly!="local_dihedral_csc")
            throw std::invalid_argument("unknown shell Hessian assembly");
        localDihedralAd=std::make_unique<NativeHybridHessian_Bilayer<Mesh>>(young,nu,h,assemblyThreads);
        const int n=size(),nv=mesh.getNumberOfVertices(),nf=mesh.getNumberOfFaces();
        fixed=Eigen::Map<const Vec>(mesh.getDataPointer(),n);
        mask=ShellEquilibrium::constrainedDofMask(mesh);
        const auto X=mesh.getRestConfiguration().getVertices();const auto F=mesh.getTopology().getFace2Vertices();
        restArea.resize(nf);double area=0;
        for(int f=0;f<nf;++f)
        {
            const Eigen::Vector3d a=(X.row(F(f,1))-X.row(F(f,0))).transpose();
            const Eigen::Vector3d b=(X.row(F(f,2))-X.row(F(f,0))).transpose();
            restArea[f]=0.5*a.cross(b).norm();area+=restArea[f];
        }
        if(!restArea.allFinite() || restArea.minCoeff()<=0 || young<=0 || h<=0 || !std::isfinite(young*h*area))
            throw std::invalid_argument("invalid shell reference geometry/material");
        scale=Vec::Ones(n);scale.head(3*nv).setConstant(std::sqrt(area));reference=young*h*area;

        Vec restVec=Vec::Zero(n);
        Eigen::Map<Eigen::MatrixXd>(restVec.data(),nv,3)=X;
        (void)computeGaugeFreeDofs(restVec,scale,true);
    }
    int size() const override{return 3*mesh.getNumberOfVertices()+mesh.getNumberOfEdges();}
    std::string identity() const override{return id;}
    Vec scales() const override{return scale;}
    double energyReference() const override{return reference;}
    std::shared_ptr<NativeNewtonSymbolicCache> symbolicCache() const override{return symbolicCache_;}
    void setSymbolicCache(std::shared_ptr<NativeNewtonSymbolicCache> cache) override{symbolicCache_=std::move(cache);}
    void refreshTargets(const std::string& newIdentity)
    {
        if(newIdentity.empty())throw std::invalid_argument("empty shell problem identity");
        id=newIdentity;
        if(localDihedralAd)localDihedralAd->invalidateMetrics();
    }
    void restore(const Vec& x) override
    {
        if(x.size()!=size())throw std::invalid_argument("shell state size mismatch");
        Eigen::Map<Vec>(mesh.getDataPointer(),size())=x;mesh.updateDeformedConfiguration();
    }
    double evaluateEnergy(const Vec& x) override
    {
        if(!x.allFinite())throw std::runtime_error("nonfinite shell state");
        for(int i=0;i<size();++i)if(mask[i] && x[i]!=fixed[i])throw std::runtime_error("physical constraint violation");
        restore(x);const auto& cur=mesh.getCurrentConfiguration();
        for(int f=0;f<mesh.getNumberOfFaces();++f)
        {
            const double ratio=(0.5*cur.getTriangleInfo(f).double_face_area)/restArea[f];
            if(!std::isfinite(ratio) || ratio<=1e-8)throw std::runtime_error("degenerate shell trial");
        }
        return energy.compute(mesh);
    }
    Value evaluate(const Vec& x) override
    {
        if(!x.allFinite())throw std::runtime_error("nonfinite shell state");
        for(int i=0;i<size();++i)if(mask[i] && x[i]!=fixed[i])throw std::runtime_error("physical constraint violation");
        restore(x);const auto& cur=mesh.getCurrentConfiguration();
        for(int f=0;f<mesh.getNumberOfFaces();++f)
        {
            const double ratio=(0.5*cur.getTriangleInfo(f).double_face_area)/restArea[f];
            if(!std::isfinite(ratio) || ratio<=1e-8)throw std::runtime_error("degenerate shell trial");
        }
        Vec g=Vec::Zero(size());const double f=energy.compute(mesh,g);return {f,g};
    }
    Sparse hessian(const Vec& x) override
    {
        restore(x);
        Sparse H=localDihedralAd->assembleHessian(mesh);
        if(localDihedralAd->lastAssemblyThreads()!=localDihedralAd->assemblyThreads())
            throw std::runtime_error("requested Hessian OpenMP team unavailable");
        return H;
    }
    int lastHessianThreads() const
    {
        return localDihedralAd ? localDihedralAd->lastAssemblyThreads() : 1;
    }
    int assemblyThreads() const
    {
        return localDihedralAd ? localDihedralAd->assemblyThreads() : 1;
    }
    std::vector<int> freeDofs(const Vec& x,const Vec& S) const override
    {
        if(x.size()!=size() || S.size()!=size() || !S.allFinite() || S.minCoeff()<=0)
            throw std::invalid_argument("invalid gauge scales");
        if(cachedGaugeDofs_.empty())
            return cachedFreeDofs_;
        if(cachedGaugeValid_ && cachedGaugeWellConditioned(x,S))
            return cachedFreeDofs_;
        return computeGaugeFreeDofs(x,S);
    }
};
}
#endif

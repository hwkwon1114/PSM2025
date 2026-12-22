#ifndef SHELL_NATIVE_FACTORIZATION_HPP
#define SHELL_NATIVE_FACTORIZATION_HPP
#ifdef NONCONVEX_WITH_CHOLMOD
#include "CholmodFactorization.hpp"
#endif
#include <Eigen/OrderingMethods>
#include <Eigen/SparseCore>
#include <algorithm>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
namespace ShellNativeHybrid {
// Supernodal CHOLMOD sparse Cholesky factorization with external Eigen AMD ordering.
// Numeric values remap into a fixed CSC pattern.
class NativeNewtonFactorization {
    using Matrix=Eigen::SparseMatrix<double>;
#ifdef NONCONVEX_WITH_CHOLMOD
    NativeCholmodFactorization cholmod;
    Matrix ordered;
    std::vector<int> order,mapping,outer,inner;
#endif
public:
    explicit NativeNewtonFactorization(const std::string& backend) {
        if(backend!="cholmod")throw std::invalid_argument("only CHOLMOD Newton backend is supported");
#ifndef NONCONVEX_WITH_CHOLMOD
        throw std::invalid_argument("CHOLMOD support not enabled");
#endif
    }
    void analyzePattern(const Matrix& A) {
#ifdef NONCONVEX_WITH_CHOLMOD
        Eigen::PermutationMatrix<Eigen::Dynamic,Eigen::Dynamic,int> P;Eigen::AMDOrdering<int>()(A,P);
        const int n=A.rows();order.resize(n);std::vector<int> inverse(n);
        for(int i=0;i<n;++i){order[i]=P.indices()[i];inverse[order[i]]=i;}
        outer.assign(A.outerIndexPtr(),A.outerIndexPtr()+n+1);inner.assign(A.innerIndexPtr(),A.innerIndexPtr()+A.nonZeros());
        std::vector<Eigen::Triplet<double>> t;t.reserve(A.nonZeros());
        for(int c=0;c<n;++c)for(Matrix::InnerIterator it(A,c);it;++it)t.emplace_back(inverse[it.row()],inverse[c],it.value());
        ordered.resize(n,n);ordered.setFromTriplets(t.begin(),t.end());mapping.resize(A.nonZeros());
        for(int c=0;c<n;++c)for(int k=outer[c];k<outer[c+1];++k){
            const int col=inverse[c],row=inverse[inner[k]];
            auto begin=ordered.innerIndexPtr()+ordered.outerIndexPtr()[col],end=ordered.innerIndexPtr()+ordered.outerIndexPtr()[col+1];
            auto found=std::lower_bound(begin,end,row);
            if(found==end || *found!=row)throw std::logic_error("permuted CSC entry missing");
            mapping[k]=found-ordered.innerIndexPtr();
        }
        cholmod.analyzePattern(ordered);
#else
        (void)A;throw std::runtime_error("CHOLMOD support not enabled");
#endif
    }
    void factorize(const Matrix& A) {
#ifdef NONCONVEX_WITH_CHOLMOD
        if(A.rows()!=ordered.rows() || A.cols()!=ordered.cols() || !A.isCompressed() || size_t(A.nonZeros())!=inner.size() ||
           !std::equal(outer.begin(),outer.end(),A.outerIndexPtr()) || !std::equal(inner.begin(),inner.end(),A.innerIndexPtr()))
            throw std::invalid_argument("CHOLMOD CSC pattern changed after analysis");
        for(int k=0;k<A.nonZeros();++k)ordered.valuePtr()[mapping[k]]=A.valuePtr()[k];
        cholmod.factorize(ordered);
#else
        (void)A;throw std::runtime_error("CHOLMOD support not enabled");
#endif
    }
    bool successful()const {
#ifdef NONCONVEX_WITH_CHOLMOD
        return cholmod.successful();
#else
        return false;
#endif
    }
    bool acceptable(double floor)const {
#ifdef NONCONVEX_WITH_CHOLMOD
        return cholmod.acceptable(floor);
#else
        (void)floor;return false;
#endif
    }
    double minPivot()const {
#ifdef NONCONVEX_WITH_CHOLMOD
        return cholmod.minPivot();
#else
        return std::numeric_limits<double>::quiet_NaN();
#endif
    }
    Eigen::VectorXd solve(const Eigen::VectorXd& b) {
#ifdef NONCONVEX_WITH_CHOLMOD
        Eigen::VectorXd rhs(b.size()),x(b.size());for(int i=0;i<b.size();++i)rhs[i]=b[order[i]];
        const Eigen::VectorXd y=cholmod.solve(rhs);for(int i=0;i<b.size();++i)x[order[i]]=y[i];return x;
#else
        (void)b;throw std::runtime_error("CHOLMOD support not enabled");
#endif
    }
    long long storedValues()const {
#ifdef NONCONVEX_WITH_CHOLMOD
        return cholmod.storedValues();
#else
        return 0;
#endif
    }
    double columnSquareWorkProxy()const {
#ifdef NONCONVEX_WITH_CHOLMOD
        return cholmod.lowerColumnSquareProxy();
#else
        return 0;
#endif
    }
};
// Process-local symbolic cache only. Numeric factors are always refreshed.
// Exact restricted-DOF order AND CSC indices are required; equal nnz is not enough.
class NativeNewtonSymbolicCache {
    using Matrix=Eigen::SparseMatrix<double>;
    std::string backend;
    std::unique_ptr<NativeNewtonFactorization> factor;
    std::vector<int> freeIds,outer,inner;
    int dimension=-1;
public:
    explicit NativeNewtonSymbolicCache(const std::string& name):backend(name){}
    const std::string& getBackend() const{return backend;}
    bool prepare(const Matrix& A,const std::vector<int>& free) {
        if(!A.isCompressed() || A.rows()!=A.cols() || A.rows()<=0 || size_t(A.rows())!=free.size())
            throw std::invalid_argument("symbolic cache requires square compressed restriction");
        const bool same=factor && dimension==A.rows() && freeIds==free && inner.size()==size_t(A.nonZeros()) &&
            std::equal(outer.begin(),outer.end(),A.outerIndexPtr()) && std::equal(inner.begin(),inner.end(),A.innerIndexPtr());
        if(same)return false;
        // Discard the old state before attempting analysis; failure cannot expose stale factors.
        factor.reset();dimension=-1;freeIds.clear();outer.clear();inner.clear();
        auto fresh=std::make_unique<NativeNewtonFactorization>(backend);fresh->analyzePattern(A);
        freeIds=free;dimension=A.rows();outer.assign(A.outerIndexPtr(),A.outerIndexPtr()+A.cols()+1);
        inner.assign(A.innerIndexPtr(),A.innerIndexPtr()+A.nonZeros());factor=std::move(fresh);return true;
    }
    NativeNewtonFactorization& get(){if(!factor)throw std::logic_error("symbolic cache unprepared");return *factor;}
};
}
#endif

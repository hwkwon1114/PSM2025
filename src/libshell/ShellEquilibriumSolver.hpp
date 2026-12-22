#ifndef ShellEquilibriumSolver_hpp
#define ShellEquilibriumSolver_hpp

/**
 * ShellEquilibriumSolver : DOF-mask and boundary-condition-aware rigid-mode
 * projection primitives for the discrete-shell (DCS) DOF layout
 * [x | y | z | edge_directors].
 */

#include "common.hpp"

#include <cmath>
#include <stdexcept>
#include <vector>

namespace ShellEquilibrium
{
    /*! total number of DOFs of the DCS layout [x|y|z|directors] */
    inline int numberOfDofs(const int nVertices, const int nEdges)
    {
        return 3 * nVertices + nEdges;
    }

    /*! mask of DOFs held fixed by the boundary conditions (1 == constrained). */
    template<typename tMesh>
    std::vector<char> constrainedDofMask(const tMesh & mesh)
    {
        const int nVertices = mesh.getNumberOfVertices();
        const int nEdges = mesh.getNumberOfEdges();
        std::vector<char> mask(numberOfDofs(nVertices, nEdges), 0);

        const auto & bc = mesh.getBoundaryConditions();
        const auto vertices_bc = bc.getVertexBoundaryConditions();
        const auto edges_bc = bc.getEdgeBoundaryConditions();

        if(vertices_bc.rows() == nVertices && vertices_bc.cols() == 3)
            for(int i = 0; i < nVertices; ++i)
                for(int d = 0; d < 3; ++d)
                    if(vertices_bc(i, d)) mask[d * nVertices + i] = 1;

        if(edges_bc.size() == nEdges)
            for(int e = 0; e < nEdges; ++e)
                if(edges_bc(e)) mask[3 * nVertices + e] = 1;

        return mask;
    }

    /*! Projection onto the subspace of admissible variations: constrained DOFs are zeroed and
     *  the boundary-condition-compatible rigid-body modes are removed. */
    class RigidModeProjector
    {
        int nVertices_ = 0;
        int nEdges_ = 0;
        int nDofs_ = 0;
        std::vector<char> mask_;
        Eigen::MatrixXd basis_;   // nDofs x nRigidModes, orthonormal, zero on constrained DOFs

        static Eigen::MatrixXd orthonormalizeColumns(const Eigen::MatrixXd & columns, const Real dropTolerance)
        {
            const int nRows = static_cast<int>(columns.rows());
            const int nCols = static_cast<int>(columns.cols());
            Eigen::MatrixXd basis(nRows, nCols);
            int kept = 0;
            for(int c = 0; c < nCols; ++c)
            {
                Eigen::VectorXd v = columns.col(c);
                const Real initialNorm = v.norm();
                if(!(initialNorm > 0.0)) continue;
                for(int pass = 0; pass < 2; ++pass)
                    for(int k = 0; k < kept; ++k)
                        v.noalias() -= basis.col(k) * basis.col(k).dot(v);
                const Real norm = v.norm();
                if(!(norm > dropTolerance * initialNorm)) continue;
                basis.col(kept) = v / norm;
                ++kept;
            }
            return basis.leftCols(kept).eval();
        }

    public:
        RigidModeProjector() = default;

        RigidModeProjector(const Eigen::Ref<const Eigen::MatrixXd> & vertices,
                           const int nEdges,
                           const std::vector<char> & mask,
                           const Real nullspaceTolerance = 1e-12,
                           const Real dropTolerance = 1e-8)
        : nVertices_(static_cast<int>(vertices.rows())), nEdges_(nEdges),
          nDofs_(numberOfDofs(static_cast<int>(vertices.rows()), nEdges)), mask_(mask)
        {
            if(vertices.cols() != 3)
                throw std::invalid_argument("ShellEquilibrium::RigidModeProjector: vertices must be nVertices x 3");
            if(nEdges_ < 0)
                throw std::invalid_argument("ShellEquilibrium::RigidModeProjector: negative number of edges");
            if(mask_.empty()) mask_.assign(nDofs_, 0);
            if(static_cast<int>(mask_.size()) != nDofs_)
                throw std::invalid_argument("ShellEquilibrium::RigidModeProjector: mask length mismatch");

            if(nVertices_ == 0)
            {
                basis_.resize(nDofs_, 0);
                return;
            }

            const Eigen::Vector3d centroid = vertices.colwise().mean();
            Eigen::MatrixXd raw = Eigen::MatrixXd::Zero(nDofs_, 6);
            for(int i = 0; i < nVertices_; ++i)
            {
                const Real dx = vertices(i, 0) - centroid(0);
                const Real dy = vertices(i, 1) - centroid(1);
                const Real dz = vertices(i, 2) - centroid(2);

                raw(0 * nVertices_ + i, 0) = 1.0;
                raw(1 * nVertices_ + i, 1) = 1.0;
                raw(2 * nVertices_ + i, 2) = 1.0;
                raw(1 * nVertices_ + i, 3) = -dz; raw(2 * nVertices_ + i, 3) =  dy;
                raw(0 * nVertices_ + i, 4) =  dz; raw(2 * nVertices_ + i, 4) = -dx;
                raw(0 * nVertices_ + i, 5) = -dy; raw(1 * nVertices_ + i, 5) =  dx;
            }

            Eigen::MatrixXd modes(nDofs_, 6);
            int nModes = 0;
            for(int c = 0; c < 6; ++c)
            {
                const Real norm = raw.col(c).norm();
                if(!(norm > 0.0)) continue;
                modes.col(nModes) = raw.col(c) / norm;
                ++nModes;
            }
            modes.conservativeResize(nDofs_, nModes);

            int nConstrained = 0;
            for(int i = 0; i < nDofs_; ++i) if(mask_[i]) ++nConstrained;

            Eigen::MatrixXd admissible;
            if(nConstrained == 0 || nModes == 0)
            {
                admissible = modes;
            }
            else
            {
                Eigen::MatrixXd constrainedRows(nConstrained, nModes);
                int row = 0;
                for(int i = 0; i < nDofs_; ++i)
                    if(mask_[i]) constrainedRows.row(row++) = modes.row(i);

                const Eigen::MatrixXd gram = constrainedRows.transpose() * constrainedRows;
                const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigenSolver(gram);
                if(eigenSolver.info() != Eigen::Success)
                    throw std::runtime_error("ShellEquilibrium::RigidModeProjector: rigid-mode Gram eigensolve failed");

                Eigen::MatrixXd coefficients(nModes, nModes);
                int nAdmissible = 0;
                for(int c = 0; c < nModes; ++c)
                    if(eigenSolver.eigenvalues()(c) <= nullspaceTolerance)
                        coefficients.col(nAdmissible++) = eigenSolver.eigenvectors().col(c);
                coefficients.conservativeResize(nModes, nAdmissible);

                admissible = (nAdmissible > 0 ? Eigen::MatrixXd(modes * coefficients)
                                              : Eigen::MatrixXd(nDofs_, 0));
                for(int i = 0; i < nDofs_; ++i)
                    if(mask_[i]) admissible.row(i).setZero();
            }

            basis_ = orthonormalizeColumns(admissible, dropTolerance);
        }

        template<typename tMesh>
        static RigidModeProjector fromMesh(const tMesh & mesh,
                                           const Real nullspaceTolerance = 1e-12,
                                           const Real dropTolerance = 1e-8)
        {
            return RigidModeProjector(mesh.getCurrentConfiguration().getVertices(),
                                      mesh.getNumberOfEdges(),
                                      constrainedDofMask(mesh),
                                      nullspaceTolerance, dropTolerance);
        }

        void applyInPlace(Eigen::VectorXd & v) const
        {
            if(v.size() != nDofs_)
                throw std::invalid_argument("ShellEquilibrium::RigidModeProjector: vector length mismatch");

            for(int i = 0; i < nDofs_; ++i)
                if(mask_[i]) v(i) = 0.0;

            if(basis_.cols() > 0)
            {
                v.noalias() -= basis_ * (basis_.transpose() * v);
                v.noalias() -= basis_ * (basis_.transpose() * v);
            }
        }

        void operator()(Eigen::VectorXd & v) const { applyInPlace(v); }

        int numberOfRigidModes() const { return static_cast<int>(basis_.cols()); }
        int numberOfConstrainedDofs() const
        {
            int count = 0;
            for(int i = 0; i < nDofs_; ++i) if(mask_[i]) ++count;
            return count;
        }
        const Eigen::MatrixXd & basis() const { return basis_; }
        const std::vector<char> & mask() const { return mask_; }
        int nDofs() const { return nDofs_; }
        int nVertices() const { return nVertices_; }
        int nEdges() const { return nEdges_; }
    };
}

#endif /* ShellEquilibriumSolver_hpp */

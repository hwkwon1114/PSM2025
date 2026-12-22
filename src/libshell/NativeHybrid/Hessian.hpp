#ifndef SHELL_NATIVE_HESSIAN_HPP
#define SHELL_NATIVE_HESSIAN_HPP

// Exact analytic Hessian of the bilayer SVK non-Euclidean discrete-shell energy,
// using TinyAD forward-mode autodiff with 9-DOF stretching/height lifting, 12-DOF
// local dihedral differentiation, fused single-pass bilayer quadratic evaluation,
// reusable CSC sparsity pattern caching, and deterministic parallel assembly.
//
// DOF layout: global index of vertex k coord d is d*nV + k; edge director e is 3*nV + e.
// Per-face 21-DOF stencil: [v0 v1 v2 | opp(e0) opp(e1) opp(e2) | phi0 phi1 phi2].
// Supports isotropic Saint Venant-Kirchhoff bilayer elasticity (Material_Isotropic).

#include "common.hpp"
#include <TinyAD/Scalar.hh>
#include <Eigen/Sparse>
#include <cmath>
#include <stdexcept>
#include <vector>
#include <array>
#include <algorithm>
#include <memory>
#include <exception>
#ifdef _OPENMP
#include <omp.h>
#endif

template<typename tMesh>
class NativeHybridHessian_Bilayer
{
    const Real E, nu, h;
    struct FaceTopologyCache
    {
        int ownIdx[3] = {0, 0, 0};
        bool interior[3] = {false, false, false};
        int sgn[3] = {1, 1, 1};
        int eIdx[3] = {0, 0, 0};
        int oppGlobal[3] = {-1, -1, -1};
        int nbrMap[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
    };
    struct CachedLayerMetric
    {
        Eigen::Matrix2d abar = Eigen::Matrix2d::Zero();
        Eigen::Matrix2d abar_inv = Eigen::Matrix2d::Zero();
        double area = 0.0;
        // Symmetric 3x3 isotropic SVK quadratic matrix in basis (x11, x12, x22):
        // x^T M y = c1 * tr(abar^-1 X) tr(abar^-1 Y) + c2 * tr(abar^-1 X abar^-1 Y).
        Eigen::Matrix3d M = Eigen::Matrix3d::Zero();
        Eigen::Vector3d sbar = Eigen::Vector3d::Zero();
        bool valid = false;
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    };
    struct FusedFaceMetric
    {
        // Combined top + bottom bilayer weights for bending and mixed terms.
        Eigen::Matrix3d C_bb = Eigen::Matrix3d::Zero();
        Eigen::Matrix3d C_ab = Eigen::Matrix3d::Zero();
        bool valid = false;
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    };
    struct Pattern
    {
        const tMesh* mesh = nullptr;
        Eigen::MatrixXi F, F2E, E2F;
        std::vector<char> bc;
        std::vector<std::array<int, 21>> stencil;
        std::vector<FaceTopologyCache> faceTopo;
        std::vector<CachedLayerMetric, Eigen::aligned_allocator<CachedLayerMetric>> metricsBot, metricsTop;
        std::vector<FusedFaceMetric, Eigen::aligned_allocator<FusedFaceMetric>> fusedMetrics;
        // CSC valuePtr offsets in face/r/c order; -1 denotes a masked DOF.
        std::vector<std::array<int, 21 * 21>> offsets;
        std::vector<int> bcDiagonalOffsets;
        Eigen::SparseMatrix<double> structure;
    };
    std::unique_ptr<Pattern> pattern_;
    int cacheBuilds_ = 0;
    const int assemblyThreads_;
    int lastAssemblyThreads_ = 1;
    // Scratch buffers reused across assemblies (~35.5 MiB for 10,560 faces).
    // Not externally reentrant.
    std::vector<std::array<double, 21 * 21>> faceHessians_;
    std::vector<std::exception_ptr> errors_;

    static void fillLayerMetric(const Eigen::Matrix2d & abar, const Real c1, const Real c2, CachedLayerMetric & m)
    {
        m.abar = abar;
        m.abar_inv = abar.inverse();
        m.area = 0.5 * std::sqrt(abar.determinant());
        const double p = m.abar_inv(0, 0);
        const double q = m.abar_inv(0, 1);
        const double r = m.abar_inv(1, 1);
        const Eigen::Vector3d t(p, 2.0 * q, r);
        Eigen::Matrix3d G;
        G << p * p,       2.0 * p * q,           q * q,
             2.0 * p * q, 2.0 * (q * q + p * r), 2.0 * q * r,
             q * q,       2.0 * q * r,           r * r;
        m.M = c1 * (t * t.transpose()) + c2 * G;
        m.sbar << abar(0, 0), abar(0, 1), abar(1, 1);
        m.valid = true;
    }

    // Per-face elastic energy using cached topology and rest-metric data.
    template<typename ADouble>
    ADouble computeFaceEnergyAD(
        const Eigen::Ref<const Eigen::MatrixXd> & V,
        const Eigen::Ref<const Eigen::VectorXd> & phi,
        const Eigen::Matrix2d & bbar,
        const FaceTopologyCache & ft,
        const CachedLayerMetric & mb,
        const CachedLayerMetric & mt,
        const FusedFaceMetric & fm) const
    {
        static_assert(ADouble::k_ == 21 && !ADouble::truncated_hessian_);
        using AD9 = TinyAD::Double<9, ADouble::with_hessian_>;
        using AD12 = TinyAD::Double<12, ADouble::with_hessian_>;
        using Vec3_9 = Eigen::Matrix<AD9, 3, 1>;
        using Vec3_12 = Eigen::Matrix<AD12, 3, 1>;

        const Real c1       = 0.5 * E * nu / (1.0 - nu * nu); // getStVenantFactor1()
        const Real c2       = 0.5 * E / (1.0 + nu);           // getStVenantFactor2()
        const Real h_aa     = 0.5 * h / 4.0;                  // bilayer compute_h_aa (half)
        const Real h_ab_bot = +h * h / 8.0;                   // bilayer compute_h_ab (bottom)
        const Real h_ab_top = -h * h / 8.0;                   // bilayer compute_h_ab (top)

        Eigen::Matrix<double, 21, 1> x0;
        x0.setZero();
        x0.segment<3>(0) = V.row(ft.ownIdx[0]).transpose();
        x0.segment<3>(3) = V.row(ft.ownIdx[1]).transpose();
        x0.segment<3>(6) = V.row(ft.ownIdx[2]).transpose();
        for(int i = 0; i < 3; ++i)
            if(ft.interior[i]) x0.segment<3>(9 + 3 * i) = V.row(ft.oppGlobal[i]).transpose();
        x0(18) = phi(ft.eIdx[0]);
        x0(19) = phi(ft.eIdx[1]);
        x0(20) = phi(ft.eIdx[2]);

        // Compute first fundamental form (aF11, aF12, aF22), triangle heights,
        // and centered bilayer stretching energy in 9-DOF AD on [v0, v1, v2].
        const Eigen::Matrix<AD9, 9, 1> v9 = AD9::make_active(x0.template head<9>());
        const Vec3_9 v0 = v9.template segment<3>(0);
        const Vec3_9 v1 = v9.template segment<3>(3);
        const Vec3_9 v2 = v9.template segment<3>(6);

        const Vec3_9 e0 = v1 - v0;
        const Vec3_9 e1 = v2 - v1;
        const Vec3_9 e2 = v0 - v2;

        const AD9 dbl_area = e2.cross(e0).norm();
        const AD9 height0_9 = dbl_area / e0.norm();
        const AD9 height1_9 = dbl_area / e1.norm();
        const AD9 height2_9 = dbl_area / e2.norm();

        const AD9 aF[3] = {e1.dot(e1), e1.dot(e2), e2.dot(e2)};

        auto layerStretch9 = [&](const CachedLayerMetric & m) -> AD9
        {
            const double ai11 = m.abar_inv(0, 0);
            const double ai12 = m.abar_inv(0, 1);
            const double ai22 = m.abar_inv(1, 1);
            const AD9 Ea11 = ai11 * aF[0] + ai12 * aF[1] - 1.0;
            const AD9 Ea12 = ai11 * aF[1] + ai12 * aF[2];
            const AD9 Ea21 = ai12 * aF[0] + ai22 * aF[1];
            const AD9 Ea22 = ai12 * aF[1] + ai22 * aF[2] - 1.0;
            const AD9 tr_a = Ea11 + Ea22;
            const AD9 trsq_a = Ea11 * Ea11 + 2.0 * Ea12 * Ea21 + Ea22 * Ea22;
            return (h_aa * m.area) * (c1 * tr_a * tr_a + c2 * trsq_a);
        };
        const AD9 e_stretch = layerStretch9(mb) + layerStretch9(mt);

        auto lift9 = [](const AD9 & a) -> ADouble
        {
            typename ADouble::GradType g = ADouble::GradType::Zero();
            g.template head<9>() = a.grad;
            typename ADouble::HessType H = ADouble::HessType::Zero();
            if constexpr (ADouble::with_hessian_)
                H.template topLeftCorner<9, 9>() = a.Hess;
            return ADouble::known_derivatives(a.val, g, H);
        };

        auto makePhi = [](double val, int idx) -> ADouble
        {
            typename ADouble::GradType g = ADouble::GradType::Zero();
            g(idx) = 1.0;
            typename ADouble::HessType H = ADouble::HessType::Zero();
            return ADouble::known_derivatives(val, g, H);
        };

        const ADouble height0 = lift9(height0_9);
        const ADouble height1 = lift9(height1_9);
        const ADouble height2 = lift9(height2_9);

        // Each signed dihedral depends only on the own face (9 DOFs) and one neighbor's
        // opposite vertex (3 DOFs); lift its exact local derivatives back to the 21-DOF stencil.
        ADouble theta[3];
        for(int i = 0; i < 3; ++i)
        {
            if(!ft.interior[i]) { theta[i] = ADouble(0.0); continue; }
            Eigen::Matrix<double, 12, 1> local;
            local.template head<9>() = x0.template head<9>();
            local.template tail<3>() = x0.template segment<3>(9 + 3 * i);
            const Eigen::Matrix<AD12, 12, 1> z = AD12::make_active(local);
            const Vec3_12 w0 = z.template segment<3>(0), w1 = z.template segment<3>(3), w2 = z.template segment<3>(6);
            const Vec3_12 a0 = w1 - w0, a1 = w2 - w1, a2 = w0 - w2;
            const Vec3_12 ownUnnorm = a2.cross(a0);
            const Vec3_12 ownNormal = ownUnnorm / ownUnnorm.norm();
            auto pick = [&](int k) -> Vec3_12 {
                const int tag = ft.nbrMap[i][k];
                if(tag == 0) return w0;
                if(tag == 1) return w1;
                if(tag == 2) return w2;
                return Vec3_12(z.template tail<3>());
            };
            const Vec3_12 nb0 = pick(0), nb1 = pick(1), nb2 = pick(2);
            const Vec3_12 neighborUnnorm = (nb0 - nb2).cross(nb1 - nb0);
            const Vec3_12 neighborNormal = neighborUnnorm / neighborUnnorm.norm();
            const Vec3_12 ownEdges[3] = {a0, a1, a2};
            const Vec3_12 edgeHat = ownEdges[i] / ownEdges[i].norm();
            const AD12 angle = atan2((ownNormal.cross(neighborNormal)).dot(edgeHat), ownNormal.dot(neighborNormal));
            typename ADouble::GradType grad = ADouble::GradType::Zero();
            grad.template head<9>() = angle.grad.template head<9>();
            grad.template segment<3>(9 + 3 * i) = angle.grad.template tail<3>();
            typename ADouble::HessType hess = ADouble::HessType::Zero();
            if constexpr (ADouble::with_hessian_)
            {
                hess.template topLeftCorner<9, 9>() = angle.Hess.template topLeftCorner<9, 9>();
                hess.template block<9, 3>(0, 9 + 3 * i) = angle.Hess.template block<9, 3>(0, 9);
                hess.template block<3, 9>(9 + 3 * i, 0) = angle.Hess.template block<3, 9>(9, 0);
                hess.template block<3, 3>(9 + 3 * i, 9 + 3 * i) = angle.Hess.template bottomRightCorner<3, 3>();
            }
            theta[i] = ADouble::known_derivatives(angle.val, grad, hess);
        }

        const ADouble alpha0 = 0.5 * theta[0] + double(ft.sgn[0]) * makePhi(x0(18), 18);
        const ADouble alpha1 = 0.5 * theta[1] + double(ft.sgn[1]) * makePhi(x0(19), 19);
        const ADouble alpha2 = 0.5 * theta[2] + double(ft.sgn[2]) * makePhi(x0(20), 20);

        const ADouble n2_dot_e1 =  height2 * sin(alpha2);
        const ADouble n0_dot_e1 = -height0 * sin(alpha0);
        const ADouble n0_dot_e2 = -n0_dot_e1;
        const ADouble n1_dot_e2 = -height1 * sin(alpha1);

        const ADouble d[3] = {
            2.0 * (n0_dot_e1 - n2_dot_e1) - bbar(0, 0),
           -2.0 * n0_dot_e1 - bbar(0, 1),
            2.0 * (n1_dot_e2 - n0_dot_e2) - bbar(1, 1)
        };

        // Single fused bilayer quadratic evaluation over (aF, d) using precomputed
        // combined isotropic metric coefficients C_bb and C_ab.
        // m0 is evaluated in centered form (s0 - sbar_L) to prevent cancellation.
        const Eigen::Vector3d s0(aF[0].val, aF[1].val, aF[2].val);
        const Eigen::Vector3d d0(d[0].val, d[1].val, d[2].val);
        const Eigen::Vector3d m0 = (h_ab_bot * mb.area) * (mb.M * (s0 - mb.sbar))
                                 + (h_ab_top * mt.area) * (mt.M * (s0 - mt.sbar));
        const Eigen::Vector3d gd = 2.0 * (fm.C_bb * d0) + m0;
        const Eigen::Vector3d gs = fm.C_ab * d0;

        const double val = e_stretch.val + d0.dot(fm.C_bb * d0) + m0.dot(d0);
        typename ADouble::GradType grad = gd(0) * d[0].grad + gd(1) * d[1].grad + gd(2) * d[2].grad;
        grad.template head<9>() += e_stretch.grad
                                + gs(0) * aF[0].grad + gs(1) * aF[1].grad + gs(2) * aF[2].grad;

        typename ADouble::HessType hess = ADouble::HessType::Zero();
        if constexpr (ADouble::with_hessian_)
        {
            hess = gd(0) * d[0].Hess + gd(1) * d[1].Hess + gd(2) * d[2].Hess;
            hess.template topLeftCorner<9, 9>() += e_stretch.Hess
                + gs(0) * aF[0].Hess + gs(1) * aF[1].Hess + gs(2) * aF[2].Hess;

            Eigen::Matrix<double, 21, 3> Jd;
            Jd.col(0) = d[0].grad;
            Jd.col(1) = d[1].grad;
            Jd.col(2) = d[2].grad;
            hess += 2.0 * (Jd * fm.C_bb) * Jd.transpose();

            Eigen::Matrix<double, 9, 3> Js;
            Js.col(0) = aF[0].grad;
            Js.col(1) = aF[1].grad;
            Js.col(2) = aF[2].grad;
            const Eigen::Matrix<double, 9, 21> cross = (Js * fm.C_ab) * Jd.transpose();
            hess.template topRows<9>() += cross;
            hess.template leftCols<9>() += cross.transpose();
        }
        return ADouble::known_derivatives(val, grad, hess);
    }

    std::vector<char> constrainedDofMask(const tMesh & mesh) const
    {
        const int nV = mesh.getNumberOfVertices();
        const int nE = mesh.getNumberOfEdges();
        const int nD = 3 * nV + nE;
        std::vector<char> mask(nD, 0);

        const auto & bc = mesh.getBoundaryConditions();
        const auto vertices_bc = bc.getVertexBoundaryConditions();
        const auto edges_bc    = bc.getEdgeBoundaryConditions();

        if(vertices_bc.rows() == nV && vertices_bc.cols() == 3)
            for(int i = 0; i < nV; ++i)
                for(int j = 0; j < 3; ++j)
                    if(vertices_bc(i, j)) mask[j * nV + i] = 1;

        if(edges_bc.size() == nE)
            for(int e = 0; e < nE; ++e)
                if(edges_bc(e)) mask[3 * nV + e] = 1;

        return mask;
    }

    void initializePattern(
        tMesh & mesh,
        const Eigen::Ref<const Eigen::MatrixXi> & F,
        const Eigen::Ref<const Eigen::MatrixXi> & F2E,
        const Eigen::Ref<const Eigen::MatrixXi> & E2F,
        const std::vector<char> & mask)
    {
        auto next = std::make_unique<Pattern>();
        next->mesh = &mesh; next->F = F; next->F2E = F2E; next->E2F = E2F; next->bc = mask;
        const int nv = mesh.getNumberOfVertices(), nd = nDofs(mesh), nf = mesh.getNumberOfFaces();
        next->stencil.resize(nf);
        next->faceTopo.resize(nf);
        next->metricsBot.resize(nf);
        next->metricsTop.resize(nf);
        next->fusedMetrics.resize(nf);

        std::vector<Eigen::Triplet<double>> trips;
        trips.reserve(std::size_t(nf) * 21 * 21);
        for(int f = 0; f < nf; ++f)
        {
            auto & g = next->stencil[f];
            auto & ft = next->faceTopo[f];
            const int own[3] = {F(f, 0), F(f, 1), F(f, 2)};
            for(int a = 0; a < 3; ++a)
            {
                ft.ownIdx[a] = own[a];
                for(int d = 0; d < 3; ++d) g[3 * a + d] = d * nv + own[a];
            }
            for(int i = 0; i < 3; ++i)
            {
                const int edge = F2E(f, i), fa = E2F(edge, 0), fb = E2F(edge, 1);
                ft.eIdx[i] = edge;
                ft.sgn[i] = (fa == f ? +1 : -1);
                int opp = -1;
                if(fa >= 0 && fb >= 0)
                {
                    ft.interior[i] = true;
                    const int other = fa == f ? fb : fa;
                    for(int k = 0; k < 3; ++k)
                    {
                        const int v = F(other, k);
                        if(v == own[0])      ft.nbrMap[i][k] = 0;
                        else if(v == own[1]) ft.nbrMap[i][k] = 1;
                        else if(v == own[2]) ft.nbrMap[i][k] = 2;
                        else { ft.nbrMap[i][k] = 3; opp = v; }
                    }
                    if(opp < 0) throw std::invalid_argument("invalid face neighbor in cached Hessian");
                }
                else
                {
                    ft.interior[i] = false;
                }
                ft.oppGlobal[i] = opp;
                for(int d = 0; d < 3; ++d) g[9 + 3 * i + d] = opp < 0 ? -1 : d * nv + opp;
                g[18 + i] = 3 * nv + edge;
            }
            for(int r = 0; r < 21; ++r)
            {
                if(g[r] < 0 || mask[g[r]]) continue;
                for(int c = 0; c < 21; ++c)
                    if(g[c] >= 0 && !mask[g[c]]) trips.emplace_back(g[r], g[c], 1.0);
            }
        }
        for(int i = 0; i < nd; ++i) if(mask[i]) trips.emplace_back(i, i, 1.0);
        next->structure.resize(nd, nd);
        next->structure.setFromTriplets(trips.begin(), trips.end());
        next->structure.makeCompressed();

        const int * outer = next->structure.outerIndexPtr();
        const int * inner = next->structure.innerIndexPtr();
        auto offset = [&](int row, int col) {
            const int * p = std::lower_bound(inner + outer[col], inner + outer[col + 1], row);
            if(p == inner + outer[col + 1] || *p != row)
                throw std::logic_error("cached Hessian pattern lookup failed");
            return int(p - inner);
        };
        next->offsets.resize(nf);
        for(int f = 0; f < nf; ++f)
        {
            auto & dest = next->offsets[f]; dest.fill(-1);
            const auto & g = next->stencil[f];
            for(int r = 0; r < 21; ++r)
            {
                if(g[r] < 0 || mask[g[r]]) continue;
                for(int c = 0; c < 21; ++c)
                    if(g[c] >= 0 && !mask[g[c]]) dest[21 * r + c] = offset(g[r], g[c]);
            }
        }
        for(int i = 0; i < nd; ++i) if(mask[i]) next->bcDiagonalOffsets.push_back(offset(i, i));
        pattern_ = std::move(next);
        ++cacheBuilds_;
    }

public:
    NativeHybridHessian_Bilayer(const Real E_, const Real nu_, const Real h_, const int assemblyThreads = 1)
    : E(E_), nu(nu_), h(h_), assemblyThreads_(assemblyThreads)
    {
        if(assemblyThreads < 1) throw std::invalid_argument("Hessian assembly threads must be positive");
#ifndef _OPENMP
        if(assemblyThreads != 1) throw std::invalid_argument("parallel Hessian requires OpenMP");
#endif
    }
    int cacheBuilds() const { return cacheBuilds_; }
    int assemblyThreads() const { return assemblyThreads_; }
    int lastAssemblyThreads() const { return lastAssemblyThreads_; }

    // Mark per-face rest-metric caches stale while preserving the CSC sparsity pattern.
    void invalidateMetrics()
    {
        if(!pattern_) return;
        for(auto & mb : pattern_->metricsBot) mb.valid = false;
        for(auto & mt : pattern_->metricsTop) mt.valid = false;
        for(auto & fm : pattern_->fusedMetrics) fm.valid = false;
    }

    int nDofs(const tMesh & mesh) const
    { return 3 * mesh.getNumberOfVertices() + mesh.getNumberOfEdges(); }

    // Full sparse exact Hessian; deterministic face/r/c CSC scatter.
    Eigen::SparseMatrix<double> assembleHessian(tMesh & mesh)
    {
        mesh.updateDeformedConfiguration();
        const int nf = mesh.getNumberOfFaces();
        const auto & topo = mesh.getTopology();
        const Eigen::Ref<const Eigen::MatrixXi> F = topo.getFace2Vertices(), F2E = topo.getFace2Edges(), E2F = topo.getEdge2Faces();
        const std::vector<char> mask = constrainedDofMask(mesh);
        if(!pattern_) initializePattern(mesh, F, F2E, E2F, mask);

        auto & cache = *pattern_;
        const auto same = [](const Eigen::MatrixXi & a, const Eigen::Ref<const Eigen::MatrixXi> & b) {
            return a.rows() == b.rows() && a.cols() == b.cols() && (a.array() == b.array()).all();
        };
        if(cache.mesh != &mesh || cache.structure.rows() != nDofs(mesh) ||
           cache.stencil.size() != std::size_t(nf) || cache.bc != mask ||
           !same(cache.F, F) || !same(cache.F2E, F2E) || !same(cache.E2F, E2F))
            throw std::invalid_argument("cached Hessian topology or constraint mask changed");

        const Eigen::Ref<const Eigen::MatrixXd> V = mesh.getCurrentConfiguration().getVertices();
        const Eigen::Ref<const Eigen::VectorXd> phi = mesh.getCurrentConfiguration().getEdgeDirectors();
        const tVecMat2d & abB = mesh.getRestConfiguration().template getFirstFundamentalForms<bottom>();
        const tVecMat2d & abT = mesh.getRestConfiguration().template getFirstFundamentalForms<top>();
        const tVecMat2d & bbars = mesh.getRestConfiguration().getSecondFundamentalForms();

        const Real c1       = 0.5 * E * nu / (1.0 - nu * nu);
        const Real c2       = 0.5 * E / (1.0 + nu);
        const Real h_bb     = 0.5 * h * h * h / 12.0;
        const Real h_ab_bot = +h * h / 8.0;
        const Real h_ab_top = -h * h / 8.0;

        for(int f = 0; f < nf; ++f)
        {
            bool changed = false;
            auto & mb = cache.metricsBot[f];
            if(!mb.valid || mb.abar != abB[f]) { fillLayerMetric(abB[f], c1, c2, mb); changed = true; }
            auto & mt = cache.metricsTop[f];
            if(!mt.valid || mt.abar != abT[f]) { fillLayerMetric(abT[f], c1, c2, mt); changed = true; }
            auto & fm = cache.fusedMetrics[f];
            if(changed || !fm.valid)
            {
                fm.C_bb = (h_bb * mb.area) * mb.M + (h_bb * mt.area) * mt.M;
                fm.C_ab = (h_ab_bot * mb.area) * mb.M + (h_ab_top * mt.area) * mt.M;
                fm.valid = true;
            }
        }

        if(faceHessians_.size() != std::size_t(nf)) faceHessians_.resize(nf);
        if(errors_.size() != std::size_t(nf)) errors_.resize(nf);

        using ADouble = TinyAD::Double<21>;
        lastAssemblyThreads_ = 1;
        bool hasError = false;

#ifdef _OPENMP
#pragma omp parallel num_threads(assemblyThreads_) if(assemblyThreads_ > 1)
        {
#pragma omp single
            lastAssemblyThreads_ = omp_get_num_threads();
#pragma omp for schedule(static)
            for(int f = 0; f < nf; ++f)
            {
                try
                {
                    const ADouble e = computeFaceEnergyAD<ADouble>(
                        V, phi, bbars[f], cache.faceTopo[f],
                        cache.metricsBot[f], cache.metricsTop[f], cache.fusedMetrics[f]);
                    for(int r = 0; r < 21; ++r)
                        for(int c = 0; c < 21; ++c)
                            faceHessians_[f][21 * r + c] = e.Hess(r, c);
                }
                catch(...)
                {
                    errors_[f] = std::current_exception();
#pragma omp atomic write
                    hasError = true;
                }
            }
        }
#else
        for(int f = 0; f < nf; ++f)
        {
            const ADouble e = computeFaceEnergyAD<ADouble>(
                V, phi, bbars[f], cache.faceTopo[f],
                cache.metricsBot[f], cache.metricsTop[f], cache.fusedMetrics[f]);
            for(int r = 0; r < 21; ++r)
                for(int c = 0; c < 21; ++c)
                    faceHessians_[f][21 * r + c] = e.Hess(r, c);
        }
#endif
        if(hasError)
        {
            std::exception_ptr firstError;
            for(auto & error : errors_)
            {
                if(error)
                {
                    if(!firstError) firstError = error;
                    error = nullptr;
                }
            }
            if(firstError) std::rethrow_exception(firstError);
        }

        // Exact serial face/r/c addition order for thread-count-independent CSC values.
        Eigen::SparseMatrix<double> H = cache.structure;
        std::fill_n(H.valuePtr(), H.nonZeros(), 0.0);
        for(int f = 0; f < nf; ++f)
            for(int j = 0; j < 21 * 21; ++j)
            {
                const int k = cache.offsets[f][j];
                if(k >= 0) H.valuePtr()[k] += faceHessians_[f][j];
            }
        for(int k : cache.bcDiagonalOffsets) H.valuePtr()[k] = 1.0;
        return H;
    }
};

#endif

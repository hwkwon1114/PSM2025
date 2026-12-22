//
//  GrowthHelper.hpp
//  Elasticity
//
//  Created by Wim van Rees on 8/17/16.
//  Copyright © 2016 Wim van Rees. All rights reserved.
//

#ifndef GrowthHelper_hpp
#define GrowthHelper_hpp

#include "common.hpp"

#include <Eigen/Eigenvalues>
#include <cmath>
#include <limits>
#include <stdexcept>

enum class GrowthMetricUpdate
{
    Multiplicative,
    RecursiveLinearized,
    ReferenceAdditiveLinearized
};

template<typename tMesh>
struct GrowthHelper
{
    // Applies an incremental orthotropic growth tensor G(theta, g1, g2) in the flat
    // material coordinate plane (u,v) to the target first fundamental form (abar) of
    // a triangle face in the discrete edge basis {e1 = v2-v1, e2 = v0-v2}.
    static void updateAbarWithMaterialGrowthIncrement(
        const Eigen::Ref<const Eigen::MatrixXd> materialCoordinates,
        const Eigen::Ref<const Eigen::MatrixXi> face2vertices,
        const int face_idx,
        const Real materialAngle,
        const Real growth_1,
        const Real growth_2,
        Eigen::Matrix2d & aform,
        const GrowthMetricUpdate update = GrowthMetricUpdate::Multiplicative)
    {
        if(materialCoordinates.cols() < 2)
            throw std::runtime_error(
                "GrowthHelper::updateAbarWithMaterialGrowthIncrement: "
                "materialCoordinates must have at least 2 columns.");

        if(face_idx < 0 || face_idx >= face2vertices.rows())
            throw std::runtime_error(
                "GrowthHelper::updateAbarWithMaterialGrowthIncrement: "
                "face index out of range.");

        if(1.0 + growth_1 <= 0.0 || 1.0 + growth_2 <= 0.0)
            throw std::runtime_error(
                "GrowthHelper::updateAbarWithMaterialGrowthIncrement: "
                "incremental stretch ratio must remain positive.");

        const int i0 = face2vertices(face_idx, 0);
        const int i1 = face2vertices(face_idx, 1);
        const int i2 = face2vertices(face_idx, 2);

        if(i0 < 0 || i1 < 0 || i2 < 0 ||
           i0 >= materialCoordinates.rows() ||
           i1 >= materialCoordinates.rows() ||
           i2 >= materialCoordinates.rows())
            throw std::runtime_error(
                "GrowthHelper::updateAbarWithMaterialGrowthIncrement: "
                "vertex index out of range.");

        Eigen::Matrix2d Dm;
        // Match TriangleInfo's aform basis: e1 = v2-v1, e2 = v0-v2.
        Dm.col(0) =
            materialCoordinates.row(i2).head<2>().transpose() -
            materialCoordinates.row(i1).head<2>().transpose();
        Dm.col(1) =
            materialCoordinates.row(i0).head<2>().transpose() -
            materialCoordinates.row(i2).head<2>().transpose();

        const Real scale = Dm.col(0).norm() * Dm.col(1).norm();
        if(scale <= std::numeric_limits<Real>::epsilon() ||
           std::abs(Dm.determinant()) <= 1e-12 * scale)
            throw std::runtime_error(
                "GrowthHelper::updateAbarWithMaterialGrowthIncrement: "
                "singular/degenerate material triangle.");

        const Real c = std::cos(materialAngle);
        const Real s = std::sin(materialAngle);
        Eigen::Matrix2d R;
        R << c, -s,
             s,  c;

        Eigen::Matrix2d L = Eigen::Matrix2d::Zero();
        L(0, 0) = 1.0 + growth_1;
        L(1, 1) = 1.0 + growth_2;

        const Eigen::Matrix2d G = R * L * R.transpose();
        const Eigen::Matrix2d T = Dm.inverse() * G * Dm;
        const Eigen::Matrix2d Tdelta = T - Eigen::Matrix2d::Identity();

        if(update == GrowthMetricUpdate::Multiplicative)
            aform = T.transpose() * aform * T;
        else if(update == GrowthMetricUpdate::RecursiveLinearized)
            aform += Tdelta.transpose() * aform + aform * Tdelta;
        else
        {
            const Eigen::Matrix2d a0 = Dm.transpose() * Dm;
            aform += Tdelta.transpose() * a0 + a0 * Tdelta;
        }
        aform = 0.5 * (aform + aform.transpose());

        Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> eig(aform);
        if(eig.info() != Eigen::Success || eig.eigenvalues().minCoeff() <= 0.0)
            throw std::runtime_error(
                "GrowthHelper::updateAbarWithMaterialGrowthIncrement: "
                "updated target metric is not positive definite.");
    }
};

#endif /* GrowthHelper_hpp */

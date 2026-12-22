//
//  CombinedOperator_Parametric.hpp
//  Elasticity
//
//  Created by Wim van Rees on 1/6/17.
//  Copyright © 2017 Wim van Rees. All rights reserved.
//

#ifndef CombinedOperator_Parametric_hpp
#define CombinedOperator_Parametric_hpp

#include "common.hpp"
#include "EnergyOperator.hpp"
#include "MaterialProperties.hpp"
#include <array>

/**
 * @brief Computes the isotropic SVK elastic energy and gradient for a monolayer or bilayer
 * @tparam tMesh Type of the mesh
 * @tparam tMaterialType Material model (Material_Isotropic)
 * @tparam layer The layer of the mesh (bottom or top)
 */
template<typename tMesh, typename tMaterialType = Material_Isotropic, MeshLayer layer = bottom>
class CombinedOperator_Parametric : public EnergyOperator_DCS<tMesh>
{
    template<typename, typename, MeshLayer> friend class CombinedOperator_Parametric;
public:
    using EnergyOperator_DCS<tMesh>::compute;
    typedef typename tMesh::tCurrentConfigData tCurrentConfigData;

    struct CachedRestMetric
    {
        Eigen::Matrix2d aform_bar;
        Eigen::Matrix2d aform_bar_inv;
        Real area = 0;
        bool valid = false;
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    };
    typedef std::vector<CachedRestMetric, Eigen::aligned_allocator<CachedRestMetric>> tCachedRestMetrics;

protected:
    const MaterialProperties<tMaterialType> & material_properties;
    mutable Real lastEnergy_aa;
    mutable Real lastEnergy_bb;
    mutable Real lastEnergy_ab;
    mutable tCachedRestMetrics cached_rest_metrics;
    mutable Eigen::MatrixXd per_face_gradients_buffer;
    mutable std::vector<std::array<Real, 6>> per_face_energies_buffer;

    Real computeAll(const tMesh & mesh, Eigen::Ref<Eigen::MatrixXd> gradient_vertices, Eigen::Ref<Eigen::VectorXd> gradient_edges, const bool computeGradient) const override;

public:
    CombinedOperator_Parametric(const MaterialProperties<tMaterialType> & material_properties):
    EnergyOperator_DCS<tMesh>(),
    material_properties(material_properties),
    lastEnergy_aa(0),
    lastEnergy_bb(0),
    lastEnergy_ab(0)
    {}

    virtual void addEnergy(std::vector<std::pair<std::string, Real>> & out) const override
    {
        std::string prefix;
        switch(layer)
        {
            case bottom : prefix = "bottom"; break;
            case top    : prefix = "top"; break;
            default     : std::cout << "no valid layer given\n";
        }

        out.push_back(std::make_pair(prefix + "stretching_aa", lastEnergy_aa));
        out.push_back(std::make_pair(prefix + "bending_bb", lastEnergy_bb));
        out.push_back(std::make_pair(prefix + "mixed_ab", lastEnergy_ab));
    }

    bool tryComputeFusedPair(const tMesh & mesh, const EnergyOperator<tMesh> * second, Eigen::Ref<Eigen::VectorXd> gradient, const bool computeGradient, Real & energyOut) const override;

    Real getLastStretchingEnergy() const { return lastEnergy_aa; }
    Real getLastBendingEnergy() const    { return lastEnergy_bb; }
    Real getLastABEnergy() const         { return lastEnergy_ab; }
};

#endif /* CombinedOperator_Parametric_hpp */

//
//  MaterialProperties.hpp
//  Elasticity
//
//  Created by Wim van Rees on 1/6/17.
//  Copyright © 2017 Wim van Rees. All rights reserved.
//

#ifndef MaterialProperties_h
#define MaterialProperties_h

#include "common.hpp"

struct Material_Isotropic
{
    Real Young; // we need to change Young in the inverse-design growth process where we use Young as design parameter
    const Real Poisson;
    Real thickness; // we need to change thickness in Derivative_FD_Inverse::computeGradient_thickness
    const Real density;

    Material_Isotropic(const Real Y, const Real P, const Real t, const Real rho = -1):
    Young(Y),
    Poisson(P),
    thickness(t),
    density(rho)
    {}

    Real getThickness() const
    {
        return thickness;
    }

    Real getDensity() const
    {
        return density;
    }

    Real getYoung() const
    {
        return Young;
    }

    Real getStVenantFactor1() const
    {
        return 0.5 * Young*Poisson/(1.0-Poisson*Poisson); // alpha/2
    }

    Real getStVenantFactor2() const
    {
        return  0.5 * Young/(1.0+Poisson); // beta
    }
};

template<typename tMaterialType>
struct MaterialProperties
{
    virtual tMaterialType getFaceMaterial(const int face_idx) const = 0;
};


struct MaterialProperties_Iso_Constant : MaterialProperties<Material_Isotropic>
{
    typedef Material_Isotropic tMaterialType;
    Material_Isotropic material; // only one for the entire mesh

    MaterialProperties_Iso_Constant(const Real Y, const Real P, const Real t, const Real rho = -1):
    material(Y, P, t, rho)
    {}

    Material_Isotropic getFaceMaterial(const int ) const
    {
        return material;
    }
};

struct MaterialProperties_Iso_Array : MaterialProperties<Material_Isotropic>
{
    typedef Material_Isotropic tMaterialType;
    std::vector<Material_Isotropic> materials;


    MaterialProperties_Iso_Array(const Real E_in, const Real P_in, const Eigen::VectorXd & t_in)
    {
        const int nFaces = t_in.rows();
        materials.reserve(nFaces);
        for(int i=0;i<nFaces;++i)
            materials.emplace_back(E_in, P_in, t_in(i));
    }

    MaterialProperties_Iso_Array(const Eigen::VectorXd & E_in, const Real P_in, const Eigen::VectorXd & t_in)
    {
        const int nFaces = t_in.rows();
        assert(E_in.rows() == nFaces);

        materials.reserve(nFaces);
        for(int i=0;i<nFaces;++i)
            materials.emplace_back(E_in(i), P_in, t_in(i));
    }

    MaterialProperties_Iso_Array(const Eigen::VectorXd & E_in, const Real P_in, const Real t_in)
    {
        const int nFaces = E_in.rows();

        materials.reserve(nFaces);
        for(int i=0;i<nFaces;++i)
            materials.emplace_back(E_in(i), P_in, t_in);
    }

    MaterialProperties_Iso_Array(const Eigen::VectorXd & E_in, const Real P_in, const Real t_in, const Eigen::VectorXd & rho_in)
    {
        const int nFaces = E_in.rows();

        materials.reserve(nFaces);
        for(int i=0;i<nFaces;++i)
            materials.emplace_back(E_in(i), P_in, t_in, rho_in(i));
    }

    Material_Isotropic getFaceMaterial(const int face_idx) const
    {
        return materials[face_idx];
    }
};

#endif /* MaterialProperties_h */

//
//  CombinedOperator_Parametric.cpp
//  Elasticity
//
//  Created by Wim van Rees on 1/6/17.
//  Copyright © 2017 Wim van Rees. All rights reserved.
//

#include "CombinedOperator_Parametric.hpp"

#include "EnergyHelper_Parametric.hpp"
#include "MergePerFaceQuantities.hpp"
#include "TriangleInfo.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

template<typename tMesh, MeshLayer layer, bool withGradient>
struct ComputeCombined_Parametric
{
    typedef typename tMesh::tReferenceConfigData tReferenceConfigData;
    typedef typename tMesh::tCurrentConfigData tCurrentConfigData;
    typedef typename CombinedOperator_Parametric<tMesh, Material_Isotropic, layer>::tCachedRestMetrics tCachedRestMetrics;

    const MaterialProperties<Material_Isotropic> & material_properties;
    const tCurrentConfigData & currentState;
    const tReferenceConfigData & restState;
    Eigen::Ref<Eigen::MatrixXd> per_face_gradients;
    tCachedRestMetrics & cached_rest_metrics;
    std::vector<std::array<Real, 6>> & per_face_energies;

    ComputeCombined_Parametric(
        const MaterialProperties<Material_Isotropic> & mat_props_in,
        const tCurrentConfigData & currentState_in,
        const tReferenceConfigData & restState_in,
        Eigen::Ref<Eigen::MatrixXd> per_face_gradients_in,
        tCachedRestMetrics & cached_rest_metrics_in,
        std::vector<std::array<Real, 6>> & per_face_energies_in):
    material_properties(mat_props_in),
    currentState(currentState_in),
    restState(restState_in),
    per_face_gradients(per_face_gradients_in),
    cached_rest_metrics(cached_rest_metrics_in),
    per_face_energies(per_face_energies_in)
    {}

    void addGradients(const ExtendedTriangleInfo & info, SaintVenantEnergy<withGradient, Material_Isotropic, layer> & SV_energy)
    {
        if constexpr (withGradient)
        {
            SV_energy.compute_gradients();
            const int i = info.face_idx;

            for(int j = 0; j < 3; ++j)
            {
                per_face_gradients(i, 3*0+j) = SV_energy.gradv0_aa(j) + SV_energy.gradv0_bb(j) + SV_energy.gradv0_ab(j);
                per_face_gradients(i, 3*1+j) = SV_energy.gradv1_aa(j) + SV_energy.gradv1_bb(j) + SV_energy.gradv1_ab(j);
                per_face_gradients(i, 3*2+j) = SV_energy.gradv2_aa(j) + SV_energy.gradv2_bb(j) + SV_energy.gradv2_ab(j);
            }
            if(info.other_faces[0] != nullptr)
                for(int j = 0; j < 3; ++j) per_face_gradients(i, 3*3+j) = SV_energy.gradv_other_e0_bb(j) + SV_energy.gradv_other_e0_ab(j);
            if(info.other_faces[1] != nullptr)
                for(int j = 0; j < 3; ++j) per_face_gradients(i, 3*4+j) = SV_energy.gradv_other_e1_bb(j) + SV_energy.gradv_other_e1_ab(j);
            if(info.other_faces[2] != nullptr)
                for(int j = 0; j < 3; ++j) per_face_gradients(i, 3*5+j) = SV_energy.gradv_other_e2_bb(j) + SV_energy.gradv_other_e2_ab(j);
            per_face_gradients(i, 3*6+0) = SV_energy.gradphi_e0_bb + SV_energy.gradphi_e0_ab;
            per_face_gradients(i, 3*6+1) = SV_energy.gradphi_e1_bb + SV_energy.gradphi_e1_ab;
            per_face_gradients(i, 3*6+2) = SV_energy.gradphi_e2_bb + SV_energy.gradphi_e2_ab;
        }
        else
        {
            _unused(info);
            _unused(SV_energy);
        }
    }

    const Eigen::Matrix2d & getFirstFundamentalForm(const int i) const
    {
        return this->restState.template getFirstFundamentalForm<layer>(i);
    }

    void operator()(const int begin, const int end)
    {
        const uint64_t gen = this->currentState.getGeneration();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for(int i = begin; i < end; ++i)
        {
            const ExtendedTriangleInfo & info = this->currentState.getTriangleInfo(i);
            const Material_Isotropic matprop = this->material_properties.getFaceMaterial(i);
            const Eigen::Matrix2d & aform_bar = getFirstFundamentalForm(i);
            const Eigen::Matrix2d & bform_bar = this->restState.getSecondFundamentalForm(i);

            auto & cached_ff = [&]() -> auto & {
                if constexpr (withGradient) return this->currentState.getCachedDeformedFormsGrad(i);
                else return this->currentState.getCachedDeformedFormsNoGrad(i);
            }();
            if(cached_ff.generation != gen)
            {
                cached_ff.firstFF.set(info);
                cached_ff.secondFF.set(info);
                cached_ff.generation = gen;
            }

            auto & cached_metric = cached_rest_metrics[i];
            if(!cached_metric.valid || cached_metric.aform_bar != aform_bar)
            {
                cached_metric.aform_bar = aform_bar;
                cached_metric.aform_bar_inv = aform_bar.inverse();
                cached_metric.area = 0.5 * std::sqrt(aform_bar.determinant());
                cached_metric.valid = true;
            }

            SaintVenantEnergy<withGradient, Material_Isotropic, layer> SV_energy(
                matprop, aform_bar, cached_metric.aform_bar_inv, cached_metric.area,
                bform_bar, cached_ff.firstFF, cached_ff.secondFF);
            SV_energy.compute();

            Real energy_ab = 0.0;
            energy_ab = SV_energy.mixed_energy_ab;
            per_face_energies[i] = {SV_energy.stretching_energy, SV_energy.bending_energy, energy_ab, 0.0, 0.0, 0.0};
            addGradients(info, SV_energy);
        }
    }
};

template<typename tMesh, typename tMaterialType, MeshLayer layer>
Real CombinedOperator_Parametric<tMesh, tMaterialType, layer>::computeAll(
    const tMesh & mesh,
    Eigen::Ref<Eigen::MatrixXd> gradient_vertices,
    Eigen::Ref<Eigen::VectorXd> gradient_edges,
    const bool computeGradient) const
{
    static_assert(std::is_same<tMaterialType, Material_Isotropic>::value,
                  "CombinedOperator_Parametric supports Material_Isotropic only");

    const auto & currentState = mesh.getCurrentConfiguration();
    const auto & restState = mesh.getRestConfiguration();
    const int nFaces = mesh.getNumberOfFaces();

    if((int)cached_rest_metrics.size() != nFaces)
        cached_rest_metrics.resize(nFaces);
    if((int)per_face_energies_buffer.size() != nFaces)
        per_face_energies_buffer.resize(nFaces);

    if(not computeGradient)
    {
        ComputeCombined_Parametric<tMesh, layer, false> compute_op(
            material_properties, currentState, restState,
            per_face_gradients_buffer, cached_rest_metrics, per_face_energies_buffer);
        compute_op(0, nFaces);
    }
    else
    {
        if(per_face_gradients_buffer.rows() != nFaces || per_face_gradients_buffer.cols() != 21)
            per_face_gradients_buffer.resize(nFaces, 21);

        ComputeCombined_Parametric<tMesh, layer, true> compute_op(
            material_properties, currentState, restState,
            per_face_gradients_buffer, cached_rest_metrics, per_face_energies_buffer);
        compute_op(0, nFaces);

        const auto & topo = mesh.getTopology();
        const auto & boundaryConditions = mesh.getBoundaryConditions();

        MergeGradVertices mergevertices(topo, boundaryConditions, per_face_gradients_buffer, gradient_vertices);
        mergevertices(0, currentState.getNumberOfVertices());

        MergeGradEdges mergeedges(topo, boundaryConditions, per_face_gradients_buffer, gradient_edges);
        mergeedges(0, topo.getNumberOfEdges());
    }

    // Deterministic serial summation in face order 0..nFaces-1.
    Real sum_aa = 0.0, sum_bb = 0.0, sum_ab = 0.0;
    for(int i = 0; i < nFaces; ++i)
    {
        const auto & ef = per_face_energies_buffer[i];
        sum_aa += ef[0];
        sum_bb += ef[1];
        sum_ab += ef[2];
    }
    lastEnergy_aa = sum_aa;
    lastEnergy_bb = sum_bb;
    lastEnergy_ab = sum_ab;
    return lastEnergy_aa + lastEnergy_bb + lastEnergy_ab;
}

template<typename tMesh, bool withGradient>
struct ComputeCombined_Parametric_BilayerFused
{
    typedef typename tMesh::tReferenceConfigData tReferenceConfigData;
    typedef typename tMesh::tCurrentConfigData tCurrentConfigData;
    typedef typename CombinedOperator_Parametric<tMesh, Material_Isotropic, bottom>::tCachedRestMetrics tCachedRestMetricsBot;
    typedef typename CombinedOperator_Parametric<tMesh, Material_Isotropic, top>::tCachedRestMetrics tCachedRestMetricsTop;

    const MaterialProperties<Material_Isotropic> & mat_props_bot;
    const MaterialProperties<Material_Isotropic> & mat_props_top;
    const tCurrentConfigData & currentState;
    const tReferenceConfigData & restState;
    Eigen::Ref<Eigen::MatrixXd> per_face_gradients;
    tCachedRestMetricsBot & cached_metrics_bot;
    tCachedRestMetricsTop & cached_metrics_top;
    std::vector<std::array<Real, 6>> & per_face_energies;

    ComputeCombined_Parametric_BilayerFused(
        const MaterialProperties<Material_Isotropic> & mat_bot_in,
        const MaterialProperties<Material_Isotropic> & mat_top_in,
        const tCurrentConfigData & currentState_in,
        const tReferenceConfigData & restState_in,
        Eigen::Ref<Eigen::MatrixXd> per_face_gradients_in,
        tCachedRestMetricsBot & cached_bot_in,
        tCachedRestMetricsTop & cached_top_in,
        std::vector<std::array<Real, 6>> & per_face_energies_in):
    mat_props_bot(mat_bot_in),
    mat_props_top(mat_top_in),
    currentState(currentState_in),
    restState(restState_in),
    per_face_gradients(per_face_gradients_in),
    cached_metrics_bot(cached_bot_in),
    cached_metrics_top(cached_top_in),
    per_face_energies(per_face_energies_in)
    {}

    void addFusedGradients(
        const ExtendedTriangleInfo & info,
        SaintVenantEnergy<withGradient, Material_Isotropic, bottom> & SV_bot,
        SaintVenantEnergy<withGradient, Material_Isotropic, top> & SV_top)
    {
        if constexpr (withGradient)
        {
            SV_bot.compute_gradients();
            SV_top.compute_gradients();
            const int i = info.face_idx;

            for(int j = 0; j < 3; ++j)
            {
                per_face_gradients(i, 3*0+j) = (SV_bot.gradv0_aa(j) + SV_bot.gradv0_bb(j) + SV_bot.gradv0_ab(j))
                                             + (SV_top.gradv0_aa(j) + SV_top.gradv0_bb(j) + SV_top.gradv0_ab(j));
                per_face_gradients(i, 3*1+j) = (SV_bot.gradv1_aa(j) + SV_bot.gradv1_bb(j) + SV_bot.gradv1_ab(j))
                                             + (SV_top.gradv1_aa(j) + SV_top.gradv1_bb(j) + SV_top.gradv1_ab(j));
                per_face_gradients(i, 3*2+j) = (SV_bot.gradv2_aa(j) + SV_bot.gradv2_bb(j) + SV_bot.gradv2_ab(j))
                                             + (SV_top.gradv2_aa(j) + SV_top.gradv2_bb(j) + SV_top.gradv2_ab(j));
            }
            if(info.other_faces[0] != nullptr)
                for(int j = 0; j < 3; ++j)
                    per_face_gradients(i, 3*3+j) = (SV_bot.gradv_other_e0_bb(j) + SV_bot.gradv_other_e0_ab(j))
                                                 + (SV_top.gradv_other_e0_bb(j) + SV_top.gradv_other_e0_ab(j));
            if(info.other_faces[1] != nullptr)
                for(int j = 0; j < 3; ++j)
                    per_face_gradients(i, 3*4+j) = (SV_bot.gradv_other_e1_bb(j) + SV_bot.gradv_other_e1_ab(j))
                                                 + (SV_top.gradv_other_e1_bb(j) + SV_top.gradv_other_e1_ab(j));
            if(info.other_faces[2] != nullptr)
                for(int j = 0; j < 3; ++j)
                    per_face_gradients(i, 3*5+j) = (SV_bot.gradv_other_e2_bb(j) + SV_bot.gradv_other_e2_ab(j))
                                                 + (SV_top.gradv_other_e2_bb(j) + SV_top.gradv_other_e2_ab(j));

            per_face_gradients(i, 3*6+0) = (SV_bot.gradphi_e0_bb + SV_bot.gradphi_e0_ab)
                                         + (SV_top.gradphi_e0_bb + SV_top.gradphi_e0_ab);
            per_face_gradients(i, 3*6+1) = (SV_bot.gradphi_e1_bb + SV_bot.gradphi_e1_ab)
                                         + (SV_top.gradphi_e1_bb + SV_top.gradphi_e1_ab);
            per_face_gradients(i, 3*6+2) = (SV_bot.gradphi_e2_bb + SV_bot.gradphi_e2_ab)
                                         + (SV_top.gradphi_e2_bb + SV_top.gradphi_e2_ab);
        }
        else
        {
            _unused(info);
            _unused(SV_bot);
            _unused(SV_top);
        }
    }

    void operator()(const int begin, const int end)
    {
        const uint64_t gen = this->currentState.getGeneration();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for(int i = begin; i < end; ++i)
        {
            const ExtendedTriangleInfo & info = this->currentState.getTriangleInfo(i);
            const Material_Isotropic mat_bot = this->mat_props_bot.getFaceMaterial(i);
            const Material_Isotropic mat_top = this->mat_props_top.getFaceMaterial(i);
            const Eigen::Matrix2d & aform_bot = this->restState.template getFirstFundamentalForm<bottom>(i);
            const Eigen::Matrix2d & aform_top = this->restState.template getFirstFundamentalForm<top>(i);
            const Eigen::Matrix2d & bform_bar = this->restState.getSecondFundamentalForm(i);

            auto & cached_ff = [&]() -> auto & {
                if constexpr (withGradient) return this->currentState.getCachedDeformedFormsGrad(i);
                else return this->currentState.getCachedDeformedFormsNoGrad(i);
            }();
            if(cached_ff.generation != gen)
            {
                cached_ff.firstFF.set(info);
                cached_ff.secondFF.set(info);
                cached_ff.generation = gen;
            }

            auto & mb = cached_metrics_bot[i];
            if(!mb.valid || mb.aform_bar != aform_bot)
            {
                mb.aform_bar = aform_bot;
                mb.aform_bar_inv = aform_bot.inverse();
                mb.area = 0.5 * std::sqrt(aform_bot.determinant());
                mb.valid = true;
            }
            auto & mt = cached_metrics_top[i];
            if(!mt.valid || mt.aform_bar != aform_top)
            {
                mt.aform_bar = aform_top;
                mt.aform_bar_inv = aform_top.inverse();
                mt.area = 0.5 * std::sqrt(aform_top.determinant());
                mt.valid = true;
            }

            SaintVenantEnergy<withGradient, Material_Isotropic, bottom> SV_bot(
                mat_bot, aform_bot, mb.aform_bar_inv, mb.area, bform_bar, cached_ff.firstFF, cached_ff.secondFF);
            SV_bot.compute();

            SaintVenantEnergy<withGradient, Material_Isotropic, top> SV_top(
                mat_top, aform_top, mt.aform_bar_inv, mt.area, bform_bar, cached_ff.firstFF, cached_ff.secondFF);
            SV_top.compute();

            per_face_energies[i] = {
                SV_bot.stretching_energy, SV_bot.bending_energy, SV_bot.mixed_energy_ab,
                SV_top.stretching_energy, SV_top.bending_energy, SV_top.mixed_energy_ab
            };

            addFusedGradients(info, SV_bot, SV_top);
        }
    }
};

template<typename tMesh, typename tMaterialType, MeshLayer layer>
bool CombinedOperator_Parametric<tMesh, tMaterialType, layer>::tryComputeFusedPair(
    const tMesh & mesh,
    const EnergyOperator<tMesh> * second,
    Eigen::Ref<Eigen::VectorXd> gradient,
    const bool computeGradient,
    Real & energyOut) const
{
    static_assert(std::is_same<tMaterialType, Material_Isotropic>::value,
                  "CombinedOperator_Parametric supports Material_Isotropic only");

    if constexpr (layer != bottom)
    {
        (void)mesh; (void)second; (void)gradient; (void)computeGradient; (void)energyOut;
        return false;
    }
    else
    {
        const auto * topOp = dynamic_cast<const CombinedOperator_Parametric<tMesh, tMaterialType, top>*>(second);
        if(topOp == nullptr) return false;

        const auto & currentState = mesh.getCurrentConfiguration();
        const auto & restState = mesh.getRestConfiguration();
        const int nFaces = mesh.getNumberOfFaces();

        if((int)cached_rest_metrics.size() != nFaces)
            cached_rest_metrics.resize(nFaces);
        if((int)topOp->cached_rest_metrics.size() != nFaces)
            topOp->cached_rest_metrics.resize(nFaces);
        if((int)per_face_energies_buffer.size() != nFaces)
            per_face_energies_buffer.resize(nFaces);

        if(not computeGradient)
        {
            ComputeCombined_Parametric_BilayerFused<tMesh, false> compute_op(
                material_properties, topOp->material_properties, currentState, restState,
                per_face_gradients_buffer, cached_rest_metrics, topOp->cached_rest_metrics, per_face_energies_buffer);
            compute_op(0, nFaces);
        }
        else
        {
            const int nVertices = mesh.getNumberOfVertices();
            const int nEdges = mesh.getNumberOfEdges();
            assert(nVertices > 0);
            assert(gradient.rows() >= 3 * nVertices + nEdges);

            if(per_face_gradients_buffer.rows() != nFaces || per_face_gradients_buffer.cols() != 21)
                per_face_gradients_buffer.resize(nFaces, 21);

            ComputeCombined_Parametric_BilayerFused<tMesh, true> compute_op(
                material_properties, topOp->material_properties, currentState, restState,
                per_face_gradients_buffer, cached_rest_metrics, topOp->cached_rest_metrics, per_face_energies_buffer);
            compute_op(0, nFaces);

            Eigen::Map<Eigen::MatrixXd> grad_vertices(gradient.data(), nVertices, 3);
            Eigen::Map<Eigen::VectorXd> grad_edges(gradient.data() + 3 * nVertices, nEdges);
            const auto & topo = mesh.getTopology();
            const auto & boundaryConditions = mesh.getBoundaryConditions();

            MergeGradVertices mergevertices(topo, boundaryConditions, per_face_gradients_buffer, grad_vertices);
            mergevertices(0, nVertices);

            MergeGradEdges mergeedges(topo, boundaryConditions, per_face_gradients_buffer, grad_edges);
            mergeedges(0, nEdges);
        }

        // Deterministic serial summation in face order 0..nFaces-1.
        Real b_aa = 0.0, b_bb = 0.0, b_ab = 0.0;
        Real t_aa = 0.0, t_bb = 0.0, t_ab = 0.0;
        for(int i = 0; i < nFaces; ++i)
        {
            const auto & ef = per_face_energies_buffer[i];
            b_aa += ef[0]; b_bb += ef[1]; b_ab += ef[2];
            t_aa += ef[3]; t_bb += ef[4]; t_ab += ef[5];
        }
        lastEnergy_aa = b_aa;
        lastEnergy_bb = b_bb;
        lastEnergy_ab = b_ab;
        topOp->lastEnergy_aa = t_aa;
        topOp->lastEnergy_bb = t_bb;
        topOp->lastEnergy_ab = t_ab;

        energyOut = (lastEnergy_aa + lastEnergy_bb + lastEnergy_ab)
                  + (topOp->lastEnergy_aa + topOp->lastEnergy_bb + topOp->lastEnergy_ab);
        return true;
    }
}

// Explicit instantiations (active bilayer isotropic operators only)
#include "Mesh.hpp"

template class CombinedOperator_Parametric<BilayerMesh, Material_Isotropic, bottom>;
template class CombinedOperator_Parametric<BilayerMesh, Material_Isotropic, top>;

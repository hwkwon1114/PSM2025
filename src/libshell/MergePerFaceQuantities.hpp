//
//  MergePerFaceQuantities.hpp
//  Elasticity
//
//  Created by Wim van Rees on 26/03/16.
//  Copyright © 2016 Wim van Rees. All rights reserved.
//

#ifndef MergePerFaceQuantities_hpp
#define MergePerFaceQuantities_hpp

#include "common.hpp"
#include "TopologyData.hpp"
#include "BoundaryConditionsData.hpp"
#include "ExtendedTriangleInfo.hpp"

struct MergeGradVertices
{
    const TopologyData & topo;
    const BoundaryConditionsData & boundaryConditions;
    const Eigen::Ref<const Eigen::MatrixXd> per_face_gradients;
    Eigen::Ref<Eigen::MatrixXd> gradient_vertices;

    MergeGradVertices(
        const TopologyData & topo,
        const BoundaryConditionsData & boundaryConditions,
        const Eigen::Ref<const Eigen::MatrixXd> pfg,
        Eigen::Ref<Eigen::MatrixXd> g):
    topo(topo),
    boundaryConditions(boundaryConditions),
    per_face_gradients(pfg),
    gradient_vertices(g)
    {}

    void operator()(const int begin, const int end)
    {
        const auto vertices_bc = boundaryConditions.getVertexBoundaryConditions();
        const auto & vertex_gather = topo.getVertexGradGather();
        const auto & vertex2faces = topo.getVertex2Faces();

        if(vertex_gather.size() == vertex2faces.size())
        {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for(int i = begin; i < end; ++i)
            {
                const bool bc0 = vertices_bc(i, 0);
                const bool bc1 = vertices_bc(i, 1);
                const bool bc2 = vertices_bc(i, 2);
                if(bc0 && bc1 && bc2) continue;

                const auto & entries = vertex_gather[i];
                for(size_t f = 0; f < entries.size(); ++f)
                {
                    const auto & entry = entries[f];
                    if(not bc0) gradient_vertices(i, 0) += per_face_gradients(entry.face_idx, entry.col_offset + 0);
                    if(not bc1) gradient_vertices(i, 1) += per_face_gradients(entry.face_idx, entry.col_offset + 1);
                    if(not bc2) gradient_vertices(i, 2) += per_face_gradients(entry.face_idx, entry.col_offset + 2);

                    if(entry.opp_face_idx >= 0)
                    {
                        if(not bc0) gradient_vertices(i, 0) += per_face_gradients(entry.opp_face_idx, entry.opp_col_offset + 0);
                        if(not bc1) gradient_vertices(i, 1) += per_face_gradients(entry.opp_face_idx, entry.opp_col_offset + 1);
                        if(not bc2) gradient_vertices(i, 2) += per_face_gradients(entry.opp_face_idx, entry.opp_col_offset + 2);
                    }
                }
            }
            return;
        }

        const auto face2edges = topo.getFace2Edges();
        const auto edge2faces = topo.getEdge2Faces();
        const auto face2vertices = topo.getFace2Vertices();

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for(int i = begin; i < end; ++i)
        {
            const std::vector<int> & faces = vertex2faces[i];
            if(vertices_bc(i, 0) && vertices_bc(i, 1) && vertices_bc(i, 2)) continue;

            for(size_t f = 0; f < faces.size(); ++f)
            {
                const int face_idx = faces[f];
                const int idx_v_rel = face2vertices(face_idx, 0) == i ? 0 : (face2vertices(face_idx, 1) == i ? 1 : 2);

                for(int j = 0; j < 3; ++j)
                    if(not vertices_bc(i, j)) gradient_vertices(i, j) += per_face_gradients(face_idx, 3*idx_v_rel+j);

                const int idx_opp_edge_rel = (idx_v_rel + 1) % 3;
                const int idx_opp_edge = face2edges(face_idx, idx_opp_edge_rel);
                const int idx_opp_face_rel = (edge2faces(idx_opp_edge, 0) == face_idx ? 1 : 0);
                const int idx_opp_face = edge2faces(idx_opp_edge, idx_opp_face_rel);

                if(idx_opp_face >= 0)
                {
                    const int idx_opp_edge_rel_other = (face2edges(idx_opp_face, 0) == idx_opp_edge ? 0 : (face2edges(idx_opp_face, 1) == idx_opp_edge ? 1 : 2));
                    for(int j = 0; j < 3; ++j)
                        if(not vertices_bc(i, j)) gradient_vertices(i, j) += per_face_gradients(idx_opp_face, 3*(idx_opp_edge_rel_other+3)+j);
                }
            }
        }
    }
};

struct MergeGradEdges
{
    const TopologyData & topo;
    const BoundaryConditionsData & boundaryConditions;
    const Eigen::Ref<const Eigen::MatrixXd> per_face_gradients;
    Eigen::Ref<Eigen::VectorXd> gradient_edges;

    MergeGradEdges(
        const TopologyData & topo,
        const BoundaryConditionsData & boundaryConditions,
        const Eigen::Ref<const Eigen::MatrixXd> pfg,
        Eigen::Ref<Eigen::VectorXd> g):
    topo(topo),
    boundaryConditions(boundaryConditions),
    per_face_gradients(pfg),
    gradient_edges(g)
    {}

    void operator()(const int begin, const int end)
    {
        const auto edges_bc = boundaryConditions.getEdgeBoundaryConditions();
        const auto & edge_gather = topo.getEdgeGradGather();
        const auto edge2faces = topo.getEdge2Faces();

        if((int)edge_gather.size() == edge2faces.rows())
        {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for(int i = begin; i < end; ++i)
            {
                if(edges_bc(i)) continue;
                const auto & entry = edge_gather[i];
                if(entry.face_idx_0 >= 0)
                    gradient_edges(i) += per_face_gradients(entry.face_idx_0, entry.col_0);
                if(entry.face_idx_1 >= 0)
                    gradient_edges(i) += per_face_gradients(entry.face_idx_1, entry.col_1);
            }
            return;
        }

        const auto face2edges = topo.getFace2Edges();

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for(int i = begin; i < end; ++i)
        {
            const int face_idx_0 = edge2faces(i, 0);
            const int face_idx_1 = edge2faces(i, 1);
            if(edges_bc(i)) continue;

            if(face_idx_0 >= 0)
            {
                const int edge_idx_rel = face2edges(face_idx_0, 0) == i ? 0 : (face2edges(face_idx_0, 1) == i ? 1 : 2);
                gradient_edges(i) += per_face_gradients(face_idx_0, 3*6 + edge_idx_rel);
            }
            if(face_idx_1 >= 0)
            {
                const int edge_idx_rel = face2edges(face_idx_1, 0) == i ? 0 : (face2edges(face_idx_1, 1) == i ? 1 : 2);
                gradient_edges(i) += per_face_gradients(face_idx_1, 3*6 + edge_idx_rel);
            }
        }
    }
};

#endif /* MergePerFaceQuantities_hpp */

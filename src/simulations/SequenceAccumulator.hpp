#ifndef SEQUENCE_ACCUMULATOR_HPP
#define SEQUENCE_ACCUMULATOR_HPP

#include "GrowthHelper.hpp"
#include "ZigZagGrowth.hpp"
#include "ZigZagSequenceGrowth.hpp"

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace SequenceAccumulator
{

struct ToolpathHits
{
    std::vector<zigzag::MaterialHit> hits;
    Eigen::VectorXi hitsThisCycle;
};

struct CycleAccumulationResult
{
    Eigen::VectorXd incG1Top;
    Eigen::VectorXd incG2Top;
    Eigen::VectorXd incG1Bot;
    Eigen::VectorXd incG2Bot;
    Eigen::VectorXd qFirst;
    Eigen::VectorXd qLast;
    Real qMin = 0.0;
    Real qMean = 0.0;
    Real qMax = 0.0;
    int qCount = 0;
    Real maxAbsTopIncrement = 0.0;
    Real maxAbsBotIncrement = 0.0;
    int coveredFaces = 0;
    Real maxBformDrift = 0.0;
};

inline void filterHitsByMargins(
    const Eigen::Ref<const Eigen::MatrixXd>& materialCoordinates,
    const Eigen::Ref<const Eigen::MatrixXi>& connect,
    const Real marginX,
    const Real marginY,
    std::vector<zigzag::MaterialHit>& hits,
    Eigen::VectorXi& hitsThisCycle)
{
    if(marginX <= 0.0 && marginY <= 0.0) return;

    const int nVert = static_cast<int>(materialCoordinates.rows());
    const int nFaces = static_cast<int>(connect.rows());
    const Real uMin = materialCoordinates.col(0).minCoeff();
    const Real uMax = materialCoordinates.col(0).maxCoeff();
    const Real vMin = materialCoordinates.col(1).minCoeff();
    const Real vMax = materialCoordinates.col(1).maxCoeff();

    Eigen::VectorXi marginVertex = Eigen::VectorXi::Zero(nVert);
    for(int i = 0; i < nVert; ++i)
    {
        const Real u = materialCoordinates(i, 0);
        const Real v = materialCoordinates(i, 1);
        if(u <= uMin + marginX || u >= uMax - marginX ||
           v <= vMin + marginY || v >= vMax - marginY)
            marginVertex(i) = 1;
    }

    Eigen::VectorXi faceEnabled = Eigen::VectorXi::Ones(nFaces);
    for(int face = 0; face < nFaces; ++face)
    {
        if(marginVertex(connect(face, 0)) == 1 &&
           marginVertex(connect(face, 1)) == 1 &&
           marginVertex(connect(face, 2)) == 1)
            faceEnabled(face) = 0;
    }

    hits.erase(
        std::remove_if(hits.begin(), hits.end(),
            [&](const zigzag::MaterialHit& hit) { return faceEnabled(hit.face_idx) == 0; }),
        hits.end());

    hitsThisCycle.setZero();
    for(const auto& hit : hits)
        hitsThisCycle(hit.face_idx) += 1;
}

inline ToolpathHits collectToolpathHits(
    const Eigen::Ref<const Eigen::MatrixXd>& materialCoordinates,
    const Eigen::Ref<const Eigen::MatrixXi>& connect,
    const zigzag_sequence::SequenceConfig& sequence,
    const zigzag_sequence::ToolpathConfig& toolpath,
    const Real marginX,
    const Real marginY)
{
    const auto& op = toolpath.operation;
    const int nFaces = static_cast<int>(connect.rows());

    zigzag::Params zz;
    zz.Lv_mm = op.lv_mm;
    zz.alpha_deg = op.alpha_deg;
    zz.N_total = op.n_strips;
    zz.w_mm = op.width_mm;
    zz.start_mode = sequence.defaults.start_mode;
    zz.top_profile_mode = op.profile.mode;
    zz.top_end_ratio = op.profile.top_end_ratio;
    zz.top_profile_power = op.profile.top_profile_power;
    zz.directional_drift_coeff = op.profile.directional_drift_coeff;
    zz.reverse_traversal = op.reverse_traversal;

    zigzag::PatternPlacement placement;
    placement.use_material_bbox_center = op.use_material_bbox_center;
    placement.center_uv_m = op.center_uv_m;
    placement.shift_uv_m = op.shift_uv_m;
    placement.shift_frame = op.shift_frame;
    placement.rotation_deg = op.rotation_deg;
    placement.require_inside_material_bounds = true;

    ToolpathHits out;
    out.hitsThisCycle = Eigen::VectorXi::Zero(nFaces);
    zigzag::collectMaterialCoordinateHits(
        materialCoordinates, connect, zz, placement,
        op.gtop, op.gbot, op.ortho, out.hits, &out.hitsThisCycle);

    if(!op.active_strips.empty())
    {
        out.hits.erase(
            std::remove_if(out.hits.begin(), out.hits.end(),
                [&](const zigzag::MaterialHit& hit)
                {
                    return !std::binary_search(
                        op.active_strips.begin(), op.active_strips.end(), hit.strip_idx);
                }),
            out.hits.end());
        out.hitsThisCycle.setZero();
        for(const auto& hit : out.hits)
            ++out.hitsThisCycle(hit.face_idx);
    }

    filterHitsByMargins(materialCoordinates, connect, marginX, marginY, out.hits, out.hitsThisCycle);
    if(out.hits.empty())
        throw std::runtime_error(
            "zigzag_sequence: toolpath '" + toolpath.id +
            "' covers no faces after placement and margins.");

    return out;
}

template<typename tMesh>
inline CycleAccumulationResult accumulateCycleHits(
    const tMesh& mesh,
    const Eigen::Ref<const Eigen::MatrixXd>& materialCoordinates,
    const Eigen::Ref<const Eigen::MatrixXi>& connect,
    const zigzag_sequence::SequenceConfig& sequence,
    const zigzag_sequence::ZigZagOperationConfig& op,
    const ToolpathHits& toolpathHits,
    const GrowthMetricUpdate metricUpdate,
    const tVecMat2d& initialBforms,
    tVecMat2d& aformsTop,
    tVecMat2d& aformsBot,
    Eigen::VectorXi& totalPassCount)
{
    const int nFaces = static_cast<int>(connect.rows());
    CycleAccumulationResult res;
    res.incG1Top = Eigen::VectorXd::Zero(nFaces);
    res.incG2Top = Eigen::VectorXd::Zero(nFaces);
    res.incG1Bot = Eigen::VectorXd::Zero(nFaces);
    res.incG2Bot = Eigen::VectorXd::Zero(nFaces);
    res.qFirst = Eigen::VectorXd::Zero(nFaces);
    res.qLast = Eigen::VectorXd::Zero(nFaces);

    Eigen::VectorXi processedThisCycle = Eigen::VectorXi::Zero(nFaces);
    Real qMin = std::numeric_limits<Real>::max();
    Real qMax = -std::numeric_limits<Real>::max();
    Real qSum = 0.0;
    int qCount = 0;

    for(const auto& hit : toolpathHits.hits)
    {
        const int face = hit.face_idx;
        const Real q = zigzag_sequence::hardeningFactor(sequence.hardening, totalPassCount(face));

        if(processedThisCycle(face) == 0) res.qFirst(face) = q;
        res.qLast(face) = q;
        processedThisCycle(face) += 1;

        qMin = std::min(qMin, q);
        qMax = std::max(qMax, q);
        qSum += q;
        ++qCount;

        const Real g1Top = q * hit.gtop * (1.0 + op.ortho_top.at(hit.strip_idx));
        const Real g2Top = q * hit.gtop * (1.0 - op.ortho_top.at(hit.strip_idx));
        const Real g1Bot = q * hit.gbot * (1.0 + op.ortho_bottom.at(hit.strip_idx));
        const Real g2Bot = q * hit.gbot * (1.0 - op.ortho_bottom.at(hit.strip_idx));

        GrowthHelper<tMesh>::updateAbarWithMaterialGrowthIncrement(
            materialCoordinates, connect, face, hit.angle_rad,
            g1Top, g2Top, aformsTop[face], metricUpdate);
        GrowthHelper<tMesh>::updateAbarWithMaterialGrowthIncrement(
            materialCoordinates, connect, face, hit.angle_rad,
            g1Bot, g2Bot, aformsBot[face], metricUpdate);

        res.incG1Top(face) += g1Top;
        res.incG2Top(face) += g2Top;
        res.incG1Bot(face) += g1Bot;
        res.incG2Bot(face) += g2Bot;

        if(zigzag_sequence::countsTowardHistory(sequence.hardening, hit))
            totalPassCount(face) += 1;
    }

    const tVecMat2d& currentBforms = mesh.getRestConfiguration().getSecondFundamentalForms();
    for(int face = 0; face < nFaces; ++face)
        res.maxBformDrift = std::max(
            res.maxBformDrift, (currentBforms[face] - initialBforms[face]).norm());

    if(res.maxBformDrift > 1e-13)
        throw std::runtime_error(
            "zigzag_sequence: b_r changed unexpectedly; "
            "metric-only treatment requires fixed reference curvature.");

    res.qCount = qCount;
    res.qMin = (qCount > 0) ? qMin : 0.0;
    res.qMax = (qCount > 0) ? qMax : 0.0;
    res.qMean = (qCount > 0) ? (qSum / static_cast<Real>(qCount)) : 0.0;
    res.maxAbsTopIncrement = std::max(res.incG1Top.cwiseAbs().maxCoeff(), res.incG2Top.cwiseAbs().maxCoeff());
    res.maxAbsBotIncrement = std::max(res.incG1Bot.cwiseAbs().maxCoeff(), res.incG2Bot.cwiseAbs().maxCoeff());
    res.coveredFaces = static_cast<int>((toolpathHits.hitsThisCycle.array() > 0).count());
    return res;
}

} // namespace SequenceAccumulator

#endif // SEQUENCE_ACCUMULATOR_HPP

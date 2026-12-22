#ifndef CONTINUATION_STEPPING_HPP
#define CONTINUATION_STEPPING_HPP

#include <cmath>
#include <algorithm>
#include <vector>
#include <Eigen/Dense>

namespace ShellContinuation
{

inline double snapTrialLoad(const double acceptedLambda, const double stepSize)
{
    const double remainingLambda = 1.0 - acceptedLambda;
    if(remainingLambda <= 1e-12) return acceptedLambda;
    double effectiveStep = stepSize;
    if(effectiveStep >= remainingLambda || (remainingLambda - effectiveStep) < 1e-6)
        effectiveStep = remainingLambda;
    return acceptedLambda + effectiveStep;
}

inline double computeNextStepOnFailure(const double trialLambda, const double acceptedLambda, const double minStep)
{
    const double actualAttempted = trialLambda - acceptedLambda;
    return std::max(minStep, 0.5 * actualAttempted);
}

inline double computeInitialStepFromStrainJump(
    const double initialStep,
    const double minStep,
    const double fullStepStrainJump,
    const double targetStrainJump)
{
    if(targetStrainJump <= 0.0 || fullStepStrainJump <= targetStrainJump)
        return initialStep;

    double step = initialStep;
    while(step * (fullStepStrainJump / initialStep) > targetStrainJump && 0.5 * step >= minStep)
    {
        step *= 0.5;
    }
    return std::max(minStep, std::min(step, initialStep));
}

inline double computeNextStepOnSuccess(
    const double currentStep,
    const double maxStep,
    const double growthFactor,
    const int consecutiveSuccesses,
    const int requiredSuccessStreak = 1,
    const double currentStrainJump = 0.0,
    const double targetStrainJump = 0.0)
{
    if(consecutiveSuccesses < requiredSuccessStreak)
        return currentStep;

    if(targetStrainJump > 0.0 && currentStrainJump > 0.0)
    {
        if(currentStrainJump * growthFactor > targetStrainJump)
            return currentStep;
    }

    return std::min(maxStep, currentStep * growthFactor);
}

inline double compute2DMetricStrainJump(const Eigen::Matrix2d& A_acc, const Eigen::Matrix2d& dA)
{
    if(dA.squaredNorm() <= 1e-28) return 0.0;
    const Eigen::Matrix2d M = A_acc.inverse() * dA;
    const double tr = M.trace();
    const double det = M.determinant();
    const double disc = std::max(0.0, tr * tr - 4.0 * det);
    const double sqrtDisc = std::sqrt(disc);
    const double s1 = std::abs(0.5 * (tr + sqrtDisc));
    const double s2 = std::abs(0.5 * (tr - sqrtDisc));
    return 0.5 * std::max(s1, s2);
}

template<typename VecMat2d>
inline double computeMaxMetricStrainJump(
    const VecMat2d& startTop,
    const VecMat2d& endTop,
    const VecMat2d& startBot,
    const VecMat2d& endBot,
    const double lamStart,
    const double lamEnd)
{
    const double dLam = lamEnd - lamStart;
    if(std::abs(dLam) <= 1e-15) return 0.0;
    double maxStrain = 0.0;
    const size_t nFaces = startTop.size();
    for(size_t f = 0; f < nFaces; ++f)
    {
        for(int layer = 0; layer < 2; ++layer)
        {
            const auto& startA = (layer == 0) ? startTop[f] : startBot[f];
            const auto& endA = (layer == 0) ? endTop[f] : endBot[f];
            const auto dA_total = endA - startA;
            if(dA_total.squaredNorm() <= 1e-28) continue;
            const auto A_acc = startA + lamStart * dA_total;
            const auto dA = dLam * dA_total;
            maxStrain = std::max(maxStrain, compute2DMetricStrainJump(A_acc, dA));
        }
    }
    return maxStrain;
}

inline bool isFlatState(
    const Eigen::Ref<const Eigen::MatrixXd>& vertices,
    const double tol = 1e-9)
{
    if(vertices.rows() == 0 || vertices.cols() < 3) return false;
    const auto z = vertices.col(2);
    const double meanZ = z.mean();
    const double maxDev = (z.array() - meanZ).abs().maxCoeff();
    return std::isfinite(maxDev) && maxDev < tol;
}

// Adds a tiny smooth symmetry-breaking perturbation ONLY to unconstrained
// z-DOFs (index 2*nVert + i in the DCS layout [x | y | z | edge_directors]).
inline void applyFlatStateSeed(
    Eigen::VectorXd& state,
    const int nVert,
    const Eigen::Ref<const Eigen::MatrixXd>& materialCoordinates,
    const std::vector<char>& constrainedMask,
    const double seedAmp,
    const double thickness)
{
    if(seedAmp == 0.0 || thickness <= 0.0 || nVert <= 0 ||
       materialCoordinates.rows() != nVert || materialCoordinates.cols() < 2 ||
       state.size() < 3 * nVert ||
       static_cast<int>(constrainedMask.size()) < 3 * nVert)
        return;

    const double uMin = materialCoordinates.col(0).minCoeff();
    const double uMax = materialCoordinates.col(0).maxCoeff();
    const double vMin = materialCoordinates.col(1).minCoeff();
    const double vMax = materialCoordinates.col(1).maxCoeff();
    const double uLen = uMax - uMin;
    const double vLen = vMax - vMin;
    if(!(uLen > 0.0) || !(vLen > 0.0)) return;

    const double uCenter = 0.5 * (uMin + uMax);
    const double vCenter = 0.5 * (vMin + vMax);
    const double amp = seedAmp * thickness;
    constexpr double kPi = 3.14159265358979323846;

    for(int i = 0; i < nVert; ++i)
    {
        const int zDof = 2 * nVert + i;
        if(constrainedMask[zDof]) continue;
        const double cu = std::cos(kPi * (materialCoordinates(i, 0) - uCenter) / uLen);
        const double cv = std::cos(kPi * (materialCoordinates(i, 1) - vCenter) / vLen);
        state[zDof] += amp * cu * cv;
    }
}

inline Eigen::VectorXd computeSecantPredictor(
    const Eigen::VectorXd& prevState,
    const double prevLambda,
    const Eigen::VectorXd& acceptedState,
    const double acceptedLambda,
    const double trialLambda,
    const std::vector<char>& constrainedMask)
{
    const double denom = acceptedLambda - prevLambda;
    if(!(denom > 0.0)) return acceptedState;
    const double ratio = (trialLambda - acceptedLambda) / denom;
    Eigen::VectorXd delta = ratio * (acceptedState - prevState);
    const Eigen::Index n = delta.size();
    const Eigen::Index nMask = static_cast<Eigen::Index>(constrainedMask.size());
    const Eigen::Index limit = std::min(n, nMask);
    for(Eigen::Index i = 0; i < limit; ++i)
        if(constrainedMask[static_cast<std::size_t>(i)]) delta[i] = 0.0;
    return acceptedState + delta;
}

} // namespace ShellContinuation

#endif // CONTINUATION_STEPPING_HPP

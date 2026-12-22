#ifndef CONTINUATION_SOLVER_HPP
#define CONTINUATION_SOLVER_HPP

#include "ArgumentParser.hpp"
#include "ContinuationStepping.hpp"
#include "EnergyOperatorList.hpp"
#include "ShellEquilibriumSolver.hpp"
#include "SimulationExporter.hpp"
#include "ZigZagSequenceGrowth.hpp"
#ifdef SHELL_WITH_NATIVE_HYBRID
#include "NativeHybridShellSolver.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace ContinuationSolver
{

struct ContinuationConfig
{
    bool adaptive = true;
    Real initialStep = 1.0;
    Real maxStep = 1.0;
    Real minStep = 1.0 / 64.0;
    Real growth = 2.0;
    int maxRetries = 8;
    int postCutbackStreak = 2;
    Real targetStrainJump = 0.0062;
    Real flatStrainJump = 0.0005;
    Real flatSeed = 1e-5;
    Real intermediateGradTol = 1e-13;
    Real equilibriumGradTol = 5e-14;
    int hessianThreads = 1;
    std::string equilibriumSolver = "native_hybrid";

    static ContinuationConfig loadFromParser(ArgumentParser& parser, const Real tol)
    {
        ContinuationConfig cfg;
        cfg.equilibriumSolver = parser.parse<std::string>("-equilibrium_solver", "native_hybrid");
        if(cfg.equilibriumSolver != "native_hybrid")
            throw std::runtime_error("zigzag_sequence: -equilibrium_solver must be 'native_hybrid'.");
#ifndef SHELL_WITH_NATIVE_HYBRID
        throw std::runtime_error("native_hybrid requires ENABLE_NATIVE_HYBRID=ON and CHOLMOD");
#endif
        cfg.equilibriumGradTol = parser.parse<Real>("-equilibrium_grad_tol", 10.0 * tol);
        cfg.hessianThreads = std::max(1, parser.parse<int>("-hessian_threads", 1));
        cfg.adaptive = parser.parse<bool>("-sequence_adaptive", true);
        cfg.initialStep = parser.parse<Real>("-sequence_initial_step", 1.0);
        cfg.maxStep = parser.parse<Real>("-sequence_max_step", 1.0);
        cfg.minStep = parser.parse<Real>("-sequence_min_step", 1.0 / 64.0);
        cfg.growth = parser.parse<Real>("-sequence_step_growth", 2.0);
        cfg.maxRetries = parser.parse<int>("-sequence_max_retries", 8);
        cfg.postCutbackStreak = parser.parse<int>("-sequence_post_cutback_streak", 2);
        cfg.targetStrainJump = parser.parse<Real>("-sequence_target_strain_jump", 0.0062);
        cfg.flatStrainJump = parser.parse<Real>("-sequence_flat_strain_jump", 0.0005);
        cfg.flatSeed = parser.parse<Real>("-sequence_flat_seed", 1e-5);
        cfg.intermediateGradTol = parser.parse<Real>("-sequence_intermediate_grad_tol", 1e-13);
        cfg.validate();
        return cfg;
    }

    void validate() const
    {
        if(!std::isfinite(equilibriumGradTol) || equilibriumGradTol <= 0.0)
            throw std::runtime_error("zigzag_sequence: -equilibrium_grad_tol must be finite and > 0.");
        if(!std::isfinite(intermediateGradTol) || intermediateGradTol <= 0.0)
            throw std::runtime_error("zigzag_sequence: -sequence_intermediate_grad_tol must be finite and > 0.");
        if(!std::isfinite(flatStrainJump) || flatStrainJump < 0.0)
            throw std::runtime_error("zigzag_sequence: -sequence_flat_strain_jump must be finite and >= 0.");
        if(!std::isfinite(flatSeed) || flatSeed < 0.0)
            throw std::runtime_error("zigzag_sequence: -sequence_flat_seed must be finite and >= 0.");
        if(!std::isfinite(initialStep) || !std::isfinite(maxStep) || !std::isfinite(minStep) ||
           !std::isfinite(growth) || !std::isfinite(targetStrainJump) ||
           initialStep <= 0.0 || maxStep <= 0.0 || initialStep > maxStep ||
           minStep > initialStep || minStep <= 0.0 || maxStep > 1.0 ||
           growth < 1.0 || maxRetries < 0 || postCutbackStreak < 1 || targetStrainJump < 0.0)
            throw std::runtime_error("zigzag_sequence: invalid adaptive-continuation controls.");
    }
};

struct NativeHybridCliConfig
{
    int warmupAttempts = 1500;
    bool refineLinearSolve = true;
    int maxHessians = 40;
    int maxAttempts = 100000;
    int maxEvaluations = 200000;
    Real seconds = 1800.0;
    std::string handoff = "adaptive";
    int minWarmup = 30;
    int window = 20;
    Real plateauRatio = 0.90;
    Real relativeGradient = 0.01;
    std::string onNewtonStall = "lbfgs";
    int newtonStallWindow = 5;
    Real newtonStallRatio = 0.85;
    int newtonStallGrace = 10;
    int maxNewtonStalls = 2;
    int maxNewtonIndefinite = 20;
    Real gradTol = 5e-14;
    bool exportState = false;

    static NativeHybridCliConfig loadFromParser(ArgumentParser& parser)
    {
        NativeHybridCliConfig cfg;
        cfg.warmupAttempts = parser.parse<int>("-native_hybrid_warmup_attempts", 1500);
        cfg.refineLinearSolve = parser.parse<bool>("-native_hybrid_refine_linear_solve", true);
        cfg.maxHessians = parser.parse<int>("-native_hybrid_max_hessians", 40);
        cfg.maxAttempts = parser.parse<int>("-native_hybrid_max_attempts", 100000);
        cfg.maxEvaluations = parser.parse<int>("-native_hybrid_max_evaluations", 200000);
        cfg.seconds = parser.parse<Real>("-native_hybrid_seconds", 1800.0);
        if(!std::isfinite(cfg.seconds) || cfg.seconds <= 0.0)
            throw std::runtime_error("native_hybrid seconds budget must be finite and positive");

        cfg.handoff = parser.parse<std::string>("-native_hybrid_handoff", "adaptive");
        if(cfg.handoff != "fixed" && cfg.handoff != "adaptive")
            throw std::runtime_error("native_hybrid handoff must be fixed or adaptive");

        cfg.minWarmup = parser.parse<int>("-native_hybrid_min_warmup", 30);
        cfg.window = parser.parse<int>("-native_hybrid_window", 20);
        cfg.plateauRatio = parser.parse<Real>("-native_hybrid_plateau_ratio", 0.90);
        cfg.relativeGradient = parser.parse<Real>("-native_hybrid_relative_gradient", 0.01);
        cfg.onNewtonStall = parser.parse<std::string>("-native_hybrid_on_newton_stall", "lbfgs");
        cfg.newtonStallWindow = parser.parse<int>("-native_hybrid_newton_stall_window", 5);
        cfg.newtonStallRatio = parser.parse<Real>("-native_hybrid_newton_stall_ratio", 0.85);
        cfg.newtonStallGrace = parser.parse<int>("-native_hybrid_newton_stall_grace", 10);
        cfg.maxNewtonStalls = parser.parse<int>("-native_hybrid_max_newton_stalls", 2);
        cfg.maxNewtonIndefinite = parser.parse<int>("-native_hybrid_max_newton_indefinite", 20);

        cfg.gradTol = parser.parse<Real>("-native_hybrid_grad_tol", 5e-14);
        if(!std::isfinite(cfg.gradTol) || cfg.gradTol <= 0.0 || cfg.gradTol > 1e-13)
            throw std::runtime_error("native_hybrid gradient target must be finite, positive and <=1e-13");

        cfg.exportState = parser.parse<bool>("-native_hybrid_export_state", false);
        return cfg;
    }

#ifdef SHELL_WITH_NATIVE_HYBRID
    ShellNativeHybrid::HybridOptions toHybridOptions(
        const ContinuationConfig& contCfg,
        const bool isIntermediateSubstep,
        const std::string& problemIdentity = std::string()) const
    {
        ShellNativeHybrid::HybridOptions options;
        options.warmupAttempts = warmupAttempts;
        options.hessianThreads = contCfg.hessianThreads;
        options.refineLinearSolve = refineLinearSolve;
        options.maxHessians = maxHessians;
        options.maxAttempts = maxAttempts;
        options.maxEvaluations = maxEvaluations;
        options.seconds = seconds;
        options.problemIdentity = problemIdentity;

        options.handoff.adaptive = (handoff == "adaptive");
        options.handoff.minimumWarmup = minWarmup;
        options.handoff.window = window;
        options.handoff.plateauRatio = plateauRatio;
        options.handoff.relativeGradient = relativeGradient;
        options.handoff.onNewtonStall = onNewtonStall;
        options.handoff.newtonStallWindow = newtonStallWindow;
        options.handoff.newtonStallRatio = newtonStallRatio;
        options.handoff.newtonStallGrace = newtonStallGrace;
        options.handoff.maxNewtonStalls = maxNewtonStalls;
        options.handoff.maxNewtonIndefinite = maxNewtonIndefinite;
        options.handoff.validate();

        const Real strictTol = std::min(gradTol, contCfg.equilibriumGradTol);
        if(isIntermediateSubstep)
        {
            options.gradientTolerance = std::max(strictTol, contCfg.intermediateGradTol);
            options.physicalGate = std::max(options.physicalGate, options.gradientTolerance);
        }
        else
        {
            options.gradientTolerance = strictTol;
        }
        return options;
    }
#endif
};

struct CycleSolveResult
{
    int code = -1;
    int iterations = 0;
    int evaluations = 0;
    Real gradientNorm = std::numeric_limits<Real>::quiet_NaN();
    bool converged = false;
    Real totalEnergy = std::numeric_limits<Real>::quiet_NaN();
    std::string terminationStatus = "unknown";
    zigzag_sequence::json lastNativeReport;
};

#ifdef SHELL_WITH_NATIVE_HYBRID
template<typename tMesh>
inline CycleSolveResult runSingleNativeHybridSolve(
    tMesh& mesh,
    ShellNativeHybrid::ShellProblem<tMesh, EnergyOperatorList<tMesh>>& problem,
    const ContinuationConfig& contCfg,
    const NativeHybridCliConfig& nhCfg,
    const Eigen::Ref<const Eigen::MatrixXd>& materialCoordinates,
    const Real E,
    const Real nu,
    const Real hTotal,
    const std::string& tag,
    const bool isIntermediateSubstep,
    const bool isTerminalEndpoint,
    const std::string& problemIdentity)
{
    const auto options = nhCfg.toHybridOptions(contCfg, isIntermediateSubstep, problemIdentity);
    const auto report = ShellNativeHybrid::solveNativeHybridShell(problem, mesh, options);

    printf("[native_hybrid] phase=%s live_handoff=%d warmup_attempts=%d total_attempts=%d "
           "total_evaluations=%d total_hessians=%d status=%s curvature=%s accepted=%d "
           "energy=%.17g gradient=%.17g\n",
           report.phase.c_str(), int(report.transitioned),
           report.lbfgsAttempts,
           report.terminal.attempts, report.evaluations(),
           report.terminal.hessians + report.verificationHessians,
           report.terminal.status.c_str(), report.curvature.c_str(), int(report.accepted),
           report.energy, report.gradientNorm);
    fflush(stdout);

    CycleSolveResult out;
    out.code = report.code();
    out.iterations = report.iterations();
    out.evaluations = report.evaluations();
    out.gradientNorm = report.gradientNorm;
    out.converged = report.accepted;
    out.totalEnergy = report.energy;
    out.terminationStatus = report.terminal.status;
    out.lastNativeReport = report.proof(options.gradientTolerance);

    std::ofstream canonicalProof(tag + "_native_hybrid_proof.jsonl", std::ios::app);
    report.writeProof(canonicalProof, options.gradientTolerance);

    if(nhCfg.exportState && isTerminalEndpoint && report.accepted)
    {
        SimulationExporter::writeNativeHybridStateJson(
            tag + "_native_hybrid_state.json",
            mesh, materialCoordinates, out.lastNativeReport, E, nu, hTotal);
    }
    return out;
}
#endif

template<typename tMesh>
inline CycleSolveResult solveCycle(
    tMesh& mesh,
    EnergyOperatorList<tMesh>& engOps,
    const ContinuationConfig& contCfg,
    const NativeHybridCliConfig& nhCfg,
    const Eigen::Ref<const Eigen::MatrixXd>& materialCoordinates,
    const Real E,
    const Real nu,
    const Real hTotal,
    const std::string& tag,
    const int executedCycle,
    const int requestedCycles,
    const tVecMat2d& pathStartAformsTop,
    const tVecMat2d& pathStartAformsBot,
    const tVecMat2d& pathEndAformsTop,
    const tVecMat2d& pathEndAformsBot,
    const Eigen::VectorXi& pathStartPassCount,
    const Eigen::VectorXi& pathEndPassCount,
    const Eigen::VectorXd& pathStartState,
    tVecMat2d& aformsTop,
    tVecMat2d& aformsBot,
    Eigen::VectorXi& totalPassCount,
    std::ofstream& convergenceSummary)
{
    const int nVert = mesh.getNumberOfVertices();
    const int nFaces = mesh.getNumberOfFaces();
    const int pathDofCount = 3 * nVert + mesh.getNumberOfEdges();
    Eigen::Map<Eigen::VectorXd> pathState(mesh.getDataPointer(), pathDofCount);
    const std::vector<char> constrainedMask = ShellEquilibrium::constrainedDofMask(mesh);

    auto setPathLoad = [&](const Real lambda)
    {
        if(lambda <= 0.0)
        {
            aformsTop = pathStartAformsTop;
            aformsBot = pathStartAformsBot;
            return;
        }
        if(lambda >= 1.0)
        {
            aformsTop = pathEndAformsTop;
            aformsBot = pathEndAformsBot;
            return;
        }
        for(int face = 0; face < nFaces; ++face)
        {
            aformsTop[face] = pathStartAformsTop[face] + lambda * (pathEndAformsTop[face] - pathStartAformsTop[face]);
            aformsBot[face] = pathStartAformsBot[face] + lambda * (pathEndAformsBot[face] - pathStartAformsBot[face]);
        }
    };

    const bool startStateIsFlat =
        ShellContinuation::isFlatState(mesh.getCurrentConfiguration().getVertices(), 1e-9);

    Real acceptedLambda = 0.0;
    Real stepSize = contCfg.adaptive ? contCfg.initialStep : 1.0;
    if(contCfg.adaptive)
    {
        const Real effectiveTargetJump =
            (startStateIsFlat && contCfg.flatStrainJump > 0.0) ? contCfg.flatStrainJump : contCfg.targetStrainJump;
        if(effectiveTargetJump > 0.0)
        {
            const Real fullStepStrainJump = ShellContinuation::computeMaxMetricStrainJump(
                pathStartAformsTop, pathEndAformsTop, pathStartAformsBot, pathEndAformsBot, 0.0, 1.0);
            stepSize = ShellContinuation::computeInitialStepFromStrainJump(
                contCfg.initialStep, contCfg.minStep, fullStepStrainJump, effectiveTargetJump);
        }
    }

    int retries = 0, attempt = 0, consecutiveSuccesses = 0;
    bool hadCutbackThisCycle = false, hasPrevAccepted = false;
    Real prevLambda = -1.0;
    Eigen::VectorXd prevAcceptedState;
    Eigen::VectorXd acceptedState = pathStartState;
    totalPassCount = pathStartPassCount;
    setPathLoad(0.0);

    CycleSolveResult lastResult;
#ifdef SHELL_WITH_NATIVE_HYBRID
    const std::string initialIdentity = ShellNativeHybrid::shellObjectiveFingerprint(mesh, E, nu, hTotal);
    ShellNativeHybrid::ShellProblem<tMesh, EnergyOperatorList<tMesh>> problem(
        mesh, engOps, E, nu, hTotal, initialIdentity, "local_dihedral_csc", contCfg.hessianThreads);
#endif

    while(acceptedLambda < 1.0)
    {
        if(1.0 - acceptedLambda <= 1e-12) break;
        const Real trialLambda = ShellContinuation::snapTrialLoad(acceptedLambda, stepSize);
        const Real metricStrainJump = ShellContinuation::computeMaxMetricStrainJump(
            pathStartAformsTop, pathEndAformsTop, pathStartAformsBot, pathEndAformsBot, acceptedLambda, trialLambda);

        ++attempt;
        setPathLoad(trialLambda);
        if(trialLambda >= 1.0)
        {
            aformsTop = pathEndAformsTop;
            aformsBot = pathEndAformsBot;
        }

#ifdef SHELL_WITH_NATIVE_HYBRID
        const std::string substepId = ShellNativeHybrid::shellObjectiveFingerprint(mesh, E, nu, hTotal);
        problem.refreshTargets(substepId);

        Eigen::VectorXd trialInit = acceptedState;
        const Eigen::Map<const Eigen::MatrixXd> acceptedVerts(acceptedState.data(), nVert, 3);
        if(ShellContinuation::isFlatState(acceptedVerts, 1e-9) && contCfg.flatSeed > 0.0)
        {
            ShellContinuation::applyFlatStateSeed(
                trialInit, nVert, materialCoordinates, constrainedMask, contCfg.flatSeed, hTotal);
        }
        else if(hasPrevAccepted && acceptedLambda > prevLambda && prevLambda >= 0.0)
        {
            const Eigen::VectorXd xSec = ShellContinuation::computeSecantPredictor(
                prevAcceptedState, prevLambda, acceptedState, acceptedLambda, trialLambda, constrainedMask);
            try
            {
                const Real eBase = problem.evaluateEnergy(acceptedState);
                const Real eSec = problem.evaluateEnergy(xSec);
                if(std::isfinite(eBase) && std::isfinite(eSec) && eSec < eBase)
                    trialInit = xSec;
            }
            catch(...)
            {
                trialInit = acceptedState;
            }
        }

        pathState = trialInit;
        mesh.updateDeformedConfiguration();

        const bool isIntermediateSubstep = (trialLambda < 1.0);
        const bool isTerminalEndpoint = (executedCycle == requestedCycles && trialLambda >= 1.0);
        lastResult = runSingleNativeHybridSolve(
            mesh, problem, contCfg, nhCfg, materialCoordinates, E, nu, hTotal,
            tag, isIntermediateSubstep, isTerminalEndpoint, substepId);
#endif

        convergenceSummary
            << executedCycle << ",1,physical," << attempt << "," << acceptedLambda << ","
            << trialLambda << "," << (trialLambda - acceptedLambda) << "," << retries << ","
            << contCfg.equilibriumSolver << "," << lastResult.code << "," << lastResult.iterations << ","
            << lastResult.evaluations << "," << lastResult.gradientNorm << ","
            << (lastResult.converged ? 1 : 0) << "," << lastResult.totalEnergy << ","
            << lastResult.terminationStatus << "," << metricStrainJump << "\n";
        convergenceSummary.flush();

        if(lastResult.converged)
        {
            prevLambda = acceptedLambda;
            prevAcceptedState = acceptedState;
            hasPrevAccepted = true;
            acceptedLambda = trialLambda;
            acceptedState = pathState;
            retries = 0;
            ++consecutiveSuccesses;
            if(contCfg.adaptive)
            {
                const int requiredStreak = hadCutbackThisCycle ? contCfg.postCutbackStreak : 1;
                const Real nextStep = ShellContinuation::computeNextStepOnSuccess(
                    stepSize, contCfg.maxStep, contCfg.growth, consecutiveSuccesses,
                    requiredStreak, metricStrainJump, contCfg.targetStrainJump);
                if(nextStep > stepSize)
                {
                    stepSize = nextStep;
                    consecutiveSuccesses = 0;
                }
            }
            continue;
        }

        pathState = acceptedState;
        mesh.updateDeformedConfiguration();
        setPathLoad(acceptedLambda);
        ++retries;
        hadCutbackThisCycle = true;
        consecutiveSuccesses = 0;
        if(!contCfg.adaptive || retries > contCfg.maxRetries ||
           (trialLambda - acceptedLambda) <= contCfg.minStep * (1.0 + 10.0 * std::numeric_limits<Real>::epsilon()))
            throw std::runtime_error(
                "zigzag_sequence: equilibrium corrector failed at cycle " +
                std::to_string(executedCycle) + ", lambda=" + std::to_string(trialLambda) +
                ", gradient_norm=" + std::to_string(lastResult.gradientNorm) +
                ", termination=" + lastResult.terminationStatus + ".");
        stepSize = ShellContinuation::computeNextStepOnFailure(trialLambda, acceptedLambda, contCfg.minStep);
    }

    aformsTop = pathEndAformsTop;
    aformsBot = pathEndAformsBot;
    totalPassCount = pathEndPassCount;
    return lastResult;
}

} // namespace ContinuationSolver

#endif // CONTINUATION_SOLVER_HPP

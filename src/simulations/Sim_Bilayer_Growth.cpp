//
//  Sim_Bilayer_Growth.cpp
//  Bilayer discrete-shell forming simulation driver.
//  Licensed under the BSD 3-Clause License (see LICENSE).
//

#include "Sim_Bilayer_Growth.hpp"
#include "CombinedOperator_Parametric.hpp"
#include "ContinuationSolver.hpp"
#include "EnergyOperatorList.hpp"
#include "Geometry.hpp"
#include "MaterialProperties.hpp"
#include "SequenceAccumulator.hpp"
#include "SimulationExporter.hpp"
#include "ZigZagSequenceGrowth.hpp"

#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <string>

void Sim_Bilayer_Growth::run()
{
    const std::string runCase = parser.parse<std::string>("-case", "");
    if(runCase == "custom")
        runCustomGrowth();
    else
    {
        std::cout << "No valid runCase defined. Options are:\n";
        std::cout << "\t -case custom\n";
    }
}

void Sim_Bilayer_Growth::runCustomGrowth()
{
    const std::string growthType = parser.parse<std::string>("-growth_type", "zigzag_sequence");
    if(growthType != "zigzag_sequence")
        throw std::runtime_error(
            "Unknown -growth_type '" + growthType + "'. Supported value is 'zigzag_sequence'.");

    const Real marginX = parser.parse<Real>("-margin_x", 0.0);
    const Real marginY = parser.parse<Real>("-margin_y", 0.0);
    tag = "bilayer_zigzag_sequence";

    initForwardProblem();

    const Real E = 1.0;
    const Real nu = 0.33;
    const Real hTotal = parser.parse<Real>("-h_total", 0.003);
    const int nVert = mesh.getNumberOfVertices();
    const auto connect = mesh.getTopology().getFace2Vertices();
    const int nFaces = mesh.getNumberOfFaces();
    const Eigen::MatrixXd materialCoordinates = mesh.getRestConfiguration().getVertices().leftCols(2);

    if(parser.parse<int>("-nsteps", 1) != 1)
        throw std::runtime_error("zigzag_sequence owns the loading loop; use -nsteps 1.");

    const std::string cycleFile = parser.parse<std::string>("-cycle_file", "");
    if(cycleFile.empty())
        throw std::runtime_error("zigzag_sequence: provide -cycle_file sequence.json.");

    const zigzag_sequence::SequenceConfig sequence = zigzag_sequence::loadSequenceJson(cycleFile);
    const std::string sequenceSolveMode = parser.parse<std::string>("-sequence_solve_mode", "every_cycle");
    if(sequenceSolveMode != "every_cycle" && sequenceSolveMode != "final_only")
        throw std::runtime_error("-sequence_solve_mode must be every_cycle or final_only.");

    int requestedCycles = 0;
    for(const auto& tp : sequence.toolpaths) requestedCycles += tp.repeat;

    std::cout << "[zigzag_sequence] file=" << cycleFile
              << ", enabled_toolpaths=" << sequence.toolpaths.size()
              << ", hardening_beta=" << sequence.hardening.beta
              << ", hardening_floor=" << sequence.hardening.floor << "\n";

    tVecMat2d& aformsBot = mesh.getRestConfiguration().getFirstFundamentalForms<bottom>();
    tVecMat2d& aformsTop = mesh.getRestConfiguration().getFirstFundamentalForms<top>();
    const tVecMat2d initialAformsBot = aformsBot;
    const tVecMat2d initialAformsTop = aformsTop;
    const tVecMat2d initialBforms = mesh.getRestConfiguration().getSecondFundamentalForms();
    Eigen::VectorXi totalPassCount = Eigen::VectorXi::Zero(nFaces);

    MaterialProperties_Iso_Constant matpropBot(E, nu, hTotal);
    MaterialProperties_Iso_Constant matpropTop(E, nu, hTotal);
    CombinedOperator_Parametric<tMesh, Material_Isotropic, bottom> engOpBot(matpropBot);
    CombinedOperator_Parametric<tMesh, Material_Isotropic, top> engOpTop(matpropTop);
    EnergyOperatorList<tMesh> engOps({&engOpBot, &engOpTop});

    const Real tol = parser.parse<Real>("-tol", 1e-12);
    const bool sequenceWarmStart = parser.parse<bool>("-sequence_warm_start", true);
    const int minimizeEvery = parser.parse<int>("-sequence_minimize_every", 1);
    if(minimizeEvery < 1)
        throw std::runtime_error("zigzag_sequence: -sequence_minimize_every must be >= 1.");

    const auto contCfg = ContinuationSolver::ContinuationConfig::loadFromParser(parser, tol);
    const auto nhCfg = ContinuationSolver::NativeHybridCliConfig::loadFromParser(parser);
    if(contCfg.adaptive && minimizeEvery != 1)
        throw std::runtime_error(
            "zigzag_sequence: adaptive continuation requires -sequence_minimize_every 1 "
            "so every physical path is equilibrated.");

    const std::string metricUpdateName = parser.parse<std::string>("-metric_update", "multiplicative");
    GrowthMetricUpdate metricUpdate = GrowthMetricUpdate::Multiplicative;
    if(metricUpdateName == "recursive_linearized")
        metricUpdate = GrowthMetricUpdate::RecursiveLinearized;
    else if(metricUpdateName == "reference_additive_linearized")
        metricUpdate = GrowthMetricUpdate::ReferenceAdditiveLinearized;
    else if(metricUpdateName != "multiplicative")
        throw std::runtime_error(
            "zigzag_sequence: -metric_update must be 'multiplicative', "
            "'recursive_linearized', or 'reference_additive_linearized'.");

    std::ofstream history("sequence_history.csv");
    if(!history) throw std::runtime_error("Cannot write sequence_history.csv");
    history << "cycle,solved,hit_events,max_total_hits\n";

    const std::string summaryFilename = tag + "_summary.csv";
    std::ofstream summary(summaryFilename);
    if(!summary) throw std::runtime_error("zigzag_sequence: cannot open summary CSV: " + summaryFilename);
    summary << std::setprecision(17)
            << "executed_cycle_index,toolpath_id,toolpath_sequence_index,repeat_index,repeat_count,"
            << "operation_count,hit_event_count,covered_face_count,max_hits_on_one_face_this_cycle,"
            << "max_total_face_hit_count,hardening_factor_min,hardening_factor_mean,hardening_factor_max,"
            << "max_abs_top_increment,max_abs_bottom_increment,max_displacement,min_U3,max_U3,"
            << "total_energy,max_tangency_error,max_bbar_drift,mapping_file,final_file\n";
    summary.flush();

    std::ofstream convergenceSummary("sequence_convergence.csv");
    if(!convergenceSummary) throw std::runtime_error("zigzag_sequence: cannot open sequence_convergence.csv.");
    convergenceSummary
        << "executed_cycle_index,minimization_performed,state_kind,substep_attempt,lambda_from,"
        << "lambda_trial,step_size,retry_count,solver,solver_code,iterations,evaluations,"
        << "final_gradient_norm,equilibrium_accepted,recomputed_energy,termination_status,"
        << "max_metric_strain_jump\n"
        << std::setprecision(17);

    const Eigen::VectorXi zeroHits = Eigen::VectorXi::Zero(nFaces);
    const Eigen::VectorXd zeroField = Eigen::VectorXd::Zero(nFaces);
    const std::string initialBase = tag + "_cycle_000_initial";
    SimulationExporter::writeSequenceState(
        mesh, materialCoordinates, connect, sequence.hardening, aformsTop, aformsBot, initialBforms,
        totalPassCount, 0, initialBase, zeroHits, zeroField, zeroField, zeroField,
        zeroField, zeroField, zeroField);

    int executedCycle = 0, toolpathSeqIdx = 0, equilibriumSolves = 0;
    std::string calibrationFinalFile;
    Real calibrationEnergy = 0.0;
    zigzag_sequence::json solveRecords = zigzag_sequence::json::array();

    for(const auto& toolpath : sequence.toolpaths)
    {
        ++toolpathSeqIdx;
        const auto toolpathHits = SequenceAccumulator::collectToolpathHits(
            materialCoordinates, connect, sequence, toolpath, marginX, marginY);
        const std::string safeId = SimulationExporter::sanitizeIdentifier(toolpath.id);

        for(int repeatIndex = 1; repeatIndex <= toolpath.repeat; ++repeatIndex)
        {
            if(!sequenceWarmStart) mesh.resetToRestState();
            ++executedCycle;

            const bool minimizeThisCycle =
                (executedCycle % minimizeEvery == 0) || (executedCycle == requestedCycles);
            const bool solveThisCycle =
                (sequenceSolveMode == "every_cycle") || (executedCycle == requestedCycles);
            const std::string cyclePrefix = tag + "_cycle_" + helpers::ToString(executedCycle, 3) +
                                            "_" + safeId + "_r" + helpers::ToString(repeatIndex, 3);
            const std::string finalBase = cyclePrefix + "_final" + (minimizeThisCycle ? "" : "_pending");

            const bool useFullPath = (sequenceSolveMode == "final_only" && contCfg.adaptive);
            const tVecMat2d pathStartAformsTop = useFullPath ? initialAformsTop : aformsTop;
            const tVecMat2d pathStartAformsBot = useFullPath ? initialAformsBot : aformsBot;
            const Eigen::VectorXi pathStartPassCount = totalPassCount;
            const Eigen::VectorXd pathStartState =
                Eigen::Map<const Eigen::VectorXd>(mesh.getDataPointer(), 3 * nVert + mesh.getNumberOfEdges());

            const auto acc = SequenceAccumulator::accumulateCycleHits(
                mesh, materialCoordinates, connect, sequence, toolpath.operation, toolpathHits,
                metricUpdate, initialBforms, aformsTop, aformsBot, totalPassCount);

            const bool actuallySolved = solveThisCycle && minimizeThisCycle;
            history << executedCycle << "," << (actuallySolved ? 1 : 0) << ","
                    << toolpathHits.hits.size() << "," << totalPassCount.maxCoeff() << "\n";
            history.flush();
            if(!solveThisCycle) continue;

            Real totalEnergy = std::numeric_limits<Real>::quiet_NaN();
            const tVecMat2d pathEndAformsTop = aformsTop;
            const tVecMat2d pathEndAformsBot = aformsBot;
            const Eigen::VectorXi pathEndPassCount = totalPassCount;
            if(minimizeThisCycle)
            {
                const auto res = ContinuationSolver::solveCycle(
                    mesh, engOps, contCfg, nhCfg, materialCoordinates, E, nu, hTotal, tag,
                    executedCycle, requestedCycles,
                    pathStartAformsTop, pathStartAformsBot, pathEndAformsTop, pathEndAformsBot,
                    pathStartPassCount, pathEndPassCount, pathStartState,
                    aformsTop, aformsBot, totalPassCount, convergenceSummary);
                totalEnergy = res.totalEnergy;
                ++equilibriumSolves;
                solveRecords.push_back({
                    {"cycle", executedCycle}, {"return_code", res.code},
                    {"reported_eps", res.gradientNorm}, {"return_code_available", true},
                    {"native_hybrid", res.lastNativeReport}});
            }
            else
            {
                convergenceSummary << executedCycle << ",0,pending,0,0,0,0,0," << contCfg.equilibriumSolver
                                   << ",-1,0,0,nan,0,nan,not_minimized,0.0\n";
                convergenceSummary.flush();
                totalEnergy = engOps.compute(mesh);
            }

            if(!std::isfinite(totalEnergy))
                throw std::runtime_error("Sequence energy is not finite.");
            calibrationEnergy = totalEnergy;
            calibrationFinalFile = finalBase + ".vtp";
            SimulationExporter::writeSequenceState(
                mesh, materialCoordinates, connect, sequence.hardening, aformsTop, aformsBot,
                initialBforms, totalPassCount, executedCycle, finalBase,
                toolpathHits.hitsThisCycle, acc.incG1Top, acc.incG2Top, acc.incG1Bot, acc.incG2Bot,
                acc.qFirst, acc.qLast);

            const Eigen::MatrixXd U = mesh.getCurrentConfiguration().getVertices() -
                                      mesh.getRestConfiguration().getVertices();
            summary << executedCycle << "," << SimulationExporter::csvQuote(toolpath.id) << ","
                    << toolpathSeqIdx << "," << repeatIndex << "," << toolpath.repeat << ",1,"
                    << toolpathHits.hits.size() << "," << acc.coveredFaces << ","
                    << toolpathHits.hitsThisCycle.maxCoeff() << "," << totalPassCount.maxCoeff() << ","
                    << acc.qMin << "," << acc.qMean << "," << acc.qMax << ","
                    << acc.maxAbsTopIncrement << "," << acc.maxAbsBotIncrement << ","
                    << U.rowwise().norm().maxCoeff() << "," << U.col(2).minCoeff() << ","
                    << U.col(2).maxCoeff() << "," << totalEnergy << ",0,"
                    << acc.maxBformDrift << "," << SimulationExporter::csvQuote("") << ","
                    << SimulationExporter::csvQuote(finalBase + ".vtp") << "\n";
            summary.flush();

            std::cout << "[zigzag_sequence] cycle=" << executedCycle
                      << ", toolpath='" << toolpath.id << "', repeat=" << repeatIndex << "/"
                      << toolpath.repeat << ", events=" << toolpathHits.hits.size()
                      << ", max_total_hits=" << totalPassCount.maxCoeff()
                      << ", energy=" << totalEnergy << "\n";
        }
    }

    std::cout << "[zigzag_sequence] completed " << executedCycle
              << " physical cycles. Summary: " << summaryFilename << "\n";
    SimulationExporter::writeSequenceResultJson(
        "sequence_result.json", sequenceSolveMode, executedCycle, equilibriumSolves,
        initialBase + ".vtp", calibrationFinalFile, calibrationEnergy,
        contCfg.equilibriumSolver, solveRecords);
}

void Sim_Bilayer_Growth::initForwardProblem()
{
    const std::string geometryCase = parser.parse<std::string>("-geometry", "rectangle");
    if(geometryCase != "rectangle")
        throw std::runtime_error("Unsupported -geometry '" + geometryCase + "'. Supported value is 'rectangle'.");

    const Real res = parser.parse<Real>("-res", 0.03);
    const Real Lx = parser.parse<Real>("-lx", 0.5);
    const Real Ly = parser.parse<Real>("-ly", 0.5);
    RectangularPlate_RightAngle geometry(Lx, Ly, 2.0 * Lx * res, false, false);
    mesh.init(geometry);
}

void Sim_Bilayer_Growth::init() {}

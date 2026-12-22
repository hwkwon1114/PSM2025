#ifndef SIMULATION_EXPORTER_HPP
#define SIMULATION_EXPORTER_HPP

#include "ComputeCurvatures.hpp"
#include "WriteVTK.hpp"
#include "ZigZagSequenceGrowth.hpp"

#include <Eigen/Dense>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace SimulationExporter
{

inline std::string sanitizeIdentifier(const std::string& input)
{
    std::string output;
    output.reserve(input.size());
    for(const char c : input)
    {
        if(std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-')
            output.push_back(c);
        else
            output.push_back('_');
    }
    return output.empty() ? std::string("toolpath") : output;
}

inline std::string csvQuote(const std::string& input)
{
    std::string escaped = "\"";
    for(const char c : input)
    {
        if(c == '\"') escaped += "\"\"";
        else escaped.push_back(c);
    }
    escaped += "\"";
    return escaped;
}

namespace detail
{

inline void writeDouble(std::ostream& out, const double value)
{
    if(!std::isfinite(value))
        throw std::runtime_error("Nonfinite value in native hybrid state export");
    char buf[40];
    const int n = std::snprintf(buf, sizeof(buf), "%.17g", value);
    if(n <= 0 || n >= static_cast<int>(sizeof(buf)))
        throw std::runtime_error("Failed formatting floating-point value for JSON export");
    out.write(buf, n);
}

template<typename Derived>
inline void streamMatrixDoubleJson(std::ostream& out, const Eigen::MatrixBase<Derived>& matrix)
{
    out.put('[');
    for(Eigen::Index i = 0; i < matrix.rows(); ++i)
    {
        if(i > 0) out.put(',');
        out.put('[');
        for(Eigen::Index j = 0; j < matrix.cols(); ++j)
        {
            if(j > 0) out.put(',');
            writeDouble(out, static_cast<double>(matrix(i, j)));
        }
        out.put(']');
    }
    out.put(']');
}

template<typename Derived>
inline void streamMatrixIntJson(std::ostream& out, const Eigen::MatrixBase<Derived>& matrix)
{
    out.put('[');
    for(Eigen::Index i = 0; i < matrix.rows(); ++i)
    {
        if(i > 0) out.put(',');
        out.put('[');
        for(Eigen::Index j = 0; j < matrix.cols(); ++j)
        {
            if(j > 0) out.put(',');
            out << matrix(i, j);
        }
        out.put(']');
    }
    out.put(']');
}

} // namespace detail

template<typename tMesh>
inline void writeSequenceState(
    tMesh& mesh,
    const Eigen::Ref<const Eigen::MatrixXd>& materialCoordinates,
    const Eigen::Ref<const Eigen::MatrixXi>& connect,
    const zigzag_sequence::HardeningConfig& hardening,
    const tVecMat2d& aformsTop,
    const tVecMat2d& aformsBot,
    const tVecMat2d& initialBforms,
    const Eigen::VectorXi& totalPassCount,
    const int executedCycle,
    const std::string& filebase,
    const Eigen::VectorXi& hitsThisCycle,
    const Eigen::VectorXd& incG1Top,
    const Eigen::VectorXd& incG2Top,
    const Eigen::VectorXd& incG1Bot,
    const Eigen::VectorXd& incG2Bot,
    const Eigen::VectorXd& qFirst,
    const Eigen::VectorXd& qLast)
{
    const int nFaces = static_cast<int>(connect.rows());
    const Eigen::MatrixXd X0 = mesh.getRestConfiguration().getVertices();
    const Eigen::MatrixXd X = mesh.getCurrentConfiguration().getVertices();
    WriteVTK writer(X, connect);

    const Eigen::MatrixXd U = X - X0;
    const Eigen::VectorXd U3 = U.col(2);
    const Eigen::VectorXd Umag = U.rowwise().norm();
    const Eigen::VectorXd materialU = materialCoordinates.col(0);
    const Eigen::VectorXd materialV = materialCoordinates.col(1);
    const Eigen::VectorXd hitsReal = hitsThisCycle.cast<Real>();
    const Eigen::VectorXd totalHitsReal = totalPassCount.cast<Real>();
    const Eigen::VectorXd cycleField = Eigen::VectorXd::Constant(nFaces, static_cast<Real>(executedCycle));

    Eigen::VectorXd qNext = Eigen::VectorXd::Zero(nFaces);
    Eigen::VectorXd aTop11(nFaces), aTop12(nFaces), aTop22(nFaces);
    Eigen::VectorXd aBot11(nFaces), aBot12(nFaces), aBot22(nFaces);
    Eigen::VectorXd bRef11(nFaces), bRef12(nFaces), bRef22(nFaces);
    Eigen::VectorXd bRefDrift(nFaces);

    const tVecMat2d& currentBforms = mesh.getRestConfiguration().getSecondFundamentalForms();
    for(int face = 0; face < nFaces; ++face)
    {
        if(hitsThisCycle(face) > 0)
            qNext(face) = zigzag_sequence::hardeningFactor(hardening, totalPassCount(face));

        aTop11(face) = aformsTop[face](0, 0);
        aTop12(face) = aformsTop[face](0, 1);
        aTop22(face) = aformsTop[face](1, 1);
        aBot11(face) = aformsBot[face](0, 0);
        aBot12(face) = aformsBot[face](0, 1);
        aBot22(face) = aformsBot[face](1, 1);
        bRef11(face) = currentBforms[face](0, 0);
        bRef12(face) = currentBforms[face](0, 1);
        bRef22(face) = currentBforms[face](1, 1);
        bRefDrift(face) = (currentBforms[face] - initialBforms[face]).norm();
    }

    writer.addVectorFieldToVertices(U, "U_from_cycle0");
    writer.addScalarFieldToVertices(U3, "U3_from_cycle0");
    writer.addScalarFieldToVertices(Umag, "Umag_from_cycle0");
    writer.addScalarFieldToVertices(materialU, "material_u");
    writer.addScalarFieldToVertices(materialV, "material_v");

    writer.addScalarFieldToFaces(cycleField, "executed_cycle_index");
    writer.addScalarFieldToFaces(hitsReal, "hits_this_cycle");
    writer.addScalarFieldToFaces(totalHitsReal, "total_hit_count");
    writer.addScalarFieldToFaces(qFirst, "hardening_factor_first_hit");
    writer.addScalarFieldToFaces(qLast, "hardening_factor_last_hit");
    writer.addScalarFieldToFaces(qNext, "hardening_factor_next_hit");

    writer.addScalarFieldToFaces(incG1Top, "effective_increment_g1_top_sum");
    writer.addScalarFieldToFaces(incG2Top, "effective_increment_g2_top_sum");
    writer.addScalarFieldToFaces(incG1Bot, "effective_increment_g1_bot_sum");
    writer.addScalarFieldToFaces(incG2Bot, "effective_increment_g2_bot_sum");

    writer.addScalarFieldToFaces(aTop11, "abar_top_11");
    writer.addScalarFieldToFaces(aTop12, "abar_top_12");
    writer.addScalarFieldToFaces(aTop22, "abar_top_22");
    writer.addScalarFieldToFaces(aBot11, "abar_bot_11");
    writer.addScalarFieldToFaces(aBot12, "abar_bot_12");
    writer.addScalarFieldToFaces(aBot22, "abar_bot_22");
    writer.addScalarFieldToFaces(bRef11, "bbar_ref_11");
    writer.addScalarFieldToFaces(bRef12, "bbar_ref_12");
    writer.addScalarFieldToFaces(bRef22, "bbar_ref_22");
    writer.addScalarFieldToFaces(bRefDrift, "bbar_reference_drift_norm");

    if(executedCycle > 0)
    {
        Eigen::VectorXd gauss(nFaces);
        Eigen::VectorXd mean(nFaces);
        ComputeCurvatures<tMesh> computeCurvatures;
        computeCurvatures.compute(mesh, gauss, mean);
        writer.addScalarFieldToFaces(gauss, "gauss");
        writer.addScalarFieldToFaces(mean, "mean");
    }

    writer.write(filebase);
}

template<typename tMesh>
inline void writeNativeHybridStateJson(
    const std::string& statePath,
    const tMesh& mesh,
    const Eigen::Ref<const Eigen::MatrixXd>& materialCoordinates,
    const zigzag_sequence::json& proofJson,
    const Real E,
    const Real nu,
    const Real hTotal)
{
    {
        std::ifstream previous(statePath);
        if(previous.good())
            throw std::runtime_error("Refusing to replace native hybrid state export");
    }

    std::vector<char> ioBuffer(1 << 16);
    std::ofstream stateFile(statePath, std::ios::binary | std::ios::trunc);
    if(!stateFile)
        throw std::runtime_error("Cannot open native hybrid state export");
    stateFile.rdbuf()->pubsetbuf(ioBuffer.data(), static_cast<std::streamsize>(ioBuffer.size()));

    stateFile << "{\"schema_version\":1,\"units\":\"metres\","
              << "\"scope\":\"selected equilibrium endpoint\","
              << "\"proof\":" << proofJson.dump() << ",\"positions\":";
    detail::streamMatrixDoubleJson(stateFile, mesh.getCurrentConfiguration().getVertices());
    stateFile << ",\"reference_positions\":";
    detail::streamMatrixDoubleJson(stateFile, mesh.getRestConfiguration().getVertices());
    stateFile << ",\"material_uv\":";
    detail::streamMatrixDoubleJson(stateFile, materialCoordinates);
    stateFile << ",\"faces\":";
    detail::streamMatrixIntJson(stateFile, mesh.getTopology().getFace2Vertices());
    stateFile << ",\"material\":{\"young\":";
    detail::writeDouble(stateFile, E);
    stateFile << ",\"nu\":";
    detail::writeDouble(stateFile, nu);
    stateFile << ",\"thickness\":";
    detail::writeDouble(stateFile, hTotal);
    stateFile << "}}\n";

    stateFile.close();
    if(!stateFile)
        throw std::runtime_error("Failed writing native hybrid state export");
}

inline void writeSequenceResultJson(
    const std::string& path,
    const std::string& solveMode,
    const int cycles,
    const int equilibriumSolves,
    const std::string& initialMesh,
    const std::string& finalMesh,
    const Real totalEnergy,
    const std::string& backend,
    const zigzag_sequence::json& solveRecords)
{
    zigzag_sequence::json result = {
        {"schema_version", 1},
        {"completed", true},
        {"solve_mode", solveMode},
        {"cycles", cycles},
        {"equilibrium_solves", equilibriumSolves},
        {"initial_mesh", initialMesh},
        {"final_mesh", finalMesh},
        {"total_energy", totalEnergy},
        {"backend", backend},
        {"solves", solveRecords}};
    std::ofstream resultFile(path);
    if(!resultFile) throw std::runtime_error("Cannot write " + path);
    resultFile << result.dump(2) << "\n";
    resultFile.close();
    if(!resultFile) throw std::runtime_error("Failed writing " + path);
}

} // namespace SimulationExporter

#endif // SIMULATION_EXPORTER_HPP

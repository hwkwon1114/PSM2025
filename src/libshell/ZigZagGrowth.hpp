//
//  ZigZagGrowth.hpp
//  Parametric zigzag toolpath geometry and material-hit collection.
//  Licensed under the BSD 3-Clause License (see LICENSE).
//

#pragma once
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace zigzag {

enum class StartMode {
    LeftBottom_Up
};

enum class ShiftFrame {
    Material,
    Pattern
};

struct PatternPlacement {
    bool use_material_bbox_center = true;
    Eigen::Vector2d center_uv_m = Eigen::Vector2d::Zero();
    Eigen::Vector2d shift_uv_m = Eigen::Vector2d::Zero();
    ShiftFrame shift_frame = ShiftFrame::Material;
    double rotation_deg = 0.0;
    bool require_inside_material_bounds = true;
};

enum class TopProfileMode {
    Uniform,
    CenterPeak,
    DirectionalDrift
};

struct Params {
    double Lv_mm      = 140.0;
    double alpha_deg  = 15.0;
    int    N_total    = 6;
    double w_mm       = 8.0;

    double offset_dx_mm = 0.0;
    double offset_dy_mm = 0.0;
    double rotation_deg = 0.0;

    bool last_wins    = true;
    StartMode start_mode = StartMode::LeftBottom_Up;
    bool zero_outside = true;

    TopProfileMode top_profile_mode = TopProfileMode::Uniform;
    double top_end_ratio = 1.0;
    double top_profile_power = 1.0;
    double directional_drift_coeff = 0.0;
    bool reverse_traversal = false;
};

inline double deg2rad(double deg) { return deg * std::numbers::pi / 180.0; }

inline Eigen::Matrix2d rot2d(double ang_rad)
{
    const double c = std::cos(ang_rad);
    const double s = std::sin(ang_rad);
    Eigen::Matrix2d R;
    R << c, -s,
         s,  c;
    return R;
}

inline double normalize_angle_pi(double a) {
    while (a <= -std::numbers::pi) a += 2.0 * std::numbers::pi;
    while (a >   std::numbers::pi) a -= 2.0 * std::numbers::pi;
    if (a < 0.0) a += std::numbers::pi;
    return a;
}

inline std::vector<double> parseCommaListReal(const std::string& s, int N, double default_val)
{
    std::vector<double> out;
    out.reserve(N);

    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        size_t b = item.find_first_not_of(" \t\r\n");
        size_t e = item.find_last_not_of(" \t\r\n");
        if (b == std::string::npos) continue;
        out.push_back(std::stod(item.substr(b, e - b + 1)));
        if ((int)out.size() >= N) break;
    }
    while ((int)out.size() < N) out.push_back(default_val);
    return out;
}

inline double dist_point_segment_2d(const Eigen::Vector2d& p,
                                    const Eigen::Vector2d& a,
                                    const Eigen::Vector2d& b)
{
    const Eigen::Vector2d ab = b - a;
    const double ab2 = ab.squaredNorm();
    if (ab2 <= 1e-30) return (p - a).norm();
    const double t = std::max(0.0, std::min(1.0, (p - a).dot(ab) / ab2));
    return (p - (a + t * ab)).norm();
}

inline TopProfileMode parseTopProfileMode(const std::string& s) {
    if (s == "uniform") return TopProfileMode::Uniform;
    if (s == "center_peak") return TopProfileMode::CenterPeak;
    if (s == "directional_drift") return TopProfileMode::DirectionalDrift;
    throw std::runtime_error("zigzag profile mode must be 'uniform', 'center_peak', or 'directional_drift'");
}

inline double path_coord_01_on_segment_2d(const Eigen::Vector2d& p,
                                          const Eigen::Vector2d& a,
                                          const Eigen::Vector2d& b)
{
    const Eigen::Vector2d ab = b - a;
    const double ab2 = ab.squaredNorm();
    if (ab2 <= 1e-30) return 0.5;
    return std::max(0.0, std::min(1.0, (p - a).dot(ab) / ab2));
}

inline double center_peak_profile_01(double s, double end_ratio, double power)
{
    const double endr = std::max(0.0, std::min(1.0, end_ratio));
    const double p = std::max(1e-12, power);
    return endr + (1.0 - endr) * std::pow(std::sin(std::numbers::pi * s), p);
}

struct StripSegment {
    Eigen::Vector2d a;
    Eigen::Vector2d b;
    double width;
    double gtop;
    double gbot;
    double ortho;
    double angle_rad;
};

struct MaterialHit {
    int face_idx = -1;
    int strip_idx = -1;
    double angle_rad = 0.0;
    double gtop = 0.0;
    double gbot = 0.0;
    double ortho = 0.0;
    double path_coord_01 = 0.5;
    double top_profile = 1.0;
};

inline std::vector<StripSegment> buildZigZagStrips(const Params& zz,
                                                   const std::vector<double>& gtop_list,
                                                   const std::vector<double>& gbot_list,
                                                   const std::vector<double>& ortho_list)
{
    if (zz.N_total < 2) throw std::runtime_error("zigzag_N must be >= 2");
    const int N_incl = zz.N_total - 2;

    const double Lv = zz.Lv_mm * 1e-3;
    const double w  = zz.w_mm  * 1e-3;
    const double p  = Lv * std::tan(deg2rad(zz.alpha_deg));

    const double y_bot = -0.5 * Lv;
    const double y_top = +0.5 * Lv;
    const double W = (N_incl > 0) ? (N_incl * p) : 0.0;
    const double x_L = -0.5 * W;
    const double x_R = +0.5 * W;

    std::vector<Eigen::Vector2d> pts;
    pts.reserve(2 + N_incl + 1);
    pts.emplace_back(x_L, y_bot);
    pts.emplace_back(x_L, y_top);
    for (int j = 1; j <= N_incl; ++j) {
        const double x = x_L + j * p;
        const double y = (j % 2 == 1) ? y_bot : y_top;
        pts.emplace_back(x, y);
    }
    const double y_other = (std::abs(pts.back().y() - y_top) < 1e-15) ? y_bot : y_top;
    pts.emplace_back(x_R, y_other);

    std::vector<StripSegment> strips;
    strips.reserve(zz.N_total);
    auto make_strip = [&](int k, const Eigen::Vector2d& a2, const Eigen::Vector2d& b2) {
        StripSegment s;
        s.a = a2;
        s.b = b2;
        s.width = w;
        s.gtop  = gtop_list.at(k);
        s.gbot  = gbot_list.at(k);
        s.ortho = ortho_list.at(k);
        const Eigen::Vector2d d = b2 - a2;
        s.angle_rad = normalize_angle_pi(std::atan2(d.y(), d.x()));
        return s;
    };

    strips.push_back(make_strip(0, pts[0], pts[1]));
    for (int k = 1; k <= N_incl; ++k)
        strips.push_back(make_strip(k, pts[k], pts[k + 1]));
    strips.push_back(make_strip(zz.N_total - 1, pts[pts.size() - 2], pts[pts.size() - 1]));

    if (zz.reverse_traversal) {
        std::reverse(strips.begin(), strips.end());
        for (auto& s : strips) {
            std::swap(s.a, s.b);
            const Eigen::Vector2d d = s.b - s.a;
            s.angle_rad = normalize_angle_pi(std::atan2(d.y(), d.x()));
        }
    }
    return strips;
}

inline void checkPlacedFootprintInsideMaterialBounds(
    const std::vector<StripSegment>& strips,
    const double half_w,
    const double umin,
    const double umax,
    const double vmin,
    const double vmax,
    const PatternPlacement& placement)
{
    if (strips.empty() || !placement.require_inside_material_bounds)
        return;

    double xmin = 1e300, xmax = -1e300, ymin = 1e300, ymax = -1e300;
    for (const auto& strip : strips) {
        xmin = std::min(xmin, std::min(strip.a.x(), strip.b.x()));
        xmax = std::max(xmax, std::max(strip.a.x(), strip.b.x()));
        ymin = std::min(ymin, std::min(strip.a.y(), strip.b.y()));
        ymax = std::max(ymax, std::max(strip.a.y(), strip.b.y()));
    }
    xmin -= half_w; xmax += half_w;
    ymin -= half_w; ymax += half_w;

    const Eigen::Vector2d materialCenter(0.5 * (umin + umax), 0.5 * (vmin + vmax));
    const Eigen::Vector2d center = placement.use_material_bbox_center ? materialCenter : placement.center_uv_m;

    const double rot_rad = deg2rad(placement.rotation_deg);
    const Eigen::Matrix2d R = rot2d(rot_rad);
    const Eigen::Vector2d translation =
        placement.shift_frame == ShiftFrame::Material ? placement.shift_uv_m : R * placement.shift_uv_m;

    const Eigen::Vector2d corners[4] = {
        {xmin, ymin}, {xmin, ymax}, {xmax, ymin}, {xmax, ymax}
    };

    double placedUmin = 1e300, placedUmax = -1e300, placedVmin = 1e300, placedVmax = -1e300;
    for (const auto& corner : corners) {
        const Eigen::Vector2d placed = center + R * corner + translation;
        placedUmin = std::min(placedUmin, placed.x());
        placedUmax = std::max(placedUmax, placed.x());
        placedVmin = std::min(placedVmin, placed.y());
        placedVmax = std::max(placedVmax, placed.y());
    }

    const double tol = 1e-12 * std::max(1.0, std::max(umax - umin, vmax - vmin));
    if (placedUmin < umin - tol || placedUmax > umax + tol ||
        placedVmin < vmin - tol || placedVmax > vmax + tol)
    {
        std::ostringstream oss;
        oss << "zigzag placement moves footprint outside material bounds.\n"
            << "Placed footprint: u=[" << placedUmin << ", " << placedUmax
            << "], v=[" << placedVmin << ", " << placedVmax << "] m\n"
            << "Material bounds: u=[" << umin << ", " << umax
            << "], v=[" << vmin << ", " << vmax << "] m";
        throw std::runtime_error(oss.str());
    }
}

inline void collectMaterialCoordinateHits(
    const Eigen::Ref<const Eigen::MatrixXd> materialCoordinates,
    const Eigen::Ref<const Eigen::MatrixXi> face2vertices,
    const Params& zz,
    const PatternPlacement& placement,
    const std::vector<double>& gtop_list,
    const std::vector<double>& gbot_list,
    const std::vector<double>& ortho_list,
    std::vector<MaterialHit>& hits,
    Eigen::VectorXi* hitCountFaces = nullptr)
{
    if (materialCoordinates.cols() < 2)
        throw std::runtime_error(
            "zigzag::collectMaterialCoordinateHits(placement): materialCoordinates must have at least 2 columns.");

    const int nFaces = face2vertices.rows();
    if ((int)gtop_list.size() != zz.N_total ||
        (int)gbot_list.size() != zz.N_total ||
        (int)ortho_list.size() != zz.N_total)
        throw std::runtime_error(
            "zigzag::collectMaterialCoordinateHits(placement): parameter lists must have size N_total.");
    if (hitCountFaces && hitCountFaces->size() != nFaces)
        throw std::runtime_error(
            "zigzag::collectMaterialCoordinateHits(placement): hitCountFaces size mismatch.");

    if (face2vertices.size() > 0 &&
        (face2vertices.minCoeff() < 0 || face2vertices.maxCoeff() >= materialCoordinates.rows()))
        throw std::runtime_error(
            "zigzag::collectMaterialCoordinateHits(placement): face index exceeds material-coordinate array.");

    const auto strips = buildZigZagStrips(zz, gtop_list, gbot_list, ortho_list);
    const double half_w = 0.5 * zz.w_mm * 1e-3;
    const double umin = materialCoordinates.col(0).minCoeff();
    const double umax = materialCoordinates.col(0).maxCoeff();
    const double vmin = materialCoordinates.col(1).minCoeff();
    const double vmax = materialCoordinates.col(1).maxCoeff();

    checkPlacedFootprintInsideMaterialBounds(strips, half_w, umin, umax, vmin, vmax, placement);

    const Eigen::Vector2d materialCenter(0.5 * (umin + umax), 0.5 * (vmin + vmax));
    const Eigen::Vector2d center = placement.use_material_bbox_center ? materialCenter : placement.center_uv_m;

    const double rot_rad = deg2rad(placement.rotation_deg);
    const Eigen::Matrix2d R = rot2d(rot_rad);
    const Eigen::Matrix2d Rinv = rot2d(-rot_rad);
    const Eigen::Vector2d translation =
        placement.shift_frame == ShiftFrame::Material ? placement.shift_uv_m : R * placement.shift_uv_m;

    hits.clear();
    if (hitCountFaces) hitCountFaces->setZero();

    for (int k = 0; k < (int)strips.size(); ++k) {
        const auto& strip = strips[k];
        for (int face = 0; face < nFaces; ++face) {
            const int i0 = face2vertices(face, 0);
            const int i1 = face2vertices(face, 1);
            const int i2 = face2vertices(face, 2);
            const Eigen::Vector2d centroid(
                (materialCoordinates(i0, 0) + materialCoordinates(i1, 0) + materialCoordinates(i2, 0)) / 3.0,
                (materialCoordinates(i0, 1) + materialCoordinates(i1, 1) + materialCoordinates(i2, 1)) / 3.0);

            const Eigen::Vector2d local = Rinv * (centroid - center - translation);
            if (dist_point_segment_2d(local, strip.a, strip.b) > half_w)
                continue;

            const double s01 = path_coord_01_on_segment_2d(local, strip.a, strip.b);
            double profile = 1.0;
            if (zz.top_profile_mode == TopProfileMode::CenterPeak)
                profile = center_peak_profile_01(s01, zz.top_end_ratio, zz.top_profile_power);
            else if (zz.top_profile_mode == TopProfileMode::DirectionalDrift)
                profile = std::max(0.0, 1.0 + zz.directional_drift_coeff * (s01 - 0.5));

            MaterialHit hit;
            hit.face_idx = face;
            hit.strip_idx = k;
            hit.angle_rad = normalize_angle_pi(strip.angle_rad + rot_rad);
            hit.gtop = strip.gtop * profile;
            hit.gbot = strip.gbot;
            hit.ortho = strip.ortho;
            hit.path_coord_01 = s01;
            hit.top_profile = profile;
            hits.push_back(hit);
            if (hitCountFaces) (*hitCountFaces)(face) += 1;
        }
    }
}

} // namespace zigzag

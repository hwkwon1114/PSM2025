//
//  Geometry.hpp
//  Discrete-shell reference geometry generators.
//  Licensed under the BSD 3-Clause License (see LICENSE).
//

#ifndef Geometry_h
#define Geometry_h

#include "common.hpp"

#include <cmath>

class Geometry
{
protected:
    mutable bool verbose;

    void initVertexBoundaries(const int nVertices, Eigen::MatrixXb & vertices_bc) const
    {
        vertices_bc.resize(nVertices, 3);
        for(int i = 0; i < nVertices; ++i)
            vertices_bc.row(i) << false, false, false;
    }

public:
    Geometry() : verbose(true) {}

    virtual void get(Eigen::MatrixXd & vertices, Eigen::MatrixXi & face2vertices, Eigen::MatrixXb & vertices_bc) const = 0;
    virtual bool analyticNormals() const = 0;
    virtual Eigen::Vector3d getNormal(const Eigen::Vector3d pos) const = 0;
    virtual ~Geometry() = default;

    void setVerbose() const { verbose = true; }
    void setQuiet() const { verbose = false; }
};

class PlateGeometry : public Geometry
{
    virtual void getPlateGeometry(Eigen::MatrixXd & vertices, Eigen::MatrixXi & face2vertices, Eigen::MatrixXb & vertices_bc) const = 0;

public:
    void get(Eigen::MatrixXd & vertices, Eigen::MatrixXi & face2vertices, Eigen::MatrixXb & vertices_bc) const override
    {
        getPlateGeometry(vertices, face2vertices, vertices_bc);
    }

    Eigen::Vector3d getNormal(const Eigen::Vector3d) const override
    {
        return (Eigen::Vector3d() << 0, 0, 1).finished();
    }

    bool analyticNormals() const override
    {
        return true;
    }
};

class RectangularPlate_RightAngle : public PlateGeometry
{
protected:
    const Real halfEdgeX;
    const Real halfEdgeY;
    const Real edgeLength;
    const bool closedX;
    const bool closedY;
    mutable int nX, nY;
    mutable Real dX, dY;

    void getPlateGeometry(Eigen::MatrixXd & vertices, Eigen::MatrixXi & face2vertices, Eigen::MatrixXb & vertices_bc) const override
    {
        const int nX_tmp = static_cast<int>(std::ceil(2 * halfEdgeX / edgeLength));
        nX = (((nX_tmp % 2 == 0) && closedX) || ((nX_tmp % 2 == 1) && !closedX)) ? nX_tmp : nX_tmp + 1;
        dX = closedX ? 2 * halfEdgeX / nX : 2 * halfEdgeX / (nX - 1);

        const int nY_tmp = static_cast<int>(std::ceil(2 * halfEdgeY / edgeLength));
        nY = (((nY_tmp % 2 == 0) && closedY) || ((nY_tmp % 2 == 1) && !closedY)) ? nY_tmp : nY_tmp + 1;
        dY = closedY ? 2 * halfEdgeY / nY : 2 * halfEdgeY / (nY - 1);

        const int nV = nX * nY;
        vertices.resize(nV, 3);
        for(int i = 0; i < nX; ++i)
            for(int j = 0; j < nY; ++j)
            {
                const int vIdx = i * nY + j;
                vertices(vIdx, 0) = -halfEdgeX + i * dX;
                vertices(vIdx, 1) = -halfEdgeY + j * dY;
                vertices(vIdx, 2) = 0.0;
            }

        const int nF_x = closedX ? nX : (nX - 1);
        const int nF_y = closedY ? nY : (nY - 1);
        const int nF = 2 * nF_x * nF_y;

        face2vertices.resize(nF, 3);
        for(int i = 0; i < nF_x; ++i)
            for(int j = 0; j < nF_y; ++j)
            {
                const int faceIdx = 2 * nF_y * i + 2 * j;
                const int rightCol = (i == nX - 1) ? 0 : (i + 1) * nY;
                const int topRow = (j == nY - 1) ? 0 : j + 1;

                const int v0_idx = i * nY + j;
                const int v1_idx = rightCol + j;
                const int v2_idx = rightCol + topRow;
                const int v3_idx = i * nY + topRow;

                face2vertices(faceIdx, 0) = v0_idx;
                face2vertices(faceIdx, 1) = v1_idx;
                face2vertices(faceIdx, 2) = v2_idx;

                face2vertices(faceIdx + 1, 0) = v0_idx;
                face2vertices(faceIdx + 1, 1) = v2_idx;
                face2vertices(faceIdx + 1, 2) = v3_idx;
            }

        initVertexBoundaries(nV, vertices_bc);
    }

public:
    RectangularPlate_RightAngle(const Real halfX, const Real halfY, const Real edgeLength, const bool closedX = false, const bool closedY = false):
    halfEdgeX(halfX),
    halfEdgeY(halfY),
    edgeLength(edgeLength),
    closedX(closedX),
    closedY(closedY),
    nX(0),
    nY(0),
    dX(0.0),
    dY(0.0)
    {}

    int getNx() const { return nX; }
    int getNy() const { return nY; }
    Real getDx() const { return dX; }
    Real getDy() const { return dY; }
};

#endif /* Geometry_h */

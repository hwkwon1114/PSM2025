//
//  WriteVTK.hpp
//  Elasticity
//
//  Created by Wim van Rees on 2/17/16.
//  Copyright © 2016 Wim van Rees. All rights reserved.
//

#ifndef WriteVTK_hpp
#define WriteVTK_hpp

#include "common.hpp"

#include <vtkVersion.h>
#include <vtkPointData.h>
#include <vtkCellData.h>
#include <vtkSmartPointer.h>
#include <vtkCellArray.h>
#include <vtkDoubleArray.h>
#include <vtkTriangle.h>
#include <vtkPoints.h>
#include <vtkPolyData.h>
#include <vtkXMLPolyDataWriter.h>

class WriteVTK
{
protected:
    const int nVertices;
    const int nFaces;
    vtkSmartPointer<vtkPolyData> polydata;

public:
    WriteVTK(const Eigen::Ref<const Eigen::MatrixXd> verts, const Eigen::Ref<const Eigen::MatrixXi> faces):
    nVertices(verts.rows()),
    nFaces(faces.rows())
    {
        assert(nVertices > 0);
        assert(nFaces > 0);
        assert(verts.cols() == 3);
        assert(faces.cols() == 3);

        vtkSmartPointer<vtkPoints> points = vtkSmartPointer<vtkPoints>::New();
        points->SetNumberOfPoints(nVertices);
        for(int i = 0; i < nVertices; ++i)
            points->SetPoint(i, verts(i, 0), verts(i, 1), verts(i, 2));

        polydata = vtkSmartPointer<vtkPolyData>::New();
        polydata->SetPoints(points);

        vtkSmartPointer<vtkCellArray> triangles = vtkSmartPointer<vtkCellArray>::New();
        for(int i = 0; i < nFaces; ++i)
        {
            vtkSmartPointer<vtkTriangle> triangle = vtkSmartPointer<vtkTriangle>::New();
            triangle->GetPointIds()->SetId(0, faces(i, 0));
            triangle->GetPointIds()->SetId(1, faces(i, 1));
            triangle->GetPointIds()->SetId(2, faces(i, 2));
            triangles->InsertNextCell(triangle);
        }
        polydata->SetPolys(triangles);
    }

    vtkSmartPointer<vtkDoubleArray> convertVectorFieldToVTK(const Eigen::Ref<const Eigen::MatrixXd> field, const std::string fieldname)
    {
        const int N = field.rows();
        assert(field.cols() == 3);
        vtkSmartPointer<vtkDoubleArray> vector_array = vtkSmartPointer<vtkDoubleArray>::New();
        vector_array->SetNumberOfComponents(3);
        vector_array->SetNumberOfTuples(N);
        vector_array->SetName(fieldname.c_str());
        for(int i = 0; i < N; ++i)
            vector_array->SetTuple3(i, field(i, 0), field(i, 1), field(i, 2));
        return vector_array;
    }

    vtkSmartPointer<vtkDoubleArray> convertScalarFieldToVTK(const Eigen::Ref<const Eigen::VectorXd> field, const std::string fieldname)
    {
        const int N = field.rows();
        vtkSmartPointer<vtkDoubleArray> scalar_array = vtkSmartPointer<vtkDoubleArray>::New();
        scalar_array->SetNumberOfComponents(1);
        scalar_array->SetNumberOfTuples(N);
        scalar_array->SetName(fieldname.c_str());
        for(int i = 0; i < N; ++i)
            scalar_array->SetTuple1(i, field(i));
        return scalar_array;
    }

    void addScalarFieldToFaces(const Eigen::Ref<const Eigen::VectorXd> field, const std::string fieldname)
    {
        assert(field.rows() == nFaces);
        polydata->GetCellData()->AddArray(convertScalarFieldToVTK(field, fieldname));
    }

    void addVectorFieldToVertices(const Eigen::Ref<const Eigen::MatrixXd> field, const std::string fieldname)
    {
        assert(field.rows() == nVertices);
        assert(field.cols() == 3);
        polydata->GetPointData()->AddArray(convertVectorFieldToVTK(field, fieldname));
    }

    void addScalarFieldToVertices(const Eigen::Ref<const Eigen::VectorXd> field, const std::string fieldname)
    {
        assert(field.rows() == nVertices);
        polydata->GetPointData()->AddArray(convertScalarFieldToVTK(field, fieldname));
    }

    int write(const std::string filename)
    {
        vtkSmartPointer<vtkXMLPolyDataWriter> writer = vtkSmartPointer<vtkXMLPolyDataWriter>::New();
#if VTK_MAJOR_VERSION <= 5
        writer->SetInput(polydata);
#else
        writer->SetInputData(polydata);
#endif
        writer->SetFileName((filename + ".vtp").c_str());
        return writer->Write();
    }
};

#endif /* WriteVTK_hpp */

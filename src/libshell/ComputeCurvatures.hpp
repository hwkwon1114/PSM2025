//
//  ComputeCurvatures.hpp
//  Elasticity
//
//  Created by Wim van Rees on 5/20/16.
//  Copyright © 2016 Wim van Rees. All rights reserved.
//

#ifndef ComputeCurvatures_hpp
#define ComputeCurvatures_hpp

#include "common.hpp"

template<typename tMesh>
class ComputeCurvatures
{
public:
    ComputeCurvatures() = default;

    // Computes Gaussian curvature K = det(S) and mean curvature H = 0.5*tr(S),
    // where S = a^{-1} b is the per-face shape operator.
    void compute(const tMesh & mesh, Eigen::VectorXd & gauss, Eigen::VectorXd & mean) const;
};

#endif /* ComputeCurvatures_hpp */

//
//  Sim_Bilayer_Growth.hpp
//  Bilayer discrete-shell forming simulation driver.
//  Licensed under the BSD 3-Clause License (see LICENSE).
//

#ifndef Sim_Bilayer_Growth_hpp
#define Sim_Bilayer_Growth_hpp

#include "Sim.hpp"
#include "Mesh.hpp"

class Sim_Bilayer_Growth : public Sim<BilayerMesh>
{
    typedef BilayerMesh tMesh;

protected:
    void runCustomGrowth();
    void initForwardProblem();

public:
    explicit Sim_Bilayer_Growth(ArgumentParser & parser):
    Sim<tMesh>(parser)
    {}

    void init() override;
    void run() override;
};

#endif /* Sim_Bilayer_Growth_hpp */

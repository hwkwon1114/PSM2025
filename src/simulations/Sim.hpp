//
//  Sim.hpp
//  Base simulation interface for discrete-shell equilibrium solvers.
//  Licensed under the BSD 3-Clause License (see LICENSE).
//

#ifndef Sim_hpp
#define Sim_hpp

#include "common.hpp"
#include <algorithm>
#include "ArgumentParser.hpp"

#include <string>

class BaseSim
{
protected:
    ArgumentParser & parser;

public:
    explicit BaseSim(ArgumentParser & parser_in):
    parser(parser_in)
    {
        parser.save_defaults();
        parser.save_options();
    }

    virtual void init() = 0;
    virtual void run() = 0;

    virtual ~BaseSim() = default;
};

template<typename tMesh>
class Sim : public BaseSim
{
protected:
    std::string tag;
    tMesh mesh;

public:
    explicit Sim(ArgumentParser & parser_in):
    BaseSim(parser_in),
    tag("Sim")
    {}

    virtual ~Sim() = default;
};

#endif /* Sim_hpp */

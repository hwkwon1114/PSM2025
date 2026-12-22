//
//  main.cpp
//  Bilayer discrete-shell equilibrium simulator.
//  Licensed under the BSD 3-Clause License (see LICENSE).
//

#include "common.hpp"
#include "ArgumentParser.hpp"
#include "Sim.hpp"
#include "Sim_Bilayer_Growth.hpp"

#include <filesystem>
namespace fs = std::filesystem;

int main(int argc, const char ** argv)
{
    BaseSim * sim = nullptr;

    ArgumentParser parser(argc, argv);

    // ---- out_dir: create and switch working directory early ----
    const std::string out_dir_str = parser.parse<std::string>("-out_dir", ".");
    if(!out_dir_str.empty() && out_dir_str != ".")
    {
        fs::path base = fs::current_path();
        fs::path outp(out_dir_str);
        if(!outp.is_absolute()) outp = base / outp;

        fs::create_directories(outp);
        fs::current_path(outp);

        std::cout << "[I] out_dir = " << fs::current_path() << std::endl;
    }

    const std::string simCase = parser.parse<std::string>("-sim", "");

    if(simCase == "bilayer_growth")
        sim = new Sim_Bilayer_Growth(parser);
    else
    {
        std::cout << "No valid sim case defined. Options are:\n";
        std::cout << "\t -sim bilayer_growth\n";
        helpers::catastrophe("sim case does not exist", __FILE__, __LINE__);
    }

    sim->init();
    sim->run();

    delete sim;

    parser.finalize();

    return 0;
}

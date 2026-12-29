#include <algorithm>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

#include "app/command_line.hpp"
#include "app/run.hpp"
#include "data/prepare.hpp"

int main(int argc, char** argv) {
    // verify prepare <options> or verify run <options>
    const std::string command = argc >= 2 ? argv[1] : "";
    // the options after the command
    const std::vector<std::string> arguments(argv + std::min(argc, 2), argv + argc);
    // errors print the message and stop with a failure status
    try {
        if(command == "prepare") {
            const auto args = image_search::parse_prepare_args(arguments);
            // C++ features, then neural.py dino
            image_search::prepare_verification_cache(args);
            std::cout << "prepared verification cache in " << args.cache_dir << "\n";
        } else if(command == "run") {
            const auto args = image_search::parse_run_args(arguments);
            // search or fixed pairs, both matchers, RANSAC, result files
            image_search::run_verification(args);
        } else {
            std::cerr << "usage: verify prepare <options> | verify run <options>\n";
            return EXIT_FAILURE;
        }
    } catch(const std::exception& error) {
        std::cerr << "error: " << error.what() << "\n";
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}

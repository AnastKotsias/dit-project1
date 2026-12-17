#include "app/run.hpp"

#include <filesystem>

namespace image_search {

void run_verification(const RunArgs& args) {
    // one directory per experiment, created if missing
    std::filesystem::create_directories(args.out_dir);
}

}  // namespace image_search

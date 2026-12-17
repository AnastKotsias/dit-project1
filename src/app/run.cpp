#include "app/run.hpp"

#include "data/prepared_cache.hpp"

#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

namespace image_search {

void run_verification(const RunArgs& args) {
    const std::filesystem::path cache(args.cache_dir);
    const auto catalog = read_catalog(cache);
    // fixed mode has no distractors
    const RunImages images = select_run_images(catalog, args.split_file, args.set_type,
                                               static_cast<std::size_t>(args.distractors));
    std::cout << args.set_type << ": " << images.queries.size() << " queries\n";

    if(args.mode == "retrieval") {
        // one row per catalog image, V values for bovw, 384 for dino
        const Matrix<float> vectors =
            read_vector_rows(cache / (args.representation + ".f32"), catalog.size());
        // equal subvectors need m | dimension
        if(args.method == "ivfpq" && vectors.cols % static_cast<std::size_t>(args.subvectors) != 0)
            throw std::invalid_argument("-m must divide the vector size " +
                                        std::to_string(vectors.cols));
        std::cout << "database: " << images.database.size() - images.distractor_count
                  << " HPatches images and " << images.distractor_count << " of "
                  << args.distractors << " distractors, " << args.representation
                  << " vectors of " << vectors.cols << " values\n";
    }

    // one directory per experiment, created if missing
    std::filesystem::create_directories(args.out_dir);
}

}  // namespace image_search

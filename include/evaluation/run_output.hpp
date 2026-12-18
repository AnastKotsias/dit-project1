#ifndef RUN_OUTPUT_HPP
#define RUN_OUTPUT_HPP

#include "data/prepared_cache.hpp"

#include <cstddef>
#include <filesystem>
#include <vector>

namespace image_search {

// one image pair of a run, both images as catalog indices
struct ImagePair {
    std::size_t query = 0;
    std::size_t target = 0;
    // initial position from 1 in retrieval, j - 1 for the target Ij in fixed
    std::size_t rank = 0;
};

// pairs.tsv: "query_id target_id rank" per pair, in the given order
// throws if the file cannot be written
void write_pairs(const std::filesystem::path& path, const std::vector<ImagePair>& pairs,
                 const std::vector<CatalogImage>& catalog);

}  // namespace image_search

#endif

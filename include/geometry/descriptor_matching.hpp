#ifndef DESCRIPTOR_MATCHING_HPP
#define DESCRIPTOR_MATCHING_HPP

#include "geometry/local_features.hpp"

#include <cstddef>
#include <vector>

namespace image_search {

struct DescriptorMatch {
    // pixel coordinates of the two matched points
    Point2 query_point;
    Point2 candidate_point;
};

// one match as point indices of the two images, as in classic.tsv and lg.tsv
struct IndexMatch {
    std::size_t query = 0;
    std::size_t target = 0;
};

// two nearest target rows per query row, kept when d1 < rho d2
// RootSIFT rows of 128 values, matches in query point order
// finite rho strictly between zero and one
std::vector<IndexMatch> match_rootsift(const DescriptorMatrix& query,
                                       const DescriptorMatrix& target,
                                       double rho);

}  // namespace image_search

#endif

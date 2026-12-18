#ifndef DESCRIPTOR_MATCHING_HPP
#define DESCRIPTOR_MATCHING_HPP

#include "geometry/local_features.hpp"

#include <cstddef>
#include <vector>

namespace image_search {

struct DescriptorMatch {
    // coordinates aligned with descriptor rows
    Point2 query_point;
    Point2 candidate_point;
    // Euclidean distance; squared distances used internally
    double descriptor_distance = 0.0;
    std::size_t query_descriptor_index = 0;
    std::size_t candidate_descriptor_index = 0;
};

// two nearest candidate descriptors per query descriptor
// strict Lowe condition d1 < rho * d2
// squared form D1 < rho^2 * D2
// one 128-dimensional descriptor row per point
// finite rho strictly between zero and one
std::vector<DescriptorMatch> match_descriptors(
    const LocalFeatureSet& query,
    const LocalFeatureSet& candidate,
    double rho);

// one match as point indices of the two images, as in classic.tsv and lg.tsv
struct IndexMatch {
    std::size_t query = 0;
    std::size_t target = 0;
};

// the same ratio test on float RootSIFT rows of 128 values
// matches in query point order
// finite rho strictly between zero and one
std::vector<IndexMatch> match_rootsift(const DescriptorMatrix& query,
                                       const DescriptorMatrix& target,
                                       double rho);

}  // namespace image_search

#endif

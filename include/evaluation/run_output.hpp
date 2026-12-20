#ifndef RUN_OUTPUT_HPP
#define RUN_OUTPUT_HPP

#include "data/prepared_cache.hpp"
#include "geometry/descriptor_matching.hpp"
#include "geometry/geometric_verification.hpp"
#include "search/search.hpp"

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

struct PairMatches {
    std::vector<IndexMatch> matches;
    double match_ms = 0.0;
};

// the verified pairs of one query
struct QueryVerification {
    // final order in retrieval, pairs.tsv order in fixed
    std::vector<CandidateVerification> ranking;
    // RANSAC of every pair and the final sort
    double verify_ms = 0.0;
};

// ann_overlap_C = |approximate ∩ exact| / |exact|, the same images compared
// exact: TopC of the exhaustive search on the same database, never empty
double ann_overlap(const std::vector<SearchCandidate>& approximate,
                   const std::vector<SearchCandidate>& exact);

// pairs.tsv: "query_id target_id rank" per pair, in the given order
// throws if the file cannot be written
void write_pairs(const std::filesystem::path& path, const std::vector<ImagePair>& pairs,
                 const std::vector<CatalogImage>& catalog);

// matcher TSV: ids, count, time, then query and target point indices
// throws if the pair and match counts differ or the file cannot be written
void write_matches(const std::filesystem::path& path, const std::vector<ImagePair>& pairs,
                   const std::vector<PairMatches>& matches,
                   const std::vector<CatalogImage>& catalog);

// retrieval results TSV: one line per candidate, in final order within each query
// query_id target_id rank_before rank_after matches valid_H inliers median_px
// median_px NA without a valid homography
// throws if the query and ranking counts differ or the file cannot be written
void write_retrieval_results(const std::filesystem::path& path,
                             const std::vector<std::size_t>& queries,
                             const std::vector<QueryVerification>& verified,
                             const std::vector<CatalogImage>& catalog);

}  // namespace image_search

#endif

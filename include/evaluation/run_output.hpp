#ifndef RUN_OUTPUT_HPP
#define RUN_OUTPUT_HPP

#include "data/prepared_cache.hpp"
#include "geometry/descriptor_matching.hpp"
#include "geometry/geometric_verification.hpp"
#include "search/search.hpp"

#include <cstddef>
#include <filesystem>
#include <locale>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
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
    // matcher times of all its pairs
    double match_ms = 0.0;
    // RANSAC of every pair and the final sort
    double verify_ms = 0.0;
};

// the retrieval of one query, the same for both matchers
struct QueryRetrieval {
    double search_ms = 0.0;
    // ann_overlap_C, 1 for the exact method
    double ann_overlap = 1.0;
};

// a fixed pair succeeds with corner_px < 5
constexpr double kSuccessCornerPx = 5.0;

// one fixed pair (I1, Ij), checked against the known H_1_j
struct FixedPairResult {
    // catalog indices of I1 and Ij
    std::size_t query = 0;
    std::size_t target = 0;
    std::size_t matches = 0;
    // matches with error < tau under H_GT
    std::size_t gt_matches = 0;
    // final inliers, 0 without a valid H
    std::size_t inliers = 0;
    bool valid = false;
    // E_corner, NA without a valid H or a finite projection
    std::optional<double> corner_px;
    double match_ms = 0.0;
    double ransac_ms = 0.0;
};

// "key value" entries of run.tsv or prepare.tsv, in writing order
using RunRecord = std::vector<std::pair<std::string, std::string>>;

// a number or text in its default stream form, e.g. 0.8
template<typename Value>
void add_entry(RunRecord& record, const std::string& key, const Value& value) {
    std::ostringstream text;
    text.imbue(std::locale::classic());
    text << value;
    record.emplace_back(key, text.str());
}

// a time with 6 decimals, in s or ms as its key says
void add_time(RunRecord& record, const std::string& key, double time);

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

// matcher TSV back, e.g. lg.tsv: exactly one record per pair, in the given order
// checks the ids, 2K indices, each below the point count m of its image, a finite time
// throws on a missing, extra or malformed record
std::vector<PairMatches> read_matches(const std::filesystem::path& path,
                                      const std::vector<ImagePair>& pairs,
                                      const std::vector<CatalogImage>& catalog);

// retrieval results TSV: one line per candidate, in final order within each query
// query_id target_id rank_before rank_after matches valid_H inliers median_px
// median_px NA without a valid homography
// throws if the query and ranking counts differ or the file cannot be written
void write_retrieval_results(const std::filesystem::path& path,
                             const std::vector<std::size_t>& queries,
                             const std::vector<QueryVerification>& verified,
                             const std::vector<CatalogImage>& catalog);

// fixed results TSV: one line per pair, in pairs.tsv order
// query_id target_id matches gt_matches gt_match_fraction inliers est_match_fraction
// valid_H corner_px success match_ms ransac_ms
// NA: fractions without matches, est_match_fraction without a valid H, missing corner_px
// throws if the file cannot be written
void write_fixed_results(const std::filesystem::path& path,
                         const std::vector<FixedPairResult>& results,
                         const std::vector<CatalogImage>& catalog);

// summary-fixed.tsv: a classic line, then an lg line
// split matcher mean_gt_fraction mean_est_fraction mean_corner_px success_rate
// means over the pairs with the field defined, NA if no pair has it
// success_rate over all pairs, failed estimates included
// throws if the file cannot be written
void write_fixed_summary(const std::filesystem::path& path, const std::string& split,
                         const std::vector<FixedPairResult>& classic,
                         const std::vector<FixedPairResult>& lightglue);

// queries.tsv: per query a classic line, then an lg line, even for an empty list
// query_id matcher candidates recall_C ann_overlap_C R5_before R10_before AP10_before
// R5_after R10_after AP10_after search_ms match_ms verify_ms total_ms
// throws if the counts differ or the file cannot be written
void write_query_results(const std::filesystem::path& path,
                         const std::vector<std::size_t>& queries,
                         const std::vector<QueryRetrieval>& retrievals,
                         const std::vector<QueryVerification>& classic,
                         const std::vector<QueryVerification>& lightglue,
                         const std::vector<CatalogImage>& catalog);

// inliers TSV: one line per pair, in the order of the results TSV
// query_id target_id L h11..h33 k0..k(L-1), H maps query to target pixels
// k: position of a final inlier in the pair's matcher record, from 0
// invalid H: only query_id target_id 0
// throws if the query and ranking counts differ or the file cannot be written
void write_final_inliers(const std::filesystem::path& path,
                         const std::vector<std::size_t>& queries,
                         const std::vector<QueryVerification>& verified,
                         const std::vector<CatalogImage>& catalog);

// run.tsv or prepare.tsv: one "key value" line per entry, in the given order
// throws if the file cannot be written
void write_run_record(const std::filesystem::path& path, const RunRecord& record);

}  // namespace image_search

#endif

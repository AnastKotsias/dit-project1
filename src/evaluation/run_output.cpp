#include "evaluation/run_output.hpp"

#include <fstream>
#include <iomanip>
#include <locale>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace image_search {

namespace {

std::ofstream open_output(const std::filesystem::path& path) {
    std::ofstream output(path);
    if(!output)
        throw std::runtime_error("could not open output file: " + path.string());
    output.imbue(std::locale::classic());
    return output;
}

void check_write(std::ofstream& output, const std::filesystem::path& path) {
    output.close();
    if(!output)
        throw std::runtime_error("could not write " + path.string());
}

// a value, or NA where it is not defined
void write_value(std::ofstream& output, const std::optional<double>& value) {
    if(value)
        output << *value;
    else
        output << "NA";
}

// gt_matches / matches, also for an invalid H
std::optional<double> gt_fraction(const FixedPairResult& result) {
    if(result.matches == 0)
        return std::nullopt;
    return static_cast<double>(result.gt_matches) / static_cast<double>(result.matches);
}

// inliers / matches, only for a valid H
std::optional<double> est_fraction(const FixedPairResult& result) {
    if(result.matches == 0 || !result.valid)
        return std::nullopt;
    return static_cast<double>(result.inliers) / static_cast<double>(result.matches);
}

bool succeeded(const FixedPairResult& result) {
    return result.corner_px && *result.corner_px < kSuccessCornerPx;
}

// mean of the defined values, NA if none is
std::optional<double> mean_of(const std::vector<std::optional<double>>& values) {
    double sum = 0.0;
    std::size_t count = 0;
    for(const auto& value : values) {
        if(value) {
            sum += *value;
            ++count;
        }
    }
    if(count == 0)
        return std::nullopt;
    return sum / static_cast<double>(count);
}

// one summary-fixed.tsv line of a matcher
void write_summary_line(std::ofstream& output, const std::string& split, const char* matcher,
                        const std::vector<FixedPairResult>& results) {
    std::vector<std::optional<double>> gt;
    std::vector<std::optional<double>> est;
    std::vector<std::optional<double>> corner;
    std::size_t successes = 0;
    for(const auto& result : results) {
        gt.push_back(gt_fraction(result));
        est.push_back(est_fraction(result));
        corner.push_back(result.corner_px);
        successes += succeeded(result) ? 1 : 0;
    }
    output << split << '\t' << matcher << '\t';
    write_value(output, mean_of(gt));
    output << '\t';
    write_value(output, mean_of(est));
    output << '\t';
    write_value(output, mean_of(corner));
    // failed estimates stay in the denominator
    output << '\t' << static_cast<double>(successes) / static_cast<double>(results.size())
           << '\n';
}

// one queries.tsv line of a matcher
void write_query_line(std::ofstream& output, const std::string& query_id, const char* matcher,
                      const QueryRetrieval& retrieval, const QueryVerification& verified,
                      const std::vector<CatalogImage>& catalog) {
    // v_bird/1 -> v_bird, relevant v_bird/2..6
    const auto sequence = query_id.substr(0, query_id.find('/'));
    const auto& ranking = verified.ranking;
    // the initial ranks are the positions 0..c-1 of the list
    std::vector<std::string> before(ranking.size());
    std::vector<std::string> after;
    after.reserve(ranking.size());
    std::size_t relevant = 0;
    for(const auto& verification : ranking) {
        const auto& id = catalog[verification.candidate.database_index].id;
        before[verification.candidate.original_rank] = id;
        after.push_back(id);
        // the query I1 is not in the database
        relevant += id.compare(0, sequence.size() + 1, sequence + "/") == 0 ? 1 : 0;
    }
    const auto metrics_before = computeRetrievalMetrics(before, sequence);
    const auto metrics_after = computeRetrievalMetrics(after, sequence);
    // the common search time counts for both matchers
    const double total_ms = retrieval.search_ms + verified.match_ms + verified.verify_ms;
    output << query_id << '\t' << matcher << '\t' << ranking.size() << '\t' << relevant / 5.0
           << '\t' << retrieval.ann_overlap << '\t' << metrics_before.recall_5 << '\t'
           << metrics_before.recall_10 << '\t' << metrics_before.ap_10 << '\t'
           << metrics_after.recall_5 << '\t' << metrics_after.recall_10 << '\t'
           << metrics_after.ap_10 << '\t' << retrieval.search_ms << '\t' << verified.match_ms
           << '\t' << verified.verify_ms << '\t' << total_ms << '\n';
}

}  // namespace

double ann_overlap(const std::vector<SearchCandidate>& approximate,
                   const std::vector<SearchCandidate>& exact) {
    std::unordered_set<std::size_t> exact_images;
    for(const auto& candidate : exact)
        exact_images.insert(candidate.database_index);
    std::size_t common = 0;
    for(const auto& candidate : approximate)
        common += exact_images.count(candidate.database_index);
    return static_cast<double>(common) / static_cast<double>(exact.size());
}

void write_pairs(const std::filesystem::path& path, const std::vector<ImagePair>& pairs,
                 const std::vector<CatalogImage>& catalog) {
    auto output = open_output(path);
    for(const auto& pair : pairs)
        output << catalog[pair.query].id << '\t' << catalog[pair.target].id << '\t' << pair.rank
               << '\n';
    check_write(output, path);
}

void write_matches(const std::filesystem::path& path, const std::vector<ImagePair>& pairs,
                   const std::vector<PairMatches>& matches,
                   const std::vector<CatalogImage>& catalog) {
    if(pairs.size() != matches.size())
        throw std::invalid_argument("pair and match counts differ");

    auto output = open_output(path);
    output << std::fixed << std::setprecision(6);
    for(std::size_t i = 0; i < pairs.size(); ++i) {
        const auto& pair = pairs[i];
        const auto& pair_matches = matches[i];
        output << catalog[pair.query].id << '\t' << catalog[pair.target].id << '\t'
               << pair_matches.matches.size() << '\t' << pair_matches.match_ms;
        for(const auto& match : pair_matches.matches)
            output << '\t' << match.query << '\t' << match.target;
        output << '\n';
    }
    check_write(output, path);
}

void write_retrieval_results(const std::filesystem::path& path,
                             const std::vector<std::size_t>& queries,
                             const std::vector<QueryVerification>& verified,
                             const std::vector<CatalogImage>& catalog) {
    if(queries.size() != verified.size())
        throw std::invalid_argument("query and ranking counts differ");

    auto output = open_output(path);
    // significant digits, an exact 4-point fit has a median near 1e-12
    output << std::setprecision(6);
    for(std::size_t q = 0; q < queries.size(); ++q) {
        const auto& ranking = verified[q].ranking;
        for(std::size_t position = 0; position < ranking.size(); ++position) {
            const auto& verification = ranking[position];
            const bool valid = verification.homography.valid;
            // ranks from 1, rank_after is the final position
            output << catalog[queries[q]].id << '\t'
                   << catalog[verification.candidate.database_index].id << '\t'
                   << verification.candidate.original_rank + 1 << '\t' << position + 1 << '\t'
                   << verification.match_count << '\t' << (valid ? 1 : 0) << '\t'
                   << final_inlier_count(verification) << '\t';
            // invalid H: inliers 0, median NA
            if(valid)
                output << *verification.homography.median_error;
            else
                output << "NA";
            output << '\n';
        }
    }
    check_write(output, path);
}

void write_fixed_results(const std::filesystem::path& path,
                         const std::vector<FixedPairResult>& results,
                         const std::vector<CatalogImage>& catalog) {
    auto output = open_output(path);
    output << std::fixed << std::setprecision(6);
    for(const auto& result : results) {
        output << catalog[result.query].id << '\t' << catalog[result.target].id << '\t'
               << result.matches << '\t' << result.gt_matches << '\t';
        write_value(output, gt_fraction(result));
        output << '\t' << result.inliers << '\t';
        write_value(output, est_fraction(result));
        output << '\t' << (result.valid ? 1 : 0) << '\t';
        write_value(output, result.corner_px);
        output << '\t' << (succeeded(result) ? 1 : 0) << '\t' << result.match_ms << '\t'
               << result.ransac_ms << '\n';
    }
    check_write(output, path);
}

void write_fixed_summary(const std::filesystem::path& path, const std::string& split,
                         const std::vector<FixedPairResult>& classic,
                         const std::vector<FixedPairResult>& lightglue) {
    auto output = open_output(path);
    output << std::fixed << std::setprecision(6);
    write_summary_line(output, split, "classic", classic);
    write_summary_line(output, split, "lg", lightglue);
    check_write(output, path);
}

void write_query_results(const std::filesystem::path& path,
                         const std::vector<std::size_t>& queries,
                         const std::vector<QueryRetrieval>& retrievals,
                         const std::vector<QueryVerification>& classic,
                         const std::vector<QueryVerification>& lightglue,
                         const std::vector<CatalogImage>& catalog) {
    if(retrievals.size() != queries.size() || classic.size() != queries.size() ||
       lightglue.size() != queries.size())
        throw std::invalid_argument("query, retrieval and ranking counts differ");

    auto output = open_output(path);
    output << std::fixed << std::setprecision(6);
    for(std::size_t q = 0; q < queries.size(); ++q) {
        const auto& query_id = catalog[queries[q]].id;
        write_query_line(output, query_id, "classic", retrievals[q], classic[q], catalog);
        write_query_line(output, query_id, "lg", retrievals[q], lightglue[q], catalog);
    }
    check_write(output, path);
}

}  // namespace image_search

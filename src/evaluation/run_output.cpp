#include "evaluation/run_output.hpp"

#include <fstream>
#include <iomanip>
#include <locale>
#include <stdexcept>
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

}  // namespace image_search

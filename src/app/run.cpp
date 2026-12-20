#include "app/run.hpp"

#include "app/python_process.hpp"
#include "data/prepared_cache.hpp"
#include "evaluation/geometric_evaluation.hpp"
#include "evaluation/run_output.hpp"
#include "geometry/geometric_verification.hpp"
#include "search/search.hpp"

#include <charconv>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace image_search {

namespace {

// the given rows as double vectors, the input of the indexes
std::vector<std::vector<double>> rows_of(const Matrix<float>& vectors,
                                         const std::vector<std::size_t>& indices) {
    std::vector<std::vector<double>> rows;
    rows.reserve(indices.size());
    for(const auto index : indices) {
        const float* row = vectors.row(index);
        rows.emplace_back(row, row + vectors.cols);
    }
    return rows;
}

using CandidateGroups = std::vector<std::vector<SearchCandidate>>;
// any of the five search methods
using SearchIndex =
    std::variant<ExactSearch, LSHSearch, HypercubeSearch, IVFFlatSearch, IVFPQSearch>;

// the selected method on the database vectors
// IVF clusters and PQ codebooks learn only the training vectors
SearchIndex build_index(const RunArgs& args,
                        const std::vector<std::vector<double>>& database,
                        const std::vector<std::string>& ids,
                        const std::vector<std::vector<double>>& training) {
    if(args.method == "lsh")
        return LSHSearch(database, ids, args.k, args.tables, args.w, args.seed);
    if(args.method == "hypercube")
        return HypercubeSearch(database, ids, args.k, args.w, args.max_candidates, args.probes,
                               args.seed);
    if(args.method == "ivfflat")
        return IVFFlatSearch(database, ids, training, args.kclusters, args.nprobe, args.seed);
    if(args.method == "ivfpq")
        return IVFPQSearch(database, ids, training, args.kclusters, args.nprobe, args.subvectors,
                           args.nbits, args.seed);
    return ExactSearch(database, ids);
}

// TopC of every query, one at a time, each with its own search time
std::vector<CandidateSearchResult> search_queries(const SearchIndex& index,
                                                  const std::vector<std::vector<double>>& queries,
                                                  const std::vector<std::string>& query_ids,
                                                  std::size_t candidate_count) {
    std::vector<CandidateSearchResult> results;
    results.reserve(queries.size());
    for(std::size_t q = 0; q < queries.size(); ++q) {
        results.push_back(std::visit(
            [&](const auto& method) {
                return method.candidates(queries[q], query_ids[q], candidate_count);
            },
            index));
    }
    return results;
}

// Builds the five candidate groups for each query
CandidateGroups fixed_candidates(const RunImages& images,
                                 const std::vector<CatalogImage>& catalog) {
    if(images.database.size() != images.queries.size() * 5)
        throw std::runtime_error("fixed mode must select exactly five targets per query");

    CandidateGroups groups(images.queries.size());
    for(std::size_t q = 0; q < images.queries.size(); ++q) {
        auto& candidates = groups[q];
        candidates.reserve(5);
        for(std::size_t j = 0; j < 5; ++j) {
            const std::size_t target = images.database[q * 5 + j];
            candidates.push_back({target, j, catalog[target].id});
        }
    }
    return groups;
}

// Converts the search results into the five candidate groups for each query
CandidateGroups retrieval_candidates(const std::vector<CandidateSearchResult>& results,
                                     const RunImages& images,
                                     const std::vector<CatalogImage>& catalog) {
    if(results.size() != images.queries.size())
        throw std::runtime_error("search returned a different number of query results");

    CandidateGroups groups(results.size());
    for(std::size_t q = 0; q < results.size(); ++q) {
        auto& candidates = groups[q];
        candidates.reserve(results[q].candidates.size());
        for(const auto& result : results[q].candidates) {
            if(result.database_index >= images.database.size())
                throw std::runtime_error("search returned an invalid database index");
            const std::size_t target = images.database[result.database_index];
            candidates.push_back({target, result.original_rank, catalog[target].id});
        }
    }
    return groups;
}

// Flattens the candidate groups into a single list of pairs
std::vector<ImagePair> image_pairs(const CandidateGroups& groups,
                                   const RunImages& images) {
    std::vector<ImagePair> pairs;
    for(std::size_t q = 0; q < groups.size(); ++q) {
        for(const auto& candidate : groups[q])
            pairs.push_back({images.queries[q], candidate.database_index,
                             candidate.original_rank + 1});
    }
    return pairs;
}

// Loads the RootSIFT descriptors of each pair and matches them with the classic ratio test
std::vector<PairMatches> match_classic(
    const std::vector<ImagePair>& pairs,
    const std::function<const StoredFeatures&(std::size_t)>& load_features,
    double rho) {
    std::vector<PairMatches> matches;
    matches.reserve(pairs.size());
    for(const auto& pair : pairs) {
        const auto& query = load_features(pair.query);
        const auto& target = load_features(pair.target);
        const auto start = std::chrono::steady_clock::now();
        const auto indices = match_rootsift(query.descriptors, target.descriptors, rho);
        const double elapsed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        matches.push_back({indices, elapsed_ms});
    }
    return matches;
}

// Parses a numeric TSV field and rejects invalid text or trailing characters
template<typename Number>
Number parse_number(const std::string& field, const std::string& path,
                    std::size_t line_number) {
    Number value{};
    const auto [end, error] = std::from_chars(field.data(), field.data() + field.size(), value);
    if(error != std::errc{} || end != field.data() + field.size())
        throw std::runtime_error(path + " has an invalid value on line " +
                                 std::to_string(line_number));
    return value;
}

// parses LightGlue’s time field
double parse_match_time(const std::string& field, const std::string& path,
                        std::size_t line_number) {
    std::size_t consumed = 0;
    double value = 0.0;
    try {
        value = std::stod(field, &consumed);
    } catch(const std::exception&) {
        throw std::runtime_error(path + " has an invalid time on line " +
                                 std::to_string(line_number));
    }
    if(consumed != field.size() || !std::isfinite(value) || value < 0.0)
        throw std::runtime_error(path + " has an invalid time on line " +
                                 std::to_string(line_number));
    return value;
}
    
// Splits a TSV line into its fields
std::vector<std::string> tab_fields(const std::string& line) {
    std::vector<std::string> fields;
    std::size_t start = 0;
    while(true) {
        const std::size_t tab = line.find('\t', start);
        fields.push_back(line.substr(start, tab == std::string::npos
                                                ? std::string::npos
                                                : tab - start));
        if(tab == std::string::npos)
            break;
        start = tab + 1;
    }
    return fields;
}

// Reads the LightGlue output and returns the matches for each pair
std::vector<PairMatches> read_lightglue_matches(
    const std::filesystem::path& path, const std::vector<ImagePair>& pairs,
    const std::vector<CatalogImage>& catalog,
    const std::function<const StoredFeatures&(std::size_t)>& load_features) {
    std::ifstream input(path);
    if(!input)
        throw std::runtime_error("could not open LightGlue output " + path.string());

    std::vector<PairMatches> matches;
    matches.reserve(pairs.size());
    std::string line;
    for(std::size_t i = 0; i < pairs.size(); ++i) {
        const std::size_t line_number = i + 1;
        if(!std::getline(input, line))
            throw std::runtime_error("LightGlue output is missing line " +
                                     std::to_string(line_number));
        const auto fields = tab_fields(line);
        if(fields.size() < 4 || fields[0] != catalog[pairs[i].query].id ||
           fields[1] != catalog[pairs[i].target].id)
            throw std::runtime_error("LightGlue output has the wrong pair on line " +
                                     std::to_string(line_number));
        const auto count = parse_number<std::size_t>(fields[2], path.string(), line_number);
        if(count > (fields.size() - 4) / 2 || fields.size() != 4 + count * 2)
            throw std::runtime_error("LightGlue output has an invalid match count on line " +
                                     std::to_string(line_number));

        PairMatches pair_matches;
        pair_matches.match_ms = parse_match_time(fields[3], path.string(), line_number);
        pair_matches.matches.reserve(count);
        const auto& query = load_features(pairs[i].query);
        const auto& target = load_features(pairs[i].target);
        for(std::size_t m = 0; m < count; ++m) {
            const std::size_t query_index =
                parse_number<std::size_t>(fields[4 + m * 2], path.string(), line_number);
            const std::size_t target_index =
                parse_number<std::size_t>(fields[5 + m * 2], path.string(), line_number);
            if(query_index >= query.points.size() || target_index >= target.points.size())
                throw std::runtime_error("LightGlue output has an out-of-range point index on line " +
                                         std::to_string(line_number));
            pair_matches.matches.push_back({query_index, target_index});
        }
        matches.push_back(std::move(pair_matches));
    }
    if(std::getline(input, line))
        throw std::runtime_error("LightGlue output contains extra records");
    return matches;
}

// point indices of a pair -> pixel coordinates of both images
std::vector<DescriptorMatch> correspondences_of(const PairMatches& pair_matches,
                                                const StoredFeatures& query,
                                                const StoredFeatures& target) {
    std::vector<DescriptorMatch> correspondences;
    correspondences.reserve(pair_matches.matches.size());
    for(const auto& match : pair_matches.matches) {
        if(match.query >= query.points.size() || match.target >= target.points.size())
            throw std::runtime_error("matcher returned an out-of-range point index");
        correspondences.push_back({query.points[match.query], target.points[match.target],
                                   0.0, match.query, match.target});
    }
    return correspondences;
}

// RANSAC on the matches of every pair, then the final order of each query
// verify_ms: RANSAC and sort only, features already read
std::vector<QueryVerification> verify_matches(
    const CandidateGroups& groups, const std::vector<PairMatches>& matches,
    const RunImages& images,
    const std::function<const StoredFeatures&(std::size_t)>& load_features,
    const RansacConfig& config, bool rerank) {
    std::size_t pair_index = 0;
    std::size_t valid_homographies = 0;
    double total_verify_ms = 0.0;
    std::vector<QueryVerification> verified(groups.size());
    for(std::size_t q = 0; q < groups.size(); ++q) {
        auto& ranking = verified[q].ranking;
        ranking.reserve(groups[q].size());
        const auto& query = load_features(images.queries[q]);
        for(const auto& candidate : groups[q]) {
            if(pair_index >= matches.size())
                throw std::runtime_error("matcher output ended before all pairs were verified");
            const auto& target = load_features(candidate.database_index);
            const auto& pair_matches = matches[pair_index];
            const auto correspondences = correspondences_of(pair_matches, query, target);

            CandidateVerification verification;
            verification.candidate = candidate;
            verification.match_count = pair_matches.matches.size();
            verified[q].match_ms += pair_matches.match_ms;
            // fewer than 4 matches: RANSAC skipped, invalid H, ransac_ms 0
            if(correspondences.size() >= 4) {
                const auto start = std::chrono::steady_clock::now();
                verification.homography = estimate_homography_ransac(correspondences, config);
                verification.ransac_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - start).count();
                verified[q].verify_ms += verification.ransac_ms;
            }
            valid_homographies += verification.homography.valid ? 1 : 0;
            ranking.push_back(std::move(verification));
            ++pair_index;
        }
        if(rerank) {
            // the final sort counts in verify_ms
            const auto start = std::chrono::steady_clock::now();
            ranking = rerank_candidates(std::move(ranking));
            verified[q].verify_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count();
        }
        total_verify_ms += verified[q].verify_ms;
    }
    if(pair_index != matches.size())
        throw std::runtime_error("matcher output contains unmatched pair records");
    std::cout << valid_homographies << " valid homographies from " << pair_index
              << " pairs, mean verify " << total_verify_ms / groups.size()
              << " ms per query\n";
    return verified;
}

// every fixed pair against H_1_j, the file next to the image Ij
// pairs, matches and rankings all in pairs.tsv order
std::vector<FixedPairResult> evaluate_fixed_pairs(
    const std::vector<ImagePair>& pairs, const std::vector<PairMatches>& matches,
    const std::vector<QueryVerification>& verified, const std::vector<CatalogImage>& catalog,
    const std::function<const StoredFeatures&(std::size_t)>& load_features, double tau) {
    std::vector<FixedPairResult> results;
    results.reserve(pairs.size());
    std::size_t pair_index = 0;
    for(const auto& query : verified) {
        for(const auto& verification : query.ranking) {
            const auto& pair = pairs[pair_index];
            const auto& pair_matches = matches[pair_index];
            // rank = j - 1 for the target Ij
            const auto ground_truth = load_ground_truth_homography(
                catalog[pair.target].path.parent_path() /
                ("H_1_" + std::to_string(pair.rank + 1)));
            const auto correspondences = correspondences_of(
                pair_matches, load_features(pair.query), load_features(pair.target));

            FixedPairResult result;
            result.query = pair.query;
            result.target = pair.target;
            result.matches = verification.match_count;
            result.gt_matches = ground_truth_match_count(ground_truth, correspondences, tau);
            result.valid = verification.homography.valid;
            result.inliers = final_inlier_count(verification);
            // corners of I1 under both homographies
            if(result.valid)
                result.corner_px = corner_error(verification.homography.matrix, ground_truth,
                                                catalog[pair.query].width,
                                                catalog[pair.query].height);
            result.match_ms = pair_matches.match_ms;
            result.ransac_ms = verification.ransac_ms;
            results.push_back(result);
            ++pair_index;
        }
    }

    std::size_t successes = 0;
    for(const auto& result : results)
        successes += result.corner_px && *result.corner_px < kSuccessCornerPx ? 1 : 0;
    std::cout << successes << " of " << results.size() << " pairs with corner error below "
              << kSuccessCornerPx << " px\n";
    return results;
}

}  // namespace

void run_verification(const RunArgs& args) {
    const std::filesystem::path cache(args.cache_dir);
    const auto catalog = read_catalog(cache);

    // fixed mode has no distractors
    std::size_t distractor_count = 0;
    if(args.mode == "retrieval")
        distractor_count = static_cast<std::size_t>(args.distractors);
    const RunImages images = select_run_images(catalog, args.split_file, args.set_type, distractor_count);
    std::cout << args.set_type << ": " << images.queries.size() << " queries\n";
    // one directory per experiment, created if missing
    const std::filesystem::path out(args.out_dir);
    std::filesystem::create_directories(out);

    CandidateGroups groups;
    std::size_t below_c = 0;
    // search time and ann_overlap_C of every query
    std::vector<QueryRetrieval> retrievals;
    if(args.mode == "fixed") {
        groups = fixed_candidates(images, catalog);
    } else {
        // one row per catalog image, V values for bovw, 384 for dino
        const Matrix<float> vectors =
            read_vector_rows(cache / (args.representation + ".f32"), catalog.size());
        // equal subvectors need m | dimension
        if(args.method == "ivfpq" && vectors.cols % static_cast<std::size_t>(args.subvectors) != 0)
            throw std::invalid_argument("-m must divide the vector size " +
                                        std::to_string(vectors.cols));
        // k-means has one point per training image
        const bool ivf = args.method == "ivfflat" || args.method == "ivfpq";
        if(ivf && static_cast<std::size_t>(args.kclusters) > images.training.size())
            throw std::invalid_argument("-kclusters must be at most the " +
                                        std::to_string(images.training.size()) +
                                        " training images");
        // the same for the 2^nbits entries of each codebook
        if(args.method == "ivfpq" && (std::size_t{1} << args.nbits) > images.training.size())
            throw std::invalid_argument("-nbits gives more codebook entries than the " +
                                        std::to_string(images.training.size()) +
                                        " training images");
        std::cout << "database: " << images.database.size() - images.distractor_count
                  << " HPatches images and " << images.distractor_count << " of "
                  << args.distractors << " distractors, " << args.representation
                  << " vectors of " << vectors.cols << " values\n";

        std::vector<std::string> database_ids;
        database_ids.reserve(images.database.size());
        for(const auto index : images.database)
            database_ids.push_back(catalog[index].id);
        const auto database = rows_of(vectors, images.database);
        const auto training = rows_of(vectors, images.training);
        const auto start = std::chrono::steady_clock::now();
        const SearchIndex index = build_index(args, database, database_ids, training);
        std::cout << args.method << " index built in "
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()
                  << " s\n";

        std::vector<std::string> query_ids;
        query_ids.reserve(images.queries.size());
        for(const auto image : images.queries)
            query_ids.push_back(catalog[image].id);
        const auto queries = rows_of(vectors, images.queries);
        const auto results = search_queries(index, queries, query_ids, args.candidate_count);

        retrievals.resize(results.size());
        for(std::size_t q = 0; q < results.size(); ++q) {
            retrievals[q].search_ms = results[q].query_time_ms;
            below_c += results[q].candidates.size() < args.candidate_count ? 1 : 0;
        }

        if(args.method != "exact") {
            // exact TopC of the same database, after the timed search
            const auto exact = search_queries(ExactSearch(database, database_ids), queries,
                                              query_ids, args.candidate_count);
            for(std::size_t q = 0; q < results.size(); ++q)
                retrievals[q].ann_overlap =
                    ann_overlap(results[q].candidates, exact[q].candidates);
        }

        groups = retrieval_candidates(results, images, catalog);
    }

    const auto pairs = image_pairs(groups, images);
    write_pairs(out / "pairs.tsv", pairs, catalog);

    if(args.mode == "retrieval" && !images.queries.empty()) {
        double search_ms = 0.0;
        double overlap = 0.0;
        for(const auto& retrieval : retrievals) {
            search_ms += retrieval.search_ms;
            overlap += retrieval.ann_overlap;
        }
        std::cout << pairs.size() << " pairs, mean search " << search_ms / retrievals.size()
                  << " ms, " << below_c << " queries with fewer than " << args.candidate_count
                  << " candidates, mean ann overlap " << overlap / retrievals.size() << '\n';
    }

    LocalFeatureFile local_file(cache / "local.f32");
    std::unordered_map<std::size_t, StoredFeatures> feature_cache;
    const auto load_features = [&](std::size_t index) -> const StoredFeatures& {
        const auto found = feature_cache.find(index);
        if(found != feature_cache.end())
            return found->second;
        return feature_cache.emplace(index, local_file.read(catalog.at(index))).first->second;
    };

    const auto classic_matches = match_classic(pairs, load_features, args.rho);
    write_matches(out / "classic.tsv", pairs, classic_matches, catalog);
    const std::filesystem::path lightglue_path = out / "lg.tsv";
    run_python({"python3", kNeuralScript, "lightglue", "--cache", args.cache_dir,
                "--device", args.device, "--pairs", (out / "pairs.tsv").string(),
                "--out", lightglue_path.string()});
    const auto lightglue_matches =
        read_lightglue_matches(lightglue_path, pairs, catalog, load_features);

    const bool retrieval = args.mode == "retrieval";
    const auto classic_verified =
        verify_matches(groups, classic_matches, images, load_features, args.ransac, retrieval);
    const auto lightglue_verified =
        verify_matches(groups, lightglue_matches, images, load_features, args.ransac, retrieval);
    if(retrieval) {
        write_retrieval_results(out / "results-classic.tsv", images.queries, classic_verified,
                                catalog);
        write_retrieval_results(out / "results-lg.tsv", images.queries, lightglue_verified,
                                catalog);
        write_query_results(out / "queries.tsv", images.queries, retrievals, classic_verified,
                            lightglue_verified, catalog);
    } else {
        std::cout << "classic: ";
        const auto classic_pairs = evaluate_fixed_pairs(pairs, classic_matches, classic_verified,
                                                        catalog, load_features, args.ransac.tau);
        std::cout << "lg: ";
        const auto lightglue_pairs =
            evaluate_fixed_pairs(pairs, lightglue_matches, lightglue_verified, catalog,
                                 load_features, args.ransac.tau);
        write_fixed_results(out / "results-classic.tsv", classic_pairs, catalog);
        write_fixed_results(out / "results-lg.tsv", lightglue_pairs, catalog);
        write_fixed_summary(out / "summary-fixed.tsv", args.set_type, classic_pairs,
                            lightglue_pairs);
    }
    std::cout << pairs.size() << " pairs matched and geometrically verified\n";
}

}  // namespace image_search

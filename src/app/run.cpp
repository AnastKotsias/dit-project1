#include "app/run.hpp"

#include "app/python_process.hpp"
#include "data/prepared_cache.hpp"
#include "evaluation/geometric_evaluation.hpp"
#include "evaluation/run_output.hpp"
#include "geometry/geometric_verification.hpp"
#include "search/search.hpp"

#include <chrono>
#include <filesystem>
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

// the candidates of every query, database_index holds catalog indices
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
    // -exact
    return ExactSearch(database, ids);
}

// TopC of every query, one at a time, each with its own search time
std::vector<CandidateSearchResult> search_queries(const SearchIndex& index,
                                                  const std::vector<std::vector<double>>& queries,
                                                  const std::vector<std::string>& query_ids,
                                                  std::size_t candidate_count) {
    std::vector<CandidateSearchResult> results;
    results.reserve(queries.size());
    // serial, single-threaded, so search times compare across methods
    for(std::size_t q = 0; q < queries.size(); ++q) {
        // the call of whichever index the variant holds
        results.push_back(std::visit(
            [&](const auto& method) {
                return method.candidates(queries[q], query_ids[q], candidate_count);
            },
            index));
    }
    return results;
}

// I2..I6 of every query, initial ranks 0..4
// the database holds them query by query
CandidateGroups fixed_candidates(const RunImages& images,
                                 const std::vector<CatalogImage>& catalog) {
    CandidateGroups groups(images.queries.size());
    for(std::size_t q = 0; q < images.queries.size(); ++q) {
        auto& candidates = groups[q];
        candidates.reserve(5);
        for(std::size_t j = 0; j < 5; ++j) {
            // I(j+2) of query q at database position 5q + j
            const std::size_t target = images.database[q * 5 + j];
            candidates.push_back({target, j, catalog[target].id});
        }
    }
    return groups;
}

// the TopC of every query, database -> catalog indices
CandidateGroups retrieval_candidates(const std::vector<CandidateSearchResult>& results,
                                     const RunImages& images,
                                     const std::vector<CatalogImage>& catalog) {
    CandidateGroups groups(results.size());
    for(std::size_t q = 0; q < results.size(); ++q) {
        auto& candidates = groups[q];
        candidates.reserve(results[q].candidates.size());
        for(const auto& result : results[q].candidates) {
            // the index numbers the database 0..n-1
            const std::size_t target = images.database[result.database_index];
            candidates.push_back({target, result.original_rank, catalog[target].id});
        }
    }
    return groups;
}

// one pair per candidate, in query order, ranks from 1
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

// ratio test on the RootSIFT of every pair
// match_ms times only the matcher, the features are read before
std::vector<PairMatches> match_classic(
    const std::vector<ImagePair>& pairs,
    const std::function<const StoredFeatures&(std::size_t)>& load_features,
    double rho) {
    std::vector<PairMatches> matches;
    matches.reserve(pairs.size());
    for(const auto& pair : pairs) {
        // read outside the timing, once per image
        const auto& query = load_features(pair.query);
        const auto& target = load_features(pair.target);
        const auto start = std::chrono::steady_clock::now();
        const auto indices = match_rootsift(query.descriptors, target.descriptors, rho);
        const double elapsed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        // one record per pair, in pairs.tsv order
        matches.push_back({indices, elapsed_ms});
    }
    return matches;
}

// point indices of a pair -> pixel coordinates of both images
// indices in range: from the matcher, or checked by read_matches
std::vector<DescriptorMatch> correspondences_of(const PairMatches& pair_matches,
                                                const StoredFeatures& query,
                                                const StoredFeatures& target) {
    std::vector<DescriptorMatch> correspondences;
    correspondences.reserve(pair_matches.matches.size());
    for(const auto& match : pair_matches.matches) {
        correspondences.push_back({query.points[match.query], target.points[match.target]});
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
    // the matches of all queries in one list, query by query
    std::size_t pair_index = 0;
    std::size_t valid_homographies = 0;
    double total_verify_ms = 0.0;
    std::vector<QueryVerification> verified(groups.size());
    for(std::size_t q = 0; q < groups.size(); ++q) {
        auto& ranking = verified[q].ranking;
        ranking.reserve(groups[q].size());
        const auto& query = load_features(images.queries[q]);
        for(const auto& candidate : groups[q]) {
            const auto& target = load_features(candidate.database_index);
            const auto& pair_matches = matches[pair_index];
            const auto correspondences = correspondences_of(pair_matches, query, target);

            CandidateVerification verification;
            verification.candidate = candidate;
            verification.match_count = pair_matches.matches.size();
            // match_ms of the query sums its pairs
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
        // fixed pairs keep their order
        if(rerank) {
            // the final sort counts in verify_ms
            const auto start = std::chrono::steady_clock::now();
            ranking = rerank_candidates(std::move(ranking));
            verified[q].verify_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count();
        }
        total_verify_ms += verified[q].verify_ms;
    }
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
            // matches with error < tau under H_GT, for any H
            result.gt_matches = ground_truth_match_count(ground_truth, correspondences, tau);
            result.valid = verification.homography.valid;
            // 0 for an invalid H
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

    // success: corner error below 5 px
    std::size_t successes = 0;
    for(const auto& result : results)
        successes += result.corner_px && *result.corner_px < kSuccessCornerPx ? 1 : 0;
    std::cout << successes << " of " << results.size() << " pairs with corner error below "
              << kSuccessCornerPx << " px\n";
    return results;
}

// the settings of the run, keys as the options without the dash
// distractors: the ones actually used, at most D
RunRecord run_settings(const RunArgs& args, std::size_t distractor_count) {
    RunRecord record;
    add_entry(record, "cache", args.cache_dir);
    add_entry(record, "split", args.split_file);
    add_entry(record, "set", args.set_type);
    add_entry(record, "mode", args.mode);
    if(args.mode == "retrieval") {
        add_entry(record, "repr", args.representation);
        add_entry(record, "D", args.distractors);
        add_entry(record, "distractors", distractor_count);
        add_entry(record, "method", args.method);
        // only the options of the selected method
        if(args.method == "lsh") {
            add_entry(record, "k", args.k);
            add_entry(record, "L", args.tables);
            add_entry(record, "w", args.w);
        }
        if(args.method == "hypercube") {
            add_entry(record, "k", args.k);
            add_entry(record, "w", args.w);
            add_entry(record, "probes", args.probes);
            add_entry(record, "M", args.max_candidates);
        }
        if(args.method == "ivfflat" || args.method == "ivfpq") {
            add_entry(record, "kclusters", args.kclusters);
            add_entry(record, "nprobe", args.nprobe);
        }
        if(args.method == "ivfpq") {
            add_entry(record, "m", args.subvectors);
            add_entry(record, "nbits", args.nbits);
        }
        add_entry(record, "C", args.candidate_count);
    }
    add_entry(record, "rho", args.rho);
    add_entry(record, "tau", args.ransac.tau);
    add_entry(record, "T", args.ransac.maximum_trials);
    add_entry(record, "p", args.ransac.confidence);
    add_entry(record, "adaptive", args.ransac.adaptive ? 1 : 0);
    add_entry(record, "seed", args.seed);
    add_entry(record, "device", args.device);
    return record;
}

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

// wall time of every stage in seconds
struct StageTimes {
    // catalog, vectors, local.f32 rows, classic.tsv and lg.tsv
    double read = 0.0;
    // retrieval only, exact_search 0 for -exact
    double index_build = 0.0;
    double search = 0.0;
    double exact_search = 0.0;
    // sum of the classic matcher times
    double classic_match = 0.0;
    // python process: model load, warm-up, matching, lg.tsv
    double lightglue = 0.0;
    // RANSAC and final sort of both matchers
    double verify = 0.0;
    // fixed only: H_1_j, corner errors, gt matches
    double evaluation = 0.0;
    // every result file except run.tsv
    double write = 0.0;
    double total = 0.0;
};

// the stage times after the settings, retrieval stages only in retrieval
void add_stage_times(RunRecord& record, const StageTimes& times, bool retrieval) {
    add_time(record, "read_s", times.read);
    if(retrieval) {
        add_time(record, "index_build_s", times.index_build);
        add_time(record, "search_s", times.search);
        add_time(record, "exact_search_s", times.exact_search);
    }
    add_time(record, "classic_match_s", times.classic_match);
    add_time(record, "lightglue_s", times.lightglue);
    add_time(record, "verify_s", times.verify);
    if(!retrieval)
        add_time(record, "evaluation_s", times.evaluation);
    add_time(record, "write_s", times.write);
    add_time(record, "total_s", times.total);
}

}  // namespace

void run_verification(const RunArgs& args) {
    const auto run_start = Clock::now();
    StageTimes times;
    // checked before the search and the classic matching
    if(!std::filesystem::exists(kNeuralScript))
        throw std::runtime_error(std::string(kNeuralScript) + " not found in the current directory");
    const std::filesystem::path cache(args.cache_dir);
    auto stage_start = Clock::now();
    // every cache image: id, path, size, local.f32 rows
    const auto catalog = read_catalog(cache);

    // fixed mode has no distractors
    std::size_t distractor_count = 0;
    if(args.mode == "retrieval")
        distractor_count = static_cast<std::size_t>(args.distractors);
    const RunImages images = select_run_images(catalog, args.split_file, args.set_type, distractor_count);
    times.read += seconds_since(stage_start);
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
        stage_start = Clock::now();
        // one row per catalog image, V values for bovw, 384 for dino
        const Matrix<float> vectors =
            read_vector_rows(cache / (args.representation + ".f32"), catalog.size());
        times.read += seconds_since(stage_start);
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
        // database: 115 HPatches images, then the distractors
        const auto database = rows_of(vectors, images.database);
        // training: the 420 images of the training sequences
        const auto training = rows_of(vectors, images.training);
        stage_start = Clock::now();
        const SearchIndex index = build_index(args, database, database_ids, training);
        times.index_build = seconds_since(stage_start);
        std::cout << args.method << " index built in " << times.index_build << " s\n";

        std::vector<std::string> query_ids;
        query_ids.reserve(images.queries.size());
        for(const auto image : images.queries)
            query_ids.push_back(catalog[image].id);
        const auto queries = rows_of(vectors, images.queries);
        stage_start = Clock::now();
        const auto results = search_queries(index, queries, query_ids, args.candidate_count);
        times.search = seconds_since(stage_start);

        // below_c: queries that got fewer than C candidates
        retrievals.resize(results.size());
        for(std::size_t q = 0; q < results.size(); ++q) {
            retrievals[q].search_ms = results[q].query_time_ms;
            below_c += results[q].candidates.size() < args.candidate_count ? 1 : 0;
        }

        if(args.method != "exact") {
            stage_start = Clock::now();
            // exact TopC of the same database, after the timed search
            const auto exact = search_queries(ExactSearch(database, database_ids), queries,
                                              query_ids, args.candidate_count);
            for(std::size_t q = 0; q < results.size(); ++q)
                retrievals[q].ann_overlap =
                    ann_overlap(results[q].candidates, exact[q].candidates);
            times.exact_search = seconds_since(stage_start);
        }

        groups = retrieval_candidates(results, images, catalog);
    }

    // the same pairs for both matchers
    const auto pairs = image_pairs(groups, images);
    stage_start = Clock::now();
    write_pairs(out / "pairs.tsv", pairs, catalog);
    times.write += seconds_since(stage_start);

    // means of the search over the queries, on stdout only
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

    // points and RootSIFT, read on first use
    LocalFeatureFile local_file(cache / "local.f32");
    std::unordered_map<std::size_t, StoredFeatures> feature_cache;
    // each image read once, its read time counted in times.read
    const auto load_features = [&](std::size_t index) -> const StoredFeatures& {
        const auto found = feature_cache.find(index);
        if(found != feature_cache.end())
            return found->second;
        const auto read_start = Clock::now();
        const auto& features =
            feature_cache.emplace(index, local_file.read(catalog.at(index))).first->second;
        times.read += seconds_since(read_start);
        return features;
    };

    const std::filesystem::path classic_path = out / "classic.tsv";
    // classic matcher on every pair, written to classic.tsv
    const auto computed_matches = match_classic(pairs, load_features, args.rho);
    for(const auto& pair_matches : computed_matches)
        times.classic_match += pair_matches.match_ms / 1000.0;
    stage_start = Clock::now();
    write_matches(classic_path, pairs, computed_matches, catalog);
    times.write += seconds_since(stage_start);

    const std::filesystem::path lightglue_path = out / "lg.tsv";
    // one python3 process for the whole pair list, lg.tsv when it ends
    stage_start = Clock::now();
    run_python({"python3", kNeuralScript, "lightglue", "--cache", args.cache_dir,
                "--device", args.device, "--pairs", (out / "pairs.tsv").string(),
                "--out", lightglue_path.string()});
    times.lightglue = seconds_since(stage_start);

    stage_start = Clock::now();
    // both files back: one record per pair, every index within its image
    const auto classic_matches = read_matches(classic_path, pairs, catalog);
    const auto lightglue_matches = read_matches(lightglue_path, pairs, catalog);
    times.read += seconds_since(stage_start);

    const bool retrieval = args.mode == "retrieval";
    stage_start = Clock::now();
    // RANSAC on both, rerank only in retrieval
    const auto classic_verified =
        verify_matches(groups, classic_matches, images, load_features, args.ransac, retrieval);
    const auto lightglue_verified =
        verify_matches(groups, lightglue_matches, images, load_features, args.ransac, retrieval);
    times.verify = seconds_since(stage_start);
    stage_start = Clock::now();
    // final H and inliers of every pair, in both modes
    write_final_inliers(out / "inliers-classic.tsv", images.queries, classic_verified, catalog);
    write_final_inliers(out / "inliers-lg.tsv", images.queries, lightglue_verified, catalog);
    times.write += seconds_since(stage_start);
    if(retrieval) {
        stage_start = Clock::now();
        write_retrieval_results(out / "results-classic.tsv", images.queries, classic_verified,
                                catalog);
        write_retrieval_results(out / "results-lg.tsv", images.queries, lightglue_verified,
                                catalog);
        write_query_results(out / "queries.tsv", images.queries, retrievals, classic_verified,
                            lightglue_verified, catalog);
        times.write += seconds_since(stage_start);
    } else {
        stage_start = Clock::now();
        std::cout << "classic: ";
        const auto classic_pairs = evaluate_fixed_pairs(pairs, classic_matches, classic_verified,
                                                        catalog, load_features, args.ransac.tau);
        std::cout << "lg: ";
        const auto lightglue_pairs =
            evaluate_fixed_pairs(pairs, lightglue_matches, lightglue_verified, catalog,
                                 load_features, args.ransac.tau);
        times.evaluation = seconds_since(stage_start);
        stage_start = Clock::now();
        write_fixed_results(out / "results-classic.tsv", classic_pairs, catalog);
        write_fixed_results(out / "results-lg.tsv", lightglue_pairs, catalog);
        write_fixed_summary(out / "summary-fixed.tsv", args.set_type, classic_pairs,
                            lightglue_pairs);
        times.write += seconds_since(stage_start);
    }
    // wall time of the whole run, run.tsv excluded
    times.total = seconds_since(run_start);
    auto record = run_settings(args, images.distractor_count);
    add_stage_times(record, times, retrieval);
    // last, so run.tsv marks a finished run
    write_run_record(out / "run.tsv", record);
    std::cout << pairs.size() << " pairs matched and geometrically verified in " << times.total
              << " s\n";
}

}  // namespace image_search

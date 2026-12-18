#include "app/run.hpp"

#include "data/prepared_cache.hpp"
#include "evaluation/run_output.hpp"
#include "search/search.hpp"

#include <chrono>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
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

}  // namespace

void run_verification(const RunArgs& args) {
    const std::filesystem::path cache(args.cache_dir);
    const auto catalog = read_catalog(cache);
    // fixed mode has no distractors
    const RunImages images = select_run_images(catalog, args.split_file, args.set_type,
                                               static_cast<std::size_t>(args.distractors));
    std::cout << args.set_type << ": " << images.queries.size() << " queries\n";
    // one directory per experiment, created if missing
    const std::filesystem::path out(args.out_dir);
    std::filesystem::create_directories(out);

    if(args.mode == "retrieval") {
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

        // candidates in their initial order, ranks from 1
        std::vector<ImagePair> pairs;
        double search_ms = 0.0;
        std::size_t below_c = 0;
        for(std::size_t q = 0; q < results.size(); ++q) {
            for(const auto& candidate : results[q].candidates)
                pairs.push_back({images.queries[q], images.database[candidate.database_index],
                                 candidate.original_rank + 1});
            search_ms += results[q].query_time_ms;
            below_c += results[q].candidates.size() < args.candidate_count ? 1 : 0;
        }
        write_pairs(out / "pairs.tsv", pairs, catalog);
        std::cout << pairs.size() << " pairs, mean search " << search_ms / results.size()
                  << " ms, " << below_c << " queries with fewer than " << args.candidate_count
                  << " candidates\n";
    }
}

}  // namespace image_search

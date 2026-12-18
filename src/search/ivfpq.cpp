#include "common.hpp"

#include "bovw/kmeans.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <utility>

namespace image_search {
using namespace detail;

namespace {

// number of codebook entries 2^bits, the bits are limited so that every code fits in a uint16_t
int checkedCodeCount(int bits) {
    if(bits <= 0 || bits > kMaxPQBits)
        throw std::invalid_argument("IVFPQ nbits must be in the range 1.." +
                                    std::to_string(kMaxPQBits));
    return 1 << bits;
}

} // namespace

// IVFPQ index: each vector is stored as the product-quantized residual from its coarse center
// the residual is split into M subvectors, and each subvector is replaced by the index of the nearest
// centroid of the codebook of its subspace
// queries are ranked by the asymmetric distance (ADC) to these codes, so the full vectors are not used
struct IVFPQSearch::Impl : DatabaseIndex {
    // number of subvectors M
    std::size_t subquantizers;
    // length of each subvector, the vector dimension divided by M
    std::size_t width;
    // coarse centers, trained on the coarse training vectors
    std::vector<Vector> centers;
    // database indices belonging to each coarse center
    std::vector<std::vector<std::size_t>> lists;
    // codebooks[m] holds the centroids of subspace m, one per row
    std::vector<Matrix<double>> codebooks;
    // codes[i * M + m] is the codebook entry of subvector m of vector i
    std::vector<std::uint16_t> codes;

    // trains the coarse clusters and the codebooks, then encodes the whole database
    Impl(const std::vector<Vector>& db, const std::vector<std::string>& names, const std::vector<Vector>& coarseTraining, const std::vector<Vector>& codebookTraining, int clusterCount, int subCount, int bits, int seed)
            : DatabaseIndex{db, names} {
        const int codeCount = checkedCodeCount(bits);
        if(clusterCount <= 0)
            throw std::invalid_argument("IVFPQ kclusters must be strictly positive");
        // the vector is split into M subvectors of equal length
        if(subCount <= 0)
            throw std::invalid_argument("IVFPQ M must be positive");
        subquantizers = static_cast<std::size_t>(subCount);
        if(database.front().size() % subquantizers != 0)
            throw std::invalid_argument("IVFPQ subquantizers must divide vector dimension");
        width = database.front().size() / subquantizers;

        auto coarse = trainIVFClusters(coarseTraining, database, clusterCount, seed);
        centers = std::move(coarse.centers);
        // all database vectors, not only the training ones, are in the list of their nearest center
        const std::vector<std::size_t> coarse_assignments = std::move(coarse.assignments);
        lists.resize(centers.size());
        for(std::size_t i = 0; i < database.size(); ++i) {
            lists[coarse_assignments[i]].push_back(i);
        }

        // residual of a vector: the vector minus the given coarse center
        const auto residualOf = [&](const Vector& vector, std::size_t center, Vector& residual) {
            for(std::size_t d = 0; d < residual.size(); ++d)
                residual[d] = vector[d] - centers[center][d];
        };

        // the codebooks are trained on the residuals of the codebook training vectors
        // training[m] holds subvector m of every residual, one per row
        const std::size_t trainingSize = codebookTraining.size();
        std::vector<Matrix<double>> training(subquantizers, Matrix<double>(trainingSize, width));
        Vector residual(database.front().size());
        for(std::size_t i = 0; i < trainingSize; ++i) {
            // the residual from its own nearest coarse center
            residualOf(codebookTraining[i], nearestCenters(codebookTraining[i], centers, 1).front(), residual);
            for(std::size_t m = 0; m < subquantizers; ++m)
                std::copy(residual.begin() + m * width, residual.begin() + (m + 1) * width,
                          training[m].row(i));
        }

        // one k-means codebook per subspace, with 2^nbits entries or fewer if there are fewer residuals
        const std::size_t codebookSize = std::min(static_cast<std::size_t>(codeCount), trainingSize);
        // seed + m + 1 is computed in unsigned arithmetic, which wraps instead of overflowing for a seed
        // near INT_MAX, and converted back to int, which C++20 defines as modular
        for(std::size_t m = 0; m < subquantizers; ++m) {
            const auto codebookSeed = static_cast<int>(
                static_cast<unsigned int>(seed) + static_cast<unsigned int>(m) + 1U);
            codebooks.push_back(image_search::kmeans(training[m], codebookSize, codebookSeed).centers);
        }

        // encode every residual: each subvector becomes the index of its nearest codebook entry
        codes.resize(database.size() * subquantizers);
        for(std::size_t i = 0; i < database.size(); ++i) {
            residualOf(database[i], coarse_assignments[i], residual);
            for(std::size_t m = 0; m < subquantizers; ++m) {
                codes[i * subquantizers + m] = static_cast<std::uint16_t>(
                    nearest_center(residual.data() + m * width, codebooks[m]));
            }
        }
    }

    // returns the database indices of the limit smallest ADC distances among the probed lists, nearest first
    // examined receives the number of ADC distances computed
    std::vector<std::size_t> candidates(const Vector& query, int probes, std::size_t limit, std::size_t& examined) const {
        const auto selected = nearestCenters(query, centers, probes);
        const std::size_t codebookSize = codebooks.front().rows;
        // vectors of the probed lists with their ADC distance to the query
        std::vector<ScoredId> ranked;
        Vector queryResidual(query.size());
        // lookup[m * codebookSize + h] is the squared distance of the query residual's subvector m to entry h of codebook m
        std::vector<double> lookup(subquantizers * codebookSize);

        // one lookup table per probed list, since the residual depends on the list's center
        for(const auto center : selected) {
            // residual of the query relative to this list's center
            for(std::size_t d = 0; d < query.size(); ++d)
                queryResidual[d] = query[d] - centers[center][d];
            for(std::size_t m = 0; m < subquantizers; ++m) {
                for(std::size_t h = 0; h < codebookSize; ++h)
                    lookup[m * codebookSize + h] = squared_distance(
                        queryResidual.data() + m * width, codebooks[m].row(h), width);
            }

            // ADC distance of each stored vector, the sum of its M table lookups
            for(const auto index : lists[center]) {
                const std::uint16_t* code = codes.data() + index * subquantizers;
                double score = 0.0;
                for(std::size_t m = 0; m < subquantizers; ++m)
                    score += lookup[m * codebookSize + code[m]];
                ranked.emplace_back(score, index);
            }
        }

        examined = ranked.size();
        // only the limit nearest by ADC are returned, there is no reranking by exact distance
        limit = std::min(limit, ranked.size());
        std::partial_sort(ranked.begin(), ranked.begin() + limit, ranked.end());
        std::vector<std::size_t> result;
        for(std::size_t i = 0; i < limit; ++i)
            result.push_back(ranked[i].second);
        return result;
    }
};

// coarse centers on a random sample, codebooks on the residuals of all n database vectors,
// since without exact reranking the codebook quality bounds the accuracy
IVFPQSearch::IVFPQSearch(const std::vector<Vector>& db, const std::vector<std::string>& ids, int clusters, int probes, int subquantizers, int bits, int seed)
    : impl(std::make_shared<Impl>(db, ids, ivfTrainingSample(db, seed), db, clusters, subquantizers, bits, seed)), probes(checkedProbes(probes)) {}

// coarse centers and codebooks both on the training vectors
IVFPQSearch::IVFPQSearch(const std::vector<Vector>& db, const std::vector<std::string>& ids, const std::vector<Vector>& training, int clusters, int probes, int subquantizers, int bits, int seed)
    : impl(std::make_shared<Impl>(db, ids, training, training, clusters, subquantizers, bits, seed)), probes(checkedProbes(probes)) {}

// copies the handle, so the trained index is shared rather than rebuilt
IVFPQSearch IVFPQSearch::withProbes(int probe_count) const {
    IVFPQSearch copy = *this;
    copy.probes = checkedProbes(probe_count);
    return copy;
}

SearchResult IVFPQSearch::search(const Vector& query, const std::string& queryId, const std::string& sequenceId) const {
    const auto start = std::chrono::steady_clock::now();
    // checked first, since the lookup tables index the query by the database dimension
    validateQuery(impl->database, query);
    std::size_t examined = 0;
    const auto ranked = impl->candidates(query, probes, 10, examined);
    return buildRankedResult(impl->ids, ranked, examined, queryId, sequenceId, start);
}

CandidateSearchResult IVFPQSearch::candidates(const Vector& query, const std::string& queryId, std::size_t candidateCount) const {
    checkedCandidateCount(candidateCount);
    const auto start = std::chrono::steady_clock::now();
    validateQuery(impl->database, query);
    std::size_t examined = 0;
    // TopC by ADC, as in search()
    const auto ranked = impl->candidates(query, probes, candidateCount, examined);
    return buildRankedCandidates(impl->ids, ranked, candidateCount, examined, queryId, start);
}

} // namespace image_search

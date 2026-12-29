#include "common.hpp"

#include <chrono>
#include <memory>
#include <stdexcept>
#include <utility>

namespace image_search {
using namespace detail;

// IVFFlat index: the full vectors are kept in one inverted list per k-means cluster
struct IVFFlatSearch::Impl : DatabaseIndex {
    // coarse centers, trained on the given training vectors
    std::vector<Vector> centers;
    // database indices belonging to each cluster
    std::vector<std::vector<std::size_t>> lists;

    Impl(const std::vector<Vector>& db, const std::vector<std::string>& names, const std::vector<Vector>& training, int clusterCount, int seed)
            : DatabaseIndex{db, names} {
        if(clusterCount <= 0)
            throw std::invalid_argument("IVFFlat kclusters must be strictly positive");
        auto clustering = trainIVFClusters(training, database, clusterCount, seed);
        centers = std::move(clustering.centers);

        // all database vectors, not only the training ones, are in the list of their nearest center
        lists.resize(centers.size());
        for(std::size_t i = 0; i < database.size(); ++i) {
            lists[clustering.assignments[i]].push_back(i);
        }
    }

    // vectors of the `probes` clusters nearest to the query
    std::vector<std::size_t> candidates(const Vector& query, int probes) const {
        const auto selected = nearestCenters(query, centers, probes);
        std::vector<std::size_t> result;
        for(const auto center : selected)
            result.insert(result.end(), lists[center].begin(), lists[center].end());
        return result;
    }
};

// trained on a random sample of the database vectors
IVFFlatSearch::IVFFlatSearch(const std::vector<Vector>& db, const std::vector<std::string>& ids, int clusters, int probes, int seed)
    : impl(std::make_shared<Impl>(db, ids, ivfTrainingSample(db, seed), clusters, seed)), probes(checkedProbes(probes)) {}

// coarse centers on the given training vectors
IVFFlatSearch::IVFFlatSearch(const std::vector<Vector>& db, const std::vector<std::string>& ids, const std::vector<Vector>& training, int clusters, int probes, int seed)
    : impl(std::make_shared<Impl>(db, ids, training, clusters, seed)), probes(checkedProbes(probes)) {}

// copies the handle, so the trained index is shared rather than rebuilt
IVFFlatSearch IVFFlatSearch::withProbes(int probe_count) const {
    IVFFlatSearch copy = *this;
    copy.probes = checkedProbes(probe_count);
    return copy;
}

SearchResult IVFFlatSearch::search(const Vector& query, const std::string& queryId, const std::string& sequenceId) const {
    const auto start = std::chrono::steady_clock::now();
    validateQuery(impl->database, query);
    return buildResult(impl->database, impl->ids, impl->candidates(query, probes), query, queryId, sequenceId, start);
}

CandidateSearchResult IVFFlatSearch::candidates(const Vector& query, const std::string& queryId, std::size_t candidateCount) const {
    checkedCandidateCount(candidateCount);
    const auto start = std::chrono::steady_clock::now();
    validateQuery(impl->database, query);
    // vectors of the nprobe nearest lists, ranked by exact distance
    return buildCandidateResult(impl->database, impl->ids, impl->candidates(query, probes), query, queryId, candidateCount, start);
}

} // namespace image_search

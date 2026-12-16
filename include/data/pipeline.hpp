#ifndef PIPELINE_HPP
#define PIPELINE_HPP

#include <cstddef>
#include <exception>
#include <filesystem>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include "data/dataset.hpp"
#include "bovw/image_features.hpp"
#include "geometry/local_features.hpp"
#include "matrix.hpp"

namespace image_search {

// SIFT extraction runs in parallel with OpenMP when available, one image per iteration
// the results are identical to a serial run, whatever the number of threads

#ifdef _OPENMP
// OMP_NUM_THREADS if the user set it, otherwise a capped default
int preprocessing_threads();
#endif

// runs work(i) for every i in [begin, end), in parallel when built with OpenMP
// only image preprocessing runs here, searches are always single-threaded
// exceptions cannot leave an OpenMP loop, so they are stored and the one with the lowest index is rethrown
template <typename Work>
void parallel_for_images(std::size_t begin, std::size_t end, const Work& work) {
    const auto count = static_cast<std::ptrdiff_t>(end - begin);
    std::vector<std::exception_ptr> errors(end - begin);
#ifdef _OPENMP
    // dynamic scheduling, since images differ in size and number of keypoints
#pragma omp parallel for schedule(dynamic) num_threads(preprocessing_threads())
#endif
    for(std::ptrdiff_t offset = 0; offset < count; ++offset) {
        try {
            work(begin + static_cast<std::size_t>(offset));
        } catch(...) {
            errors[static_cast<std::size_t>(offset)] = std::current_exception();
        }
    }
    for(const auto& error : errors) {
        if(error)
            std::rethrow_exception(error);
    }
}

// sampled training descriptors together with a report of the images that failed
struct TrainingDescriptorResult {
    // one matrix per successful image, holding at most S sampled descriptors
    std::vector<DescriptorMatrix> sampled_descriptors;
    std::size_t successful_images = 0;
    std::size_t failed_images = 0;
    std::vector<std::filesystem::path> failed_paths;
    // reason each image in failed_paths failed
    std::vector<SiftExtractionStatus> failed_statuses;
};

// extracts SIFT descriptors from each training image and keeps at most max_features of them
// an image that fails is recorded in the result instead of aborting, deciding what a failure
// means is left to the caller
// the sampling uses rng in image order, so it is reproducible for a fixed seed
TrainingDescriptorResult extract_training_descriptors(
    const std::vector<std::filesystem::path>& image_paths,
    int max_features,
    std::mt19937& rng);

// an image that could not be turned into a vector, with the reason
struct FailedImageRecord {
    ImageRecord record;
    SiftExtractionStatus status;
};

// BoVW vectors of the successfully processed images, plus the failures
struct BowVectorResult {
    // one normalized histogram per successful image
    std::vector<std::vector<double>> vectors;
    // identifier of each image, at the same position as its vector
    std::vector<std::string> identifiers;
    // images skipped because their descriptors could not be extracted
    std::vector<FailedImageRecord> failed_records;
    // position in the input records of each successful image, e.g. for its file path
    std::vector<std::size_t> record_indices;
};

// converts the records, in order, to BoVW vectors, skipping the images that fail
// a non-zero successful_limit stops after that many successful images, so the first D usable
// images can be taken, a failed image is replaced by the next record; zero processes all records
BowVectorResult extract_bow_vectors(
    const std::vector<ImageRecord>& records,
    const DescriptorMatrix& vocabulary,
    std::size_t successful_limit = 0);

// BoVW vectors of the same images under several vocabularies
struct MultiBowVectorResult {
    // vectors[v][i] is the histogram of the i-th successful image under vocabulary v
    std::vector<std::vector<std::vector<double>>> vectors;
    // identifier of each successful image
    std::vector<std::string> identifiers;
    // position in the input records of each successful image, which tells how many images
    // were skipped before any prefix of the successful ones
    std::vector<std::size_t> record_indices;
    std::vector<FailedImageRecord> failed_records;
};

// like extract_bow_vectors, but builds one histogram per vocabulary from a single SIFT extraction
// per image, so comparing vocabulary sizes does not repeat the extraction
// throws if no vocabulary is given
MultiBowVectorResult extract_bow_vector_sets(
    const std::vector<ImageRecord>& records,
    const std::vector<DescriptorMatrix>& vocabularies,
    std::size_t successful_limit = 0);

// load_features(image_id) of geometric verification: SIFT keypoints and descriptors of each
// image, extracted once and kept for later queries, so extraction stays outside the timers
class LocalFeatureStore {
public:
    // one image path per index, e.g. in the database order of the BoVW vectors
    explicit LocalFeatureStore(std::vector<std::filesystem::path> image_paths);

    // extracts the listed images that are not stored yet, in parallel like the BoVW vectors
    // throws if an index is out of range or an image has no descriptors, storing none of them
    void load(const std::vector<std::size_t>& indices);

    // stored features of an image, throws if it was not loaded first
    const LocalFeatureSet& features(std::size_t index) const;

    // number of images with stored features
    std::size_t loaded_count() const;

private:
    std::vector<std::filesystem::path> paths;
    // empty until the image is loaded
    std::vector<std::optional<LocalFeatureSet>> stored;
    std::size_t loaded = 0;
};

}  // namespace image_search

#endif

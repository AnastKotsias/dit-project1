#ifndef PREPARED_CACHE_HPP
#define PREPARED_CACHE_HPP

#include "geometry/local_features.hpp"
#include "matrix.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace image_search {

// one images.tsv line "image_id path W H start m"
struct CatalogImage {
    std::string id;
    std::filesystem::path path;
    // size of the original image
    std::size_t width = 0;
    std::size_t height = 0;
    // first local.f32 row, from 0, and number of points m
    std::uint64_t start = 0;
    std::size_t count = 0;
};

// images.tsv of the cache, in file order
// a relative path is taken relative to the cache directory
// throws on a missing file, a line without 6 fields, an invalid number or a repeated id
std::vector<CatalogImage> read_catalog(const std::filesystem::path& cache_dir);

// bovw.f32 or dino.f32: row_count rows of little-endian float32, no header
// the columns follow from the file size
// throws unless the file holds row_count rows of at least one value
Matrix<float> read_vector_rows(const std::filesystem::path& path, std::size_t row_count);

// points of one image as stored in local.f32
struct StoredFeatures {
    // (x, y) in pixels of the original image
    std::vector<Point2> points;
    // one 128-value RootSIFT row per point, in the same order
    DescriptorMatrix descriptors;
};

// reads the points of single images from local.f32, the file stays open
// rows of 132 values: x, y, scale, angle, 128 RootSIFT
class LocalFeatureFile {
public:
    // throws if the file cannot be opened or holds a partial row
    explicit LocalFeatureFile(const std::filesystem::path& path);

    // rows start..start+m-1 of the image
    // throws if they are past the end of the file or cannot be read
    StoredFeatures read(const CatalogImage& image);

private:
    std::filesystem::path path;
    std::ifstream file;
    std::uint64_t row_count = 0;
};

// catalog indices of the images of one run
struct RunImages {
    // I1 of every sequence of the set, in split order
    std::vector<std::size_t> queries;
    // I2..I6 of every sequence of the set, then the distractors
    std::vector<std::size_t> database;
    // first D distractors in catalog order, fewer if fewer are available
    std::size_t distractor_count = 0;
    // the 6 images of every training sequence, for the index codebooks
    std::vector<std::size_t> training;
};

// distractors: ids without a sequence, e.g. im123.jpg
// throws if an image of a split sequence is not in the catalog
RunImages select_run_images(const std::vector<CatalogImage>& catalog,
                            const std::string& split_file,
                            const std::string& set_type,
                            std::size_t distractors);

}  // namespace image_search

#endif

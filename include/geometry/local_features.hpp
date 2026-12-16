#ifndef LOCAL_FEATURES_HPP
#define LOCAL_FEATURES_HPP

#include "bovw/image_features.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace image_search {

using Point2 = std::array<double, 2>;

// SIFT descriptor rows, OpenCV values are whole numbers 0..255
// 1 byte per value instead of 4
using LocalDescriptorMatrix = Matrix<std::uint8_t>;

struct LocalFeatureSet {
    std::vector<Point2> points;
    std::vector<double> scales;
    std::vector<double> orientations;
    LocalDescriptorMatrix descriptors;
    SiftExtractionStatus status = SiftExtractionStatus::ImageUnreadable;
    // image size in pixels, zero when unreadable
    std::size_t width = 0;
    std::size_t height = 0;
};

// grayscale SIFT keypoints and descriptors in the same row order
// image size kept for the corner error, also without descriptors
// descriptor values copied as bytes without loss
// max_points > 0 keeps the max_points strongest responses, 0 keeps all
// throws if a value is not a whole number 0..255
LocalFeatureSet extract_sift_features(const std::filesystem::path& image_path,
                                      int max_points = 0);

}  // namespace image_search

#endif

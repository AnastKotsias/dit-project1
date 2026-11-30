#ifndef HOMOGRAPHY_HPP
#define HOMOGRAPHY_HPP

#include "geometry/local_features.hpp"

#include <array>
#include <cstddef>
#include <optional>
#include <vector>

namespace image_search {

// row-major h11..h33
using Matrix3 = std::array<double, 9>;

struct PointCorrespondence {
    // query pixel p
    Point2 source;
    // candidate pixel p'
    Point2 destination;
};

struct HomographyResult {
    bool valid = false;
    Matrix3 matrix{};
    // indices into the M matches
    std::vector<std::size_t> inlier_indices;
    // median e_i(H) of the inliers
    std::optional<double> median_error;
};

// four-point RANSAC sample check
// repeated points or collinear triple in either image
bool is_degenerate_sample(
    const std::vector<PointCorrespondence>& sample);

// final inlier set check: at least four distinct, non-collinear points in each image
// same repeated-point threshold as the minimal sample
bool has_four_distinct_points(
    const std::vector<PointCorrespondence>& correspondences);

// normalized DLT result for a set of point correspondences
// repeated points allowed for refits
HomographyResult estimate_homography(
    const std::vector<PointCorrespondence>& correspondences);

// projection result with denominator and finiteness checks
std::optional<Point2> project_point(const Matrix3& homography,
                                    const Point2& point);

}  // namespace image_search

#endif

#ifndef GEOMETRIC_EVALUATION_HPP
#define GEOMETRIC_EVALUATION_HPP

#include "geometry/descriptor_matching.hpp"
#include "geometry/homography.hpp"

#include <array>
#include <cstddef>
#include <filesystem>
#include <optional>
#include <vector>

namespace image_search {

// HPatches ground truth, used only in evaluation, never in verification

// H_1_j^GT, 3 x 3 row by row, maps I1 pixels to Ij pixels
// throws unless the file holds exactly 9 finite numbers
Matrix3 load_ground_truth_homography(const std::filesystem::path& path);

// a_1, ..., a_4: centers of the corner pixels of a width x height image,
// (0,0), (w-1,0), (w-1,h-1), (0,h-1), as in SIFT keypoint coordinates
// throws if width or height is zero
std::array<Point2, 4> image_corners(std::size_t width, std::size_t height);

// E_corner = 1/4 sum_i ||pi(H a_i) - pi(H_GT a_i)||_2, in Ij pixels
// a_i the corners of I1; nullopt if a corner of H does not project
// to finite coordinates (no valid estimate)
// throws if a corner of H_GT does not project
std::optional<double> corner_error(const Matrix3& estimated,
                                   const Matrix3& ground_truth,
                                   std::size_t width, std::size_t height);

// gt_matches: matches with ||pi(H_GT p) - p'||_2 < tau, in Ij pixels
// a query point H_GT cannot project does not count
std::size_t ground_truth_match_count(const Matrix3& ground_truth,
                                     const std::vector<DescriptorMatch>& matches, double tau);

}  // namespace image_search

#endif

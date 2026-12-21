#include "geometry/descriptor_matching.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace image_search {
namespace {

constexpr std::size_t kSiftDimension = 128;

// D = sum (a_i - b_i)^2 of two RootSIFT rows
// unit rows, so D <= 4 and float keeps enough digits
// 8 separate sums, one SIMD register, since float addition is not reordered by the compiler
float squared_distance(const float* first, const float* second) {
    constexpr std::size_t kLanes = 8;
    float sums[kLanes] = {};
    for(std::size_t i = 0 ; i < kSiftDimension ; i += kLanes) {
        for(std::size_t lane = 0 ; lane < kLanes ; ++lane) {
            const float difference = first[i + lane] - second[i + lane];
            sums[lane] += difference * difference;
        }
    }
    float result = 0.0F;
    for(const float sum : sums)
        result += sum;
    return result;
}

void validate_rho(double rho) {
    if(!std::isfinite(rho) || rho <= 0.0 || rho >= 1.0)
        throw std::invalid_argument("rho must be finite and strictly between 0 and 1");
}

}  // namespace

std::vector<IndexMatch> match_rootsift(const DescriptorMatrix& query,
                                       const DescriptorMatrix& target,
                                       double rho) {
    validate_rho(rho);
    if((query.rows > 0 && query.cols != kSiftDimension) ||
       (target.rows > 0 && target.cols != kSiftDimension))
        throw std::invalid_argument("RootSIFT descriptors must have 128 columns");

    const double rho_squared = rho * rho;
    std::vector<IndexMatch> matches;
    // fewer than two target points gives an empty result
    if(target.rows < 2)
        return matches;

    for(std::size_t query_index = 0 ; query_index < query.rows ; ++query_index) {
        // above any D <= 4
        float best = std::numeric_limits<float>::max();
        float second_best = std::numeric_limits<float>::max();
        std::size_t best_index = 0;

        for(std::size_t target_index = 0 ; target_index < target.rows ; ++target_index) {
            const float distance =
                squared_distance(query.row(query_index), target.row(target_index));
            // strict comparisons keep the lowest index on ties
            if(distance < best) {
                second_best = best;
                best = distance;
                best_index = target_index;
            } else if(distance < second_best) {
                second_best = distance;
            }
        }

        // d1 < rho d2  <=>  D1 < rho^2 D2, in double
        // D2 = 0 leaves the ratio undefined
        if(second_best > 0.0F &&
           static_cast<double>(best) < rho_squared * static_cast<double>(second_best))
            matches.push_back({query_index, best_index});
    }
    return matches;
}

}  // namespace image_search

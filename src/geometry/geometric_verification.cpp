#include "geometry/geometric_verification.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>

namespace image_search {
namespace {

constexpr std::size_t kMinimumSampleSize = 4;

// Euclidean transfer error in destination-image pixels
double reprojection_error(const DescriptorMatch& match,
                          const Matrix3& homography) {
    // points at infinity cannot produce a finite inlier error
    const auto projected = project_point(homography, match.query_point);
    if(!projected.has_value())
        return std::numeric_limits<double>::infinity();

    // compare the projected query point with its matched candidate point
    const double dx = (*projected)[0] - match.candidate_point[0];
    const double dy = (*projected)[1] - match.candidate_point[1];
    return std::sqrt(dx * dx + dy * dy);
}

// median transfer error among one hypothesis's inliers
std::optional<double> median_inlier_error(
    const std::vector<double>& errors,
    const std::vector<std::size_t>& inlier_indices) {
    if(inlier_indices.empty())
        return std::nullopt;

    // collect only inlier errors because outliers must not affect the tie-break
    std::vector<double> inlier_errors;
    inlier_errors.reserve(inlier_indices.size());
    for(const std::size_t index : inlier_indices)
        inlier_errors.push_back(errors[index]);
    std::sort(inlier_errors.begin(), inlier_errors.end());
    const std::size_t middle = inlier_errors.size() / 2;
    if(inlier_errors.size() % 2 == 1)
        return inlier_errors[middle];
    return (inlier_errors[middle - 1] + inlier_errors[middle]) / 2.0;
}

// update the maximum number of trials from the current inlier ratio
std::size_t adaptive_limit(std::size_t current_limit,
                           std::size_t inlier_count,
                           std::size_t match_count,
                           double confidence,
                           std::size_t completed_trials) {
    // w = m / M
    const double inlier_ratio =
        static_cast<double>(inlier_count) / static_cast<double>(match_count);
    // zero inliers provide no estimate of the probability of a clean sample
    if(inlier_ratio <= 0.0)
        return current_limit;
    // a perfect hypothesis needs no additional trials
    if(inlier_ratio >= 1.0)
        return completed_trials;

    // four correspondences are needed for a homography hypothesis
    const double sample_probability = std::pow(inlier_ratio, 4.0);
    // log1p avoids loss of precision when the sample probability is small
    const double denominator = std::log1p(-sample_probability);
    const double numerator = std::log1p(-confidence);
    if(!std::isfinite(numerator) || !std::isfinite(denominator) ||
       denominator == 0.0)
        return current_limit;

    // invert p = 1 - (1 - w^4)^T and round upward
    const double required_trials = std::ceil(numerator / denominator);
    if(!std::isfinite(required_trials) || required_trials < 1.0)
        return current_limit;
    const auto required = static_cast<std::size_t>(
        std::min(required_trials,
                 static_cast<double>(std::numeric_limits<std::size_t>::max())));
    // T_limit <- min(T_limit, T_new)
    return std::min(current_limit, required);
}

// four distinct match indices, drawn uniformly
std::vector<std::size_t> draw_sample(std::size_t match_count,
                                     std::mt19937_64& generator) {
    std::vector<std::size_t> sample_indices;
    sample_indices.reserve(kMinimumSampleSize);
    std::uniform_int_distribution<std::size_t> distribution(0, match_count - 1);
    while(sample_indices.size() < kMinimumSampleSize) {
        const std::size_t index = distribution(generator);
        if(std::find(sample_indices.begin(), sample_indices.end(), index) ==
           sample_indices.end())
            sample_indices.push_back(index);
    }
    return sample_indices;
}

// (p_i, p'_i) of the chosen matches, for normalized DLT
std::vector<PointCorrespondence> correspondences_of(
    const std::vector<DescriptorMatch>& matches,
    const std::vector<std::size_t>& indices) {
    std::vector<PointCorrespondence> correspondences;
    correspondences.reserve(indices.size());
    for(const std::size_t index : indices)
        correspondences.push_back({matches[index].query_point,
                                   matches[index].candidate_point});
    return correspondences;
}

// e_i(H) of all M matches, inliers e_i(H) < tau
struct MatchScores {
    std::vector<double> errors;
    std::vector<std::size_t> inliers;
};

MatchScores score_matches(const std::vector<DescriptorMatch>& matches,
                          const Matrix3& homography, double tau) {
    MatchScores scores;
    scores.errors.reserve(matches.size());
    scores.inliers.reserve(matches.size());
    for(std::size_t index = 0; index < matches.size(); ++index) {
        const double error = reprojection_error(matches[index], homography);
        scores.errors.push_back(error);
        if(error < tau)
            scores.inliers.push_back(index);
    }
    return scores;
}

}  // namespace

HomographyResult estimate_homography_ransac(
    const std::vector<DescriptorMatch>& matches,
    const RansacConfig& config) {
    if(!std::isfinite(config.tau) || config.tau <= 0.0)
        throw std::invalid_argument("tau must be finite and positive");
    if(config.maximum_trials == 0)
        throw std::invalid_argument("maximum_trials must be positive");
    if(!std::isfinite(config.confidence) || config.confidence <= 0.0 ||
       config.confidence >= 1.0)
        throw std::invalid_argument(
            "confidence must be finite and strictly between 0 and 1");

    HomographyResult failure;
    // RANSAC cannot form its minimum projective sample otherwise
    if(matches.size() < kMinimumSampleSize)
        return failure;

    constexpr double infinity = std::numeric_limits<double>::infinity();
    std::mt19937_64 generator(config.seed);
    // the adaptive limit can only reduce the configured maximum
    std::size_t trial_limit = config.maximum_trials;
    bool has_best = false;
    HomographyResult best;

    // one hypothesis per trial, stops once t reaches T_limit, which can shrink
    for(std::size_t trial = 0; trial < trial_limit; ++trial) {
        const auto sample =
            correspondences_of(matches, draw_sample(matches.size(), generator));
        // degenerate samples and invalid H still count as trials
        if(is_degenerate_sample(sample))
            continue;
        const auto hypothesis = estimate_homography(sample);
        if(!hypothesis.valid)
            continue;

        auto scores = score_matches(matches, hypothesis.matrix, config.tau);
        const auto median = median_inlier_error(scores.errors, scores.inliers);
        // more inliers, or as many with a smaller median
        const std::size_t count = scores.inliers.size();
        const std::size_t best_count = best.inlier_indices.size();
        const bool better =
            !has_best || count > best_count ||
            (count == best_count &&
             median.value_or(infinity) < best.median_error.value_or(infinity));
        if(!better)
            continue;

        has_best = true;
        best = hypothesis;
        best.inlier_indices = std::move(scores.inliers);
        best.median_error = median;
        if(config.adaptive)
            // improve the stopping bound only after a better hypothesis
            trial_limit = adaptive_limit(trial_limit, best.inlier_indices.size(),
                                          matches.size(), config.confidence,
                                          trial + 1);
    }

    // a valid refit requires at least four inliers
    if(!has_best || best.inlier_indices.size() < kMinimumSampleSize)
        return failure;

    // refit only from the m inliers, no degeneracy check
    const auto refit =
        estimate_homography(correspondences_of(matches, best.inlier_indices));
    if(!refit.valid)
        return failure;

    // final inliers: all M matches again, under the refit H
    auto final_scores = score_matches(matches, refit.matrix, config.tau);
    if(final_scores.inliers.size() < kMinimumSampleSize)
        return failure;
    // many matches onto one candidate keypoint collapse the refit H
    if(!has_four_distinct_points(
            correspondences_of(matches, final_scores.inliers)))
        return failure;

    HomographyResult result = refit;
    result.median_error =
        median_inlier_error(final_scores.errors, final_scores.inliers);
    result.inlier_indices = std::move(final_scores.inliers);
    return result;
}

CandidateVerification verify_candidate(
    const SearchCandidate& candidate,
    const LocalFeatureSet& query_features,
    const LocalFeatureSet& candidate_features,
    double rho,
    const RansacConfig& config) {
    CandidateVerification verification;
    verification.candidate = candidate;
    // Lowe test: d1 < rho d2
    const auto matches = match_descriptors(query_features, candidate_features, rho);
    // M, also the naive ranking by accepted matches
    verification.match_count = matches.size();
    // M < 4 or no valid H: invalid result, S(I) = 0
    verification.homography = estimate_homography_ransac(matches, config);
    return verification;
}

std::size_t final_inlier_count(const CandidateVerification& verification) {
    // RANSAC failure gives zero inliers by convention
    if(!verification.homography.valid)
        return 0;
    return verification.homography.inlier_indices.size();
}

std::vector<CandidateVerification> rerank_candidates(
    std::vector<CandidateVerification> verifications) {
    // missing median ranks after any finite median
    const auto median_of = [](const CandidateVerification& verification) {
        if(!verification.homography.valid)
            return std::numeric_limits<double>::infinity();
        return verification.homography.median_error.value_or(
            std::numeric_limits<double>::infinity());
    };

    std::sort(verifications.begin(), verifications.end(),
              [&](const CandidateVerification& first,
                  const CandidateVerification& second) {
        // 1st key: S(I) descending
        const std::size_t first_inliers = final_inlier_count(first);
        const std::size_t second_inliers = final_inlier_count(second);
        if(first_inliers != second_inliers)
            return first_inliers > second_inliers;
        // 2nd key: median inlier error ascending
        const double first_median = median_of(first);
        const double second_median = median_of(second);
        if(first_median != second_median)
            return first_median < second_median;
        // 3rd key: original BoVW/ANN order
        // failed candidates keep their relative order
        return first.candidate.original_rank < second.candidate.original_rank;
    });
    return verifications;
}

std::vector<CandidateVerification> rank_by_match_count(
    std::vector<CandidateVerification> verifications) {
    std::sort(verifications.begin(), verifications.end(),
              [](const CandidateVerification& first,
                 const CandidateVerification& second) {
        // 1st key: Lowe matches descending, a failed RANSAC still counts its matches
        if(first.match_count != second.match_count)
            return first.match_count > second.match_count;
        // 2nd key: original BoVW/ANN order
        return first.candidate.original_rank < second.candidate.original_rank;
    });
    return verifications;
}

VerificationResult verify_candidates(
    const std::vector<SearchCandidate>& candidates,
    const LocalFeatureSet& query_features,
    const FeatureLookup& load_features,
    double rho,
    const RansacConfig& config) {
    // T_verify starts once TopC(Q) is available
    const auto start = std::chrono::steady_clock::now();
    std::vector<CandidateVerification> verifications;
    verifications.reserve(candidates.size());
    // only the returned candidates, fewer than C for some ANN methods
    for(const auto& candidate : candidates)
        verifications.push_back(verify_candidate(
            candidate, query_features, load_features(candidate.database_index),
            rho, config));

    VerificationResult result;
    // S(I) descending, median ascending, original rank
    result.ranking = rerank_candidates(std::move(verifications));
    result.verification_time_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();
    return result;
}

}  // namespace image_search

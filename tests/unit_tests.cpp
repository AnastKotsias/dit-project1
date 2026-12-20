#include "app/command_line.hpp"
#include "data/cache.hpp"
#include "data/dataset.hpp"
#include "geometry/descriptor_matching.hpp"
#include "evaluation/geometric_evaluation.hpp"
#include "geometry/geometric_verification.hpp"
#include "geometry/homography.hpp"
#include "geometry/local_features.hpp"
#include "data/pipeline.hpp"
#include "data/prepared_cache.hpp"
#include "bovw/kmeans.hpp"
#include "search/search.hpp"
#include "evaluation/verification_output.hpp"
#include "evaluation/run_output.hpp"

#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using image_search::ExactSearch;
using image_search::Matrix;

// Check that the given condition is true. If it is not, the test fails with the given message.
void check(bool condition, const std::string& message) {
    if(!condition)
        throw std::runtime_error(message);
}

// Check that the given operation throws an exception. If it does not, the test fails with the given message.
void checkThrows(const std::function<void()>& operation, const std::string& message) {
    bool threw = false;
    try {
        operation();
    } catch(const std::exception&) {
        threw = true;
    }
    check(threw, message);
}

// Compare two doubles with a fixed tolerance.
bool near(double value, double expected) {
    return std::abs(value - expected) < 1e-12;
}

// Check that H equals the expected matrix up to scale. The expected matrix has h33 = 1.
bool equalUpToScale(const image_search::Matrix3& estimated,
                    const image_search::Matrix3& expected) {
    // H ~ lambda H, fix lambda by h33 = 1
    if(std::abs(estimated[8]) < 1e-12)
        return false;
    for(std::size_t index = 0; index < 9; ++index) {
        if(std::abs(estimated[index] / estimated[8] - expected[index]) > 1e-6)
            return false;
    }
    return true;
}

// Check that H maps every source point onto its destination with near-zero error.
bool reprojectsExactly(
    const image_search::Matrix3& homography,
    const std::vector<image_search::PointCorrespondence>& correspondences) {
    for(const auto& correspondence : correspondences) {
        const auto projected =
            image_search::project_point(homography, correspondence.source);
        if(!projected.has_value() ||
           std::hypot((*projected)[0] - correspondence.destination[0],
                      (*projected)[1] - correspondence.destination[1]) > 1e-6)
            return false;
    }
    return true;
}

// Write text to a temporary file and return its path.
std::filesystem::path writeTemporaryFile(const std::string& name, const std::string& text) {
    const auto path = std::filesystem::temp_directory_path() / name;
    std::ofstream file(path);
    file << text;
    check(static_cast<bool>(file), "could not write temporary file " + path.string());
    return path;
}

// Write a 160 x 120 checkerboard, an image with many SIFT keypoints.
cv::Mat writeCheckerboard(const std::filesystem::path& path, int square) {
    cv::Mat board(120, 160, CV_8UC1);
    for(int row = 0; row < board.rows; ++row) {
        for(int column = 0; column < board.cols; ++column)
            board.at<unsigned char>(row, column) =
                ((row / square + column / square) % 2 == 0) ? 30 : 220;
    }
    check(cv::imwrite(path.string(), board), "could not write " + path.string());
    return board;
}

// Write a blank 64 x 48 image, which has no SIFT keypoints.
void writeBlankImage(const std::filesystem::path& path) {
    check(cv::imwrite(path.string(), cv::Mat(48, 64, CV_8UC1, cv::Scalar(128))),
          "could not write " + path.string());
}

// Test the Matrix class and the squared_distance function.
void testMatrixAndDistance() {
    Matrix<double> matrix(2, 3);    // allocates a 2x3 matrix of zeros
    matrix.row(0)[1] = 2.0;
    matrix.row(1)[2] = 3.0;

    check(matrix.rows == 2 && matrix.cols == 3, "matrix dimensions are incorrect");
    check(matrix.row(0)[1] == 2.0 && matrix.row(1)[2] == 3.0, "matrix rows are not contiguous");   // check that the rows are contiguous
    check(image_search::squared_distance(matrix.row(0), matrix.row(1), 3) == 13.0, "squared distance is incorrect");  // check that the squared distance is correct
}

// Test the k-means clustering implementation.
void testKmeans() {
    Matrix<double> points(4, 2);
    points.data = {0.0, 0.0, 0.0, 2.0, 10.0, 10.0, 10.0, 12.0};     // four points in two clusters

    const auto result = image_search::kmeans(points, 2, 7);
    check(result.centers.rows == 2 && result.centers.cols == 2,
          "k-means returned incorrect center dimensions");
    check(result.assignments.size() == points.rows, "k-means returned incomplete assignments");
    check(result.converged, "k-means did not converge on separated points");

    bool found_low_center = false;
    bool found_high_center = false;
    for(std::size_t center = 0; center < result.centers.rows; ++center) {
        const double x = result.centers.row(center)[0];
        const double y = result.centers.row(center)[1];
        found_low_center = found_low_center || (x == 0.0 && y == 1.0);
        found_high_center = found_high_center || (x == 10.0 && y == 11.0);
    }
    check(found_low_center && found_high_center, "k-means centers are incorrect");
    checkThrows([&] { image_search::kmeans(points, 0, 1); }, "k-means accepted zero clusters");      // check that k-means throws an exception when the number of clusters is zero
    checkThrows([&] { image_search::kmeans(points, 5, 1); }, "k-means accepted too many clusters");  // check that k-means throws an exception when the number of clusters is greater than the number of points
}

// Test the ExactSearch class.
void testExactSearch() {
    const std::vector<std::vector<double>> database = {
        {1.0, 0.0}, {2.0, 0.0}, {3.0, 0.0},
        {4.0, 0.0}, {5.0, 0.0}, {100.0, 0.0}
    };
    const std::vector<std::string> ids = {
        "sequence/2", "sequence/3", "sequence/4",
        "sequence/5", "sequence/6", "other/2"
    };

    const ExactSearch search(database, ids);
    const auto result = search.search({0.0, 0.0}, "query", "sequence");
    check(result.query_id == "query", "exact search returned the wrong query id");
    check(result.top_10_ids == ids, "exact search ranking is incorrect");
    check(result.recall_5 == 1.0 && result.recall_10 == 1.0, "exact search recall is incorrect");
    check(result.ap_10 == 1.0, "exact search average precision is incorrect");
    check(result.candidates_examined == database.size(), "exact search examined the wrong number of candidates");

    const auto candidates = search.candidates({0.0, 0.0}, "query", 3);
    check(candidates.query_id == "query" &&
              candidates.candidates.size() == 3 &&
              candidates.candidates[0].database_index == 0 &&
              candidates.candidates[0].original_rank == 0 &&
              candidates.candidates[0].id == "sequence/2" &&
              candidates.candidates[2].database_index == 2 &&
              candidates.candidates_examined == database.size(),
          "exact candidate retrieval returned the wrong ranking metadata");
    checkThrows([&] { search.candidates({0.0, 0.0}, "query", 0); },
                "exact candidate retrieval accepted zero candidates");
    checkThrows([&] { search.search({0.0}, "query", "sequence"); }, "exact search accepted a query with the wrong dimension");
    checkThrows([&] { ExactSearch({}, {}); }, "exact search accepted an empty database");
}

// Test the dataset path generation.
void testDatasetPaths() {
    const auto paths = image_search::get_training_image_paths("dataset", {"v_bird", "i_bike"});

    check(paths.size() == 12, "training path count is incorrect");
    check(paths.front() == std::filesystem::path("dataset") / "v_bird" / "1.ppm", "first training path is incorrect");
    check(paths.back() == std::filesystem::path("dataset") / "i_bike" / "6.ppm", "last training path is incorrect");
}

// Check that TopC of one index agrees with its search() ranking.
template<typename Index>
void checkCandidateRetrieval(const Index& index, const std::vector<double>& query,
                             const std::string& name) {
    const auto top = index.search(query, "query", "sequence");
    const auto first_10 = index.candidates(query, "query", 10);
    const auto first_25 = index.candidates(query, "query", 25);
    check(!first_10.candidates.empty(), name + " returned no candidates");
    check(first_25.candidates.size() <= 25, name + " returned more than C candidates");

    // the first 10 of TopC are the top 10 of search()
    std::vector<std::string> first_10_ids;
    for(const auto& candidate : first_10.candidates)
        first_10_ids.push_back(candidate.id);
    check(first_10_ids == top.top_10_ids,
          name + " TopC does not start with the search() ranking");
    // a larger C extends the same ranking
    for(std::size_t rank = 0; rank < first_25.candidates.size(); ++rank) {
        const auto& candidate = first_25.candidates[rank];
        check(candidate.original_rank == rank,
              name + " candidate has the wrong original rank");
        if(rank < first_10.candidates.size())
            check(candidate.database_index == first_10.candidates[rank].database_index,
                  name + " TopC changes with C");
    }
}

// Test TopC retrieval of the approximate methods
void testCandidateRetrieval() {
    // 40 seeded points in 4 dimensions
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> coordinate(0.0, 1.0);
    std::vector<std::vector<double>> database(40, std::vector<double>(4));
    std::vector<std::string> ids;
    for(std::size_t i = 0; i < database.size(); ++i) {
        for(double& value : database[i])
            value = coordinate(rng);
        ids.push_back("image" + std::to_string(i));
    }
    const std::vector<double> query = {0.5, 0.5, 0.5, 0.5};

    // parameters that leave at least ten candidates
    checkCandidateRetrieval(image_search::LSHSearch(database, ids, 2, 3, 10.0), query, "LSH");
    checkCandidateRetrieval(
        image_search::HypercubeSearch(database, ids, 3, 10.0, 40, 8), query, "Hypercube");
    checkCandidateRetrieval(image_search::IVFFlatSearch(database, ids, 2, 2), query, "IVFFlat");
    checkCandidateRetrieval(
        image_search::IVFPQSearch(database, ids, 2, 2, 2, 2), query, "IVFPQ");

    // M = 5 gives fewer than C candidates
    const image_search::HypercubeSearch limited(database, ids, 3, 10.0, 5, 8);
    check(limited.candidates(query, "query", 10).candidates.size() == 5,
          "Hypercube TopC exceeded the candidate budget M");
}

// Test the IVF indexes trained on separate training vectors
void testTrainedIVF() {
    // 40 database and 8 training points in 4 dimensions
    std::mt19937 rng(11);
    std::uniform_real_distribution<double> coordinate(0.0, 1.0);
    std::vector<std::vector<double>> database(40, std::vector<double>(4));
    std::vector<std::vector<double>> training(8, std::vector<double>(4));
    std::vector<std::string> ids;
    for(std::size_t i = 0; i < database.size(); ++i) {
        for(double& value : database[i])
            value = coordinate(rng);
        ids.push_back("image" + std::to_string(i));
    }
    for(auto& point : training) {
        for(double& value : point)
            value = coordinate(rng);
    }
    const std::vector<double> query = {0.5, 0.5, 0.5, 0.5};

    checkCandidateRetrieval(image_search::IVFFlatSearch(database, ids, training, 2, 2), query,
                            "trained IVFFlat");
    checkCandidateRetrieval(image_search::IVFPQSearch(database, ids, training, 2, 2, 2, 2), query,
                            "trained IVFPQ");

    // one training vector gives one cluster, which holds the whole database
    const std::vector<std::vector<double>> single = {training.front()};
    const image_search::IVFFlatSearch one_cluster(database, ids, single, 4, 1);
    check(one_cluster.candidates(query, "query", 10).candidates_examined == database.size(),
          "kclusters was not capped at the training size");

    // no training vectors, another dimension, a NaN
    const std::vector<std::vector<double>> empty;
    const std::vector<std::vector<double>> short_vector = {{0.1, 0.2, 0.3}};
    const std::vector<std::vector<double>> not_finite = {{0.1, std::nan(""), 0.3, 0.4}};
    for(const auto* invalid : {&empty, &short_vector, &not_finite}) {
        checkThrows([&] { image_search::IVFFlatSearch(database, ids, *invalid, 2, 2); },
                    "IVFFlat accepted invalid training vectors");
        checkThrows([&] { image_search::IVFPQSearch(database, ids, *invalid, 2, 2, 2, 2); },
                    "IVFPQ accepted invalid training vectors");
    }
}

// Test Recall@5, Recall@10 and AP@10 of a ranking before and after reranking
void testRetrievalMetrics() {
    // relevant at ranks 1, 3, 6, 10; v_b/2 other sequence; rank 11 ignored
    const std::vector<std::string> before = {
        "v_a/2", "im1.jpg", "v_a/3", "im2.jpg", "im3.jpg", "v_a/4",
        "v_b/2", "im4.jpg", "im5.jpg", "v_a/5", "v_a/6"};
    const auto original = image_search::computeRetrievalMetrics(before, "v_a");
    // AP@10 = (1/1 + 2/3 + 3/6 + 4/10) / 5
    check(near(original.recall_5, 0.4) && near(original.recall_10, 0.8) &&
              near(original.ap_10, (1.0 + 2.0 / 3.0 + 0.5 + 0.4) / 5.0),
          "retrieval metrics of the original ranking are incorrect");

    // same candidates, relevant first: Recall@10 unchanged, AP@10 = 4/5
    const std::vector<std::string> after = {
        "v_a/2", "v_a/3", "v_a/4", "v_a/5", "im1.jpg", "im2.jpg",
        "im3.jpg", "v_b/2", "im4.jpg", "im5.jpg", "v_a/6"};
    const auto reranked = image_search::computeRetrievalMetrics(after, "v_a");
    check(near(reranked.recall_5, 0.8) && near(reranked.recall_10, 0.8) &&
              near(reranked.ap_10, 0.8),
          "retrieval metrics of the reranked ranking are incorrect");

    // fewer than 10 ranks: denominators stay 5
    const auto few = image_search::computeRetrievalMetrics({"im1.jpg", "v_a/2"}, "v_a");
    check(near(few.recall_5, 0.2) && near(few.recall_10, 0.2) && near(few.ap_10, 0.1),
          "retrieval metrics of a short ranking are incorrect");
}

// Test the search command line: defaults, method options and rejected input
void testSearchArgs() {
    // existing directories for -hp and -mir
    const std::string directory = std::filesystem::temp_directory_path().string();
    const std::vector<std::string> base = {"-hp", directory, "-mir", directory,
                                           "-split", "split.txt", "-vocab", "256"};
    const auto with = [&](const std::vector<std::string>& extra) {
        std::vector<std::string> arguments = base;
        arguments.insert(arguments.end(), extra.begin(), extra.end());
        return arguments;
    };

    const auto exact = image_search::parse_search_args(with({"-exact"}));
    check(exact.method == "exact" && exact.vocab == 256 && exact.s_max == 500 &&
              exact.d_mir == 1000 && exact.set_type == "validation" &&
              exact.out_file == "output.txt" && exact.seed == 1 && exact.cache_dir.empty(),
          "search arguments did not keep the defaults");
    // -M defaults to 16 for IVFPQ, -kclusters stays unset
    const auto ivfpq = image_search::parse_search_args(with({"-ivfpq", "-nprobe", "3"}));
    check(ivfpq.m_param == 16 && ivfpq.ivf_nprobe == 3 && ivfpq.ivf_kclusters == -1,
          "IVFPQ arguments are incorrect");

    const std::vector<std::vector<std::string>> invalid = {
        with({}),                                // no method
        with({"-exact", "-lsh"}),                // two methods
        with({"-exact", "-vocab", "128"}),       // duplicate option
        with({"-exact", "-k", "4"}),             // option of another method
        with({"-exact", "-D", "2000"}),          // D not in {1000, 5000, 10000, 25000}
        with({"-exact", "-S", "50x"}),           // trailing characters
        with({"-ivfpq", "-M", "7"}),             // 256 not divisible by 7
        with({"-exact", "-set"}),                // missing value
        with({"-experiment", "-cache", directory}),  // experiment builds its own vocabularies
        {"-hp", directory, "-mir", directory, "-split", "split.txt", "-exact"}};  // no -vocab
    for(const auto& arguments : invalid)
        checkThrows([&] { image_search::parse_search_args(arguments); },
                    "invalid search arguments were accepted");
}

// Test the verify run command line: defaults, both modes, every method and rejected input
void testRunArgs() {
    const std::string directory = std::filesystem::temp_directory_path().string();
    const std::vector<std::string> base = {"-cache", directory, "-split", "split.txt",
                                           "-set", "validation", "-out", "runs/test"};
    const auto with = [&](const std::vector<std::string>& extra) {
        std::vector<std::string> arguments = base;
        arguments.insert(arguments.end(), extra.begin(), extra.end());
        return arguments;
    };

    // retrieval, C 50, rho 0.8, tau 3, T 2000, p 0.99, adaptive 1, seed 1, device auto
    const auto defaults =
        image_search::parse_run_args(with({"-repr", "bovw", "-D", "1000", "-exact"}));
    check(defaults.mode == "retrieval" && defaults.representation == "bovw" &&
              defaults.distractors == 1000 && defaults.method == "exact" &&
              defaults.candidate_count == 50 && defaults.rho == 0.8 &&
              defaults.ransac.tau == 3.0 && defaults.ransac.maximum_trials == 2000 &&
              defaults.ransac.confidence == 0.99 && defaults.ransac.adaptive &&
              defaults.ransac.seed == 1 && defaults.device == "auto" &&
              defaults.out_dir == "runs/test",
          "run arguments did not keep the defaults");

    // the IVFFlat example run with every common option
    const auto example = image_search::parse_run_args(with({
        "-mode", "retrieval", "-repr", "dino", "-D", "10000", "-ivfflat",
        "-kclusters", "16", "-nprobe", "5", "-C", "20", "-rho", "0.7", "-tau", "5",
        "-T", "500", "-p", "0.95", "-adaptive", "0", "-seed", "7", "-device", "cpu"}));
    check(example.representation == "dino" && example.distractors == 10000 &&
              example.method == "ivfflat" && example.kclusters == 16 && example.nprobe == 5 &&
              example.candidate_count == 20 && example.rho == 0.7 &&
              example.ransac.tau == 5.0 && example.ransac.maximum_trials == 500 &&
              example.ransac.confidence == 0.95 && !example.ransac.adaptive &&
              example.seed == 7 && example.ransac.seed == 7 && example.device == "cpu",
          "run arguments were not parsed");

    // the options of the other methods
    const auto lsh = image_search::parse_run_args(
        with({"-repr", "bovw", "-D", "5000", "-lsh", "-k", "4", "-L", "5", "-w", "0.5"}));
    check(lsh.k == 4 && lsh.tables == 5 && lsh.w == 0.5, "lsh arguments were not parsed");
    const auto cube = image_search::parse_run_args(with({
        "-repr", "dino", "-D", "10000", "-hypercube", "-k", "14", "-w", "0.5",
        "-probes", "10", "-M", "500"}));
    check(cube.k == 14 && cube.w == 0.5 && cube.probes == 10 && cube.max_candidates == 500,
          "hypercube arguments were not parsed");
    const auto pq = image_search::parse_run_args(with({
        "-repr", "bovw", "-D", "25000", "-ivfpq", "-kclusters", "16", "-nprobe", "5",
        "-m", "16", "-nbits", "8"}));
    check(pq.kclusters == 16 && pq.nprobe == 5 && pq.subvectors == 16 && pq.nbits == 8,
          "ivfpq arguments were not parsed");

    // fixed pairs need no search options
    const auto fixed = image_search::parse_run_args(with({"-mode", "fixed", "-tau", "5"}));
    check(fixed.mode == "fixed" && fixed.method.empty() && fixed.ransac.tau == 5.0,
          "fixed arguments were not parsed");

    const std::string missing_directory = directory + "/image_search_no_such_cache";
    const std::vector<std::vector<std::string>> invalid = {
        with({"-repr", "bovw", "-D", "1000"}),                     // no method
        with({"-repr", "bovw", "-D", "1000", "-exact", "-exact"}),  // two methods
        with({"-D", "1000", "-exact"}),                            // -repr required
        with({"-repr", "bovw", "-exact"}),                         // -D required
        with({"-repr", "sift", "-D", "1000", "-exact"}),           // unknown representation
        with({"-repr", "bovw", "-D", "2000", "-exact"}),           // D not in the study
        with({"-repr", "bovw", "-D", "1000", "-exact", "-C", "9"}),  // C < 10
        with({"-repr", "bovw", "-D", "1000", "-ivfflat", "-kclusters", "16"}),  // -nprobe
        with({"-repr", "bovw", "-D", "1000", "-ivfflat", "-kclusters", "4",
              "-nprobe", "5"}),                                    // nprobe > kclusters
        with({"-repr", "bovw", "-D", "1000", "-ivfpq", "-kclusters", "16", "-nprobe", "5",
              "-m", "16", "-nbits", "17"}),                        // codes above 16 bits
        with({"-repr", "bovw", "-D", "1000", "-hypercube", "-k", "21", "-w", "0.5",
              "-probes", "10", "-M", "500"}),                      // more than 20 bits
        with({"-repr", "bovw", "-D", "1000", "-lsh", "-k", "4", "-L", "5",
              "-w", "inf"}),                                       // non-finite w
        with({"-repr", "bovw", "-D", "1000", "-exact", "-k", "4"}),  // option of another method
        with({"-repr", "bovw", "-D", "1000", "-hypercube", "-kproj", "14", "-w", "0.5",
              "-probes", "10", "-M", "500"}),                      // assignment 1 name
        with({"-mode", "fixed", "-exact"}),                        // no method in fixed
        with({"-mode", "fixed", "-D", "1000"}),                    // no distractors in fixed
        with({"-mode", "both"}),                                   // unknown mode
        with({"-mode", "fixed", "-set", "test"}),                  // duplicate
        with({"-mode", "fixed", "-rho", "1"}),                     // rho not below 1
        with({"-mode", "fixed", "-tau", "0"}),                     // tau not positive
        with({"-mode", "fixed", "-T", "0"}),                       // no trials
        with({"-mode", "fixed", "-p", "1"}),                       // log(1 - p) undefined
        with({"-mode", "fixed", "-adaptive", "2"}),                // not 0 or 1
        with({"-mode", "fixed", "-device", "gpu"}),                // unknown device
        with({"-mode"}),                                           // missing value
        {"-cache", directory, "-split", "split.txt", "-set", "validation",
         "-mode", "fixed"},                                        // -out required
        {"-cache", directory, "-split", "split.txt", "-set", "train", "-out", "runs/test",
         "-mode", "fixed"},                                        // not an evaluation set
        {"-cache", missing_directory, "-split", "split.txt", "-set", "validation",
         "-out", "runs/test", "-mode", "fixed"}};                  // no cache directory
    for(const auto& arguments : invalid)
        checkThrows([&] { image_search::parse_run_args(arguments); },
                    "invalid run arguments were accepted");
}

// Test the prepared cache: catalog fields, vector rows, run images and rejected files
void testPreparedCache() {
    namespace fs = std::filesystem;
    const auto directory = fs::temp_directory_path() / "image_search_prepared_cache";
    fs::remove_all(directory);
    fs::create_directories(directory);

    // 70 training, 23 validation and 23 test sequences s0..s115
    std::string split;
    std::string catalog;
    std::size_t start = 0;
    for(int sequence = 0; sequence < 116; ++sequence) {
        const std::string name = "s" + std::to_string(sequence);
        split += name + (sequence < 70 ? " train\n" : sequence < 93 ? " validation\n" : " test\n");
        for(int number = 1; number <= 6; ++number) {
            catalog += name + "/" + std::to_string(number) + "\timg/" + name + ".ppm\t640\t480\t" +
                       std::to_string(start) + "\t2\n";
            start += 2;
        }
    }
    // distractors after HPatches, the first with an absolute path
    catalog += "im1.jpg\t/data/im1.jpg\t500\t375\t" + std::to_string(start) + "\t1\n";
    catalog += "im2.jpg\tim2.jpg\t500\t375\t" + std::to_string(start + 1) + "\t1\n";
    catalog += "im3.jpg\tim3.jpg\t500\t375\t" + std::to_string(start + 2) + "\t1\n";
    const auto split_file = writeTemporaryFile("image_search_prepared_cache/split.txt", split);
    writeTemporaryFile("image_search_prepared_cache/images.tsv", catalog);

    const auto images = image_search::read_catalog(directory);
    check(images.size() == 699, "catalog size is wrong");
    check(images[1].id == "s0/2" && images[1].path == directory / "img" / "s0.ppm" &&
              images[1].width == 640 && images[1].height == 480 && images[1].start == 2 &&
              images[1].count == 2,
          "catalog fields were not read");
    check(images[696].path == "/data/im1.jpg", "absolute catalog path was changed");

    // 699 rows of 2 values, row r = (r, -r)
    std::vector<float> values;
    for(int row = 0; row < 699; ++row) {
        values.push_back(static_cast<float>(row));
        values.push_back(static_cast<float>(-row));
    }
    {
        std::ofstream file(directory / "bovw.f32", std::ios::binary);
        file.write(reinterpret_cast<const char*>(values.data()),
                   static_cast<std::streamsize>(values.size() * sizeof(float)));
    }
    const auto rows = image_search::read_vector_rows(directory / "bovw.f32", 699);
    check(rows.rows == 699 && rows.cols == 2 && rows.row(698)[0] == 698.0F &&
              rows.row(698)[1] == -698.0F,
          "vector rows were not read");
    checkThrows([&] { image_search::read_vector_rows(directory / "bovw.f32", 700); },
                "a file of other rows was accepted");

    // validation s70..s92: I1 queries, I2..I6 then the first D distractors
    const auto run = image_search::select_run_images(images, split_file.string(), "validation", 2);
    check(run.queries.size() == 23 && images[run.queries[0]].id == "s70/1" &&
              images[run.queries[22]].id == "s92/1",
          "queries are not I1 of the set");
    check(run.database.size() == 117 && images[run.database[0]].id == "s70/2" &&
              images[run.database[114]].id == "s92/6" && run.distractor_count == 2 &&
              images[run.database[115]].id == "im1.jpg" &&
              images[run.database[116]].id == "im2.jpg",
          "database is not I2..I6 and the first D distractors");
    check(run.training.size() == 420 && images[run.training[419]].id == "s69/6",
          "training images are wrong");
    const auto all = image_search::select_run_images(images, split_file.string(), "test", 25000);
    check(all.distractor_count == 3 && all.database.size() == 118 &&
              images[all.queries[0]].id == "s93/1",
          "available distractors were not all used");
    const auto fixed = image_search::select_run_images(images, split_file.string(), "test", 0);
    check(fixed.database.size() == 115 && fixed.distractor_count == 0,
          "fixed pairs got distractors");

    const std::vector<std::string> invalid = {
        "s0/1\tx.ppm\t640\t480\t0\n",          // 5 fields
        "s0/1\tx.ppm\t640\t480x\t0\t2\n",      // trailing characters
        "s0/1\tx.ppm\t640\t-480\t0\t2\n",      // negative size
        "s0/1\tx.ppm\t640\t480\t0\t2\ns0/1\tx.ppm\t640\t480\t2\t2\n",  // repeated id
        ""};                                    // no images
    for(const auto& text : invalid) {
        writeTemporaryFile("image_search_prepared_cache/images.tsv", text);
        checkThrows([&] { image_search::read_catalog(directory); },
                    "an invalid images.tsv was accepted");
    }
    // s93/4 missing from the catalog
    auto partial = images;
    partial.erase(partial.begin() + 93 * 6 + 3);
    checkThrows([&] {
        image_search::select_run_images(partial, split_file.string(), "test", 0);
    }, "a missing split image was accepted");
    fs::remove_all(directory);
}

// Test the local.f32 rows of single images: points, RootSIFT, bounds
void testLocalFeatureFile() {
    const auto path = std::filesystem::temp_directory_path() / "image_search_local.f32";
    // 3 rows, row r = (r, 10r, scale, angle, r + 0.5 then zeros)
    std::vector<float> values(3 * 132, 0.0F);
    for(int row = 0; row < 3; ++row) {
        values[row * 132] = static_cast<float>(row);
        values[row * 132 + 1] = 10.0F * static_cast<float>(row);
        values[row * 132 + 2] = 2.0F;
        values[row * 132 + 3] = 1.5F;
        values[row * 132 + 4] = static_cast<float>(row) + 0.5F;
    }
    {
        std::ofstream file(path, std::ios::binary);
        file.write(reinterpret_cast<const char*>(values.data()),
                   static_cast<std::streamsize>(values.size() * sizeof(float)));
    }

    image_search::CatalogImage image;
    image.id = "v_bird/2";
    image.start = 1;
    image.count = 2;
    image_search::LocalFeatureFile local(path);
    const auto features = local.read(image);
    check(features.points.size() == 2 && features.points[1][0] == 2.0 &&
              features.points[1][1] == 20.0,
          "local.f32 points were not read");
    check(features.descriptors.rows == 2 && features.descriptors.cols == 128 &&
              features.descriptors.row(0)[0] == 1.5F && features.descriptors.row(1)[127] == 0.0F,
          "local.f32 RootSIFT was not read after scale and angle");
    image.count = 0;
    check(local.read(image).points.empty(), "an image without points was not empty");

    // rows 2..3 of 3
    image.start = 2;
    image.count = 2;
    checkThrows([&] { local.read(image); }, "points past the end of local.f32 were read");
    // a partial row
    {
        std::ofstream file(path, std::ios::binary | std::ios::app);
        file.write(reinterpret_cast<const char*>(values.data()), sizeof(float));
    }
    checkThrows([&] { image_search::LocalFeatureFile partial(path); },
                "a local.f32 with a partial row was accepted");
    std::filesystem::remove(path);
}

// Test ann_overlap_C: common images over the exact list, order ignored
void testAnnOverlap() {
    const std::vector<image_search::SearchCandidate> exact = {
        {4, 0, "a"}, {7, 1, "b"}, {2, 2, "c"}, {9, 3, "d"}};
    // 7 and 4 in another order, 5 not in the exact list
    const std::vector<image_search::SearchCandidate> approximate = {
        {7, 0, "b"}, {5, 1, "e"}, {4, 2, "a"}};
    check(near(image_search::ann_overlap(approximate, exact), 0.5),
          "ann overlap is not over the exact list");
    check(near(image_search::ann_overlap(exact, exact), 1.0) &&
              image_search::ann_overlap({}, exact) == 0.0,
          "ann overlap of the same or an empty list is wrong");
}

// Test the pairs.tsv lines: ids of both images and the rank
void testPairsOutput() {
    std::vector<image_search::CatalogImage> catalog(3);
    catalog[0].id = "v_bird/1";
    catalog[1].id = "v_bird/4";
    catalog[2].id = "im7.jpg";
    const auto path = std::filesystem::temp_directory_path() / "image_search_pairs.tsv";
    image_search::write_pairs(path, {{0, 2, 1}, {0, 1, 2}}, catalog);
    std::ifstream file(path);
    const std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    check(text == "v_bird/1\tim7.jpg\t1\nv_bird/1\tv_bird/4\t2\n", "pairs.tsv lines are wrong");

    // K = 0 gives 4 fields, then i0 j0 i1 j1
    const std::vector<image_search::ImagePair> pairs = {{0, 2, 1}, {0, 1, 2}};
    const std::vector<image_search::PairMatches> matches = {{{}, 0.25}, {{{7, 2}, {9, 1}}, 3.4}};
    image_search::write_matches(path, pairs, matches, catalog);
    std::ifstream classic(path);
    const std::string lines((std::istreambuf_iterator<char>(classic)), std::istreambuf_iterator<char>());
    check(lines == "v_bird/1\tim7.jpg\t0\t0.250000\n"
                   "v_bird/1\tv_bird/4\t2\t3.400000\t7\t2\t9\t1\n",
          "classic.tsv lines are wrong");
    checkThrows([&] { image_search::write_matches(path, pairs, {}, catalog); },
                "matches of another pair count were written");
    std::filesystem::remove(path);

    checkThrows([&] {
        image_search::write_pairs(std::filesystem::temp_directory_path() / "missing" / "pairs.tsv",
                                  {}, catalog);
    }, "a pairs.tsv in a missing directory was accepted");
}

// Test reading a matcher TSV back: one record per pair, ids, indices, time
void testReadMatches() {
    std::vector<image_search::CatalogImage> catalog(3);
    catalog[0].id = "v_bird/1";
    catalog[1].id = "v_bird/4";
    catalog[2].id = "im7.jpg";
    // m = 10, 3 and 5 points
    catalog[0].count = 10;
    catalog[1].count = 3;
    catalog[2].count = 5;
    const std::vector<image_search::ImagePair> pairs = {{0, 2, 1}, {0, 1, 2}};
    const auto path = std::filesystem::temp_directory_path() / "image_search_lg.tsv";
    const auto read = [&](const std::string& text) {
        std::ofstream(path) << text;
        return image_search::read_matches(path, pairs, catalog);
    };

    // the lines of write_matches, K = 0 with 4 fields
    const std::string valid = "v_bird/1\tim7.jpg\t0\t0.25\n"
                              "v_bird/1\tv_bird/4\t2\t3.4\t7\t2\t9\t1\n";
    const auto matches = read(valid);
    check(matches.size() == 2 && matches[0].matches.empty() && near(matches[0].match_ms, 0.25) &&
              matches[1].matches.size() == 2 && matches[1].matches[1].query == 9 &&
              matches[1].matches[1].target == 1 && near(matches[1].match_ms, 3.4),
          "matcher TSV was not read back");

    checkThrows([&] { read("v_bird/1\tim7.jpg\t0\t0.25\n"); }, "a missing record was accepted");
    checkThrows([&] { read(valid + "v_bird/1\tim7.jpg\t0\t0.25\n"); },
                "an extra record was accepted");
    checkThrows([&] { read("v_bird/1\tv_bird/4\t0\t0.25\nv_bird/1\tim7.jpg\t0\t1.0\n"); },
                "records of other pairs were accepted");
    // v_bird/4 has 3 points, indices 0..2
    checkThrows([&] { read("v_bird/1\tim7.jpg\t0\t0.25\nv_bird/1\tv_bird/4\t1\t3.4\t7\t3\n"); },
                "a point index out of range was accepted");
    checkThrows([&] { read("v_bird/1\tim7.jpg\t0\t0.25\nv_bird/1\tv_bird/4\t2\t3.4\t7\t2\t9\n"); },
                "an odd number of indices was accepted");
    checkThrows([&] { read("v_bird/1\tim7.jpg\t0\tnan\nv_bird/1\tv_bird/4\t0\t3.4\n"); },
                "a time that is not finite was accepted");
    checkThrows([&] { read("v_bird/1\tim7.jpg\t0\t0.25ms\nv_bird/1\tv_bird/4\t0\t3.4\n"); },
                "a time with trailing text was accepted");
    std::filesystem::remove(path);
}

// Test both cache files: exact round trip, keys, other keys and damaged files rejected
void testCache() {
    const auto directory = std::filesystem::temp_directory_path() / "image_search_cache";
    std::filesystem::remove_all(directory);
    const auto image = writeTemporaryFile("image_search_cache_image", "12345");

    // vocabulary key: K, S, seed and every training image with its size
    const auto key = image_search::vocabulary_cache_key({image}, 256, 500, 1);
    check(key == "K=256 S=500 seed=1\n" + image.string() + " 5\n",
          "vocabulary cache key is incorrect");
    const auto other_key = image_search::vocabulary_cache_key({image}, 256, 500, 2);
    const auto path = image_search::vocabulary_cache_path(directory.string(), 256, 500, 1);
    check(path == directory / "vocabulary_K256_S500_seed1.bin",
          "vocabulary cache path is incorrect");

    // values that a text format would round
    image_search::DescriptorMatrix vocabulary(2, 3);
    vocabulary.data = {0.1F, -0.0F, 1e-30F, 3.4e38F, 255.0F, 1.0F / 3.0F};
    image_search::save_vocabulary_cache(path, key, vocabulary);
    const auto loaded = image_search::load_vocabulary_cache(path, key);
    check(loaded && loaded->rows == 2 && loaded->cols == 3 &&
              std::equal(vocabulary.data.begin(), vocabulary.data.end(), loaded->data.begin(),
                         [](float a, float b) { return std::signbit(a) == std::signbit(b) && a == b; }),
          "vocabulary cache did not load the saved values exactly");
    check(!image_search::load_vocabulary_cache(path, other_key),
          "vocabulary cache loaded a file with another key");
    std::filesystem::resize_file(path, std::filesystem::file_size(path) - 1);
    check(!image_search::load_vocabulary_cache(path, key),
          "vocabulary cache loaded a truncated file");

    // BoVW key: vocabulary key, set, D, then every image with its size
    image_search::EvaluationDataset dataset;
    dataset.queries = {{image.string(), "v_q"}};
    dataset.database = {{image.string(), "v_q/2"}};
    dataset.distractor_pool = {{image.string(), "im1.jpg"}};
    const auto bow_key = image_search::bow_cache_key(key, "validation", 1000, dataset);
    check(bow_key == key + "set=validation D=1000\n" + image.string() + " 5\n" +
                         image.string() + " 5\n" + image.string() + " 5\n",
          "BoVW cache key is incorrect");
    const auto bow_path = image_search::bow_cache_path(directory.string(), 256, 500, 1,
                                                       "validation", 1000);
    check(bow_path == directory / "bovw_K256_S500_seed1_validation_D1000.bin",
          "BoVW cache path is incorrect");

    image_search::BowCache cache;
    cache.database_bows = {{0.1, 0.9}, {1.0 / 3.0, 2.0 / 3.0}};
    cache.database_ids = {"v_q/2", "im1.jpg"};
    cache.database_paths = {image, image};
    cache.queries = {{image.string(), "v_q"}};
    cache.query_bows = {{-0.0, 1e-300}};
    cache.distractors_skipped = 7;
    image_search::save_bow_cache(bow_path, bow_key, cache);
    const auto bows = image_search::load_bow_cache(bow_path, bow_key);
    check(bows && bows->database_bows == cache.database_bows &&
              bows->database_ids == cache.database_ids &&
              bows->database_paths == cache.database_paths &&
              bows->queries.size() == 1 && bows->queries[0].identifier == "v_q" &&
              bows->query_bows == cache.query_bows &&
              std::signbit(bows->query_bows[0][0]) && bows->distractors_skipped == 7,
          "BoVW cache did not load the saved values exactly");
    check(!image_search::load_bow_cache(
              bow_path, image_search::bow_cache_key(key, "test", 1000, dataset)),
          "BoVW cache loaded a file with another key");
    // misaligned ids are never saved
    auto misaligned = cache;
    misaligned.database_ids.pop_back();
    checkThrows([&] { image_search::save_bow_cache(bow_path, bow_key, misaligned); },
                "BoVW cache saved misaligned vectors and ids");

    std::filesystem::remove_all(directory);
    std::filesystem::remove(image);
}

// Test that BoVW extraction reports the input record of every successful image
void testBowRecordIndices() {
    const auto directory = std::filesystem::temp_directory_path();
    const auto board_path = directory / "image_search_bow_board.pgm";
    const auto blank_path = directory / "image_search_bow_blank.pgm";
    writeCheckerboard(board_path, 20);
    writeBlankImage(blank_path);

    // blank and missing images fail, the boards succeed
    const std::vector<image_search::ImageRecord> records = {
        {blank_path.string(), "blank"}, {board_path.string(), "first"},
        {(directory / "image_search_bow_missing.pgm").string(), "missing"},
        {board_path.string(), "second"}};
    const image_search::DescriptorMatrix vocabulary(2, 128);
    const auto all = image_search::extract_bow_vectors(records, vocabulary);
    check(all.record_indices == std::vector<std::size_t>{1, 3} &&
              all.identifiers == std::vector<std::string>{"first", "second"} &&
              all.failed_records.size() == 2,
          "BoVW extraction did not report the records of the successful images");
    // first D = 1 usable image
    const auto limited = image_search::extract_bow_vectors(records, vocabulary, 1);
    check(limited.record_indices == std::vector<std::size_t>{1},
          "BoVW extraction with a limit reported the wrong record");

    std::filesystem::remove(board_path);
    std::filesystem::remove(blank_path);
}

// Test local feature extraction: status, image size and byte descriptors
void testLocalFeatures() {
    const auto missing = image_search::extract_sift_features(
        std::filesystem::path("missing-image-for-unit-test.pgm"));
    check(missing.status == image_search::SiftExtractionStatus::ImageUnreadable &&
              missing.points.empty() && missing.width == 0,
          "local feature extraction did not report an unreadable image");

    // blank image: size kept without descriptors
    const auto blank_path =
        std::filesystem::temp_directory_path() / "image_search_blank_test.pgm";
    writeBlankImage(blank_path);
    const auto blank = image_search::extract_sift_features(blank_path);
    std::filesystem::remove(blank_path);
    check(blank.status == image_search::SiftExtractionStatus::NoDescriptors &&
              blank.width == 64 && blank.height == 48,
          "image without descriptors lost its size");

    const auto board_path =
        std::filesystem::temp_directory_path() / "image_search_board_test.pgm";
    const cv::Mat board = writeCheckerboard(board_path, 20);
    const auto features = image_search::extract_sift_features(board_path);
    std::filesystem::remove(board_path);
    check(features.status == image_search::SiftExtractionStatus::Success &&
              features.width == 160 && features.height == 120,
          "local feature extraction stored the wrong image size");
    check(features.points.size() == features.descriptors.rows,
          "keypoints and descriptors are misaligned");
    // stored bytes equal the float values of OpenCV SIFT
    std::vector<cv::KeyPoint> keypoints;
    cv::Mat reference;
    cv::SIFT::create()->detectAndCompute(board, cv::noArray(), keypoints, reference);
    bool same_values = reference.rows == static_cast<int>(features.descriptors.rows) &&
                       reference.cols == static_cast<int>(features.descriptors.cols);
    for(std::size_t row = 0; same_values && row < features.descriptors.rows; ++row) {
        for(std::size_t column = 0; column < features.descriptors.cols; ++column)
            same_values = same_values &&
                          static_cast<float>(features.descriptors.row(row)[column]) ==
                              reference.at<float>(static_cast<int>(row),
                                                  static_cast<int>(column));
    }
    check(same_values, "byte descriptors differ from the OpenCV SIFT values");
}

// Test that local features are extracted once and only read afterwards
void testLocalFeatureStore() {
    const auto directory = std::filesystem::temp_directory_path();
    const std::vector<std::filesystem::path> paths = {
        directory / "image_search_store_20.pgm", directory / "image_search_store_16.pgm",
        directory / "image_search_store_blank.pgm"};
    writeCheckerboard(paths[0], 20);
    writeCheckerboard(paths[1], 16);
    writeBlankImage(paths[2]);

    image_search::LocalFeatureStore store(paths);
    checkThrows([&] { store.features(0); },
                "feature store returned features before loading them");

    // a repeated index is extracted once
    store.load({1, 0, 1});
    check(store.loaded_count() == 2, "feature store loaded the wrong number of images");
    const auto direct = image_search::extract_sift_features(paths[0]);
    const auto& stored = store.features(0);
    check(stored.points == direct.points &&
              stored.descriptors.data == direct.descriptors.data,
          "feature store returned different features than direct extraction");
    store.load({0});
    check(store.loaded_count() == 2, "feature store extracted an image twice");

    // a failed load stores nothing
    checkThrows([&] { store.load({2}); },
                "feature store accepted an image without descriptors");
    checkThrows([&] { store.load({3}); },
                "feature store accepted an out-of-range index");
    check(store.loaded_count() == 2, "failed loads changed the feature store");

    for(const auto& path : paths)
        std::filesystem::remove(path);
}

// Test the strict Lowe test on squared distances, ties, few candidates and the largest distance
void testDescriptorMatching() {
    image_search::LocalFeatureSet query;
    query.points = {{{1.0, 2.0}, {3.0, 4.0}}};
    query.descriptors = image_search::LocalDescriptorMatrix(2, 128);
    query.descriptors.row(1)[0] = 10;

    image_search::LocalFeatureSet candidate;
    candidate.points = {{{5.0, 6.0}, {7.0, 8.0}, {9.0, 10.0}}};
    candidate.descriptors = image_search::LocalDescriptorMatrix(3, 128);
    candidate.descriptors.row(1)[0] = 1;
    candidate.descriptors.row(2)[0] = 20;

    const auto matches = image_search::match_descriptors(query, candidate, 0.5);
    check(matches.size() == 1, "descriptor ratio matching accepted the wrong matches");
    check(matches.front().query_descriptor_index == 0 &&
          matches.front().candidate_descriptor_index == 0,
          "descriptor matching selected the wrong nearest descriptors");

    candidate.descriptors.data[3] = 0;
    const auto tied = image_search::match_descriptors(query, candidate, 0.5);
    check(tied.front().candidate_descriptor_index == 0,
          "descriptor matching did not use the lowest index for a tie");
    checkThrows([&] { image_search::match_descriptors(query, candidate, 0.0); },
                "descriptor matching accepted an invalid rho");

    candidate.points.resize(1);
    candidate.descriptors = image_search::LocalDescriptorMatrix(1, 128);
    check(image_search::match_descriptors(query, candidate, 0.5).empty(),
          "descriptor matching accepted a candidate with one descriptor");

    // d1 / d2 = 0.9 fails rho = 0.85, though D1 / D2 = 0.81
    image_search::LocalFeatureSet single_query;
    single_query.points = {{{1.0, 2.0}}};
    single_query.descriptors = image_search::LocalDescriptorMatrix(1, 128);
    image_search::LocalFeatureSet ratio_candidate;
    ratio_candidate.points = {{{5.0, 6.0}, {7.0, 8.0}}};
    ratio_candidate.descriptors = image_search::LocalDescriptorMatrix(2, 128);
    ratio_candidate.descriptors.row(0)[0] = 9;
    ratio_candidate.descriptors.row(1)[0] = 10;
    check(image_search::match_descriptors(single_query, ratio_candidate, 0.85).empty(),
          "descriptor matching compared squared distances with rho instead of rho squared");

    // d1 / d2 = 0.8 passes rho = 0.85
    ratio_candidate.descriptors.row(0)[0] = 8;
    const auto ratio_matches =
        image_search::match_descriptors(single_query, ratio_candidate, 0.85);
    check(ratio_matches.size() == 1 &&
              std::abs(ratio_matches.front().descriptor_distance - 8.0) < 1e-12,
          "descriptor matching rejected a match below the Lowe ratio");

    // largest distances: D1 = 128 * 254^2, D2 = 128 * 255^2, d1 / d2 = 254 / 255
    std::fill(single_query.descriptors.data.begin(), single_query.descriptors.data.end(), 255);
    std::fill(ratio_candidate.descriptors.row(0), ratio_candidate.descriptors.row(0) + 128, 1);
    std::fill(ratio_candidate.descriptors.row(1), ratio_candidate.descriptors.row(1) + 128, 0);
    const auto extreme_matches =
        image_search::match_descriptors(single_query, ratio_candidate, 0.999);
    check(extreme_matches.size() == 1 &&
              extreme_matches.front().candidate_descriptor_index == 0 &&
              std::abs(extreme_matches.front().descriptor_distance -
                       254.0 * std::sqrt(128.0)) < 1e-9,
          "descriptor matching overflowed on the largest SIFT distances");
}

// Test the ratio test on float RootSIFT rows: indices, ties, rho squared, invalid input
void testRootSiftMatching() {
    // query 0 near target 0, query 1 between targets 1 and 2
    image_search::DescriptorMatrix query(2, 128);
    query.row(0)[0] = 0.1F;
    query.row(1)[0] = 0.5F;
    image_search::DescriptorMatrix target(3, 128);
    target.row(0)[0] = 0.1F;
    target.row(1)[0] = 0.4F;
    target.row(2)[0] = 0.6F;
    const auto matches = image_search::match_rootsift(query, target, 0.8);
    check(matches.size() == 1 && matches.front().query == 0 && matches.front().target == 0,
          "RootSIFT matching accepted the wrong matches");

    // query 0 equal to targets 0 and 1: D2 = 0, no match
    target.row(1)[0] = 0.1F;
    const auto undefined = image_search::match_rootsift(query, target, 0.8);
    check(undefined.size() == 1 && undefined.front().query == 1 && undefined.front().target == 2,
          "RootSIFT matching accepted an undefined ratio");

    // d1 / d2 = 0.9 fails rho = 0.85, though D1 / D2 = 0.81
    image_search::DescriptorMatrix single(1, 128);
    image_search::DescriptorMatrix pair(2, 128);
    pair.row(0)[0] = 0.9F;
    pair.row(1)[0] = 1.0F;
    check(image_search::match_rootsift(single, pair, 0.85).empty(),
          "RootSIFT matching compared squared distances with rho");
    // d1 / d2 = 0.8 passes rho = 0.85
    pair.row(0)[0] = 0.8F;
    check(image_search::match_rootsift(single, pair, 0.85).size() == 1,
          "RootSIFT matching rejected a match below the ratio");

    // two equal nearest rows give d1 = d2
    image_search::DescriptorMatrix tied(3, 128);
    tied.row(0)[0] = 0.2F;
    tied.row(1)[0] = 0.2F;
    tied.row(2)[0] = 1.0F;
    check(image_search::match_rootsift(single, tied, 0.99).empty(),
          "RootSIFT matching accepted two equal nearest rows");

    // fewer than two target points, no query points
    check(image_search::match_rootsift(query, image_search::DescriptorMatrix(1, 128), 0.8).empty(),
          "RootSIFT matching accepted a target with one point");
    check(image_search::match_rootsift(image_search::DescriptorMatrix(), target, 0.8).empty(),
          "RootSIFT matching matched an image without points");
    checkThrows([&] { image_search::match_rootsift(query, target, 1.0); },
                "RootSIFT matching accepted an invalid rho");
    checkThrows([&] { image_search::match_rootsift(query, image_search::DescriptorMatrix(2, 64), 0.8); },
                "RootSIFT matching accepted rows of 64 values");
}

// Test homography projection and invalid denominator handling.
void testHomographyProjection() {
    const image_search::Matrix3 translation = {
        1.0, 0.0, 4.0,
        0.0, 1.0, -2.0,
        0.0, 0.0, 1.0};
    const auto projected = image_search::project_point(translation, {3.0, 5.0});
    check(projected.has_value() && (*projected == image_search::Point2{7.0, 3.0}),
          "homography projection is incorrect");

    const image_search::Matrix3 zero_denominator = {
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 0.0};
    check(!image_search::project_point(zero_denominator, {1.0, 2.0}).has_value(),
          "homography accepted a zero projection denominator");

    // lambda H projects like H
    const image_search::Matrix3 scaled_translation = {
        1e-20, 0.0, 4e-20,
        0.0, 1e-20, -2e-20,
        0.0, 0.0, 1e-20};
    const auto scaled_projected =
        image_search::project_point(scaled_translation, {3.0, 5.0});
    check(scaled_projected.has_value() &&
              std::abs((*scaled_projected)[0] - 7.0) < 1e-12 &&
              std::abs((*scaled_projected)[1] - 3.0) < 1e-12,
          "homography projection is not scale invariant");
}

// Test normalized DLT on known homographies and invalid estimates
void testHomographyEstimation() {
    // p'_i = p_i gives H ~ I3
    const std::vector<image_search::PointCorrespondence> identity = {
        {{1.0, 2.0}, {1.0, 2.0}},
        {{40.0, 5.0}, {40.0, 5.0}},
        {{8.0, 30.0}, {8.0, 30.0}},
        {{35.0, 42.0}, {35.0, 42.0}}};
    const auto identity_result = image_search::estimate_homography(identity);
    check(identity_result.valid &&
              equalUpToScale(identity_result.matrix,
                             {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}) &&
              reprojectsExactly(identity_result.matrix, identity),
          "normalized DLT did not estimate H ~ I3 for the identity");

    // (x, y) <-> (x + 20, y + 10)
    const std::vector<image_search::PointCorrespondence> correspondences = {
        {{0.0, 0.0}, {20.0, 10.0}},
        {{10.0, 0.0}, {30.0, 10.0}},
        {{0.0, 10.0}, {20.0, 20.0}},
        {{10.0, 10.0}, {30.0, 20.0}}};
    const auto result = image_search::estimate_homography(correspondences);
    check(result.valid &&
              equalUpToScale(result.matrix, {1.0, 0.0, 20.0, 0.0, 1.0, 10.0, 0.0, 0.0, 1.0}) &&
              reprojectsExactly(result.matrix, correspondences),
          "normalized DLT did not estimate the known translation");

    // refit: 6 inliers, 3 collinear and one repeated
    const std::vector<image_search::PointCorrespondence> refit = {
        {{0.0, 0.0}, {4.0, -2.0}},
        {{1.0, 0.0}, {5.0, -2.0}},
        {{2.0, 0.0}, {6.0, -2.0}},
        {{0.0, 1.0}, {4.0, -1.0}},
        {{1.0, 1.0}, {5.0, -1.0}},
        {{0.0, 0.0}, {4.0, -2.0}}};
    const auto refit_result = image_search::estimate_homography(refit);
    check(refit_result.valid && reprojectsExactly(refit_result.matrix, refit),
          "homography refit rejected collinear or repeated inlier points");

    // rank-two map u = 0.1 x + 0.2 y, v = 0: sigma3 / sigma1 ~ 0
    const std::vector<image_search::PointCorrespondence> onto_line = {
        {{0.0, 0.0}, {0.0, 0.0}},
        {{10.0, 0.0}, {1.0, 0.0}},
        {{0.0, 10.0}, {2.0, 0.0}},
        {{10.0, 10.0}, {3.0, 0.0}}};
    check(!image_search::estimate_homography(onto_line).valid,
          "homography accepted a non-invertible estimate");

    // one destination point: mean distance 0, no normalization
    auto one_destination = correspondences;
    for(auto& correspondence : one_destination)
        correspondence.destination = {7.0, 7.0};
    check(!image_search::estimate_homography(one_destination).valid,
          "homography accepted a zero normalization mean distance");
}

// Test the degeneracy checks of the minimal sample and of the final inliers
void testDegeneracyChecks() {
    const std::vector<image_search::PointCorrespondence> square = {
        {{0.0, 0.0}, {20.0, 10.0}},
        {{10.0, 0.0}, {30.0, 10.0}},
        {{0.0, 10.0}, {20.0, 20.0}},
        {{10.0, 10.0}, {30.0, 20.0}}};
    check(!image_search::is_degenerate_sample(square),
          "a non-degenerate minimal sample was rejected");

    // repeated point in the destination only
    auto repeated = square;
    repeated[3].destination = repeated[0].destination;
    check(image_search::is_degenerate_sample(repeated),
          "minimal sample check accepted a repeated point");
    // collinear triple in the destination only
    auto collinear = square;
    collinear[2].destination = {25.0, 10.0};
    check(image_search::is_degenerate_sample(collinear),
          "minimal sample check accepted a collinear triple in one image");
    // eta = |cross| / L^2 does not depend on the image scale
    const std::vector<image_search::PointCorrespondence> nearly_collinear = {
        {{0.0, 0.0}, {0.0, 0.0}},
        {{1000000.0, 0.0}, {1000000.0, 0.0}},
        {{2000000.0, 1.0}, {2000000.0, 1.0}},
        {{0.0, 1000000.0}, {0.0, 1000000.0}}};
    check(image_search::is_degenerate_sample(nearly_collinear),
          "minimal sample check accepted a near-collinear sample");

    // final inliers: four distinct, non-collinear points in each image
    check(image_search::has_four_distinct_points(square),
          "inlier check rejected four distinct points");
    // 50 query points onto 3 candidate points, as with a hub keypoint
    std::vector<image_search::PointCorrespondence> collapsed;
    for(std::size_t index = 0; index < 50; ++index) {
        const double x = static_cast<double>(index % 10) * 30.0;
        const double y = static_cast<double>(index / 10) * 30.0;
        collapsed.push_back({{x, y}, {100.0 + static_cast<double>(index % 3), 100.0}});
    }
    check(!image_search::has_four_distinct_points(collapsed),
          "inlier check accepted three distinct candidate points");
    auto four = collapsed;
    four.push_back({{400.0, 400.0}, {150.0, 120.0}});
    check(image_search::has_four_distinct_points(four),
          "inlier check rejected a fourth distinct candidate point");
    auto collinear_query = square;
    for(std::size_t index = 0; index < collinear_query.size(); ++index)
        collinear_query[index].source = {static_cast<double>(index), static_cast<double>(index)};
    check(!image_search::has_four_distinct_points(collinear_query),
          "inlier check accepted four collinear query points");
}

// Test RANSAC on 5 correct matches of a translation and 2 wrong ones
void testHomographyRansac() {
    std::vector<image_search::DescriptorMatch> matches;
    // (x, y) -> (x + 20, y + 10), spread so no projective H also fits a wrong match
    const std::vector<image_search::Point2> source = {
        {0.0, 0.0}, {100.0, 0.0}, {0.0, 100.0}, {100.0, 100.0},
        {50.0, 30.0}};
    for(std::size_t index = 0; index < source.size(); ++index) {
        matches.push_back({source[index],
                           {source[index][0] + 20.0,
                            source[index][1] + 10.0},
                           0.0, index, index});
    }
    matches.push_back({{30.0, 30.0}, {200.0, 150.0}, 0.0, 5, 5});
    matches.push_back({{70.0, 50.0}, {15.0, 180.0}, 0.0, 6, 6});

    image_search::RansacConfig config;
    config.maximum_trials = 500;
    const auto first = image_search::estimate_homography_ransac(matches, config);
    const auto second = image_search::estimate_homography_ransac(matches, config);
    const std::vector<std::size_t> expected_inliers = {0, 1, 2, 3, 4};
    check(first.valid && first.inlier_indices == expected_inliers,
          "RANSAC did not isolate the synthetic inliers");
    check(equalUpToScale(first.matrix,
                         {1.0, 0.0, 20.0, 0.0, 1.0, 10.0, 0.0, 0.0, 1.0}),
          "RANSAC did not estimate the expected translation");
    check(first.median_error.has_value() && *first.median_error < config.tau,
          "RANSAC refit has unexpected reprojection error");
    // same seed, same result
    check(first.inlier_indices == second.inlier_indices &&
              first.matrix == second.matrix,
          "RANSAC is not deterministic for a fixed seed");
    checkThrows(
        [&] { image_search::estimate_homography_ransac(matches, {0.0}); },
        "RANSAC accepted an invalid reprojection threshold");

    // repeated inlier, as with multi-orientation SIFT keypoints
    auto repeated = matches;
    repeated.push_back(matches.front());
    const auto repeated_result =
        image_search::estimate_homography_ransac(repeated, config);
    check(repeated_result.valid && repeated_result.inlier_indices.size() == 6,
          "RANSAC failed when an inlier location was repeated");

    // all matches on one line: every sample is degenerate
    std::vector<image_search::DescriptorMatch> collinear_matches;
    for(std::size_t index = 0; index < 5; ++index) {
        const double t = static_cast<double>(index);
        collinear_matches.push_back({{t, t}, {t + 4.0, t - 2.0}, 0.0, index, index});
    }
    check(!image_search::estimate_homography_ransac(collinear_matches, config).valid,
          "RANSAC accepted all-collinear matches");
}

// Build features where point i has its own descriptor, so it only matches point i of an image built the same way.
image_search::LocalFeatureSet distinctFeatures(const std::vector<image_search::Point2>& points) {
    image_search::LocalFeatureSet features;
    features.points = points;
    features.descriptors = image_search::LocalDescriptorMatrix(points.size(), 128);
    // D1 = 0 for the same row, D2 = 2 * 100^2 for any other row
    for(std::size_t row = 0; row < points.size(); ++row)
        features.descriptors.row(row)[row] = 100;
    features.status = image_search::SiftExtractionStatus::Success;
    return features;
}

// Test matching and RANSAC of a whole TopC list followed by reranking
void testCandidateVerification() {
    const std::vector<image_search::Point2> query_points = {
        {0.0, 0.0}, {100.0, 0.0}, {0.0, 100.0}, {100.0, 100.0},
        {50.0, 30.0}, {30.0, 30.0}, {70.0, 50.0}};
    const auto query = distinctFeatures(query_points);

    // index 10: 3 points, query rows 3 to 6 tie at D1 = D2, so M = 3 and RANSAC fails
    // index 11: 5 translated points and 2 wrong ones
    // index 12: all 7 points translated
    std::vector<image_search::Point2> translated;
    for(const auto& point : query_points)
        translated.push_back({point[0] + 20.0, point[1] + 10.0});
    auto with_outliers = translated;
    with_outliers[5] = {200.0, 150.0};
    with_outliers[6] = {15.0, 180.0};
    const std::vector<image_search::LocalFeatureSet> database = {
        distinctFeatures({translated.begin(), translated.begin() + 3}),
        distinctFeatures(with_outliers),
        distinctFeatures(translated)};

    std::vector<std::size_t> requested;
    const image_search::FeatureLookup lookup =
        [&](std::size_t index) -> const image_search::LocalFeatureSet& {
            requested.push_back(index);
            return database.at(index - 10);
        };
    const std::vector<image_search::SearchCandidate> candidates = {
        {10, 0, "first"}, {11, 1, "second"}, {12, 2, "third"}};
    image_search::RansacConfig config;
    config.maximum_trials = 500;
    const auto result = image_search::verify_candidates(
        candidates, query, lookup, 0.8, config);

    check(requested == std::vector<std::size_t>({10, 11, 12}),
          "candidate verification looked up the wrong database indices");
    // 7, 5 and 0 final inliers
    check(result.ranking.size() == 3 &&
              result.ranking[0].candidate.id == "third" &&
              result.ranking[0].candidate.database_index == 12 &&
              result.ranking[0].candidate.original_rank == 2 &&
              result.ranking[1].candidate.id == "second" &&
              result.ranking[2].candidate.id == "first",
          "candidate verification did not rerank by final inliers");
    check(result.ranking[0].match_count == 7 && result.ranking[1].match_count == 7 &&
              result.ranking[2].match_count == 3,
          "candidate verification did not count the Lowe matches");
    check(image_search::final_inlier_count(result.ranking[0]) == 7 &&
              image_search::final_inlier_count(result.ranking[1]) == 5 &&
              image_search::final_inlier_count(result.ranking[2]) == 0 &&
              !result.ranking[2].homography.valid,
          "candidate verification returned wrong inlier counts");
    check(equalUpToScale(result.ranking[1].homography.matrix,
                         {1.0, 0.0, 20.0, 0.0, 1.0, 10.0, 0.0, 0.0, 1.0}),
          "candidate verification did not estimate the expected translation");

    // a short TopC verifies only the returned candidates
    const auto empty = image_search::verify_candidates({}, query, lookup, 0.8, config);
    check(empty.ranking.empty(), "candidate verification invented candidates");
}

// Build a verified candidate with the given original rank, inlier count and median error.
image_search::CandidateVerification verifiedCandidate(
    std::size_t original_rank, std::size_t inliers, double median) {
    image_search::CandidateVerification verification;
    verification.candidate = {original_rank, original_rank,
                              "candidate" + std::to_string(original_rank)};
    verification.homography.valid = true;
    verification.homography.inlier_indices.resize(inliers);
    verification.homography.median_error = median;
    return verification;
}

// Build a candidate for which RANSAC failed.
image_search::CandidateVerification failedCandidate(std::size_t original_rank) {
    image_search::CandidateVerification verification;
    verification.candidate = {original_rank, original_rank,
                              "candidate" + std::to_string(original_rank)};
    return verification;
}

// Check the original ranks of a ranking in order.
bool hasOriginalRanks(const std::vector<image_search::CandidateVerification>& ranking,
                      const std::vector<std::size_t>& expected) {
    if(ranking.size() != expected.size())
        return false;
    for(std::size_t position = 0; position < expected.size(); ++position) {
        if(ranking[position].candidate.original_rank != expected[position])
            return false;
    }
    return true;
}

// Test reranking by inliers, median error and original rank, and the match-count ranking
void testReranking() {
    // input in original order; ranks 3 and 5 tie on inliers and median
    std::vector<image_search::CandidateVerification> verifications = {
        failedCandidate(0),
        verifiedCandidate(1, 6, 1.0),
        verifiedCandidate(2, 8, 2.0),
        verifiedCandidate(3, 6, 0.5),
        failedCandidate(4),
        verifiedCandidate(5, 6, 0.5)};
    check(image_search::final_inlier_count(verifications[0]) == 0 &&
              image_search::final_inlier_count(verifications[2]) == 8,
          "final inlier count is incorrect");

    // 8 inliers, then 6 by median, then by rank, failures last in original order
    check(hasOriginalRanks(image_search::rerank_candidates(verifications), {2, 3, 5, 1, 0, 4}),
          "geometric reranking order is incorrect");

    // by Lowe matches only, a failed candidate can come first, ties by rank
    const std::vector<std::size_t> match_counts = {12, 30, 12, 7, 30, 1};
    for(std::size_t i = 0; i < verifications.size(); ++i)
        verifications[i].match_count = match_counts[i];
    check(hasOriginalRanks(image_search::rank_by_match_count(verifications), {1, 4, 0, 2, 3, 5}),
          "match-count ranking order is incorrect");
}

// Test the retrieval results lines: ranks before and after, invalid H with NA
void testRetrievalResultsOutput() {
    std::vector<image_search::CatalogImage> catalog(3);
    catalog[0].id = "v_bird/1";
    catalog[1].id = "v_bird/4";
    catalog[2].id = "im7.jpg";
    // catalog indices 1 and 2, initial ranks 2 and 3
    auto valid = verifiedCandidate(1, 6, 1.4);
    valid.match_count = 31;
    auto failed = failedCandidate(2);
    failed.match_count = 3;
    // the second query has no candidates, so no lines
    const std::vector<image_search::QueryVerification> verified = {{{valid, failed}, 0.0},
                                                                   {{}, 0.0}};
    const auto path = std::filesystem::temp_directory_path() / "image_search_results.tsv";
    image_search::write_retrieval_results(path, {0, 0}, verified, catalog);
    std::ifstream file(path);
    const std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    check(text == "v_bird/1\tv_bird/4\t2\t1\t31\t1\t6\t1.4\n"
                  "v_bird/1\tim7.jpg\t3\t2\t3\t0\t0\tNA\n",
          "retrieval results lines are wrong");
    checkThrows([&] { image_search::write_retrieval_results(path, {0}, verified, catalog); },
                "rankings of another query count were written");
    std::filesystem::remove(path);
}

// Test the fixed results and summary lines: fractions, success and every NA case
void testFixedResultsOutput() {
    std::vector<image_search::CatalogImage> catalog(4);
    catalog[0].id = "v_bird/1";
    catalog[1].id = "v_bird/2";
    catalog[2].id = "v_bird/3";
    catalog[3].id = "v_bird/4";
    // 12 of 20 within tau of H_GT, 15 inliers, corners 4 px off
    image_search::FixedPairResult success{0, 1, 20, 12, 15, true, 4.0, 3.4, 1.25};
    // valid, but corners 7 px off
    image_search::FixedPairResult far{0, 2, 10, 2, 5, true, 7.0, 2.0, 0.5};
    // 3 matches: no valid H, RANSAC skipped
    image_search::FixedPairResult invalid{0, 3, 3, 1, 0, false, std::nullopt, 1.5, 0.0};
    // no matches: both fractions NA
    image_search::FixedPairResult empty{0, 3, 0, 0, 0, false, std::nullopt, 1.0, 0.0};
    const auto path = std::filesystem::temp_directory_path() / "image_search_fixed.tsv";
    image_search::write_fixed_results(path, {success, far, invalid, empty}, catalog);
    std::ifstream file(path);
    const std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    check(text == "v_bird/1\tv_bird/2\t20\t12\t0.600000\t15\t0.750000\t1\t4.000000\t1\t"
                  "3.400000\t1.250000\n"
                  "v_bird/1\tv_bird/3\t10\t2\t0.200000\t5\t0.500000\t1\t7.000000\t0\t"
                  "2.000000\t0.500000\n"
                  "v_bird/1\tv_bird/4\t3\t1\t0.333333\t0\tNA\t0\tNA\t0\t1.500000\t0.000000\n"
                  "v_bird/1\tv_bird/4\t0\t0\tNA\t0\tNA\t0\tNA\t0\t1.000000\t0.000000\n",
          "fixed results lines are wrong");

    // means over the defined values, success over all 4 pairs
    // lg: no pair with matches, every mean NA
    image_search::write_fixed_summary(path, "validation", {success, far, invalid, empty},
                                      {empty, empty});
    std::ifstream summary(path);
    const std::string lines((std::istreambuf_iterator<char>(summary)), std::istreambuf_iterator<char>());
    // (0.6 + 0.2 + 1/3) / 3, (0.75 + 0.5) / 2, (4 + 7) / 2, 1 / 4
    check(lines == "validation\tclassic\t0.377778\t0.625000\t5.500000\t0.250000\n"
                   "validation\tlg\tNA\tNA\tNA\t0.000000\n",
          "summary-fixed.tsv lines are wrong");
    std::filesystem::remove(path);
}

// Test the queries.tsv lines: metrics before and after, times, an empty list
void testQueryResultsOutput() {
    std::vector<image_search::CatalogImage> catalog(4);
    catalog[0].id = "v_bird/1";
    catalog[1].id = "v_bird/4";
    catalog[2].id = "im7.jpg";
    catalog[3].id = "i_dome/1";
    // initial order im7.jpg, v_bird/4
    image_search::CandidateVerification distractor;
    distractor.candidate = {2, 0, "im7.jpg"};
    image_search::CandidateVerification relevant;
    relevant.candidate = {1, 1, "v_bird/4"};
    // classic moves v_bird/4 to rank 1, lg keeps the initial order
    const std::vector<image_search::QueryVerification> classic = {
        {{relevant, distractor}, 2.0, 1.25}, {{}, 0.0, 0.0}};
    const std::vector<image_search::QueryVerification> lightglue = {
        {{distractor, relevant}, 10.0, 0.5}, {{}, 0.0, 0.0}};
    const std::vector<image_search::QueryRetrieval> retrievals = {{0.5, 1.0}, {0.25, 0.0}};
    const auto path = std::filesystem::temp_directory_path() / "image_search_queries.tsv";
    image_search::write_query_results(path, {0, 3}, retrievals, classic, lightglue, catalog);
    std::ifstream file(path);
    const std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    // AP@10 before 1/2 / 5, after 1/1 / 5; total = search + match + verify
    check(text ==
              "v_bird/1\tclassic\t2\t0.200000\t1.000000\t0.200000\t0.200000\t0.100000\t"
              "0.200000\t0.200000\t0.200000\t0.500000\t2.000000\t1.250000\t3.750000\n"
              "v_bird/1\tlg\t2\t0.200000\t1.000000\t0.200000\t0.200000\t0.100000\t"
              "0.200000\t0.200000\t0.100000\t0.500000\t10.000000\t0.500000\t11.000000\n"
              "i_dome/1\tclassic\t0\t0.000000\t0.000000\t0.000000\t0.000000\t0.000000\t"
              "0.000000\t0.000000\t0.000000\t0.250000\t0.000000\t0.000000\t0.250000\n"
              "i_dome/1\tlg\t0\t0.000000\t0.000000\t0.000000\t0.000000\t0.000000\t"
              "0.000000\t0.000000\t0.000000\t0.250000\t0.000000\t0.000000\t0.250000\n",
          "queries.tsv lines are wrong");
    checkThrows([&] {
        image_search::write_query_results(path, {0, 3}, retrievals, classic, {}, catalog);
    }, "queries of another ranking count were written");
    std::filesystem::remove(path);
}

// Test the run.tsv lines: one key and value per line, in the given order
void testRunRecordOutput() {
    const image_search::RunRecord record = {{"mode", "retrieval"}, {"D", "25000"},
                                            {"rho", "0.8"}};
    const auto path = std::filesystem::temp_directory_path() / "image_search_run.tsv";
    image_search::write_run_record(path, record);
    std::ifstream file(path);
    const std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    check(text == "mode\tretrieval\nD\t25000\nrho\t0.8\n", "run.tsv lines are wrong");
    checkThrows([&] {
        image_search::write_run_record(std::filesystem::temp_directory_path() /
                                           "image_search_missing" / "run.tsv", record);
    }, "run.tsv was written to a missing directory");
    std::filesystem::remove(path);
}

// Test the HPatches ground-truth homography path and file parsing
void testGroundTruthHomography() {
    check(image_search::ground_truth_homography_path("hp", "v_bird", 2) ==
              std::filesystem::path("hp") / "v_bird" / "H_1_2",
          "ground truth homography path is incorrect");
    checkThrows([] { image_search::ground_truth_homography_path("hp", "v_bird", 1); },
                "ground truth path accepted the query image");

    // several spaces, upper-case exponent, trailing blank line
    const auto valid = writeTemporaryFile("image_search_H_valid",
        "0.5  -1E-5  20 \n0  1  10 \n-9.5E-6  0  1 \n\n");
    const image_search::Matrix3 expected = {0.5, -1e-5, 20.0, 0.0, 1.0, 10.0,
                                            -9.5e-6, 0.0, 1.0};
    check(image_search::load_ground_truth_homography(valid) == expected,
          "ground truth homography was not read row by row");

    const auto short_file = writeTemporaryFile("image_search_H_short", "1 0 0\n0 1 0\n0 0\n");
    const auto text_file = writeTemporaryFile("image_search_H_text", "1 0 0\n0 x 0\n0 0 1\n");
    for(const auto& path : {short_file, text_file})
        checkThrows([&] { image_search::load_ground_truth_homography(path); },
                    "malformed ground truth homography was accepted: " + path.string());

    for(const auto& path : {valid, short_file, text_file})
        std::filesystem::remove(path);
}

// Test the corners a_1, ..., a_4 and the corner error of an estimated homography
void testCornerError() {
    const std::array<image_search::Point2, 4> corners = {
        {{0.0, 0.0}, {159.0, 0.0}, {159.0, 119.0}, {0.0, 119.0}}};
    check(image_search::image_corners(160, 120) == corners,
          "image corners are not the corner pixel centers");

    const image_search::Matrix3 identity = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    const image_search::Matrix3 translation = {1, 0, 20, 0, 1, 10, 0, 0, 1};
    // H = H_GT, and lambda H ~ H gives the same projections
    const image_search::Matrix3 scaled = {2, 0, 40, 0, 2, 20, 0, 0, 2};
    const auto exact = image_search::corner_error(translation, translation, 160, 120);
    const auto rescaled = image_search::corner_error(scaled, translation, 160, 120);
    check(exact.has_value() && near(*exact, 0.0) && rescaled.has_value() && near(*rescaled, 0.0),
          "corner error is not zero for the ground truth homography");

    // every corner off by (20, 10)
    const auto shifted = image_search::corner_error(identity, translation, 160, 120);
    check(shifted.has_value() && near(*shifted, std::sqrt(500.0)),
          "corner error of a missing translation is incorrect");

    // H_GT = 2 I on a 3 x 2 image: corner errors 0, 2, sqrt(5), 1
    const image_search::Matrix3 doubling = {2, 0, 0, 0, 2, 0, 0, 0, 1};
    const auto mean = image_search::corner_error(identity, doubling, 3, 2);
    check(mean.has_value() && near(*mean, (0.0 + 2.0 + std::sqrt(5.0) + 1.0) / 4.0),
          "corner error is not the mean over the four corners");

    // c = x is zero at corner (0, 0): no valid estimate
    const image_search::Matrix3 at_infinity = {1, 0, 0, 0, 1, 0, 1, 0, 0};
    check(!image_search::corner_error(at_infinity, translation, 160, 120).has_value(),
          "corner error accepted a corner projected to infinity");
}

// Test gt_matches: strict error below tau under H_GT, unprojectable points skipped
void testGroundTruthMatchCount() {
    // H_GT: x + 10
    const image_search::Matrix3 translation = {1, 0, 10, 0, 1, 0, 0, 0, 1};
    const auto match = [](double x, double candidate_x) {
        return image_search::DescriptorMatch{{x, 5.0}, {candidate_x, 5.0}, 0.0, 0, 0};
    };
    // errors 0, 2.9, 3 and 20 px
    const std::vector<image_search::DescriptorMatch> matches = {
        match(1.0, 11.0), match(2.0, 14.9), match(3.0, 16.0), match(4.0, 34.0)};
    check(image_search::ground_truth_match_count(translation, matches, 3.0) == 2,
          "ground-truth matches are not the errors below tau");
    // c = x is zero at x = 0
    const image_search::Matrix3 at_infinity = {1, 0, 0, 0, 1, 0, 1, 0, 0};
    check(image_search::ground_truth_match_count(at_infinity, {match(0.0, 0.0)}, 3.0) == 0,
          "a point projected to infinity was counted");
}

// Test the corner error and failure cases of the 5 relevant pairs of a query
void testRelevantPairEvaluation() {
    // <hp>/v_test/H_1_j, only for the pairs with a valid estimate
    const auto hp_dir = std::filesystem::temp_directory_path() / "image_search_hp";
    std::filesystem::create_directories(hp_dir / "v_test");
    for(const std::string name : {"H_1_2", "H_1_3", "H_1_5"})
        writeTemporaryFile("image_search_hp/v_test/" + name, "1 0 20\n0 1 10\n0 0 1\n");

    const image_search::Matrix3 translation = {1, 0, 20, 0, 1, 10, 0, 0, 1};
    const image_search::Matrix3 identity = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    const image_search::Matrix3 at_infinity = {1, 0, 0, 0, 1, 0, 1, 0, 0};
    const auto verified = [](std::size_t rank, const std::string& id, bool valid,
                             const image_search::Matrix3& matrix) {
        image_search::CandidateVerification verification;
        verification.candidate = {rank, rank, id};
        verification.homography.valid = valid;
        verification.homography.matrix = matrix;
        return verification;
    };
    // v_test/6 not in TopC, non-relevant candidates ignored
    std::vector<image_search::CandidateVerification> ranking = {
        verified(0, "im7.jpg", true, identity),
        verified(1, "v_test/5", true, at_infinity),
        verified(2, "v_test/3", true, identity),
        verified(3, "v_other/2", true, identity),
        verified(4, "v_test/4", false, identity),
        verified(5, "v_test/2", true, translation)};
    // v_test/2: original rank 1, now at position 6
    ranking[5].candidate.original_rank = 0;
    ranking[5].match_count = 40;
    ranking[5].homography.inlier_indices = {0, 1, 2, 3, 4, 5, 6};
    // v_test/4: failed RANSAC keeps its matches, S(I) = 0
    ranking[4].match_count = 9;
    ranking[4].homography.inlier_indices = {0, 1, 2, 3};
    const auto pairs = image_search::evaluate_relevant_pairs(
        ranking, hp_dir.string(), "v_test", 160, 120);

    // ranks from original_rank and from the position in the ranking
    check(pairs[0].image_number == 2 && pairs[0].before_rank == 1 && pairs[0].after_rank == 6 &&
              pairs[0].match_count == 40 && pairs[0].inlier_count == 7,
          "relevant pair ranks, matches or inliers are incorrect");
    check(pairs[2].match_count == 9 && pairs[2].inlier_count == 0,
          "failed RANSAC pair did not keep its matches with zero inliers");
    // H = H_GT: zero error; identity: every corner off by (20, 10)
    check(pairs[0].corner_error.has_value() && near(*pairs[0].corner_error, 0.0) &&
              pairs[1].corner_error.has_value() &&
              near(*pairs[1].corner_error, std::sqrt(500.0)),
          "relevant pair corner error is incorrect");
    // RANSAC failure and a corner at infinity: retrieved, no corner error
    check(pairs[2].retrieved && !pairs[2].corner_error.has_value() &&
              pairs[3].retrieved && !pairs[3].corner_error.has_value(),
          "relevant pair without a valid estimate received a corner error");
    check(!pairs[4].retrieved && !pairs[4].corner_error.has_value() &&
              pairs[4].before_rank == 0 && pairs[4].inlier_count == 0,
          "relevant image outside TopC was evaluated");

    // valid estimate without H_1_j^GT: error, not a silent skip
    checkThrows([&] {
        image_search::evaluate_relevant_pairs(
            {verified(0, "v_test/6", true, identity)}, hp_dir.string(), "v_test", 160, 120);
    }, "missing ground truth homography was skipped");
    std::filesystem::remove_all(hp_dir);
}

// Test the before and after rankings, metrics, times and pairs of one query
void testQueryEvaluation() {
    const auto hp_dir = std::filesystem::temp_directory_path() / "image_search_hp_query";
    std::filesystem::create_directories(hp_dir / "v_q");
    for(const std::string name : {"H_1_2", "H_1_3"})
        writeTemporaryFile("image_search_hp_query/v_q/" + name, "1 0 20\n0 1 10\n0 0 1\n");

    const image_search::Matrix3 translation = {1, 0, 20, 0, 1, 10, 0, 0, 1};
    const image_search::Matrix3 identity = {1, 0, 0, 0, 1, 0, 0, 0, 1};

    // TopC, C = 12: v_q/2 at rank 2 with 30 inliers, v_q/3 at rank 11 with 20
    image_search::CandidateSearchResult candidates;
    candidates.query_time_ms = 2.0;
    std::vector<image_search::CandidateVerification> verifications;
    for(std::size_t rank = 0; rank < 12; ++rank) {
        std::string id = "im" + std::to_string(rank) + ".jpg";
        image_search::CandidateVerification verification;
        if(rank == 1 || rank == 10) {
            id = rank == 1 ? "v_q/2" : "v_q/3";
            verification.homography.valid = true;
            verification.homography.matrix = rank == 1 ? translation : identity;
            verification.homography.inlier_indices.resize(rank == 1 ? 30 : 20);
            verification.homography.median_error = 1.0;
        }
        verification.candidate = {rank, rank, id};
        candidates.candidates.push_back(verification.candidate);
        verifications.push_back(verification);
    }
    // by matches: v_q/3, im0.jpg, v_q/2, then the rest in original order
    verifications[10].match_count = 50;
    verifications[0].match_count = 40;
    verifications[1].match_count = 10;
    image_search::VerificationResult verification;
    verification.ranking = image_search::rerank_candidates(verifications);
    verification.verification_time_ms = 3.5;

    const auto query = image_search::evaluate_query(
        candidates, verification, hp_dir.string(), "v_q", 160, 120);
    check(query.candidate_count == 12 && query.before_ids.size() == 10 &&
              query.after.size() == 10 && query.before_ids[1] == "v_q/2" &&
              query.after[0].candidate.id == "v_q/2" && query.after[1].candidate.id == "v_q/3",
          "query evaluation did not keep the first 10 of both rankings");
    // before: relevant at rank 2; after: ranks 1 and 2; matches: ranks 1 and 3
    check(near(query.before_metrics.recall_10, 0.2) && near(query.before_metrics.ap_10, 0.1) &&
              near(query.after_metrics.recall_5, 0.4) && near(query.after_metrics.ap_10, 0.4) &&
              near(query.match_count_metrics.ap_10, (1.0 + 2.0 / 3.0) / 5.0),
          "query evaluation metrics are incorrect");
    check(query.total_time_ms == 5.5, "query total time is not T_candidates + T_verify");
    // v_q/3 at rank 11 of TopC is still evaluated
    check(query.pairs[1].corner_error.has_value() &&
              near(*query.pairs[1].corner_error, std::sqrt(500.0)) && !query.pairs[2].retrieved,
          "query evaluation did not evaluate relevant pairs below rank 10");

    // verification must cover every candidate
    verification.ranking.pop_back();
    checkThrows([&] {
        image_search::evaluate_query(candidates, verification, hp_dir.string(), "v_q", 160, 120);
    }, "query evaluation accepted a verification of fewer candidates");
    std::filesystem::remove_all(hp_dir);
}

// Test the valid and accurate rates and the mean corner error over all relevant pairs
void testHomographyAccuracy() {
    const auto pair = [](bool retrieved, std::optional<double> error) {
        image_search::PairEvaluation evaluation;
        evaluation.retrieved = retrieved;
        evaluation.corner_error = error;
        return evaluation;
    };
    // 2 queries, 10 pairs: 4 valid, 1 RANSAC failure, 5 outside TopC
    std::vector<image_search::PairEvaluation> pairs = {
        pair(true, 0.5), pair(true, 2.0), pair(true, 4.0), pair(true, 5.0),
        pair(true, std::nullopt)};
    for(int i = 0; i < 5; ++i)
        pairs.push_back(pair(false, std::nullopt));

    const auto accuracy = image_search::summarize_homography_accuracy(pairs);
    check(near(accuracy.valid_rate, 0.4),
          "valid homography rate does not divide by all relevant pairs");
    // E_corner = 5 is not below 5 px
    check(near(accuracy.accurate_rates[0], 0.1) && near(accuracy.accurate_rates[1], 0.2) &&
              near(accuracy.accurate_rates[2], 0.3),
          "accurate homography rates at 1, 3, 5 px are incorrect");
    // (0.5 + 2 + 4 + 5) / 4, invalid pairs excluded
    check(accuracy.mean_corner_error.has_value() && near(*accuracy.mean_corner_error, 2.875),
          "mean corner error is not over the valid pairs only");

    // no valid estimate: rates 0, mean NA, not 0
    const auto none = image_search::summarize_homography_accuracy(
        {pair(true, std::nullopt), pair(false, std::nullopt)});
    check(none.valid_rate == 0.0 && !none.mean_corner_error.has_value(),
          "mean corner error was set without a valid estimate");
}

// Test the verify output format, missing ranks, NA values and the summaries
void testVerificationOutput() {
    image_search::CandidateVerification valid;
    valid.candidate = {0, 0, "v_a/2"};
    valid.homography.valid = true;
    valid.homography.inlier_indices = {0, 1, 2, 3, 4};
    valid.homography.median_error = 0.5;
    image_search::CandidateVerification failed;
    failed.candidate = {1, 1, "im1.jpg"};

    // TopC of 2: ranks 3 to 10 missing, one corner error of 2 px
    image_search::QueryEvaluation first;
    first.sequence = "v_a";
    first.candidate_count = 2;
    first.before_ids = {"im1.jpg", "v_a/2"};
    first.after = {valid, failed};
    first.before_metrics = {0.2, 0.2, 0.1};
    first.after_metrics = {0.2, 0.2, 0.2};
    first.match_count_metrics = {0.2, 0.2, 0.05};
    first.candidate_time_ms = 2.0;
    first.verification_time_ms = 3.0;
    first.total_time_ms = 5.0;
    for(int j = 2; j <= 6; ++j)
        first.pairs[static_cast<std::size_t>(j - 2)].image_number = j;
    // v_a/2: rank 2 before, 1 after
    first.pairs[0] = {2, true, 2, 1, 12, 5, 2.0};
    // TopC of 1, no relevant image, no valid estimate
    image_search::QueryEvaluation second;
    second.pairs = first.pairs;
    second.pairs[0] = {2, false, 0, 0, 0, 0, std::nullopt};
    second.sequence = "i_b";
    second.candidate_count = 1;
    second.before_ids = {"im1.jpg"};
    second.after = {failed};
    second.candidate_time_ms = 4.0;
    second.verification_time_ms = 1.0;
    second.total_time_ms = 5.0;

    const auto read_output = [](const std::filesystem::path& path) {
        std::ifstream file(path);
        return std::string(std::istreambuf_iterator<char>(file),
                           std::istreambuf_iterator<char>());
    };
    const auto path = std::filesystem::temp_directory_path() / "image_search_verify_output";
    // C = 2: only i_b returned fewer candidates
    image_search::write_verification_results(path.string(), "Exact", 2, {first, second});
    const std::string text = read_output(path);

    check(text.rfind("Exact\nQuery: v_a\nCandidates: 2\n"
                     "Before-Rank-1: im1.jpg\nBefore-Rank-2: v_a/2\nBefore-Rank-3: -\n", 0) == 0,
          "verify output does not start with the method and first query");
    // inliers 0 and median NA on RANSAC failure, '-' for missing ranks
    check(text.find("After-Rank-1: v_a/2\nAfter-Inliers-1: 5\nAfter-MedianError-1: 0.5000\n"
                    "After-Rank-2: im1.jpg\nAfter-Inliers-2: 0\nAfter-MedianError-2: NA\n"
                    "After-Rank-3: -\nAfter-Inliers-3: -\nAfter-MedianError-3: -\n") !=
              std::string::npos,
          "verify output after-ranking lines are incorrect");
    // metrics, then the extra fields in order
    check(text.find("After-MedianError-10: -\nBefore-Recall@5: 0.2000\nBefore-Recall@10: 0.2000\n"
                    "Before-AP@10: 0.1000\nAfter-Recall@5: 0.2000\nAfter-Recall@10: 0.2000\n"
                    "After-AP@10: 0.2000\nCandidateTimeMs: 2.0000\n"
                    "VerificationTimeMs: 3.0000\nTotalTimeMs: 5.0000\n"
                    "MatchCount-Recall@5: 0.2000\n"
                    "MatchCount-Recall@10: 0.2000\nMatchCount-AP@10: 0.0500\n"
                    "Pair-2-BeforeRank: 2\nPair-2-AfterRank: 1\nPair-2-Matches: 12\n"
                    "Pair-2-Inliers: 5\nPair-2-CornerErrorPx: 2.0000\n"
                    "Pair-3-BeforeRank: -\n") != std::string::npos,
          "verify output query lines are incorrect");
    // 10 pairs, one valid with E_corner = 2 px
    const std::string summary =
        "MeanBeforeRecall@5: 0.1000\nMeanBeforeRecall@10: 0.1000\nMeanBeforeMAP@10: 0.0500\n"
        "MeanAfterRecall@5: 0.1000\nMeanAfterRecall@10: 0.1000\nMeanAfterMAP@10: 0.1000\n"
        "AverageCandidateTimeMs: 3.0000\nAverageVerificationTimeMs: 2.0000\n"
        "AverageTotalTimeMs: 5.0000\nValidHomographyRate: 0.1000\n"
        "AccurateHomographyRate5px: 0.1000\nMeanCornerErrorPx: 2.0000\n"
        "AccurateHomographyRate1px: 0.0000\nAccurateHomographyRate3px: 0.1000\n"
        "MeanMatchCountRecall@5: 0.1000\nMeanMatchCountRecall@10: 0.1000\n"
        "MeanMatchCountMAP@10: 0.0250\nQueriesBelowC: 1\n";
    check(text.find("\n\n" + summary + "Illumination-Queries: 1\n") != std::string::npos,
          "verify output summary is incorrect");
    // i_b alone: no valid estimate; v_a alone: 1 valid pair of 5
    check(text.find("Illumination-MeanCornerErrorPx: NA\n") != std::string::npos &&
              text.find("Viewpoint-ValidHomographyRate: 0.2000\n") != std::string::npos,
          "verify output group summaries are incorrect");

    // no viewpoint query: no viewpoint lines
    image_search::write_verification_results(path.string(), "Exact", 2, {second});
    check(read_output(path).find("Viewpoint-") == std::string::npos,
          "verify output printed a summary for a group without queries");
    checkThrows([&] {
                    image_search::write_verification_results(path.string(), "Exact", 0, {second});
                },
                "verify output accepted C = 0");
    std::filesystem::remove(path);
}

}

int main() {
    try {
        // Each function tests one reusable part of the code. An exception stops the run and is converted into a non-zero test result for CTest.
        testMatrixAndDistance();
        testKmeans();
        testExactSearch();
        testDatasetPaths();
        testCandidateRetrieval();
        testTrainedIVF();
        testRetrievalMetrics();
        testSearchArgs();
        testRunArgs();
        testPreparedCache();
        testLocalFeatureFile();
        testAnnOverlap();
        testPairsOutput();
        testReadMatches();
        testCache();
        testBowRecordIndices();
        testLocalFeatures();
        testLocalFeatureStore();
        testDescriptorMatching();
        testRootSiftMatching();
        testHomographyProjection();
        testHomographyEstimation();
        testDegeneracyChecks();
        testHomographyRansac();
        testCandidateVerification();
        testReranking();
        testRetrievalResultsOutput();
        testQueryResultsOutput();
        testFixedResultsOutput();
        testRunRecordOutput();
        testGroundTruthHomography();
        testCornerError();
        testGroundTruthMatchCount();
        testRelevantPairEvaluation();
        testQueryEvaluation();
        testHomographyAccuracy();
        testVerificationOutput();
    } catch(const std::exception& error) {
        std::cerr << "unit test failure: " << error.what() << '\n';
        return 1;
    }
    std::cout << "all unit tests passed\n";
    return 0;
}

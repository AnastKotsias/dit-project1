#include "data/prepare.hpp"

#include "data/dataset.hpp"
#include "geometry/local_features.hpp"
#include "bovw/vocabulary.hpp"
#include "bovw/image_features.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>

namespace image_search {
namespace {

// RootSIFT normalization of descriptors
DescriptorMatrix root_sift(const DescriptorMatrix& descriptors) {
    if(descriptors.empty())
        return descriptors;
    DescriptorMatrix root(descriptors.rows, descriptors.cols);
    for(std::size_t row = 0; row < descriptors.rows; ++row) {
        double sum = 0.0;
        for(std::size_t column = 0; column < descriptors.cols; ++column)
            sum += descriptors.data[row * descriptors.cols + column];
        if(sum <= 0.0)
            continue;
        for(std::size_t column = 0; column < descriptors.cols; ++column) {
            const double value = descriptors.data[row * descriptors.cols + column] / sum;
            root.data[row * descriptors.cols + column] =
                static_cast<float>(std::sqrt(std::max(value, 0.0)));
        }
    }
    return root;
}

// Create a shell quote for a path, so that it can be passed to a shell command
std::string shell_quote(const std::filesystem::path& path) {
    const std::string value = path.string();
    std::string quoted("\"");
    for(char character : value) {
        if(character == '"')
            quoted += "\\\"";
        else
            quoted.push_back(character);
    }
    quoted.push_back('"');
    return quoted;
}

// Write a float in a file in little-endian format
void write_f32(std::ofstream& file, float value) {
    file.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

struct CacheImage {
    std::string id;
    std::string path;
};

// Get the relative path of an image 
std::string relative_id(const std::filesystem::path& hp_path,
                        const std::filesystem::path& image_path) {
    std::error_code error;
    const auto relative = std::filesystem::relative(image_path, hp_path, error);
    if(!error)
        return relative.generic_string();
    return image_path.generic_string();
}

}  // namespace

// Prepare the cache for verification including RootSIFT vocabulary and DINO features
void prepare_verification_cache(const PrepareArgs& args) {
    namespace fs = std::filesystem;
    fs::create_directories(args.cache_dir);

    const auto splits = load_dataset_splits(args.split_file);
    const std::vector<fs::path> training_paths =
        get_training_image_paths(args.hp_path, splits.at("train"));

    std::mt19937 rng(static_cast<std::mt19937::result_type>(args.seed));
    std::vector<DescriptorMatrix> training_descriptors;
    training_descriptors.reserve(training_paths.size());

    for(const fs::path& path : training_paths) {
        const auto extracted = extract_sift_features(path);
        if(extracted.status != SiftExtractionStatus::Success)
            continue;
        DescriptorMatrix raw(extracted.descriptors.rows, extracted.descriptors.cols);
        std::copy(extracted.descriptors.data.begin(), extracted.descriptors.data.end(),
                  raw.data.begin());
        const std::size_t limit = std::min<std::size_t>(args.max_points, raw.rows);
        DescriptorMatrix sampled(limit, raw.cols);
        std::vector<std::size_t> indices(raw.rows);
        std::iota(indices.begin(), indices.end(), 0);
        std::shuffle(indices.begin(), indices.end(), rng);
        for(std::size_t row = 0; row < limit; ++row)
            std::copy(raw.row(indices[row]), raw.row(indices[row]) + raw.cols,
                      sampled.row(row));
        training_descriptors.push_back(root_sift(sampled));
    }
    if(training_descriptors.empty())
        throw std::runtime_error("no RootSIFT training descriptors found");

    std::cout << "training RootSIFT vocabulary from " << training_descriptors.size() << " images\n";
    // compute the visual vocabulary from the training descriptors
    const DescriptorMatrix vocabulary = compute_visual_vocabulary(training_descriptors, args.vocab_size, args.seed);

    std::ofstream vocab_file(fs::path(args.cache_dir) / "vocab.f32",
                             std::ios::binary | std::ios::trunc);
    if(!vocab_file)
        throw std::runtime_error("could not write vocab.f32");
    for(float value : vocabulary.data)
        write_f32(vocab_file, value);

    std::vector<CacheImage> cache_images;
    for(const fs::path& path : training_paths)
        cache_images.push_back({relative_id(args.hp_path, path), path.string()});

    // Add all validation and test images to the cache
    const EvaluationDataset validation =
        get_evaluation_paths(args.hp_path, args.mir_path, args.split_file, "validation");
    for(const ImageRecord& record : validation.queries)
        cache_images.push_back({record.identifier, record.filepath});
    for(const ImageRecord& record : validation.database)
        cache_images.push_back({record.identifier, record.filepath});
    const EvaluationDataset test =
        get_evaluation_paths(args.hp_path, args.mir_path, args.split_file, "test");
    for(const ImageRecord& record : test.queries)
        cache_images.push_back({record.identifier, record.filepath});
    for(const ImageRecord& record : test.database)
        cache_images.push_back({record.identifier, record.filepath});
    
    // Add all distractor images to the cache
    for(const ImageRecord& record : validation.distractor_pool) {
        const auto features = extract_sift_features(record.filepath);
        if(features.status == SiftExtractionStatus::Success)
            cache_images.push_back({record.identifier, record.filepath});
    }

    std::cout << "caching " << cache_images.size() << " usable images (including training)\n";

    // Open the files for writing: images.tsv, local.f32 and bovw.f32
    std::ofstream images_file(fs::path(args.cache_dir) / "images.tsv",
                              std::ios::trunc);
    std::ofstream local_file(fs::path(args.cache_dir) / "local.f32",
                             std::ios::binary | std::ios::trunc);
    std::ofstream bovw_file(fs::path(args.cache_dir) / "bovw.f32",
                            std::ios::binary | std::ios::trunc);
    if(!images_file || !local_file || !bovw_file)
        throw std::runtime_error("could not create assignment cache files");

    std::uint64_t local_start = 0;
    std::size_t usable = 0;
    for(std::size_t index = 0; index < cache_images.size(); ++index) {
        const auto features = extract_sift_features(cache_images[index].path);
        if(features.status != SiftExtractionStatus::Success)
            continue;

        const std::size_t point_count =
            std::min<std::size_t>(args.max_points, features.points.size());
        const fs::path path(cache_images[index].path);
        int width = 0;
        int height = 0;
        cv::Mat image = cv::imread(path.string(), cv::IMREAD_COLOR);
        if(!image.empty()) {
            width = image.cols;
            height = image.rows;
        }

        DescriptorMatrix raw(point_count, 128);
        for(std::size_t row = 0; row < point_count; ++row)
            std::copy(features.descriptors.row(row),
                      features.descriptors.row(row) + 128, raw.row(row));
        const DescriptorMatrix root = root_sift(raw);

        // Write the image record to images.tsv and the local features to local.f32
        images_file << cache_images[index].id << '\t'
                    << path.string() << '\t'
                    << width << '\t' << height << '\t'
                    << local_start << '\t' << point_count << '\n';

        for(std::size_t row = 0; row < point_count; ++row) {
            write_f32(local_file, static_cast<float>(features.points[row][0]));
            write_f32(local_file, static_cast<float>(features.points[row][1]));
            write_f32(local_file, static_cast<float>(features.scales[row]));
            write_f32(local_file, static_cast<float>(features.orientations[row]));
            for(std::size_t column = 0; column < 128; ++column)
                write_f32(local_file, root.data[row * 128 + column]);
        }
        local_start += point_count;

        // Compute the bow histogram for the current image
        const auto bow = compute_image_bow_histogram(root, vocabulary);
        for(double value : bow)
            write_f32(bovw_file, static_cast<float>(value));
        ++usable;
    }

    if(usable == 0)
        throw std::runtime_error("no cache images with SIFT descriptors");

    std::cout << "wrote images.tsv, local.f32, vocab.f32 and bovw.f32 with "
              << usable << " images\n";

    // Run the DINO feature extraction python script
    const fs::path neural_script = fs::path("neural.py");
    if(!fs::exists(neural_script))
        throw std::runtime_error("missing neural.py; DINO extraction was not started");
    std::string python_executable = "python3";
    if(const char* configured_python = std::getenv("PYTHON"))
        python_executable = configured_python;
    else {
        const fs::path msys_python("C:/msys64/ucrt64/bin/python.exe");
        if(fs::exists(msys_python))
            python_executable = msys_python.string();
    }
    const std::string command =
        shell_quote(python_executable) + " " + shell_quote(neural_script) + " dino --cache " +
        shell_quote(args.cache_dir) + " --device " + args.device +
        " --batch-size " + std::to_string(args.batch_size);
    std::cout << "running " << command << "\n";
    const int result = std::system(command.c_str());
    if(result != 0)
        throw std::runtime_error("DINO neural.py dino failed");
}

}  // namespace image_search
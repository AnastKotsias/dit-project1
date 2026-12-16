#include "data/prepare.hpp"

#include "data/dataset.hpp"
#include "data/pipeline.hpp"
#include "geometry/local_features.hpp"
#include "bovw/vocabulary.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace image_search {
namespace {

// the .f32 files hold the raw native floats
static_assert(std::endian::native == std::endian::little, "the .f32 cache files are little-endian");

// images extracted in parallel at a time, then written in catalog order
constexpr std::size_t kPrepareBatchSize = 64;
constexpr std::size_t kDescriptorSize = 128;
// x, y, scale, angle in rad and the 128 RootSIFT values
constexpr std::size_t kLocalRowSize = 4 + kDescriptorSize;

// one images.tsv line before extraction
struct CatalogEntry {
    std::string id;
    std::filesystem::path path;
    // MIRFlickr images without points are left out
    bool distractor = false;
};

// features of one catalog image, ready to write
struct CachedImage {
    SiftExtractionStatus status = SiftExtractionStatus::ImageUnreadable;
    std::size_t width = 0;
    std::size_t height = 0;
    // m rows of kLocalRowSize values, as in local.f32
    std::vector<float> local;
    // the same m RootSIFT rows, for the vocabulary and the BoVW
    DescriptorMatrix root;
    // l2-normalized BoVW row
    std::vector<float> bovw;
};

// images 1..6 of every sequence, id "<sequence>/<number>", absolute path
void add_sequences(std::vector<CatalogEntry>& catalog, const std::string& hp_path,
                   const std::vector<std::string>& sequences) {
    for(const auto& path : get_training_image_paths(hp_path, sequences))
        catalog.push_back({path.parent_path().filename().string() + "/" + path.stem().string(),
                           std::filesystem::absolute(path), false});
}

// at most max_points strongest SIFT points, zero descriptors dropped with their point
// RootSIFT r_k = sqrt(d_k / sum_l d_l), computed once here
CachedImage extract_cached_image(const std::filesystem::path& path, int max_points) {
    const LocalFeatureSet features = extract_sift_features(path, max_points);
    const LocalDescriptorMatrix& descriptors = features.descriptors;
    CachedImage image;
    image.status = features.status;
    image.width = features.width;
    image.height = features.height;

    // l1 norm of each descriptor, the values are non-negative
    std::vector<std::uint32_t> sums(descriptors.rows, 0);
    for(std::size_t row = 0; row < descriptors.rows; ++row)
        for(std::size_t column = 0; column < kDescriptorSize; ++column)
            sums[row] += descriptors.row(row)[column];
    const auto kept = static_cast<std::size_t>(
        std::count_if(sums.begin(), sums.end(), [](std::uint32_t sum) { return sum > 0; }));

    image.root = DescriptorMatrix(kept, kDescriptorSize);
    image.local.reserve(kept * kLocalRowSize);
    std::size_t next = 0;
    for(std::size_t row = 0; row < descriptors.rows; ++row) {
        if(sums[row] == 0)
            continue;
        float* root = image.root.row(next++);
        for(std::size_t column = 0; column < kDescriptorSize; ++column)
            root[column] = static_cast<float>(std::sqrt(
                static_cast<double>(descriptors.row(row)[column]) / sums[row]));
        image.local.push_back(static_cast<float>(features.points[row][0]));
        image.local.push_back(static_cast<float>(features.points[row][1]));
        image.local.push_back(static_cast<float>(features.scales[row]));
        image.local.push_back(static_cast<float>(features.orientations[row]));
        image.local.insert(image.local.end(), root, root + kDescriptorSize);
    }
    return image;
}

// BoVW counts divided by their l2 norm, a zero row without points
std::vector<float> encode_bovw(const DescriptorMatrix& root, const DescriptorMatrix& vocabulary) {
    std::vector<float> row(vocabulary.rows, 0.0F);
    if(root.empty())
        return row;
    // fractions of the descriptors, same direction as the counts
    const std::vector<double> histogram = compute_image_bow_histogram(root, vocabulary);
    double squared = 0.0;
    for(double value : histogram)
        squared += value * value;
    const double norm = std::sqrt(squared);
    for(std::size_t word = 0; word < row.size(); ++word)
        row[word] = static_cast<float>(histogram[word] / norm);
    return row;
}

// HPatches images are queries or relevant images, a missing one is an error
void require_readable(const CatalogEntry& entry, const CachedImage& image) {
    if(image.status == SiftExtractionStatus::ImageUnreadable)
        throw std::runtime_error("could not read image " + entry.path.string());
}

void write_floats(std::ofstream& file, const std::vector<float>& values) {
    file.write(reinterpret_cast<const char*>(values.data()),
               static_cast<std::streamsize>(values.size() * sizeof(float)));
}

// images.tsv, local.f32 and bovw.f32, one entry per image in catalog order
struct CacheWriter {
    std::ofstream images;
    std::ofstream local;
    std::ofstream bovw;
    // first local.f32 row of the next image
    std::uint64_t start = 0;
};

// images.tsv line "image_id path W H start m" and the m rows of local.f32
void write_image(CacheWriter& writer, const CatalogEntry& entry, const CachedImage& image) {
    const std::size_t count = image.root.rows;
    writer.images << entry.id << '\t' << entry.path.string() << '\t' << image.width << '\t'
                  << image.height << '\t' << writer.start << '\t' << count << '\n';
    write_floats(writer.local, image.local);
    writer.start += count;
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

}  // namespace

// Prepare the cache for verification including RootSIFT vocabulary and DINO features
void prepare_verification_cache(const PrepareArgs& args) {
    namespace fs = std::filesystem;
    fs::create_directories(args.cache_dir);
    const fs::path cache(args.cache_dir);

    // training first, the vocabulary needs only these
    const auto splits = load_dataset_splits(args.split_file);
    std::vector<CatalogEntry> catalog;
    add_sequences(catalog, args.hp_path, splits.at("train"));
    const std::size_t training_count = catalog.size();
    add_sequences(catalog, args.hp_path, splits.at("validation"));
    add_sequences(catalog, args.hp_path, splits.at("test"));
    const std::size_t hpatches_count = catalog.size();
    // every MIRFlickr image in ascending number
    const EvaluationDataset dataset =
        get_evaluation_paths(args.hp_path, args.mir_path, args.split_file, "validation");
    for(const ImageRecord& record : dataset.distractor_pool)
        catalog.push_back({record.identifier, fs::absolute(record.filepath), true});

    CacheWriter writer;
    writer.images.open(cache / "images.tsv", std::ios::trunc);
    writer.local.open(cache / "local.f32", std::ios::binary | std::ios::trunc);
    writer.bovw.open(cache / "bovw.f32", std::ios::binary | std::ios::trunc);
    std::ofstream vocab_file(cache / "vocab.f32", std::ios::binary | std::ios::trunc);
    if(!writer.images || !writer.local || !writer.bovw || !vocab_file)
        throw std::runtime_error("could not create the cache files in " + args.cache_dir);

    // training images: written now, RootSIFT kept for the vocabulary
    std::vector<CachedImage> training(training_count);
    parallel_for_images(0, training_count, [&](std::size_t i) {
        training[i] = extract_cached_image(catalog[i].path, args.max_points);
    });
    std::vector<DescriptorMatrix> training_descriptors(training_count);
    for(std::size_t i = 0; i < training_count; ++i) {
        require_readable(catalog[i], training[i]);
        write_image(writer, catalog[i], training[i]);
        training_descriptors[i] = std::move(training[i].root);
    }
    training.clear();

    std::cout << "training the RootSIFT vocabulary on " << training_count << " images\n";
    const DescriptorMatrix vocabulary =
        compute_visual_vocabulary(training_descriptors, args.vocab_size, args.seed);
    write_floats(vocab_file, vocabulary.data);

    // bovw.f32 starts with the training rows
    std::vector<std::vector<float>> training_bovw(training_count);
    parallel_for_images(0, training_count, [&](std::size_t i) {
        training_bovw[i] = encode_bovw(training_descriptors[i], vocabulary);
    });
    for(const auto& row : training_bovw)
        write_floats(writer.bovw, row);

    // validation, test and distractors in batches, to bound the memory
    std::size_t distractor_count = 0;
    for(std::size_t begin = training_count; begin < catalog.size(); begin += kPrepareBatchSize) {
        const std::size_t end = std::min(begin + kPrepareBatchSize, catalog.size());
        std::vector<CachedImage> batch(end - begin);
        parallel_for_images(begin, end, [&](std::size_t i) {
            CachedImage& image = batch[i - begin];
            image = extract_cached_image(catalog[i].path, args.max_points);
            image.bovw = encode_bovw(image.root, vocabulary);
        });
        for(std::size_t i = begin; i < end; ++i) {
            const CachedImage& image = batch[i - begin];
            // distractors without points are excluded
            if(catalog[i].distractor) {
                if(image.root.empty())
                    continue;
                ++distractor_count;
            } else {
                require_readable(catalog[i], image);
            }
            write_image(writer, catalog[i], image);
            write_floats(writer.bovw, image.bovw);
        }
    }

    // flushed before python reads images.tsv
    writer.images.close();
    writer.local.close();
    writer.bovw.close();
    vocab_file.close();
    if(!writer.images || !writer.local || !writer.bovw || !vocab_file)
        throw std::runtime_error("could not write the cache files in " + args.cache_dir);
    std::cout << "wrote images.tsv, local.f32, vocab.f32 and bovw.f32 for "
              << hpatches_count + distractor_count << " images, " << distractor_count << " of "
              << dataset.distractor_pool.size() << " MIRFlickr images have SIFT points\n";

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

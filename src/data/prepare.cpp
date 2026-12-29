#include "data/prepare.hpp"

#include "app/python_process.hpp"
#include "data/dataset.hpp"
#include "data/pipeline.hpp"
#include "evaluation/run_output.hpp"
#include "geometry/local_features.hpp"
#include "bovw/vocabulary.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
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
    // kept rows stay in SIFT order, strongest first
    std::size_t next = 0;
    for(std::size_t row = 0; row < descriptors.rows; ++row) {
        if(sums[row] == 0)
            continue;
        float* root = image.root.row(next++);
        for(std::size_t column = 0; column < kDescriptorSize; ++column)
            root[column] = static_cast<float>(std::sqrt(
                static_cast<double>(descriptors.row(row)[column]) / sums[row]));
        // local.f32 row: x y scale angle r_1..r_128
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
    // norm > 0, every descriptor falls in some word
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

// raw float32 values, no header or separator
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
    // the next image starts after these m rows
    writer.start += count;
}

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

// wall time of every stage in seconds
struct PrepareTimes {
    // read, SIFT and RootSIFT of every image, in parallel
    double extraction = 0.0;
    // k-means on the training RootSIFT
    double vocabulary = 0.0;
    // BoVW rows of every image, in parallel
    double encoding = 0.0;
    double write = 0.0;
    // python process: model load, image reads, DINO, dino.f32
    double dino = 0.0;
    double total = 0.0;
};

// a new query, one image at a time, the mean ms per image
struct QueryCost {
    // read, SIFT and RootSIFT
    double features_ms = 0.0;
    double bovw_ms = 0.0;
};

// validation and test queries I1 extracted again, serially
QueryCost new_query_cost(const std::vector<CatalogEntry>& queries, int max_points,
                         const DescriptorMatrix& vocabulary) {
    QueryCost cost;
    for(const auto& query : queries) {
        auto start = Clock::now();
        const CachedImage image = extract_cached_image(query.path, max_points);
        cost.features_ms += 1000.0 * seconds_since(start);
        start = Clock::now();
        encode_bovw(image.root, vocabulary);
        cost.bovw_ms += 1000.0 * seconds_since(start);
    }
    // mean per query image
    cost.features_ms /= static_cast<double>(queries.size());
    cost.bovw_ms /= static_cast<double>(queries.size());
    return cost;
}

}  // namespace

void prepare_verification_cache(const PrepareArgs& args) {
    namespace fs = std::filesystem;
    const auto prepare_start = Clock::now();
    PrepareTimes times;
    // checked before the long extraction
    if(!fs::exists(kNeuralScript))
        throw std::runtime_error(std::string(kNeuralScript) + " not found in the current directory");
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
    // distractor id: the MIRFlickr file name
    for(const ImageRecord& record : dataset.distractor_pool)
        catalog.push_back({record.identifier, fs::absolute(record.filepath), true});

    // every file truncated, an old cache is replaced
    CacheWriter writer;
    writer.images.open(cache / "images.tsv", std::ios::trunc);
    writer.local.open(cache / "local.f32", std::ios::binary | std::ios::trunc);
    writer.bovw.open(cache / "bovw.f32", std::ios::binary | std::ios::trunc);
    std::ofstream vocab_file(cache / "vocab.f32", std::ios::binary | std::ios::trunc);
    if(!writer.images || !writer.local || !writer.bovw || !vocab_file)
        throw std::runtime_error("could not create the cache files in " + args.cache_dir);

    // training images: written now, RootSIFT kept for the vocabulary
    std::vector<CachedImage> training(training_count);
    auto stage_start = Clock::now();
    parallel_for_images(0, training_count, [&](std::size_t i) {
        training[i] = extract_cached_image(catalog[i].path, args.max_points);
    });
    times.extraction += seconds_since(stage_start);
    std::vector<DescriptorMatrix> training_descriptors(training_count);
    stage_start = Clock::now();
    for(std::size_t i = 0; i < training_count; ++i) {
        require_readable(catalog[i], training[i]);
        write_image(writer, catalog[i], training[i]);
        training_descriptors[i] = std::move(training[i].root);
    }
    times.write += seconds_since(stage_start);
    training.clear();

    std::cout << "training the RootSIFT vocabulary on " << training_count << " images\n";
    stage_start = Clock::now();
    const DescriptorMatrix vocabulary =
        compute_visual_vocabulary(training_descriptors, args.vocab_size, args.seed);
    times.vocabulary = seconds_since(stage_start);
    // V rows of 128 values
    write_floats(vocab_file, vocabulary.data);

    // bovw.f32 starts with the training rows
    std::vector<std::vector<float>> training_bovw(training_count);
    stage_start = Clock::now();
    parallel_for_images(0, training_count, [&](std::size_t i) {
        training_bovw[i] = encode_bovw(training_descriptors[i], vocabulary);
    });
    times.encoding += seconds_since(stage_start);
    stage_start = Clock::now();
    for(const auto& row : training_bovw)
        write_floats(writer.bovw, row);
    times.write += seconds_since(stage_start);

    // validation, test and distractors in batches, to bound the memory
    std::size_t distractor_count = 0;
    for(std::size_t begin = training_count; begin < catalog.size(); begin += kPrepareBatchSize) {
        const std::size_t end = std::min(begin + kPrepareBatchSize, catalog.size());
        std::vector<CachedImage> batch(end - begin);
        // batch[i - begin] holds catalog image i
        // two loops, so extraction and encoding are timed apart
        stage_start = Clock::now();
        parallel_for_images(begin, end, [&](std::size_t i) {
            batch[i - begin] = extract_cached_image(catalog[i].path, args.max_points);
        });
        times.extraction += seconds_since(stage_start);
        stage_start = Clock::now();
        parallel_for_images(begin, end, [&](std::size_t i) {
            CachedImage& image = batch[i - begin];
            image.bovw = encode_bovw(image.root, vocabulary);
        });
        times.encoding += seconds_since(stage_start);
        stage_start = Clock::now();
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
            // the same order in images.tsv, local.f32 and bovw.f32
            write_image(writer, catalog[i], image);
            write_floats(writer.bovw, image.bovw);
        }
        times.write += seconds_since(stage_start);
    }

    // flushed before python reads images.tsv
    stage_start = Clock::now();
    writer.images.close();
    writer.local.close();
    writer.bovw.close();
    vocab_file.close();
    times.write += seconds_since(stage_start);
    if(!writer.images || !writer.local || !writer.bovw || !vocab_file)
        throw std::runtime_error("could not write the cache files in " + args.cache_dir);
    std::cout << "wrote images.tsv, local.f32, vocab.f32 and bovw.f32 for "
              << hpatches_count + distractor_count << " images, " << distractor_count << " of "
              << dataset.distractor_pool.size() << " MIRFlickr images have SIFT points\n";

    // validation and test queries, timed one at a time
    std::vector<CatalogEntry> queries;
    // the I1 of every validation and test sequence, 23 + 23
    for(std::size_t i = training_count; i < hpatches_count; ++i)
        if(catalog[i].path.stem() == "1")
            queries.push_back(catalog[i]);
    const QueryCost query_cost = new_query_cost(queries, args.max_points, vocabulary);

    // dino.f32, one CLS row per images.tsv line
    stage_start = Clock::now();
    run_python({"python3", kNeuralScript, "dino", "--cache", args.cache_dir,
                "--device", args.device, "--batch-size", std::to_string(args.batch_size)});
    times.dino = seconds_since(stage_start);
    times.total = seconds_since(prepare_start);

    // the settings, the counts, then the stage times
    const std::size_t image_count = hpatches_count + distractor_count;
    RunRecord record;
    add_entry(record, "hp", args.hp_path);
    add_entry(record, "mir", args.mir_path);
    add_entry(record, "split", args.split_file);
    add_entry(record, "S", args.max_points);
    add_entry(record, "vocab", args.vocab_size);
    add_entry(record, "seed", args.seed);
    add_entry(record, "device", args.device);
    add_entry(record, "batch_size", args.batch_size);
#ifdef _OPENMP
    add_entry(record, "threads", preprocessing_threads());
#endif
    add_entry(record, "images", image_count);
    add_entry(record, "distractors", distractor_count);
    add_entry(record, "points", writer.start);
    add_time(record, "extraction_s", times.extraction);
    add_time(record, "vocabulary_s", times.vocabulary);
    add_time(record, "encoding_s", times.encoding);
    add_time(record, "write_s", times.write);
    add_time(record, "dino_s", times.dino);
    add_time(record, "total_s", times.total);
    // per image: serial SIFT, BoVW, DINO from its batched run
    add_entry(record, "query_images", queries.size());
    add_time(record, "query_features_ms", query_cost.features_ms);
    add_time(record, "query_bovw_ms", query_cost.bovw_ms);
    add_time(record, "query_dino_ms", 1000.0 * times.dino / static_cast<double>(image_count));
    // last, so prepare.tsv marks a finished prepare
    write_run_record(cache / "prepare.tsv", record);
}

}  // namespace image_search

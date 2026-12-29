#include "data/prepared_cache.hpp"

#include "data/dataset.hpp"

#include <algorithm>
#include <bit>
#include <charconv>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <unordered_map>

namespace image_search {
namespace {

// the .f32 files hold the raw native floats
static_assert(std::endian::native == std::endian::little, "the .f32 cache files are little-endian");

// x, y, scale, angle and 128 RootSIFT values per local.f32 row
constexpr std::size_t kLocalRowValues = 132;
constexpr std::size_t kRootSiftOffset = 4;

// whole field as an unsigned number, rejects text like "12x"
template<typename Number>
Number parse_field(const std::string& field, const std::string& line) {
    Number value{};
    const auto [end, error] = std::from_chars(field.data(), field.data() + field.size(), value);
    if(error != std::errc() || end != field.data() + field.size())
        throw std::runtime_error("invalid number in images.tsv line: " + line);
    return value;
}

// catalog index of every id
std::unordered_map<std::string, std::size_t> index_ids(const std::vector<CatalogImage>& catalog) {
    std::unordered_map<std::string, std::size_t> indices;
    for(std::size_t i = 0; i < catalog.size(); ++i)
        indices.emplace(catalog[i].id, i);
    return indices;
}

// catalog index of "<sequence>/<number>"
std::size_t find_image(const std::unordered_map<std::string, std::size_t>& indices,
                       const std::string& sequence, int number) {
    const std::string id = sequence + "/" + std::to_string(number);
    const auto found = indices.find(id);
    if(found == indices.end())
        throw std::runtime_error("image " + id + " is not in images.tsv");
    return found->second;
}

}  // namespace

std::vector<CatalogImage> read_catalog(const std::filesystem::path& cache_dir) {
    const auto manifest = cache_dir / "images.tsv";
    std::ifstream file(manifest);
    if(!file)
        throw std::runtime_error("could not open " + manifest.string());

    std::vector<CatalogImage> catalog;
    // ids seen so far, each must be unique
    std::unordered_map<std::string, std::size_t> seen;
    std::string line;
    while(std::getline(file, line)) {
        // exactly 6 TAB-separated fields
        std::vector<std::string> fields;
        std::istringstream stream(line);
        for(std::string field; std::getline(stream, field, '\t');)
            fields.push_back(field);
        if(fields.size() != 6 || fields[0].empty() || fields[1].empty())
            throw std::runtime_error("malformed images.tsv line: " + line);
        if(!seen.emplace(fields[0], catalog.size()).second)
            throw std::runtime_error("repeated image id in images.tsv: " + fields[0]);

        CatalogImage image;
        image.id = fields[0];
        // an absolute path replaces the cache directory
        image.path = cache_dir / fields[1];
        image.width = parse_field<std::size_t>(fields[2], line);
        image.height = parse_field<std::size_t>(fields[3], line);
        // first local.f32 row of the image and its point count m
        image.start = parse_field<std::uint64_t>(fields[4], line);
        image.count = parse_field<std::size_t>(fields[5], line);
        catalog.push_back(std::move(image));
    }
    if(catalog.empty())
        throw std::runtime_error(manifest.string() + " has no images");
    return catalog;
}

Matrix<float> read_vector_rows(const std::filesystem::path& path, std::size_t row_count) {
    std::ifstream file(path, std::ios::binary);
    if(!file)
        throw std::runtime_error("could not open " + path.string());
    // bytes = rows * columns * 4
    const auto bytes = static_cast<std::size_t>(std::filesystem::file_size(path));
    // one value per row and column, so columns = bytes / row_bytes
    const std::size_t row_bytes = row_count * sizeof(float);
    if(row_count == 0 || bytes == 0 || bytes % row_bytes != 0)
        throw std::runtime_error(path.string() + " does not hold " + std::to_string(row_count) +
                                 " rows of float32 values");

    // the whole file in one read, row by row as stored
    Matrix<float> rows(row_count, bytes / row_bytes);
    file.read(reinterpret_cast<char*>(rows.data.data()), static_cast<std::streamsize>(bytes));
    if(!file)
        throw std::runtime_error("could not read " + path.string());
    return rows;
}

LocalFeatureFile::LocalFeatureFile(const std::filesystem::path& local_path)
        : path(local_path), file(local_path, std::ios::binary) {
    if(!file)
        throw std::runtime_error("could not open " + path.string());
    const auto bytes = static_cast<std::uint64_t>(std::filesystem::file_size(path));
    // 132 floats = 528 bytes per point
    const std::uint64_t row_bytes = kLocalRowValues * sizeof(float);
    if(bytes % row_bytes != 0)
        throw std::runtime_error(path.string() + " does not hold whole rows of 132 values");
    row_count = bytes / row_bytes;
}

StoredFeatures LocalFeatureFile::read(const CatalogImage& image) {
    // rows start .. start + m - 1 must exist, written without overflow
    if(image.start > row_count || image.count > row_count - image.start)
        throw std::runtime_error("points of " + image.id + " are past the end of " + path.string());

    // the m rows of the image are contiguous
    std::vector<float> rows(image.count * kLocalRowValues);
    // byte offset = start * 528
    file.seekg(static_cast<std::streamoff>(image.start * kLocalRowValues * sizeof(float)));
    file.read(reinterpret_cast<char*>(rows.data()),
              static_cast<std::streamsize>(rows.size() * sizeof(float)));
    if(!file)
        throw std::runtime_error("could not read the points of " + image.id);

    StoredFeatures features;
    features.points.reserve(image.count);
    features.descriptors = DescriptorMatrix(image.count, kLocalRowValues - kRootSiftOffset);
    for(std::size_t i = 0; i < image.count; ++i) {
        const float* row = rows.data() + i * kLocalRowValues;
        // x, y in pixels of the original image
        features.points.push_back({row[0], row[1]});
        // scale and angle are used only by LightGlue
        std::copy(row + kRootSiftOffset, row + kLocalRowValues, features.descriptors.row(i));
    }
    return features;
}

RunImages select_run_images(const std::vector<CatalogImage>& catalog,
                            const std::string& split_file,
                            const std::string& set_type,
                            std::size_t distractors) {
    const auto splits = load_dataset_splits(split_file);
    const auto indices = index_ids(catalog);
    RunImages images;

    // I1..I6 of every training sequence, 70 * 6 = 420
    for(const auto& sequence : splits.at("train"))
        for(int number = 1; number <= 6; ++number)
            images.training.push_back(find_image(indices, sequence, number));

    // query I1, relevant I2..I6
    for(const auto& sequence : splits.at(set_type)) {
        images.queries.push_back(find_image(indices, sequence, 1));
        for(int number = 2; number <= 6; ++number)
            images.database.push_back(find_image(indices, sequence, number));
    }

    // the same first D for every system, smaller D a prefix of larger D
    for(std::size_t i = 0; i < catalog.size() && images.distractor_count < distractors; ++i) {
        // HPatches ids hold a '/', distractor ids do not
        if(catalog[i].id.find('/') != std::string::npos)
            continue;
        images.database.push_back(i);
        ++images.distractor_count;
    }
    return images;
}

}  // namespace image_search

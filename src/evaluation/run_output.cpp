#include "evaluation/run_output.hpp"

#include <fstream>
#include <iomanip>
#include <locale>
#include <stdexcept>

namespace image_search {

namespace {

std::ofstream open_output(const std::filesystem::path& path) {
    std::ofstream output(path);
    if(!output)
        throw std::runtime_error("could not open output file: " + path.string());
    output.imbue(std::locale::classic());
    return output;
}

void check_write(std::ofstream& output, const std::filesystem::path& path) {
    output.close();
    if(!output)
        throw std::runtime_error("could not write " + path.string());
}

}  // namespace

void write_pairs(const std::filesystem::path& path, const std::vector<ImagePair>& pairs,
                 const std::vector<CatalogImage>& catalog) {
    auto output = open_output(path);
    for(const auto& pair : pairs)
        output << catalog[pair.query].id << '\t' << catalog[pair.target].id << '\t' << pair.rank
               << '\n';
    check_write(output, path);
}

void write_matches(const std::filesystem::path& path, const std::vector<ImagePair>& pairs,
                   const std::vector<PairMatches>& matches,
                   const std::vector<CatalogImage>& catalog) {
    if(pairs.size() != matches.size())
        throw std::invalid_argument("pair and match counts differ");

    auto output = open_output(path);
    output << std::fixed << std::setprecision(6);
    for(std::size_t i = 0; i < pairs.size(); ++i) {
        const auto& pair = pairs[i];
        const auto& pair_matches = matches[i];
        output << catalog[pair.query].id << '\t' << catalog[pair.target].id << '\t'
               << pair_matches.matches.size() << '\t' << pair_matches.match_ms;
        for(const auto& match : pair_matches.matches)
            output << '\t' << match.query << '\t' << match.target;
        output << '\n';
    }
    check_write(output, path);
}

}  // namespace image_search

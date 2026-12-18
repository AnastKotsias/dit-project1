#include "evaluation/run_output.hpp"

#include <fstream>
#include <stdexcept>

namespace image_search {

void write_pairs(const std::filesystem::path& path, const std::vector<ImagePair>& pairs,
                 const std::vector<CatalogImage>& catalog) {
    std::ofstream output(path);
    if(!output)
        throw std::runtime_error("could not open output file: " + path.string());
    for(const auto& pair : pairs)
        output << catalog[pair.query].id << '\t' << catalog[pair.target].id << '\t' << pair.rank
               << '\n';
    // a full disk shows up only on the flush
    output.close();
    if(!output)
        throw std::runtime_error("could not write " + path.string());
}

}  // namespace image_search

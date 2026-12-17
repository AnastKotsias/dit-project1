#ifndef RUN_HPP
#define RUN_HPP

#include "app/command_line.hpp"

namespace image_search {

// verify run: candidates or fixed pairs, both matchers, RANSAC and the result files
// reads only the prepared cache, writes into args.out_dir
void run_verification(const RunArgs& args);

}  // namespace image_search

#endif

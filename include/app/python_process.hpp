#ifndef PYTHON_PROCESS_HPP
#define PYTHON_PROCESS_HPP

#include <string>
#include <vector>

namespace image_search {

// DINO and LightGlue script, run from the repository root
inline constexpr char kNeuralScript[] = "neural.py";

// starts args[0] from the PATH with args as argv and waits for it
// each argument is passed as is, paths with spaces need no quoting
// throws if it cannot start or does not exit with status 0
void run_python(std::vector<std::string> args);

}  // namespace image_search

#endif

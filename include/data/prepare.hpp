#ifndef PREPARE_HPP
#define PREPARE_HPP

#include "app/command_line.hpp"

namespace image_search {

// verify prepare: images.tsv, local.f32, vocab.f32, bovw.f32, then neural.py dino
// writes prepare.tsv last, so it marks a finished cache
void prepare_verification_cache(const PrepareArgs& args);

}  // namespace image_search
#endif

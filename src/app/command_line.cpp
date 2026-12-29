#include "app/command_line.hpp"

#include "search/search.hpp"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <system_error>

namespace image_search {
namespace {

// parses an integer, rejects text like "256abc"
int parse_int(const std::string& arg_name, const std::string& val_str) {
    try {
        size_t pos;
        int val = std::stoi(val_str, &pos);
        if(pos == val_str.length())
            return val;
    } catch(const std::exception&) {
    }
    throw std::invalid_argument("invalid integer value for " + arg_name);
}

// parses a double, rejects text like "0.05x"
double parse_double(const std::string& arg_name, const std::string& val_str) {
    try {
        size_t pos;
        double val = std::stod(val_str, &pos);
        if(pos == val_str.length())
            return val;
    } catch(const std::exception&) {
    }
    throw std::invalid_argument("invalid double value for " + arg_name);
}

}  // namespace

SearchArgs parse_search_args(const std::vector<std::string>& arguments) {
    SearchArgs args;
    // options that take a value and were seen so far
    std::set<std::string> parsed_options;

    for(std::size_t i = 0 ; i < arguments.size() ; ++i) {
        const std::string& arg = arguments[i];

        if(parsed_options.count(arg))
            throw std::invalid_argument("duplicate argument " + arg);

        // -experiment and the method flags are switches without a value
        if(arg == "-experiment") {
            if(args.experiment)
                throw std::invalid_argument("duplicate argument -experiment");
            args.experiment = true;
            continue;
        }
        const bool is_method = (arg == "-exact" || arg == "-lsh" || arg == "-hypercube" || arg == "-ivfflat" || arg == "-ivfpq");
        if(is_method) {
            if(!args.method.empty())
                throw std::invalid_argument("multiple methods flags provided");
            args.method = arg.substr(1);
            continue;
        }
        parsed_options.insert(arg);

        if(i + 1 >= arguments.size())
            throw std::invalid_argument("missing value for argument " + arg);
        const std::string& value = arguments[++i];

        if(arg == "-hp") args.hp_path = value;
        else if(arg == "-mir") args.mir_path = value;
        else if(arg == "-split") args.split_file = value;
        else if(arg == "-vocab") args.vocab = parse_int(arg, value);
        else if(arg == "-S") args.s_max = parse_int(arg, value);
        else if(arg == "-D") args.d_mir = parse_int(arg, value);
        else if(arg == "-set") args.set_type = value;
        else if(arg == "-o") args.out_file = value;
        else if(arg == "-seed") args.seed = parse_int(arg, value);
        else if(arg == "-cache") args.cache_dir = value;

        else if(arg == "-k") args.lsh_k = parse_int(arg, value);
        else if(arg == "-L") args.lsh_l = parse_int(arg, value);
        else if(arg == "-w") args.w = parse_double(arg, value);
        else if(arg == "-kproj") args.hyper_kproj = parse_int(arg, value);
        else if(arg == "-probes") args.hyper_probes = parse_int(arg, value);
        else if(arg == "-kclusters") args.ivf_kclusters = parse_int(arg, value);
        else if(arg == "-nprobe") args.ivf_nprobe = parse_int(arg, value);
        else if(arg == "-M") args.m_param = parse_int(arg, value);
        else if(arg == "-nbits") args.pq_nbits = parse_int(arg, value);

        else
            throw std::invalid_argument("unknown argument " + arg);
    }

    if(args.hp_path.empty() || args.mir_path.empty() || args.split_file.empty() || args.out_file.empty())
        throw std::invalid_argument("missing required arguments (-hp, -mir, -split, -o, -vocab)");
    // experiment mode without -vocab compares several vocabulary sizes, a single run needs one
    if(!args.experiment && !parsed_options.count("-vocab"))
        throw std::invalid_argument("missing required argument -vocab");
    if(args.method.empty() && !args.experiment)
        throw std::invalid_argument("exactly one search method flag is required");

    // experiment mode builds its own vocabularies
    if(args.experiment && parsed_options.count("-cache"))
        throw std::invalid_argument("-cache cannot be used with -experiment");
    if(parsed_options.count("-cache")) {
        if(args.cache_dir.empty())
            throw std::invalid_argument("-cache needs a directory");
        // created on the first save, but a file in its place is an error
        std::error_code cache_error;
        if(std::filesystem::exists(args.cache_dir, cache_error) &&
           !std::filesystem::is_directory(args.cache_dir, cache_error))
            throw std::invalid_argument("-cache is not a directory: " + args.cache_dir);
    }

    if(args.experiment && !args.method.empty())
        throw std::invalid_argument("-experiment cannot be combined with a search method flag");
    // experiment mode chooses these itself, so they would be silently ignored
    if(args.experiment) {
        for(const char* option : {"-D", "-set", "-k", "-L", "-w", "-kproj", "-probes",
                                  "-kclusters", "-nprobe", "-M", "-nbits"}) {
            if(parsed_options.count(option))
                throw std::invalid_argument(std::string(option) +
                                            " cannot be used with -experiment, which sets it itself");
        }
    }

    // checked now, otherwise a wrong path is only noticed after the training images are processed
    std::error_code directory_error;
    if(!std::filesystem::is_directory(args.hp_path, directory_error))
        throw std::invalid_argument("-hp is not a directory: " + args.hp_path);
    if(!std::filesystem::is_directory(args.mir_path, directory_error))
        throw std::invalid_argument("-mir is not a directory: " + args.mir_path);

    // options of another method are rejected
    if(args.method == "exact" && (parsed_options.count("-k") || parsed_options.count("-L") || parsed_options.count("-w") ||
                                parsed_options.count("-kproj") || parsed_options.count("-probes") || parsed_options.count("-kclusters") ||
                                parsed_options.count("-nprobe") || parsed_options.count("-M") || parsed_options.count("-nbits"))) {
        throw std::invalid_argument("exact search does not accept method-specific parameters");
    } else if(args.method == "lsh" && (parsed_options.count("-kproj") || parsed_options.count("-probes") || parsed_options.count("-kclusters") ||
                                parsed_options.count("-nprobe") || parsed_options.count("-M") || parsed_options.count("-nbits"))) {
        throw std::invalid_argument("invalid parameters for lsh search");
    } else if(args.method == "hypercube" && (parsed_options.count("-k") || parsed_options.count("-L") ||
                                parsed_options.count("-kclusters") ||
                                parsed_options.count("-nprobe") || parsed_options.count("-nbits"))) {
        throw std::invalid_argument("invalid parameters for hypercube search");
    } else if(args.method == "ivfflat" && (parsed_options.count("-k") || parsed_options.count("-L") || parsed_options.count("-w") ||
                                parsed_options.count("-kproj") || parsed_options.count("-probes") || parsed_options.count("-M") ||
                                parsed_options.count("-nbits"))) {
        throw std::invalid_argument("invalid parameters for ivfflat search");
    } else if(args.method == "ivfpq" && (parsed_options.count("-k") || parsed_options.count("-L") || parsed_options.count("-w") ||
                                parsed_options.count("-kproj") || parsed_options.count("-probes"))) {
        throw std::invalid_argument("invalid parameters for ivfpq search");
    }

    if((parsed_options.count("-vocab") && args.vocab <= 0) || args.s_max <= 0 || args.d_mir <= 0)
        throw std::invalid_argument("-vocab, -S, and -D must be strictly positive");
    if(args.d_mir != 1000 && args.d_mir != 5000 &&
       args.d_mir != 10000 && args.d_mir != 25000)
        throw std::invalid_argument("-D must be 1000, 5000, 10000, or 25000");
    if(args.set_type != "validation" && args.set_type != "test")
        throw std::invalid_argument("-set must be either validation or test");

    if(args.lsh_k <= 0 || args.lsh_l <= 0 || args.w <= 0.0 || args.hyper_kproj <= 0 ||
        args.hyper_probes <= 0 || args.pq_nbits <= 0)
        throw std::invalid_argument("method parameters (k, L, w, kproj, probes, nbits) must be strictly positive");
    // upper limits of the index constructors, checked here so they fail before any image is processed
    if(args.hyper_kproj > kMaxHypercubeProjections)
        throw std::invalid_argument("-kproj must be at most " +
                                    std::to_string(kMaxHypercubeProjections));
    if(args.pq_nbits > kMaxPQBits)
        throw std::invalid_argument("-nbits must be at most " + std::to_string(kMaxPQBits));
    // nan and inf pass the positivity check above
    if(!std::isfinite(args.w) || args.w <= 0.0)
        throw std::invalid_argument("-w must be finite and strictly positive");

    if(args.ivf_kclusters != -1 && args.ivf_kclusters <= 0)
        throw std::invalid_argument("-kclusters must be strictly positive");
    if(args.ivf_nprobe != -1 && args.ivf_nprobe <= 0)
        throw std::invalid_argument("-nprobe must be strictly positive");
    if(args.m_param != -1 && args.m_param <= 0)
        throw std::invalid_argument("-M must be strictly positive");

    // experiment mode sets its own method parameters
    if(args.experiment)
        return args;

    if(args.m_param == -1) {
        if(args.method == "hypercube") args.m_param = 500;
        else if(args.method == "ivfpq") args.m_param = 16;
    }

    if(args.method == "ivfpq" && args.vocab % args.m_param != 0)
        throw std::invalid_argument("-vocab must be divisible by -M for IVFPQ");

    return args;
}

PrepareArgs parse_prepare_args(const std::vector<std::string>& arguments) {
    PrepareArgs args;
    // options seen so far, each allowed once
    std::set<std::string> parsed;

    // "-option value" pairs, defaults kept for the missing ones
    for(std::size_t i = 0; i < arguments.size(); ++i) {
        const std::string& option = arguments[i];
        if(parsed.count(option))
            throw std::invalid_argument("duplicate argument " + option);
        parsed.insert(option);
        if(i + 1 >= arguments.size())
            throw std::invalid_argument("missing value for argument " + option);
        const std::string& value = arguments[++i];

        if(option == "-hp") args.hp_path = value;
        else if(option == "-mir") args.mir_path = value;
        else if(option == "-split") args.split_file = value;
        else if(option == "-cache") args.cache_dir = value;
        else if(option == "-S") args.max_points = parse_int(option, value);
        else if(option == "-vocab") args.vocab_size = parse_int(option, value);
        else if(option == "-seed") args.seed = parse_int(option, value);
        else if(option == "-device") args.device = value;
        else if(option == "-batch-size") args.batch_size = parse_int(option, value);
        else
            throw std::invalid_argument("unknown argument " + option);
    }

    // the inputs must exist, -cache is created by prepare
    if(args.hp_path.empty() || args.mir_path.empty() ||
       args.split_file.empty() || args.cache_dir.empty())
        throw std::invalid_argument("missing required arguments (-hp, -mir, -split, -cache)");
    if(!std::filesystem::is_directory(args.hp_path))
        throw std::invalid_argument("-hp is not a directory: " + args.hp_path);
    if(!std::filesystem::is_directory(args.mir_path))
        throw std::invalid_argument("-mir is not a directory: " + args.mir_path);
    if(args.max_points <= 0)
        throw std::invalid_argument("-S must be strictly positive");
    if(args.vocab_size <= 0)
        throw std::invalid_argument("-vocab must be strictly positive");
    if(args.batch_size <= 0)
        throw std::invalid_argument("-batch-size must be strictly positive");
    if(args.device != "auto" && args.device != "cpu" && args.device != "cuda")
        throw std::invalid_argument("-device must be auto, cpu, or cuda");
    return args;
}

RunArgs parse_run_args(const std::vector<std::string>& arguments) {
    RunArgs args;
    // every option with its value, the method flags take none
    std::map<std::string, std::string> values;
    for(std::size_t i = 0; i < arguments.size(); ++i) {
        const std::string& option = arguments[i];
        if(option == "-exact" || option == "-lsh" || option == "-hypercube" ||
           option == "-ivfflat" || option == "-ivfpq") {
            if(!args.method.empty())
                throw std::invalid_argument("exactly one search method flag is allowed");
            args.method = option.substr(1);
            continue;
        }
        if(values.count(option))
            throw std::invalid_argument("duplicate argument " + option);
        if(i + 1 >= arguments.size())
            throw std::invalid_argument("missing value for argument " + option);
        values[option] = arguments[++i];
    }

    // each option is removed once read, the ones left do not apply
    const auto take = [&](const std::string& option) -> std::optional<std::string> {
        const auto found = values.find(option);
        if(found == values.end())
            return std::nullopt;
        std::string value = found->second;
        values.erase(found);
        return value;
    };
    const auto required = [&](const std::string& option) {
        const auto value = take(option);
        if(!value)
            throw std::invalid_argument("missing required argument " + option);
        return *value;
    };
    const auto required_int = [&](const std::string& option) {
        return parse_int(option, required(option));
    };

    // required in both modes
    args.cache_dir = required("-cache");
    args.split_file = required("-split");
    args.set_type = required("-set");
    args.out_dir = required("-out");
    // optional, the defaults stay when absent
    if(const auto value = take("-mode"))
        args.mode = *value;
    if(const auto value = take("-rho"))
        args.rho = parse_double("-rho", *value);
    if(const auto value = take("-tau"))
        args.ransac.tau = parse_double("-tau", *value);
    if(const auto value = take("-T")) {
        const int trials = parse_int("-T", *value);
        if(trials <= 0)
            throw std::invalid_argument("-T must be strictly positive");
        args.ransac.maximum_trials = static_cast<std::size_t>(trials);
    }
    if(const auto value = take("-p"))
        args.ransac.confidence = parse_double("-p", *value);
    if(const auto value = take("-adaptive")) {
        const int adaptive = parse_int("-adaptive", *value);
        if(adaptive != 0 && adaptive != 1)
            throw std::invalid_argument("-adaptive must be 0 or 1");
        args.ransac.adaptive = adaptive == 1;
    }
    if(const auto value = take("-seed"))
        args.seed = parse_int("-seed", *value);
    // same seed for the index and RANSAC
    args.ransac.seed = static_cast<std::uint64_t>(args.seed);
    if(const auto value = take("-device"))
        args.device = *value;

    if(args.mode == "retrieval") {
        args.representation = required("-repr");
        args.distractors = required_int("-D");
        if(const auto value = take("-C")) {
            // C >= 10: rankings of 10 images
            const int count = parse_int("-C", *value);
            if(count < 10)
                throw std::invalid_argument("-C must be at least 10");
            args.candidate_count = static_cast<std::size_t>(count);
        }
        if(args.method.empty())
            throw std::invalid_argument("exactly one search method flag is required");

        // every option of the method is given explicitly
        if(args.method == "lsh") {
            args.k = required_int("-k");
            args.tables = required_int("-L");
            args.w = parse_double("-w", required("-w"));
        } else if(args.method == "hypercube") {
            args.k = required_int("-k");
            args.w = parse_double("-w", required("-w"));
            args.probes = required_int("-probes");
            args.max_candidates = required_int("-M");
        } else if(args.method == "ivfflat" || args.method == "ivfpq") {
            args.kclusters = required_int("-kclusters");
            args.nprobe = required_int("-nprobe");
            if(args.method == "ivfpq") {
                args.subvectors = required_int("-m");
                args.nbits = required_int("-nbits");
            }
        }
    } else if(args.mode == "fixed") {
        // the pairs come from the split, no search
        if(!args.method.empty())
            throw std::invalid_argument("-mode fixed takes no search method");
    } else {
        throw std::invalid_argument("-mode must be retrieval or fixed");
    }
    if(!values.empty())
        throw std::invalid_argument("argument " + values.begin()->first +
                                    " does not apply to this mode or method");

    if(!std::filesystem::is_directory(args.cache_dir))
        throw std::invalid_argument("-cache is not a directory: " + args.cache_dir);
    if(args.set_type != "validation" && args.set_type != "test")
        throw std::invalid_argument("-set must be either validation or test");
    if(args.device != "auto" && args.device != "cpu" && args.device != "cuda")
        throw std::invalid_argument("-device must be auto, cpu, or cuda");
    // 0 < rho < 1, nan fails both comparisons
    if(!(args.rho > 0.0 && args.rho < 1.0))
        throw std::invalid_argument("-rho must be strictly between 0 and 1");
    // e_i(H) < tau pixels
    if(!std::isfinite(args.ransac.tau) || args.ransac.tau <= 0.0)
        throw std::invalid_argument("-tau must be finite and strictly positive");
    // log(1 - p) finite and negative
    if(!(args.ransac.confidence > 0.0 && args.ransac.confidence < 1.0))
        throw std::invalid_argument("-p must be strictly between 0 and 1");
    if(args.mode == "fixed")
        return args;

    // retrieval only: the representation, D and the method options
    if(args.representation != "bovw" && args.representation != "dino")
        throw std::invalid_argument("-repr must be bovw or dino");
    // the four database sizes of the study
    if(args.distractors != 1000 && args.distractors != 5000 &&
       args.distractors != 10000 && args.distractors != 25000)
        throw std::invalid_argument("-D must be 1000, 5000, 10000, or 25000");
    if(args.method == "lsh" && (args.k <= 0 || args.tables <= 0))
        throw std::invalid_argument("-k and -L must be strictly positive");
    if(args.method == "hypercube") {
        if(args.k <= 0 || args.k > kMaxHypercubeProjections)
            throw std::invalid_argument("-k must be between 1 and " +
                                        std::to_string(kMaxHypercubeProjections));
        if(args.probes <= 0 || args.max_candidates <= 0)
            throw std::invalid_argument("-probes and -M must be strictly positive");
    }
    // nan and inf fail the comparison
    if((args.method == "lsh" || args.method == "hypercube") &&
       !(std::isfinite(args.w) && args.w > 0.0))
        throw std::invalid_argument("-w must be finite and strictly positive");
    // 1 <= nprobe <= kclusters
    if((args.method == "ivfflat" || args.method == "ivfpq") &&
       (args.kclusters <= 0 || args.nprobe <= 0 || args.nprobe > args.kclusters))
        throw std::invalid_argument("-kclusters and -nprobe must satisfy 1 <= nprobe <= kclusters");
    // -m divides the vector size, checked once it is read from the cache
    if(args.method == "ivfpq") {
        if(args.subvectors <= 0)
            throw std::invalid_argument("-m must be strictly positive");
        if(args.nbits <= 0 || args.nbits > kMaxPQBits)
            throw std::invalid_argument("-nbits must be between 1 and " +
                                        std::to_string(kMaxPQBits));
    }
    return args;
}

}  // namespace image_search

#include "app/python_process.hpp"

#include <cerrno>
#include <iostream>
#include <stdexcept>

#include <spawn.h>
#include <sys/wait.h>

extern char** environ;

namespace image_search {

void run_python(std::vector<std::string> args) {
    // argv of the child, null-terminated
    std::vector<char*> argv;
    for(auto& arg : args)
        argv.push_back(arg.data());
    argv.push_back(nullptr);

    // our buffered output before the child's
    std::cout.flush();
    // the child gets our environment, so an active venv's python3
    pid_t pid;
    if(posix_spawnp(&pid, argv[0], nullptr, nullptr, argv.data(), environ) != 0)
        throw std::runtime_error("cannot launch " + args[0]);

    // waitpid is retried if a signal interrupts it
    int status;
    pid_t done;
    do {
        done = waitpid(pid, &status, 0);
    } while(done == -1 && errno == EINTR);

    if(done == -1 || !WIFEXITED(status) || WEXITSTATUS(status) != 0)
        throw std::runtime_error(args[0] + " " + args[1] + " did not complete successfully");
}

}  // namespace image_search

#include "tests/common/captured_stream_scope.hpp"

#include <cstdio>
#include <stdexcept>
#include <string>
#if defined(__linux__)
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {
constexpr int kInjectedError = 17;
constexpr int kUnexpectedSuccess = 99;

struct Fixture {
    std::string events;
    bool active = false;
    int begin_status = 0, end_status = 0, query_status = 0, execute_status = 0;
    int synchronize_status = 0, destroy_status = 0;
    int descriptor = -1;

    void record(char event) {
        events += event;
#if defined(__linux__)
        if (descriptor >= 0 && ::write(descriptor, &event, 1) != 1) std::_Exit(kUnexpectedSuccess);
#endif
    }

    tq_testing::CapturedStreamRuntime runtime() {
        return {this,
            [](void* context, void*) {
                auto& state = *static_cast<Fixture*>(context);
                state.record('B');
                state.active = state.begin_status == 0;
                return state.begin_status;
            },
            [](void* context, void*, void** model) {
                auto& state = *static_cast<Fixture*>(context);
                state.record('E');
                const auto status = state.end_status == 0 && !state.active ? kInjectedError : state.end_status;
                if (status == 0) {
                    state.active = false;
                    *model = context;
                }
                return status;
            },
            [](void* context, void*, bool* active) {
                auto& state = *static_cast<Fixture*>(context);
                state.record('Q');
                *active = state.active;
                return state.active ? kInjectedError : state.query_status;
            },
            [](void* context, void*, void*) {
                auto& state = *static_cast<Fixture*>(context);
                state.record('X');
                return state.execute_status;
            },
            [](void* context, void*) {
                auto& state = *static_cast<Fixture*>(context);
                state.record('S');
                return state.synchronize_status;
            },
            [](void* context, void*) {
                auto& state = *static_cast<Fixture*>(context);
                state.record('D');
                return state.destroy_status;
            }};
    }
};

struct Allocation {
    Fixture& fixture;
    ~Allocation() { fixture.record('F'); }
};

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void ordinary_paths() {
    Fixture success;
    {
        Allocation allocation{success};
        tq_testing::CapturedStreamScope owner(&success, success.runtime());
        owner.begin_capture();
        owner.finish_capture();
        owner.execute();
        owner.synchronize();
        owner.close();
    }
    require(success.events == "BEQXSSDF", "successful scope cleanup is not drain/destroy/free");
    Fixture eager;
    try {
        Allocation allocation{eager};
        tq_testing::CapturedStreamScope owner(&eager, eager.runtime());
        throw std::runtime_error("submitted eager launch failed");
    } catch (const std::runtime_error&) {}
    require(eager.events == "SF", "eager unwind frees before stream drain");
    Fixture capture;
    try {
        Allocation allocation{capture};
        tq_testing::CapturedStreamScope owner(&capture, capture.runtime());
        owner.begin_capture();
        throw std::runtime_error("captured launch failed");
    } catch (const std::runtime_error&) {}
    require(capture.events == "BEQSDF", "active capture unwind does not release/drain/destroy before free");
    Fixture execute;
    execute.execute_status = kInjectedError;
    try {
        Allocation allocation{execute};
        tq_testing::CapturedStreamScope owner(&execute, execute.runtime());
        owner.begin_capture();
        owner.finish_capture();
        owner.execute();
    } catch (const std::runtime_error&) {}
    require(execute.events == "BEQXSDF", "failed graph execute frees before drain/destroy");
}

#if defined(__linux__)
void failure_paths() {
    for (unsigned failure = 0; failure < 6; ++failure) {
        int descriptors[2];
        require(::pipe(descriptors) == 0, "cannot create cleanup-test pipe");
        const auto child = ::fork();
        require(child >= 0, "cannot fork cleanup-test child");
        if (child == 0) {
            ::close(descriptors[0]);
            Fixture state;
            state.descriptor = descriptors[1];
            try {
                Allocation allocation{state};
                tq_testing::CapturedStreamScope owner(&state, state.runtime());
                if (failure == 0) state.synchronize_status = kInjectedError;
                else if (failure == 5) {
                    state.begin_status = kInjectedError;
                    owner.begin_capture();
                }
                else {
                    owner.begin_capture();
                    if (failure == 1) state.query_status = kInjectedError;
                    else if (failure == 2) state.end_status = kInjectedError;
                    else if (failure == 3) {
                        state.end_status = kInjectedError;
                        owner.finish_capture();
                    } else {
                        owner.finish_capture();
                        owner.execute();
                        state.destroy_status = kInjectedError;
                    }
                }
                throw std::runtime_error("force cleanup");
            } catch (const std::runtime_error&) {}
            std::_Exit(kUnexpectedSuccess);
        }
        ::close(descriptors[1]);
        std::string events;
        char event = 0;
        while (::read(descriptors[0], &event, 1) == 1) events += event;
        ::close(descriptors[0]);
        int status = 0;
        require(::waitpid(child, &status, 0) == child, "cannot reap cleanup-test child");
        require(WIFEXITED(status) && WEXITSTATUS(status) == EXIT_FAILURE,
            "ambiguous cleanup did not fail closed");
        require(events.find('F') == std::string::npos, "ambiguous cleanup released an allocation");
        if (failure == 0) require(events == "S", "failed drain cleanup order differs");
        if (failure == 1) require(events == "BEQ", "failed capture query cleanup order differs");
        if (failure == 2) require(events == "BE", "failed recovery capture end cleanup order differs");
        if (failure == 3) require(events == "BE", "ambiguous capture end was retried");
        if (failure == 4) require(events == "BEQXSD", "failed destroy cleanup order differs");
        if (failure == 5) require(events == "BE", "failed capture begin did not retain allocations");
    }
}
#endif
}

int main() try {
    ordinary_paths();
#if defined(__linux__)
    failure_paths();
#endif
    std::puts("PASS captured stream scope success/error ordering, model release and fail-closed allocation lifetime; CPU only");
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}

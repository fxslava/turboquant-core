#pragma once

#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace tq_testing {

struct CapturedStreamRuntime {
    void* context;
    int (*begin)(void*, void*);
    int (*end)(void*, void*, void**);
    int (*capture_active)(void*, void*, bool*);
    int (*execute)(void*, void*, void*);
    int (*synchronize)(void*, void*);
    int (*destroy)(void*, void*);
};

class CapturedStreamScope {
public:
    CapturedStreamScope(void* stream, CapturedStreamRuntime runtime) : stream_(stream), runtime_(runtime) {}
    CapturedStreamScope(const CapturedStreamScope&) = delete;
    CapturedStreamScope& operator=(const CapturedStreamScope&) = delete;
    ~CapturedStreamScope() noexcept { close(); }

    void begin_capture() {
        if (closed_ || capture_possible_ || model_) throw std::logic_error("capture scope already used");
        capture_possible_ = true;
        check(runtime_.begin(runtime_.context, stream_), "capture begin failed");
    }

    void finish_capture() {
        if (!capture_possible_) throw std::logic_error("capture scope is not active");
        void* captured = nullptr;
        const auto status = runtime_.end(runtime_.context, stream_, &captured);
        if (status != 0 || !captured) {
            ambiguous_end_ = true;
            throw std::runtime_error("capture end did not establish model ownership");
        }
        capture_possible_ = false;
        model_ = captured;
        bool active = true;
        const auto query_status = runtime_.capture_active(runtime_.context, stream_, &active);
        if (query_status != 0 || active) {
            ambiguous_end_ = true;
            throw std::runtime_error("capture end did not establish released stream ownership");
        }
    }

    void execute() {
        if (!model_ || closed_) throw std::logic_error("capture model is not owned");
        check(runtime_.execute(runtime_.context, model_, stream_), "capture execute failed");
    }

    void synchronize() { check(runtime_.synchronize(runtime_.context, stream_), "capture stream drain failed"); }

    void close() noexcept {
        if (closed_) return;
        try {
            if (ambiguous_end_) fail_closed("ambiguous capture-end ownership", -1);
            if (capture_possible_) {
                void* captured = nullptr;
                cleanup(runtime_.end(runtime_.context, stream_, &captured), "capture end during cleanup");
                if (!captured) fail_closed("capture cleanup returned no owned model", -1);
                model_ = captured;
                capture_possible_ = false;
                bool active = true;
                cleanup(runtime_.capture_active(runtime_.context, stream_, &active), "capture state query");
                if (active) fail_closed("capture remains active after cleanup end", -1);
            }
            cleanup(runtime_.synchronize(runtime_.context, stream_), "stream drain during cleanup");
            if (model_) {
                cleanup(runtime_.destroy(runtime_.context, model_), "model destroy during cleanup");
                model_ = nullptr;
            }
            closed_ = true;
        } catch (...) {
            fail_closed("unexpected cleanup exception", -1);
        }
    }

private:
    static void check(int status, const char* operation) {
        if (status != 0) {
            std::fprintf(stderr, "%s: %d\n", operation, status);
            throw std::runtime_error(operation);
        }
    }

    [[noreturn]] static void fail_closed(const char* operation, int status) noexcept {
        std::fprintf(stderr, "E8 runner cleanup failed: %s (%d); exiting before device-buffer release\n", operation, status);
        std::fflush(stderr);
        std::_Exit(EXIT_FAILURE);
    }

    static void cleanup(int status, const char* operation) noexcept {
        if (status != 0) fail_closed(operation, status);
    }

    void* stream_;
    CapturedStreamRuntime runtime_;
    void* model_ = nullptr;
    bool capture_possible_ = false;
    bool ambiguous_end_ = false;
    bool closed_ = false;
};

}

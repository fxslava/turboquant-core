#include <dlfcn.h>
#include "e8_fullorbit_abi.h"
#include <acl/acl.h>
#include <fcntl.h>
#include <unistd.h>
#include <spawn.h>
#include <sys/wait.h>
extern char** environ;
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
namespace {
using Clock = std::chrono::steady_clock;
void require(bool condition,const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}
bool gridStripsEnabled() {
    const char* setting = std::getenv("E8_GRID_STRIPS");
    require(!setting || std::strcmp(setting,"0") == 0 || std::strcmp(setting,"1") == 0,
            "E8_GRID_STRIPS must be0or1");
    return setting && std::strcmp(setting,"1") == 0;
}
void check(aclError result,const char* call) {
    if (result != ACL_SUCCESS) throw std::runtime_error(std::string(call) + ": " + std::to_string(result));
}
aclError launchProducerChecked(aclrtStream stream,void* raw,void* matrix,void* metadata,void* reserved,void* sigma,void* products,void* diagnostics,unsigned tiles,unsigned validRows,unsigned paddedRows,unsigned panels) {
    aclrtFuncHandle function = nullptr;
    const char* libraryPath = std::getenv("E8_KERNEL_LIBRARY");
    require(libraryPath,"candidate DLL path");
    static void* library = dlopen(libraryPath,RTLD_NOW | RTLD_LOCAL);
    require(library,"candidate DLL load");
    void* symbol = dlsym(library,"e8_wave5_full");
    require(symbol,"common device symbol");
    check(aclrtGetFuncBySymbol(symbol,&function),"registered kernel resolution");
    aclrtLaunchKernelAttr attribute{};
    attribute.id = ACL_RT_LAUNCH_KERNEL_ATTR_DYN_UBUF_SIZE;
    const char* dynamic = std::getenv("E8_DYNAMIC_UB_BYTES");
    require(dynamic != nullptr,"dynamic UB launch bytes");
    size_t parsed = 0;
    unsigned long bytes = std::stoul(dynamic,&parsed);
    require(parsed == std::strlen(dynamic) && bytes > 0 && bytes <= 221184 && bytes % 32 == 0,"dynamic UB bounds");
    attribute.value.dynUBufSize = static_cast<unsigned>(bytes);
    aclrtLaunchKernelCfg configuration{&attribute,1};
    void* arguments[] = {&raw,&matrix,&metadata,&reserved,&sigma,&products,&diagnostics,&tiles,&validRows,&paddedRows,&panels};
    static_assert(sizeof(arguments) / sizeof(arguments[0]) == 11,"producer argument ABI");
    return aclrtLaunchKernelWithArgsArray(function,1,stream,&configuration,arguments);
}
void phase(const char* label) {
    std::printf("PHASE %s steady_seconds=%.9f\n",label,std::chrono::duration<double>(Clock::now().time_since_epoch()).count());
    std::fflush(stdout);
}
std::vector<uint8_t> readFile(const std::filesystem::path& path,std::size_t length) {
    require(std::filesystem::file_size(path) == length,"sealed oracle file length: " + path.string());
    std::ifstream input(path,std::ios::binary);
    std::vector<uint8_t> bytes(length);
    input.read(reinterpret_cast<char*>(bytes.data()),static_cast<std::streamsize>(length));
    require(input.good(),"sealed oracle read: " + path.string());
    return bytes;
}
unsigned dumpCensus() {
    unsigned count = 0;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(".")) {
        std::string name = entry.path().filename().string();
        if (entry.is_regular_file() && entry.file_size() != 0 && (name.find("exception") != std::string::npos || name.find("core_dump") != std::string::npos || name.find("excp") != std::string::npos)) {
            std::fprintf(stderr,"EXCEPTION_DUMP %s\n",entry.path().c_str());
            ++count;
        }
    }
    return count;
}
class LaunchWatchdog {
    std::mutex mutex;
    std::condition_variable signal;
    bool done = false;
    unsigned timeoutSeconds;
    std::thread worker;
    static unsigned timeoutConfiguration() {
        const char* token = std::getenv("E8_DEVICE_WATCHDOG_SECONDS");
        if (!token) return 140;
        unsigned seconds = 0;
        unsigned digits = 0;
        for (const char* cursor = token; *cursor; ++cursor) {
            require(*cursor >= 48 && *cursor <= 57 && digits < 3,"bounded watchdog decimal token");
            seconds = seconds * 10 + static_cast<unsigned>(*cursor - 48);
            ++digits;
        }
        require(digits > 0,"nonempty watchdog token");
        require(seconds > 0 && seconds <= 145,"watchdog must stay within145s shared outer bound");
        return seconds;
    }
public:
    LaunchWatchdog() : timeoutSeconds(timeoutConfiguration()), worker([this] {
        std::unique_lock<std::mutex> lock(mutex);
        if (!signal.wait_for(lock,std::chrono::seconds(timeoutSeconds),[this] { return done; })) {
            std::fprintf(stderr,"DEVICE_WATCHDOG_TIMEOUT seconds=%u\n",timeoutSeconds);
            std::fflush(nullptr);
            std::_Exit(124);
        }
    }) {}
    ~LaunchWatchdog() {
        { std::lock_guard<std::mutex> lock(mutex); done = true; }
        signal.notify_one();
        worker.join();
    }
};
struct Session {
    aclrtStream stream = nullptr;
    bool initialized = false;
    bool selected = false;
    void cleanupNoThrow() noexcept {
        if (stream) {
            aclError status = aclrtDestroyStream(stream);
            if (status != ACL_SUCCESS) std::fprintf(stderr,"FAIL cleanup destroyStream=%d\n",status);
            stream = nullptr;
        }
        if (selected) {
            aclError status = aclrtResetDevice(0);
            if (status != ACL_SUCCESS) std::fprintf(stderr,"FAIL cleanup resetDevice=%d\n",status);
            selected = false;
        }
        if (initialized) {
            aclError status = aclFinalize();
            if (status != ACL_SUCCESS) std::fprintf(stderr,"FAIL cleanup finalize=%d\n",status);
            initialized = false;
        }
    }
    Session() {
        check(aclInit(nullptr),"aclInit");
        initialized = true;
        try {
            check(aclrtSetDevice(0),"aclrtSetDevice");
            selected = true;
            check(aclrtCreateStream(&stream),"aclrtCreateStream");
        } catch (...) {
            cleanupNoThrow();
            throw;
        }
    }
    void close() {
        aclError destroyed = stream ? aclrtDestroyStream(stream) : ACL_SUCCESS;
        stream = nullptr;
        aclError reset = selected ? aclrtResetDevice(0) : ACL_SUCCESS;
        selected = false;
        aclError finalized = initialized ? aclFinalize() : ACL_SUCCESS;
        initialized = false;
        std::printf("FINALIZED {\"destroyStream\":%d,\"resetDevice\":%d,\"finalize\":%d}\n",destroyed,reset,finalized);
        std::fflush(stdout);
        check(destroyed,"checked destroyStream");
        check(reset,"checked resetDevice");
        check(finalized,"checked finalize");
    }
    ~Session() { cleanupNoThrow(); }
};
class GuardedBuffer {
    static constexpr unsigned guard = 512;
    std::vector<uint8_t> expected;
    void* device = nullptr;
    std::string name;
public:
    std::vector<uint8_t> bytes;
    std::size_t active;
    GuardedBuffer(std::string label,std::size_t length) : expected(length + 2 * guard + 512,0x5A), name(std::move(label)), bytes(expected), active(length) {
        require(length % 32 == 0,"GM length alignment");
        uint32_t sentinel = 0x7FC0BEEF;
        std::memcpy(bytes.data() + guard - 4,&sentinel,4);
        std::memcpy(bytes.data() + guard + length,&sentinel,4);
        expected = bytes;
        check(aclrtMalloc(&device,bytes.size(),ACL_MEM_MALLOC_NORMAL_ONLY),"aclrtMalloc");
        if (reinterpret_cast<uintptr_t>(device) % 128 != 0) {
            aclError freed = aclrtFree(device);
            device = nullptr;
            check(freed,"misaligned allocation cleanup");
            throw std::runtime_error("ACL allocation must preserve128-byte status and32-byte DMA alignment");
        }
    }
    ~GuardedBuffer() {
        if (device) {
            aclError status = aclrtFree(device);
            if (status != ACL_SUCCESS) std::fprintf(stderr,"FAIL cleanup free=%d\n",status);
        }
    }
    void release() {
        if (device) {
            check(aclrtFree(device),"checked buffer free");
            device = nullptr;
        }
    }
    GuardedBuffer(const GuardedBuffer&) = delete;
    void* payload() { return static_cast<uint8_t*>(device) + guard; }
    uint8_t* host() { return bytes.data() + guard; }
    void assign(const std::vector<uint8_t>& values) {
        require(values.size() == active,"host assignment size");
        std::memcpy(host(),values.data(),active);
        expected = bytes;
    }
    void upload() { check(aclrtMemcpy(device,bytes.size(),bytes.data(),bytes.size(),ACL_MEMCPY_HOST_TO_DEVICE),"H2D"); }
    void download() { check(aclrtMemcpy(bytes.data(),bytes.size(),device,bytes.size(),ACL_MEMCPY_DEVICE_TO_HOST),"D2H"); }
    void assertInactive(const std::vector<uint8_t>& written) {
        require(written.size() == active,"cache mask extent");
        for (std::size_t index = 0; index < active; ++index) {
            if (!written[index] && bytes[guard + index] != expected[guard + index])
                throw std::runtime_error(name + " inactive mismatch at byte " + std::to_string(index));
        }
    }
    void assertUntouched(bool input) {
        for (std::size_t index = 0; index < bytes.size(); ++index) {
            if ((input || index < guard || index >= guard + active) && bytes[index] != expected[index]) throw std::runtime_error(name + " guard/untouched mismatch at byte " + std::to_string(index));
        }
    }
};
uint32_t word(const uint8_t* bytes) {
    uint32_t value;
    std::memcpy(&value,bytes,4);
    return value;
}
constexpr unsigned packetBytes = 4352;
constexpr unsigned regionBytes = 4 * packetBytes;
constexpr unsigned cacheBytes = 8 * regionBytes;
struct Placement {
    unsigned region, mode;
    std::array<unsigned,16> labelOffset{}, sigmaOffset{};

    Placement(const uint8_t* metadata,unsigned strips)
        : region(word(metadata + 16 * 4)), mode(word(metadata + 17 * 4)) {
        require(region < 8 && mode <= 1 && word(metadata + 18 * 4) == strips,"packet header");
        std::array<bool,32> used{};
        unsigned first = word(metadata);
        for (unsigned run = 0; run < strips * 2; ++run) {
            unsigned slot = word(metadata + run * 4);
            require(slot < 256 && slot % 8 == 0 && !used[slot / 8],"unique aligned packet run");
            used[slot / 8] = true;
            if (mode == 0)
                require(slot == first + run * 8 && slot / 64 == first / 64,"Sorted needs one contiguous packet span");
            unsigned packet = region * regionBytes + slot / 64 * packetBytes;
            labelOffset[run] = packet + slot % 64 * 64;
            sigmaOffset[run] = packet + 4096 + slot % 64 * 4;
        }
    }
    void* address(GuardedBuffer& cache,unsigned offset) const {
        return static_cast<uint8_t*>(cache.payload()) + (mode == 0 ? offset : region * regionBytes);
    }
    void gather(GuardedBuffer& cache,unsigned strips,std::vector<uint8_t>& labels,std::vector<uint8_t>& sigma) const {
        std::vector<uint8_t> written(cacheBytes);
        for (unsigned run = 0; run < strips * 2; ++run) {
            std::memcpy(labels.data() + run * 512,cache.host() + labelOffset[run],512);
            std::memcpy(sigma.data() + run * 32,cache.host() + sigmaOffset[run],32);
            std::fill_n(written.begin() + labelOffset[run],512,1);
            std::fill_n(written.begin() + sigmaOffset[run],32,1);
        }
        cache.assertInactive(written);
    }
};
float value(const uint8_t* bytes) {
    float result;
    std::memcpy(&result,bytes,4);
    return result;
}

}
int main(int argc,char** argv) {
    try {
        require(argc == 2,"usage: e8_wave5_runner strips");
        std::string token(argv[1]);
        require(token.size() == 1 && token[0] >= '1' && token[0] <= '8',"bounded strip count 1 to 8");
        unsigned strips = static_cast<unsigned>(token[0] - '0');
        unsigned rows = strips * 16;
        const bool grid = false;
        require(!gridStripsEnabled(),"Full-strip primary streams through one MIX triplet");
        const unsigned groups = grid ? strips : 1;
        const unsigned groupRows = grid ? 16 : rows;
        const char* fixtureEnv = std::getenv("E8_ORACLE_DIR");
        require(fixtureEnv,"common fixture location");
        std::filesystem::path fixtures(fixtureEnv);
        phase("oracle_prepare_begin");
        auto prefix = [&](const char* name,std::size_t active) {
            auto path = fixtures / name;
            auto bytes = readFile(path,std::filesystem::file_size(path));
            require(active <= bytes.size(),"common fixture active prefix");
            bytes.resize(active);
            return bytes;
        };
        auto raw = prefix("raw_bf16.bin",rows * 512);
        auto tablePath = fixtures / "tables.bin";
        auto tables = readFile(tablePath,std::filesystem::file_size(tablePath));
        require(tables.size() == e8_fullorbit_abi::kTableBytes,"common table blob extent");
        auto metadata = readFile(fixtures / "metadata.bin",12288);
        const Placement placement(metadata.data(),strips);
        auto aux = readFile(fixtures / "aux.bin",13824);
        auto expectedSigma = prefix("sigma_f32.bin",rows * 4);
        auto expectedLabels = prefix("labels_u16.bin",rows * 64);
        auto expectedReconstruction = prefix("reconstruction_f32.bin",rows * 1024);
        auto pointBook = readFile(fixtures / "codebook_scaled_f32.bin",e8_fullorbit_abi::kLabelCount * 8 * 4);
        phase("oracle_prepare_end");
        double cosine = 1.0;
        double maxRelativeL2 = 0;
        unsigned labelMismatches = 0;
        unsigned sigmaMismatches = 0;
        uint64_t activeTicks = 0;
        uint64_t earliestStart = UINT64_MAX;
        uint64_t latestDone = 0;
        {
            phase("runtime_setup_begin");
            Session session;
            GuardedBuffer input("raw",raw.size()),table("tables",tables.size()),geometry("metadata",12288),reserved("aux",aux.size()),cache("cache",cacheBytes),diagnostics("diagnostics",384 * groups);
            input.assign(raw);
            table.assign(tables);
            geometry.assign(metadata);
            reserved.assign(aux);
            std::array<GuardedBuffer*,6> buffers{{&input,&table,&geometry,&reserved,&cache,&diagnostics}};
            for (auto buffer : buffers) buffer->upload();
            check(aclrtSynchronizeStream(session.stream),"PRELAUNCH synchronization");
            phase("runtime_setup_end");
            {
                LaunchWatchdog watchdog;
                phase("launch");
                check(launchProducerChecked(session.stream,input.payload(),table.payload(),geometry.payload(),reserved.payload(),placement.address(cache,placement.sigmaOffset[0]),placement.address(cache,placement.labelOffset[0]),diagnostics.payload(),strips,rows,rows,64),"immediate full-search launch return");
                phase("device_measurement_begin");
                check(aclrtSynchronizeStream(session.stream),"postlaunch synchronization");
                phase("device_measurement_end");
            }
            phase("copyout_teardown_begin");
            for (auto buffer : buffers) buffer->download();
            for (auto buffer : buffers) buffer->release();
            session.close();
            phase("postclose_output_verification_begin");
            for (auto buffer : buffers) buffer->assertUntouched(buffer == &input || buffer == &table || buffer == &geometry || buffer == &reserved);
            auto dump = [](const char* name,const uint8_t* bytes,std::size_t length) {
                std::ofstream output(name,std::ios::binary);
                output.write(reinterpret_cast<const char*>(bytes),static_cast<std::streamsize>(length));
                output.close();
                require(output.good(),"actual output capture");
            };
            dump("actual_cache_u8.bin",cache.host(),cache.active);
            std::vector<uint8_t> sigma(rows * 4), labels(rows * 64);
            placement.gather(cache,strips,labels,sigma);
            dump("actual_labels_u16.bin",labels.data(),labels.size());
            dump("actual_sigma_f32.bin",sigma.data(),sigma.size());
            dump("actual_diagnostics_u32.bin",diagnostics.host(),diagnostics.active);
            dump("actual_aux_u8.bin",reserved.host(),reserved.active);
            for (unsigned row = 0; row < rows; ++row) {
                float actualScale = value(sigma.data() + row * 4);
                require(std::isfinite(actualScale) && actualScale > 0,"finite positive sigma");
                sigmaMismatches += word(sigma.data() + row * 4) != word(expectedSigma.data() + row * 4);
                double squaredError = 0.0, dot = 0.0,actualNorm = 0.0,referenceNorm = 0.0;
                for (unsigned block = 0; block < 32; ++block) {
                    uint16_t actualLabel,referenceLabel;
                    std::memcpy(&actualLabel,labels.data() + (row * 32 + block) * 2,2);
                    std::memcpy(&referenceLabel,expectedLabels.data() + (row * 32 + block) * 2,2);
                    require(actualLabel < e8_fullorbit_abi::kLabelCount,"full-orbit label range");
                    labelMismatches += actualLabel != referenceLabel;
                    for (unsigned axis = 0; axis < 8; ++axis) {
                        float coordinate = value(pointBook.data() + (actualLabel * 8 + axis) * 4);
                        float reconstructed = coordinate * actualScale;
                        uint32_t bits;
                        std::memcpy(&bits,&reconstructed,4);
                        bits = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
                        std::memcpy(&reconstructed,&bits,4);
                        double reference = value(expectedReconstruction.data() + (row * 256 + block * 8 + axis) * 4);
                        double error = reconstructed - reference;
                        squaredError += error * error;
                        dot += reconstructed * reference;
                        actualNorm += static_cast<double>(reconstructed) * reconstructed;
                        referenceNorm += reference * reference;
                    }
                }
                double rowCosine = actualNorm == 0 && referenceNorm == 0 ? 1 : (actualNorm == 0 || referenceNorm == 0 ? 0 : dot / std::sqrt(actualNorm * referenceNorm));
                require(std::isfinite(rowCosine),"finite row cosine");
                cosine = std::min(cosine,rowCosine);
                double relativeL2 = referenceNorm > 0 ? std::sqrt(squaredError / referenceNorm) : (actualNorm == 0 ? 0 : 1);
                require(std::isfinite(relativeL2),"finite row relative L2");
                maxRelativeL2 = std::max(maxRelativeL2,relativeL2);
            }
            require(dumpCensus() == 0,"exception census before finalization");
            for (unsigned group = 0; group < groups; ++group) {
                uint64_t groupStart = UINT64_MAX;
                uint64_t groupDone = 0;
                for (unsigned role = 0; role < 3; ++role) {
                    auto line = diagnostics.host() + group * 384 + role * 128;
                    require(word(line) == 1,"finalized group role entry marker");
                    require(word(line + 12) == 1,"finalized group role done marker");
                    require(word(line + 4) == (role ? groupRows / 2 : 0),"finalized group role row progression");
                    require(word(line + 8) == (role ? groupRows * 16 : 0),"finalized group E8 block progression");
                    uint64_t start,done;
                    std::memcpy(&start,line + 16,8);
                    std::memcpy(&done,line + 24,8);
                    require(done >= start,"finalized role cycle order");
                    earliestStart = std::min(earliestStart,start);
                    latestDone = std::max(latestDone,done);
                    groupStart = std::min(groupStart,start);
                    groupDone = std::max(groupDone,done);
                    std::printf("FINALIZED_ROLE {\"block\":%u,\"role\":%u,\"start\":%llu,\"done\":%llu}\n",
                        group,role,static_cast<unsigned long long>(start),static_cast<unsigned long long>(done));
                }
                std::printf("FINALIZED_GROUP {\"block\":%u,\"start\":%llu,\"done\":%llu,\"span\":%llu}\n",
                    group,static_cast<unsigned long long>(groupStart),static_cast<unsigned long long>(groupDone),
                    static_cast<unsigned long long>(groupDone-groupStart));
            }
            activeTicks = latestDone - earliestStart;
            phase("postclose_output_verification_end");
        }
        phase("copyout_teardown_end");
        phase("postverify_begin");
        require(dumpCensus() == 0,"finalized exception census");
        phase("postverify_end");
        std::printf("E8_DIRECT {\"ring_slots\":0,\"blocks_per_strip\":512,\"strips\":%u,\"workspace_bytes\":0,\"aux_bytes\":13824,\"launch_blocks\":1,\"diagnostic_bytes\":384}\n",strips);
        std::printf("WAVE5_GRID {\"enabled\":%u,\"launch_blocks\":%u,\"diagnostic_bytes\":%u,\"complete_roles\":%u}\n",
            grid ? 1u : 0u,groups,384 * groups,3 * groups);
        std::printf("WAVE5_FULL_COMPLETE {\"completed\":true,\"strips\":%u,\"rows\":%u,\"labels\":%u,\"sigma\":%u,\"cosine\":%.17g,\"max_row_relative_l2\":%.17g,\"label_mismatches\":%u,\"sigma_bit_mismatches\":%u,\"guard_errors\":0,\"exception_count\":0}\n",strips,rows,rows * 32,rows,cosine,maxRelativeL2,labelMismatches,sigmaMismatches);
        std::fflush(stdout);
        std::printf("WAVE5_FINALIZED_TICKS {\"active_core_ticks\":%llu,\"earliest_role_start\":%llu,\"latest_role_done\":%llu,\"scope\":\"role_envelope_not_engine_utilization\"}\n",static_cast<unsigned long long>(activeTicks),static_cast<unsigned long long>(earliestStart),static_cast<unsigned long long>(latestDone));
        require(maxRelativeL2 <= 1.0/128.0,"device reconstructed row relative L2 above BF16 quantum");
        require(cosine >= .995,"device reconstructed row cosine below.995");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr,"FAIL %s\n",error.what());
        dumpCensus();
        return 1;
    }
}


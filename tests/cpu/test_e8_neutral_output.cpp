#include "tests/common/e8_neutral_output.hpp"
#include "tests/common/turboquant_production.hpp"

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {
constexpr std::uint16_t kBf16NegativeZero = 0x8000;
constexpr std::uint16_t kBf16SmallestPositive = 0x0001;
constexpr std::uint16_t kBf16SmallestNegative = 0x8001;
constexpr std::uint16_t kBf16One = 0x3f80;

void rejected(const std::vector<std::uint16_t>& actual, const std::vector<double>& expected) {
    bool failed = false;
    try { tq_testing::require_e8_neutral_rows(actual, expected); }
    catch (const std::runtime_error&) { failed = true; }
    tq_production::require(failed, "neutral-output gate accepted a nonzero BF16 bit pattern");
}
}

int main() try {
    constexpr auto channels = tq_testing::kE8OutputChannels;
    std::vector<std::uint16_t> actual(2 * channels, 0);
    std::vector<double> expected(actual.size(), 0.0);
    tq_testing::require_e8_neutral_rows(actual, expected);
    actual[1] = kBf16NegativeZero;
    tq_testing::require_e8_neutral_rows(actual, expected);
    for (const auto bits : {kBf16SmallestPositive, kBf16SmallestNegative, std::uint16_t{0x0d80}}) {
        actual[channels - 1] = bits;
        rejected(actual, expected);
    }
    actual.assign(2 * channels, 0);
    std::fill(actual.begin() + channels, actual.end(), kBf16One);
    std::fill(expected.begin() + channels, expected.end(), 1.0);
    actual[0] = kBf16SmallestPositive;
    const auto aggregate = tq_production::metrics(actual, expected);
    tq_production::require(aggregate.cosine >= 0.99999 && aggregate.relative_l2 < 0.003,
        "mixed-row mutation does not distinguish the aggregate tolerance from the exact neutral contract");
    rejected(actual, expected);
    actual[0] = kBf16NegativeZero;
    tq_testing::require_e8_neutral_rows(actual, expected);
    std::puts("PASS E8 neutral rows accept signed zero and reject smallest nonzero BF16 in all-zero and mixed outputs; CPU only");
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}

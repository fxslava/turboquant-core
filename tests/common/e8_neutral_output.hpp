#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace tq_testing {

constexpr std::size_t kE8OutputChannels = 256;
constexpr std::uint16_t kBf16MagnitudeMask = 0x7fff;

inline void require_e8_neutral_rows(const std::vector<std::uint16_t>& actual,
                                    const std::vector<double>& expected) {
    if (actual.empty() || actual.size() != expected.size() || actual.size() % kE8OutputChannels != 0)
        throw std::runtime_error("invalid E8 neutral-output check shape");
    for (std::size_t row = 0; row < expected.size(); row += kE8OutputChannels) {
        bool neutral = true;
        for (std::size_t channel = 0; channel < kE8OutputChannels; ++channel)
            neutral = neutral && expected[row + channel] == 0.0;
        if (!neutral) continue;
        for (std::size_t channel = 0; channel < kE8OutputChannels; ++channel)
            if ((actual[row + channel] & kBf16MagnitudeMask) != 0)
                throw std::runtime_error("E8 neutral output row contains a nonzero BF16 value");
    }
}

}

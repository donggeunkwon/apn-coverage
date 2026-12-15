#pragma once
#include <array>
#include <bit>
#include <cstdint>
#include <stdexcept>

namespace qam {
using Lut = std::array<std::uint8_t, 256>;
using Spectrum = std::array<std::uint32_t, 129>;
using Bits = std::array<std::uint64_t, 4>;

inline const std::array<Bits,256>& orthogonal_masks() {
    static const auto masks = [] {
        std::array<Bits,256> out{};
        for (unsigned value = 0; value < 256; ++value)
            for (unsigned mask = 1; mask < 256; ++mask)
                if ((std::popcount(value & mask) % 2) == 0)
                    out[value][mask / 64] |= (std::uint64_t{1} << (mask % 64));
        return out;
    }();
    return masks;
}

inline Lut ortho(const Lut& f) {
    const auto& masks = orthogonal_masks();
    Lut pi{};
    for (unsigned d = 1; d < 256; ++d) {
        auto normals = masks[0];
        for (unsigned x = 1; x < 256; x <<= 1) {
            const auto& ok = masks[f[0] ^ f[d] ^ f[x] ^ f[d ^ x]];
            for (unsigned k=0; k<4; ++k) normals[k] &= ok[k];
        }
        unsigned population = 0;
        for (unsigned k=0; k<4; ++k) {
            population += std::popcount(normals[k]);
            if (normals[k])
                pi[d] = static_cast<std::uint8_t>(64*k + std::countr_zero(normals[k]));
        }
        if (population != 1) throw std::invalid_argument("quadratic APN rank test failed");
    }
    return pi;
}

inline Spectrum odds_from_ortho(const Lut& pi) {
    Spectrum histogram{};
    for (unsigned d = 1; d < 256; ++d) {
        std::array<std::uint8_t,256> pairs{};
        const unsigned step = d & -d;
        for (unsigned start=0; start<256; start+=2*step)
            for (unsigned x=start; x<start+step; ++x)
                ++pairs[pi[x] ^ pi[x ^ d]];
        for (auto count : pairs) ++histogram[count];
    }
    return histogram;
}

inline Spectrum odds(const Lut& lut) {
    return odds_from_ortho(ortho(lut));
}
}

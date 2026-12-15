#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <ctime>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace ea {

using NS = std::uint64_t;

inline NS cpu_ns() {
    timespec t{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t)) throw std::runtime_error("thread clock");
    return 1000000000ULL * t.tv_sec + t.tv_nsec;
}

template <unsigned N>
struct Dim {
    static_assert(N >= 3 && N <= 8, "ea.hpp supports 3 <= N <= 8");
    static constexpr unsigned S = 1u << N;
};

template <unsigned N> using Table = std::array<unsigned, Dim<N>::S>;
template <unsigned N> using Basis = std::array<unsigned, N>;
template <unsigned N> using Lut = std::array<std::uint8_t, Dim<N>::S>;
template <unsigned N> using Spectrum = std::array<std::uint32_t, (Dim<N>::S >> 1) + 1>;

template <unsigned N>
struct Function {
    static constexpr unsigned S = Dim<N>::S;
    Table<N> lut{}, orth{}, fiber{};
    std::array<Table<N>, S> polar{};
    std::array<std::vector<int>, S> colors;
    void initialize() {
        for (unsigned x = 1; x < S; ++x) {
            for (unsigned y = 0; y < S; ++y)
                polar[x][y] = lut[0] ^ lut[x] ^ lut[y] ^ lut[x ^ y];
            for (unsigned u = 1; u < S; ++u) {
                bool good = true;
                for (unsigned i = 0; i < N && good; ++i)
                    good = (std::popcount(u & polar[x][1u << i]) % 2 == 0);
                if (good) { orth[x] = u; break; }
            }
            ++fiber[orth[x]];
        }
        for (unsigned x = 1; x < S; ++x) {
            colors[x].push_back(fiber[orth[x]]);
            for (unsigned y = 1; y < S; ++y) {
                if (y == x) continue;
                unsigned a = fiber[orth[y]], b = fiber[orth[x ^ y]];
                colors[x].push_back(S * std::min(a,b) + std::max(a,b));
            }
            std::sort(colors[x].begin() + 1, colors[x].end());
        }
    }
};

template <unsigned N>
struct OutputMap {
    Basis<N> left{}, right{};
    bool add(unsigned x, unsigned y) {
        for (int k = int(N) - 1; k >= 0 && x; --k) {
            if (!(x & (1u << k))) continue;
            if (left[k]) { x ^= left[k]; y ^= right[k]; }
            else { left[k] = x; right[k] = y; return true; }
        }
        return y == 0;
    }
    unsigned image(unsigned x) const {
        unsigned y = 0;
        for (int k = int(N) - 1; k >= 0; --k)
            if (x & (1u << k)) { x ^= left[k]; y ^= right[k]; }
        return y;
    }
};

template <unsigned N>
struct Search {
    static constexpr unsigned S = Dim<N>::S;
    const Function<N> &f, &g;
    unsigned attempts = 0, limit = std::numeric_limits<unsigned>::max();
    NS stop_at = std::numeric_limits<NS>::max();
    struct ClockReached {};
    struct LimitReached {};
    std::array<std::vector<unsigned>, S> matches;
    Table<N> span_f{}, span_g{}, color_f{}, color_g{};
    Basis<N> a{}, b{};
    using PlaneHistogram = std::array<unsigned, 128>;
    PlaneHistogram source_plane{};
    static PlaneHistogram plane(const Function<N> &h, unsigned x, unsigned y) {
        PlaneHistogram hist{};
        const unsigned xy = x ^ y, w = h.polar[x][y];
        auto dot = [](unsigned a, unsigned b) { return std::popcount(a & b) % 2; };
        for (unsigned z = 0; z < S; ++z) {
            unsigned code = dot(h.orth[z], w);
            code = 2*code + dot(h.orth[z ^ x], w);
            code = 2*code + dot(h.orth[z ^ y], w);
            code = 2*code + dot(h.orth[z ^ xy], w);
            code = 2*code + dot(h.orth[x], h.polar[y][z]);
            code = 2*code + dot(h.orth[y], h.polar[x][z]);
            code = 2*code + dot(h.orth[xy], h.polar[x][z]);
            ++hist[code];
        }
        return hist;
    }
    Search(const Function<N> &first, const Function<N> &second): f(first), g(second) {
        std::map<std::vector<int>, unsigned> palette;
        auto encode = [&palette](const std::vector<int> &data) {
            return palette.emplace(data, palette.size()).first->second;
        };
        for (unsigned x = 1; x < S; ++x) {
            color_f[x] = encode(f.colors[x]);
            color_g[x] = encode(g.colors[x]);
        }
        for (unsigned x = 1; x < S; ++x)
            for (unsigned y = 1; y < S; ++y)
                if (color_f[x] == color_g[y]) matches[x].push_back(y);
        std::array<bool, S> used{};
        used[0] = true;
        for (unsigned d = 0; d < N; ++d) {
            unsigned x = 0;
            for (unsigned t = 1; t < S; ++t)
                if (!used[t] && (!x || matches[t].size() < matches[x].size())) x = t;
            for (unsigned z = 0; z < (1u << d); ++z) {
                span_f[(1u << d) + z] = span_f[z] ^ x;
                used[span_f[z] ^ x] = true;
            }
        }
        source_plane = plane(f, span_f[1], span_f[2]);
    }
    bool solve(unsigned d, OutputMap<N> map) {
        if (d == N) {
            OutputMap<N> input;
            for (unsigned i = 0; i < N; ++i)
                input.add(span_f[1u << i], span_g[1u << i]);
            std::array<bool, S> reached{};
            for (unsigned x = 0; x < S; ++x) reached[map.image(x)] = true;
            if (std::count(reached.begin(), reached.end(), true) != S) return false;
            for (unsigned i = 0; i < N; ++i)
                { a[i] = input.image(1u << i); b[i] = map.image(1u << i); }
            return true;
        }
        const unsigned size = 1u << d, x = span_f[size];
        for (unsigned y : matches[x]) {
            if (!(attempts&63u) && cpu_ns()>stop_at) throw ClockReached{};
            if (attempts == limit) throw LimitReached{};
            ++attempts;
            if (std::find(span_g.begin(), span_g.begin() + size, y) != span_g.begin() + size) continue;
            OutputMap<N> next = map;
            bool ok = true;
            for (unsigned z = 0; z < size && ok; ++z) {
                span_g[size + z] = span_g[z] ^ y;
                ok = color_f[span_f[size + z]] == color_g[span_g[size + z]];
            }
            if (ok && d == 1) ok = source_plane == plane(g, span_g[1], y);
            for (unsigned j = 0; j < d && ok; ++j)
                ok = next.add(f.polar[x][span_f[1u << j]], g.polar[y][span_g[1u << j]]);
            for (unsigned z = 1; z < 2*size && ok; ++z) {
                unsigned u = f.orth[span_f[z]], v = g.orth[span_g[z]];
                for (unsigned i = 0; i < N && ok; ++i)
                    ok = std::popcount(u & next.left[i]) % 2 == std::popcount(v & next.right[i]) % 2;
            }
            if (ok && solve(d + 1, next)) return true;
        }
        return false;
    }
};

template <unsigned N>
Table<N> extend(const Basis<N>& cols) {
    Table<N> lut{};
    for (unsigned i = 0; i < N; ++i)
        for (unsigned x = 0; x < (1u << i); ++x) lut[x + (1u << i)] = lut[x] ^ cols[i];
    return lut;
}

template <unsigned N>
struct Proof {
    Basis<N> a{}, b{}, c{};
    unsigned c0 = 0;
};

template <unsigned N, class L>
void require_range(const L& raw) {
    for (unsigned x = 0; x < Dim<N>::S; ++x)
        if (unsigned(raw[x]) >= Dim<N>::S) throw std::invalid_argument("table entry out of range");
}

template <unsigned N, class L>
std::unique_ptr<Function<N>> init(const L& raw) {
    require_range<N>(raw);
    auto f = std::make_unique<Function<N>>();
    for (unsigned x = 0; x < Dim<N>::S; ++x) f->lut[x] = raw[x];
    f->initialize();
    return f;
}

template <unsigned N, class F, class G>
Proof<N> verify(const F& f, const G& g, const Search<N>& s) {
    constexpr unsigned S = Dim<N>::S;
    require_range<N>(f); require_range<N>(g);
    Proof<N> p;
    p.a = s.a; p.b = s.b;
    auto a = extend<N>(p.a), b = extend<N>(p.b);
    std::array<bool, S> have_a{}, have_b{};
    for (unsigned x = 0; x < S; ++x) {
        have_a[a[x]] = true; have_b[b[x]] = true;
    }
    if (std::count(have_a.begin(), have_a.end(), true) != S ||
        std::count(have_b.begin(), have_b.end(), true) != S) throw std::runtime_error("singular");
    p.c0 = g[0] ^ b[f[0]];
    for (unsigned i = 0; i < N; ++i) p.c[i] = g[a[1u << i]] ^ b[f[1u << i]] ^ p.c0;
    const auto c = extend<N>(p.c);
    for (unsigned x = 0; x < S; ++x)
        if (g[a[x]] != (b[f[x]] ^ c[x] ^ p.c0)) throw std::runtime_error("false witness");
    return p;
}

template <unsigned N, class F, class G>
bool check(const F& f, const G& g, const Proof<N>& p) {
    constexpr unsigned S = Dim<N>::S;
    for (unsigned i = 0; i < N; ++i)
        if (p.a[i] >= S || p.b[i] >= S || p.c[i] >= S) return false;
    if (p.c0 >= S) return false;
    for (unsigned x = 0; x < S; ++x)
        if (unsigned(f[x]) >= S || unsigned(g[x]) >= S) return false;
    const auto a = extend<N>(p.a), b = extend<N>(p.b), c = extend<N>(p.c);
    std::array<bool, S> have_a{}, have_b{};
    for (unsigned x = 0; x < S; ++x) { have_a[a[x]] = true; have_b[b[x]] = true; }
    if (std::count(have_a.begin(), have_a.end(), true) != S ||
        std::count(have_b.begin(), have_b.end(), true) != S) return false;
    for (unsigned x = 0; x < S; ++x)
        if (unsigned(g[a[x]]) != (b[unsigned(f[x])] ^ c[x] ^ p.c0)) return false;
    return true;
}

template <unsigned N>
std::string columns(const Basis<N>& cols) {
    static const char* hex = "0123456789abcdef";
    std::string text;
    for (unsigned value : cols) { text += hex[(value >> 4) & 15]; text += hex[value & 15]; }
    return text;
}

template <unsigned N> using Bits = std::array<std::uint64_t, (Dim<N>::S + 63) / 64>;

template <unsigned N>
const std::array<Bits<N>, Dim<N>::S>& orthogonal_masks() {
    static const auto masks = [] {
        constexpr unsigned S = Dim<N>::S;
        std::array<Bits<N>, S> out{};
        for (unsigned value = 0; value < S; ++value)
            for (unsigned mask = 1; mask < S; ++mask)
                if ((std::popcount(value & mask) % 2) == 0)
                    out[value][mask / 64] |= (std::uint64_t{1} << (mask % 64));
        return out;
    }();
    return masks;
}

template <unsigned N, class L>
Lut<N> ortho(const L& f) {
    constexpr unsigned S = Dim<N>::S, W = (S + 63) / 64;
    require_range<N>(f);
    const auto& masks = orthogonal_masks<N>();
    Lut<N> pi{};
    for (unsigned d = 1; d < S; ++d) {
        auto normals = masks[0];
        for (unsigned x = 1; x < S; x <<= 1) {
            const auto& ok = masks[f[0] ^ f[d] ^ f[x] ^ f[d ^ x]];
            for (unsigned k = 0; k < W; ++k) normals[k] &= ok[k];
        }
        unsigned population = 0;
        for (unsigned k = 0; k < W; ++k) {
            population += std::popcount(normals[k]);
            if (normals[k])
                pi[d] = static_cast<std::uint8_t>(64*k + std::countr_zero(normals[k]));
        }
        if (population != 1) throw std::invalid_argument("quadratic APN rank test failed");
    }
    return pi;
}

template <unsigned N>
Spectrum<N> odds_from_ortho(const Lut<N>& pi) {
    constexpr unsigned S = Dim<N>::S;
    Spectrum<N> histogram{};
    for (unsigned d = 1; d < S; ++d) {
        std::array<std::uint8_t, S> pairs{};
        const unsigned step = d & -d;
        for (unsigned start = 0; start < S; start += 2*step)
            for (unsigned x = start; x < start + step; ++x)
                ++pairs[pi[x] ^ pi[x ^ d]];
        for (auto count : pairs) ++histogram[count];
    }
    return histogram;
}

template <unsigned N, class L>
Spectrum<N> odds(const L& lut) {
    return odds_from_ortho<N>(ortho<N>(lut));
}

template <unsigned N>
std::uint32_t td(const Lut<N>& pi, unsigned d) {
    constexpr unsigned S = Dim<N>::S;
    std::array<unsigned, S> first{};
    for (unsigned x = 0; x < S; ++x) first[x] = pi[x] ^ pi[x ^ d];
    std::uint32_t total = 0;
    for (unsigned b = 1; b < S; ++b) {
        if (b >= (b ^ d)) continue;
        std::array<bool, S> seen{};
        unsigned image = 0;
        for (unsigned x = 0; x < S; ++x) {
            const unsigned v = first[x] ^ first[x ^ b];
            image += !seen[v];
            seen[v] = true;
        }
        total += S - image;
    }
    return total;
}

template <unsigned N, class L>
Lut<N> normal(const L& f) {
    constexpr unsigned S = Dim<N>::S;
    Basis<N> cols{};
    for (unsigned i = 0; i < N; ++i) cols[i] = f[1u << i] ^ f[0];
    const auto affine = extend<N>(cols);
    Lut<N> n;
    for (unsigned x = 0; x < S; ++x) n[x] = f[x] ^ f[0] ^ affine[x];
    return n;
}

template <unsigned N>
unsigned rotate(unsigned x, unsigned r) { return ((x << r) | (x >> (N - r))) & (Dim<N>::S - 1); }

template <unsigned N>
struct Code { Lut<N> sig{}, enc{}, dec{}; };

template <unsigned N>
Code<N> code_for(const Lut<N>& k, unsigned rot) {
    constexpr unsigned S = Dim<N>::S;
    Code<N> out;
    std::array<bool, S> seen{};
    unsigned size = 1;
    seen[0] = true;
    auto extend_if_new = [&](unsigned y) {
        if (seen[y]) return;
        for (unsigned j = 0; j < size; ++j) {
            unsigned v = out.dec[j] ^ y;
            out.dec[size + j] = v; out.enc[v] = size + j; seen[v] = true;
        }
        size *= 2;
    };
    for (unsigned x = 0; x < S; ++x) {
        unsigned y = k[rotate<N>(x, rot)];
        extend_if_new(y);
        out.sig[x] = out.enc[y];
    }
    for (unsigned y = 1; size < S && y < S; ++y) extend_if_new(y);
    return out;
}

template <unsigned N>
Proof<N> fast_proof(const Lut<N>& f, const Lut<N>& g, unsigned rot, const Lut<N>& enc, const Lut<N>& dec) {
    constexpr unsigned S = Dim<N>::S;
    require_range<N>(f); require_range<N>(g); require_range<N>(enc); require_range<N>(dec);
    Proof<N> p;
    for (unsigned i = 0; i < N; ++i) {
        p.a[i] = rotate<N>(1u << i, rot); p.b[i] = dec[enc[1u << i]];
    }
    auto aa = extend<N>(p.a), bb = extend<N>(p.b);
    auto a = aa, b = bb;
    std::sort(a.begin(), a.end()); std::sort(b.begin(), b.end());
    for (unsigned i = 0; i < S; ++i) if (a[i] != i || b[i] != i) throw std::runtime_error("singular");
    p.c0 = g[0] ^ bb[f[0]];
    for (unsigned i = 0; i < N; ++i) p.c[i] = g[p.a[i]] ^ bb[f[1u << i]] ^ p.c0;
    auto cc = extend<N>(p.c);
    for (unsigned x = 0; x < S; ++x) if (g[aa[x]] != (bb[f[x]] ^ cc[x] ^ p.c0)) throw std::runtime_error("fast cert");
    return p;
}

}

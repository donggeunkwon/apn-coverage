#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <map>
#include <vector>

using Table = std::array<unsigned, 256>;
using Basis = std::array<unsigned, 8>;

struct Function {
    Table lut{}, orth{}, fiber{};
    std::array<Table, 256> polar{};
    std::array<std::vector<int>, 256> colors;
    void initialize() {
        for (unsigned x = 1; x < 256; ++x) {
            for (unsigned y = 0; y < 256; ++y)
                polar[x][y] = lut[0] ^ lut[x] ^ lut[y] ^ lut[x ^ y];
            for (unsigned u = 1; u < 256; ++u) {
                bool good = true;
                for (unsigned i = 0; i < 8 && good; ++i)
                    good = (std::popcount(u & polar[x][1u << i]) % 2 == 0);
                if (good) { orth[x] = u; break; }
            }
            ++fiber[orth[x]];
        }
        for (unsigned x = 1; x < 256; ++x) {
            colors[x].push_back(fiber[orth[x]]);
            for (unsigned y = 1; y < 256; ++y) {
                if (y == x) continue;
                unsigned a = fiber[orth[y]], b = fiber[orth[x ^ y]];
                colors[x].push_back(256 * std::min(a,b) + std::max(a,b));
            }
            std::sort(colors[x].begin() + 1, colors[x].end());
        }
    }
};

struct OutputMap {
    Basis left{}, right{};
    bool add(unsigned x, unsigned y) {
        for (int k = 7; k >= 0 && x; --k) {
            if (!(x & (1u << k))) continue;
            if (left[k]) { x ^= left[k]; y ^= right[k]; }
            else { left[k] = x; right[k] = y; return true; }
        }
        return y == 0;
    }
    unsigned image(unsigned x) const {
        unsigned y = 0;
        for (int k = 7; k >= 0; --k)
            if (x & (1u << k)) { x ^= left[k]; y ^= right[k]; }
        return y;
    }
};

struct Search {
    const Function &f, &g;
    std::array<std::vector<unsigned>, 256> matches;
    Table span_f{}, span_g{}, color_f{}, color_g{};
    Basis a{}, b{};
    using PlaneHistogram = std::array<unsigned, 128>;
    PlaneHistogram source_plane{};
    static PlaneHistogram plane(const Function &h, unsigned x, unsigned y) {
        PlaneHistogram hist{};
        const unsigned xy = x ^ y, w = h.polar[x][y];
        auto dot = [](unsigned a, unsigned b) { return std::popcount(a & b) % 2; };
        for (unsigned z = 0; z < 256; ++z) {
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
    Search(const Function &first, const Function &second): f(first), g(second) {
        std::map<std::vector<int>, unsigned> palette;
        auto encode = [&palette](const std::vector<int> &data) {
            return palette.emplace(data, palette.size()).first->second;
        };
        for (unsigned x = 1; x < 256; ++x) {
            color_f[x] = encode(f.colors[x]);
            color_g[x] = encode(g.colors[x]);
        }
        for (unsigned x = 1; x < 256; ++x)
            for (unsigned y = 1; y < 256; ++y)
                if (color_f[x] == color_g[y]) matches[x].push_back(y);
        std::array<bool, 256> used{};
        used[0] = true;
        for (unsigned d = 0; d < 8; ++d) {
            unsigned x = 0;
            for (unsigned t = 1; t < 256; ++t)
                if (!used[t] && (!x || matches[t].size() < matches[x].size())) x = t;
            for (unsigned z = 0; z < (1u << d); ++z) {
                span_f[(1u << d) + z] = span_f[z] ^ x;
                used[span_f[z] ^ x] = true;
            }
        }
        source_plane = plane(f, span_f[1], span_f[2]);
    }
    bool solve(unsigned d, OutputMap map) {
        if (d == 8) {
            OutputMap input;
            for (unsigned i = 0; i < 8; ++i)
                input.add(span_f[1u << i], span_g[1u << i]);
            std::array<bool, 256> reached{};
            for (unsigned x = 0; x < 256; ++x) reached[map.image(x)] = true;
            if (std::count(reached.begin(), reached.end(), true) != 256) return false;
            for (unsigned i = 0; i < 8; ++i)
                { a[i] = input.image(1u << i); b[i] = map.image(1u << i); }
            return true;
        }
        const unsigned size = 1u << d, x = span_f[size];
        for (unsigned y : matches[x]) {
            if (std::find(span_g.begin(), span_g.begin() + size, y) != span_g.begin() + size) continue;
            OutputMap next = map;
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
                for (unsigned i = 0; i < 8 && ok; ++i)
                    ok = std::popcount(u & next.left[i]) % 2 == std::popcount(v & next.right[i]) % 2;
            }
            if (ok && solve(d + 1, next)) return true;
        }
        return false;
    }
};

int main() {
    unsigned groups;
    if (!(std::cin >> groups)) return 1;
    for (unsigned i = 0; i < groups; ++i) {
        Function ref;
        for (auto &x : ref.lut) std::cin >> x;
        ref.initialize();
        unsigned cases;
        std::cin >> cases;
        for (unsigned j = 0; j < cases; ++j) {
            std::string label;
            Function target;
            std::cin >> label;
            for (auto &x : target.lut) std::cin >> x;
            target.initialize();
            Search test(ref, target);
            if (!test.solve(0, {})) return 2;
            std::cout << label;
            for (auto x : test.a) std::cout << ' ' << x;
            for (auto x : test.b) std::cout << ' ' << x;
            std::cout << std::endl;
        }
    }
}

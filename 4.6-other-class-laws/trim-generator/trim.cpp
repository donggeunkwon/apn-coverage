#include "ea.hpp"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

std::vector<std::uint8_t> read_file(const std::string& name) {
    std::ifstream in(name, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + name);
    return std::vector<std::uint8_t>(std::istreambuf_iterator<char>(in), {});
}

double wall_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

unsigned parity(unsigned v) { return std::popcount(v) & 1u; }

template <unsigned M>
std::array<unsigned, (1u << (M - 1))> input_chart(unsigned alpha) {
    constexpr unsigned S = 1u << (M - 1);
    const unsigned p = std::countr_zero(alpha), low = (1u << p) - 1;
    std::array<unsigned, S> phi{};
    for (unsigned u = 0; u < S; ++u) {
        const unsigned r = (u & low) | ((u >> p) << (p + 1));
        phi[u] = r | (parity(r & alpha) << p);
    }
    std::array<bool, (1u << M)> hit{};
    for (unsigned u = 0; u < S; ++u) {
        if (parity(phi[u] & alpha) || hit[phi[u]]) throw std::logic_error("bad input chart");
        hit[phi[u]] = true;
        for (unsigned v = 0; v < S; ++v)
            if (phi[u ^ v] != (phi[u] ^ phi[v])) throw std::logic_error("input chart not linear");
    }
    return phi;
}

template <unsigned M>
std::array<std::uint8_t, (1u << M)> output_chart(unsigned beta) {
    constexpr unsigned S = 1u << M;
    const unsigned p = std::countr_zero(beta), low = (1u << p) - 1;
    std::array<std::uint8_t, S> q{};
    for (unsigned v = 0; v < S; ++v) {
        const unsigned w = ((v >> p) & 1u) ? (v ^ beta) : v;
        q[v] = static_cast<std::uint8_t>((w & low) | ((w >> (p + 1)) << p));
    }
    std::array<unsigned, (S >> 1)> fiber{};
    for (unsigned v = 0; v < S; ++v) {
        if (q[v] >= (S >> 1)) throw std::logic_error("output chart range");
        ++fiber[q[v]];
        for (unsigned w = 0; w < S; ++w)
            if (q[v ^ w] != (q[v] ^ q[w])) throw std::logic_error("output chart not linear");
    }
    for (unsigned y = 0; y < (S >> 1); ++y)
        if (fiber[y] != 2) throw std::logic_error("output chart not onto");
    if (q[0] || q[beta]) throw std::logic_error("output chart kernel");
    return q;
}

template <unsigned N>
bool is_apn(const std::array<std::uint8_t, (1u << N)>& t) {
    constexpr unsigned S = 1u << N;
    for (unsigned a = 1; a < S; ++a) {
        std::array<std::uint8_t, S> count{};
        for (unsigned u = 0; u < S; ++u)
            if (++count[t[u ^ a] ^ t[u]] > 2) return false;
    }
    return true;
}

template <unsigned M>
int enumerate(const std::string& parents_file, const std::string& out_file, const std::string& stats_file) {
    constexpr unsigned S = 1u << M, H = S >> 1;
    const auto raw = read_file(parents_file);
    if (raw.empty() || raw.size() % S) throw std::runtime_error("parents file size");
    const std::size_t parents = raw.size() / S;
    std::vector<std::array<unsigned, H>> phi(S);
    std::vector<std::array<std::uint8_t, S>> q(S);
    for (unsigned m = 1; m < S; ++m) { phi[m] = input_chart<M>(m); q[m] = output_chart<M>(m); }
    std::ofstream out(out_file, std::ios::binary);
    std::ofstream stats(stats_file);
    stats << "parent,proposals,direct_accepts,polar_accepts,disagreements\n";
    const double t0 = wall_s();
    std::uint64_t total = 0, accepted = 0, disagree = 0;
    for (std::size_t p = 0; p < parents; ++p) {
        const std::uint8_t* f = raw.data() + S * p;
        std::uint64_t direct_n = 0, polar_n = 0, bad = 0;
        for (unsigned alpha = 1; alpha < S; ++alpha) {
            std::array<unsigned, H> r{};
            for (unsigned u = 0; u < H; ++u) r[u] = f[phi[alpha][u]];
            std::array<bool, S> covered{};
            for (unsigned d = 1; d < H; ++d)
                for (unsigned x = 0; x < H; ++x) covered[r[d ^ x] ^ r[d] ^ r[x] ^ r[0]] = true;
            for (unsigned beta = 1; beta < S; ++beta) {
                std::array<std::uint8_t, H> t{};
                for (unsigned u = 0; u < H; ++u) t[u] = q[beta][r[u]];
                const bool direct = is_apn<M - 1>(t), polar = !covered[beta];
                ++total;
                direct_n += direct; polar_n += polar; bad += (direct != polar);
                if (direct) {
                    const std::uint8_t head[4] = {std::uint8_t(p & 255), std::uint8_t(p >> 8),
                                                  std::uint8_t(alpha), std::uint8_t(beta)};
                    out.write(reinterpret_cast<const char*>(head), 4);
                    out.write(reinterpret_cast<const char*>(t.data()), H);
                }
            }
        }
        accepted += direct_n; disagree += bad;
        stats << p << ',' << (S - 1) * (S - 1) << ',' << direct_n << ',' << polar_n << ',' << bad << '\n';
    }
    std::cout << "M=" << M << " parents=" << parents << " proposals=" << total << " accepted=" << accepted
              << " disagreements=" << disagree << " wall_s=" << (wall_s() - t0) << '\n';
    return (out && stats && disagree == 0) ? 0 : 3;
}

template <unsigned N>
struct Row {
    std::size_t table = 0;
    unsigned cls = 0, attempts = 0;
    char status = 'E';
    double wall_ms = 0;
    ea::Proof<N> proof{};
};

template <unsigned N>
int classify(const std::string& tables_file, const std::string& catalog_file, unsigned cap,
             unsigned threads, const std::string& out_file) {
    constexpr unsigned S = 1u << N;
    const auto raw = read_file(tables_file), cat = read_file(catalog_file);
    if (raw.size() % S || cat.empty() || cat.size() % S) throw std::runtime_error("input size");
    const std::size_t count = raw.size() / S, classes = cat.size() / S;
    (void)ea::orthogonal_masks<N>();
    std::vector<ea::Lut<N>> tables(count), refs(classes);
    for (std::size_t i = 0; i < count; ++i) std::copy(raw.begin() + S * i, raw.begin() + S * (i + 1), tables[i].begin());
    for (std::size_t c = 0; c < classes; ++c) std::copy(cat.begin() + S * c, cat.begin() + S * (c + 1), refs[c].begin());
    std::map<ea::Spectrum<N>, std::vector<unsigned>> by_odds;
    std::vector<std::unique_ptr<ea::Function<N>>> ref_f(classes);
    for (std::size_t c = 0; c < classes; ++c) {
        by_odds[ea::odds<N>(refs[c])].push_back(unsigned(c));
        ref_f[c] = ea::init<N>(refs[c]);
    }
    std::vector<std::vector<Row<N>>> rows(count);
    auto work = [&](std::size_t first, std::size_t step) {
        for (std::size_t i = first; i < count; i += step) {
            const auto spectrum = ea::odds<N>(tables[i]);
            const auto it = by_odds.find(spectrum);
            if (it == by_odds.end()) { Row<N> r; r.table = i; rows[i].push_back(r); continue; }
            const auto f = ea::init<N>(tables[i]);
            for (unsigned c : it->second) {
                Row<N> r;
                r.table = i; r.cls = c + 1;
                const double w0 = wall_s();
                ea::Search<N> s(*f, *ref_f[c]);
                s.limit = cap;
                try {
                    r.status = s.solve(0, {}) ? 'W' : 'X';
                } catch (typename ea::Search<N>::LimitReached&) { r.status = 'L'; }
                if (r.status == 'W') {
                    try { r.proof = ea::verify<N>(tables[i], refs[c], s); } catch (std::runtime_error&) { r.status = 'F'; }
                }
                r.attempts = s.attempts;
                r.wall_ms = 1e3 * (wall_s() - w0);
                rows[i].push_back(r);
            }
        }
    };
    const double t0 = wall_s();
    std::vector<std::thread> pool;
    for (unsigned k = 0; k < threads; ++k) pool.emplace_back(work, k, threads);
    for (auto& t : pool) t.join();
    std::ofstream out(out_file);
    out << "table,class,status,attempts,wall_ms,A,B,C,c0\n";
    std::size_t witnesses = 0, problems = 0;
    for (const auto& list : rows) {
        unsigned w = 0;
        for (const auto& r : list) {
            out << r.table << ',' << r.cls << ',' << r.status << ',' << r.attempts << ',' << r.wall_ms << ',';
            if (r.status == 'W')
                out << ea::columns<N>(r.proof.a) << ',' << ea::columns<N>(r.proof.b) << ','
                    << ea::columns<N>(r.proof.c) << ',' << r.proof.c0;
            else
                out << ",,,";
            out << '\n';
            w += (r.status == 'W');
            problems += (r.status == 'L' || r.status == 'F' || r.status == 'E');
        }
        witnesses += w;
        problems += (w != 1);
    }
    std::cout << "N=" << N << " tables=" << count << " witnesses=" << witnesses << " problems=" << problems
              << " wall_s=" << (wall_s() - t0) << '\n';
    return (out && problems == 0) ? 0 : 4;
}

}

int main(int argc, char** argv) {
    try {
        const std::string mode = argc > 1 ? argv[1] : "";
        if (mode == "enum" && argc == 6) {
            switch (std::stoul(argv[2])) {
                case 7: return enumerate<7>(argv[3], argv[4], argv[5]);
                case 8: return enumerate<8>(argv[3], argv[4], argv[5]);
                default: break;
            }
        } else if (mode == "classify" && argc == 8) {
            const unsigned cap = unsigned(std::stoul(argv[5])), threads = unsigned(std::stoul(argv[6]));
            switch (std::stoul(argv[2])) {
                case 6: return classify<6>(argv[3], argv[4], cap, threads, argv[7]);
                case 7: return classify<7>(argv[3], argv[4], cap, threads, argv[7]);
                default: break;
            }
        }
        std::cerr << "usage: trim enum 7|8 parents.bin accepted.bin stats.csv | "
                     "trim classify 6|7 tables.bin catalog.bin cap threads out.csv\n";
        return 2;
    } catch (std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
}

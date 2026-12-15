#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

constexpr int points = 100;
using Grid = std::array<double, points>;
constexpr std::array<int, 3> intervals{1, 16, 64};

struct Account {
    Grid invested{};
    int age = 0;
    double total = .999, reserve = .999;

    void advance(const Grid& factors, const std::vector<double>& weights) {
        const double incoming = weights[++age];
        reserve -= incoming;
        double active_wealth = 0;
        for (int j = 0; j < points; ++j) {
            invested[j] = (invested[j] + incoming) * factors[j];
            active_wealth += invested[j];
        }
        total = reserve + active_wealth / points;
    }
};

struct Clock { int gate, warmup; };

int main(int argc, char** argv) {
    if (argc != 7) {
        std::cerr << "usage: restart_grid scores.bin n_streams horizon g:w[,g:w...] threads out.csv\n";
        return 1;
    }
    const std::string path = argv[1];
    const int n = std::stoi(argv[2]), horizon = std::stoi(argv[3]);
    std::vector<Clock> clocks;
    {
        std::stringstream spec(argv[4]);
        std::string item;
        while (std::getline(spec, item, ',')) {
            const auto colon = item.find(':');
            if (colon == std::string::npos) return 2;
            clocks.push_back({std::stoi(item.substr(0, colon)), std::stoi(item.substr(colon + 1))});
        }
    }
    const int threads = std::stoi(argv[5]);
    std::vector<unsigned char> scores(static_cast<size_t>(n) * horizon);
    {
        std::ifstream in(path, std::ios::binary);
        if (!in.read(reinterpret_cast<char*>(scores.data()), scores.size())) return 3;
        char extra;
        if (in.read(&extra, 1)) return 4;
    }
    std::array<Grid, 2> factors{};
    for (int y = 0; y < 2; ++y)
        for (int j = 0; j < points; ++j)
            factors[y][j] = 1.0 + (j + .5) / points * (.01 - y);
    std::vector<double> weights(horizon + 1);
    for (int t = 1; t <= horizon; ++t) {
        const double l = std::log(t + 1.);
        weights[t] = 1.0 / (2.11 * (t + 1) * l * l);
    }
    const size_t nc = clocks.size();
    std::vector<std::array<int, 3>> first(static_cast<size_t>(n) * nc, std::array<int, 3>{0, 0, 0});
    std::atomic<int> next{0};
    std::atomic<bool> bad{false};
    auto work = [&]() {
        for (int s = next++; s < n; s = next++) {
            const unsigned char* y = scores.data() + static_cast<size_t>(s) * horizon;
            for (size_t c = 0; c < nc; ++c) {
                const Clock clock = clocks[c];
                Account account;
                std::array<int, 3> hit{0, 0, 0};
                int zeros = 0, found = 0;
                for (int t = 1; t <= horizon && found < 3; ++t) {
                    const int score = y[t - 1];
                    if (score > 1) { bad = true; return; }
                    if (t > clock.warmup && zeros >= clock.gate) account.advance(factors[score], weights);
                    for (int i = 0; i < 3; ++i)
                        if (!hit[i] && t % intervals[i] == 0 && account.total > 200.0) { hit[i] = t; ++found; }
                    zeros = score ? 0 : zeros + 1;
                }
                first[static_cast<size_t>(s) * nc + c] = hit;
            }
        }
    };
    std::vector<std::thread> pool;
    for (int i = 0; i < threads; ++i) pool.emplace_back(work);
    for (auto& th : pool) th.join();
    if (bad) return 5;
    std::FILE* out = std::fopen(argv[6], "wb");
    if (!out) return 6;
    std::fprintf(out, "stream,gate,warmup,t1,t16,t64\n");
    for (int s = 0; s < n; ++s)
        for (size_t c = 0; c < nc; ++c) {
            const auto& h = first[static_cast<size_t>(s) * nc + c];
            std::fprintf(out, "%d,%d,%d,%d,%d,%d\n", s, clocks[c].gate, clocks[c].warmup, h[0], h[1], h[2]);
        }
    std::fclose(out);
    return 0;
}

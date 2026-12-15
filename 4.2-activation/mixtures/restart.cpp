#include <array>
#include <cmath>
#include <iostream>
#include <vector>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

constexpr int horizon = 3744, points = 100;
using Grid = std::array<double, points>;

struct Account {
    Grid invested{};
    int age = 0;
    double total = .999, reserve = .999;
    int crossing = 0;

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
    void inspect(int t) {
        if (crossing == 0 && total > 200.0) crossing = t;
    }
};

int main() {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
#endif
    std::array<Grid,2> factors{};
    for (int y = 0; y < 2; ++y)
        for (int j = 0; j < points; ++j)
            factors[y][j] = 1.0 + (j + .5) / points * (.01 - y);
    std::vector<double> weights(horizon + 1);
    for (int t = 1; t <= horizon; ++t) {
        const double l = std::log(t + 1.);
        weights[t] = 1.0 / (2.11 * (t + 1) * l * l);
    }
    std::array<unsigned char,horizon> scores{};
    while (std::cin.read(reinterpret_cast<char*>(scores.data()), scores.size())) {
        Account all, quiet;
        int zeros = 0;
        for (int t = 1; t <= horizon; ++t) {
            const auto y = scores[t - 1];
            if (y > 1) return 2;
            if (!all.crossing) all.advance(factors[y], weights);
            if (!quiet.crossing && t > 32 && zeros >= 64)
                quiet.advance(factors[y], weights);
            if (t % 16 == 0) {
                all.inspect(t);
                quiet.inspect(t);
                if (all.crossing && quiet.crossing) break;
            }
            zeros = y ? 0 : zeros + 1;
        }
        std::cout << all.crossing << ',' << quiet.crossing << '\n';
    }
    return (std::cin.eof() && !std::cin.gcount()) ? 0 : 3;
}

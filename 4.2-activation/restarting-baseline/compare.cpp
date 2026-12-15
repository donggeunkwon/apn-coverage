#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

constexpr unsigned grid = 100;
constexpr double eps = .01, boundary = 200.0;

struct Published {
    std::array<double,grid> invested{}, old_factor{}, new_factor{};
    double reserve = .999;
    Published() {
        for (unsigned k=0;k<grid;++k) {
            const double lambda = (k+.5)/grid;
            old_factor[k] = 1.0+lambda*eps;
            new_factor[k] = 1.0+lambda*(eps-1.0);
        }
    }
    double step(bool fresh, double weight) {
        const auto& factor = fresh ? new_factor : old_factor;
        double total = 0;
        for (unsigned k=0;k<grid;++k) {
            invested[k] = (invested[k]+weight)*factor[k];
            total += invested[k];
        }
        reserve -= weight;
        return total/grid+reserve;
    }
};

struct Quiet {
    std::array<double,3> capital{1,1,1};
    unsigned last = 0;
    bool step(unsigned t, bool fresh) {
        if (t>32 && t-1-last>=64) {
            constexpr std::array<double,3> alt{0,.0025,.005};
            for (unsigned k=0;k<3;++k) {
                capital[k] *= fresh ? alt[k]/eps : (1-alt[k])/(1-eps);
            }
        }
        if (fresh) last=t;
        return t%16==0 && capital[0]+capital[1]+capital[2]>=3*boundary;
    }
};

int main(int argc, char** argv) {
    if (argc<2 || argc>3) return 2;
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
#endif
    const unsigned horizon=std::stoul(argv[1]);
    if (horizon==0 || horizon>10000) return 2;
    const bool trace=argc==3 && std::string(argv[2])=="trace";
    std::vector<double> weights(horizon+1);
    for (unsigned t=1;t<=horizon;++t) {
        const double log_time=std::log(t+1.0);
        weights[t]=1.0/(2.11*(t+1.0)*log_time*log_time);
    }
    std::vector<char> y(horizon);
    while (std::cin.read(y.data(), horizon)) {
        Quiet quiet;
        Published paper;
        unsigned quiet_t=0, every_t=0, grid_t=0;
        for (unsigned t=1;t<=horizon;++t) {
            if (y[t-1]!=0 && y[t-1]!=1) return 3;
            if (!quiet_t && quiet.step(t, y[t-1])) quiet_t=t;
            if (!grid_t || !every_t || trace) {
                const double m=paper.step(y[t-1], weights[t]);
                if (trace) std::cout << std::setprecision(17) << m << '\n';
                if (m>boundary) {
                    if (!every_t) every_t=t;
                    if (t%16==0 && !grid_t) grid_t=t;
                }
            }
            if (!trace && quiet_t && every_t && grid_t) break;
        }
        if (!trace) std::cout<<quiet_t<<','<<every_t<<','<<grid_t<<'\n';
    }
    return (std::cin.eof() && !std::cin.gcount()) ? 0 : 4;
}

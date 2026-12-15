#include "solver_pre.hpp"
#include <cstdio>

int main(int argc, char** argv) {
    if (argc != 3) return 1;
    const auto refs = read_tables(argv[1], 27);
    std::ifstream in(argv[2], std::ios::binary);
    std::vector<std::unique_ptr<Function>> anchors(refs.size());
    std::array<unsigned char, 257> record{};
    unsigned job = 0;
    std::printf("job,anchor,attempts,outcome\n");
    while (in.read(reinterpret_cast<char*>(record.data()), record.size())) {
        const unsigned j = record[0];
        if (j >= refs.size()) return 2;
        qam::Lut table{};
        std::copy(record.begin() + 1, record.end(), table.begin());
        if (!anchors[j]) anchors[j] = init(refs[j]);
        const auto source = init(table);
        Search search(*source, *anchors[j]);
        search.limit = 262144;
        search.stop_at = ~std::uint64_t{0};
        char outcome = 'U';
        try {
            if (search.solve(0, {})) { verify(table, refs[j], search); outcome = 'G'; }
        } catch (Search::LimitReached&) { outcome = 'U'; }
        std::printf("%u,%u,%u,%c\n", job++, j, search.attempts, outcome);
    }
    return in.eof() ? 0 : 3;
}

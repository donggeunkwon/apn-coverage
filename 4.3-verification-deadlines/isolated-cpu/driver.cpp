int main(int argc, char** argv) {
    if (argc != 3) return 2;
    const int host = std::stoi(argv[1]);
    const int pass = std::stoi(argv[2]);
    if ((host != 1 && host != 2) || (pass != 1 && pass != 2)) return 2;
    const auto rows = read_tables("candidates.bin", 216);
    const auto refs = read_tables("references.bin", 24);
    timespec resolution{};
    if (clock_getres(CLOCK_THREAD_CPUTIME_ID, &resolution)) return 3;
    const auto start = cpu_ns();
    const ReferenceIndex index(refs);
    const auto index_ns = cpu_ns() - start;
    std::cerr << "pass=" << pass << " index_cpu_ns=" << index_ns
              << " clock_resolution_ns=" << resolution.tv_sec * 1000000000ULL + resolution.tv_nsec << '\n';

    const int offset = pass == 1 ? (host == 1 ? 0 : 215) : (host == 1 ? 107 : 108);
    const int direction = host == pass ? 1 : -1;
    std::cout << "host,pass,sequence,blind_index,status,attempts,ref_index,shortlist_mask,"
                 "row_cpu_ns,screen_cpu_ns,A,B,C,c0\n";
    for (int step = 0; step < 216; ++step) {
        const int row = (offset + direction * step + 216) % 216;
        const auto first = cpu_ns();
        const auto decision = classify(rows[row], refs, index, 262144);
        const auto elapsed = cpu_ns() - first;
        std::cout << host << ',' << pass << ',' << step << ',' << row << ',' << decision.status
                  << ',' << decision.attempts << ',' << decision.ref << ',' << decision.mask
                  << ',' << elapsed << ',' << decision.screen_ns << ',';
        if (decision.status == 'W') {
            std::cout << columns(decision.proof.a) << ',' << columns(decision.proof.b) << ','
                      << columns(decision.proof.c) << ',' << decision.proof.c0;
        } else {
            std::cout << ",,,";
        }
        std::cout << '\n';
    }
}

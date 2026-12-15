#include "ea.hpp"

#include <algorithm>
#include <array>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef NBITS
#error "compile with -DNBITS=<3..8>"
#endif
#ifndef CAND_NS
#define CAND_NS 32000000ULL
#endif
#ifndef MAX_REFS
#define MAX_REFS 64
#endif
#ifndef BUDGET_CHECK_NS
#define BUDGET_CHECK_NS 1500000000ULL
#endif
#ifndef BUDGET_PRIMARY_NS
#define BUDGET_PRIMARY_NS 45000000000ULL
#endif

constexpr unsigned N = NBITS;
constexpr unsigned S = 1u << N;
using Lut = ea::Lut<N>;
using NS = ea::NS;
using Key = std::vector<std::uint32_t>;

constexpr NS Cand = CAND_NS;
constexpr unsigned Cap = 262144;
constexpr std::array<NS, 2> Budgets{BUDGET_CHECK_NS, BUDGET_PRIMARY_NS};
static_assert(Budgets[0] < Budgets[1] && MAX_REFS >= 1);

struct Rule {
    char name;
    bool td;
    bool promote;
    bool archive;
    unsigned cap;
};
constexpr std::array<Rule, 4> Rules{{{'S', false, true, false, 1},
                                     {'M', false, true, true, MAX_REFS},
                                     {'T', true, true, false, 1},
                                     {'F', false, false, false, 1}}};

struct Ref {
    Lut table{};
    bool visited = false;
    int source = 0;
    std::unique_ptr<ea::Function<N>> polar{};
};
struct Cmp {
    int ref;
    char out;
    unsigned attempts;
    NS ns;
};
struct Event {
    unsigned t = 0, y = 1, on = 0, active = 0, ones = 0;
    char kind = '1';
    int anchor = -1, ref = -1;
    bool keyed = false;
    std::uint64_t key = 0;
    std::vector<Cmp> cmps;
    NS work = 0, total = 0;
    ea::Proof<N> proof{};
};
struct Endpoint {
    unsigned draws = 0;
    NS actual = 0;
    std::string reason;
};

struct Policy {
    Rule rule;
    std::set<Lut> raw;
    std::vector<Ref> refs;
    std::map<Key, std::vector<int>> index;

    Policy(const Rule& r, const std::vector<Lut>& preload) : rule(r) {
        for (std::size_t i = 0; i < preload.size(); ++i) {
            const int id = store(preload[i], 0, nullptr);
            auto& ids = index[key(preload[i])];
            if (ids.size() < rule.cap) ids.push_back(id);
            else std::cerr << "note: policy " << rule.name << " keeps preloaded reference " << i
                           << " out of the index (key already holds " << rule.cap << ")\n";
        }
    }
    Key key(const Lut& f) const {
        const auto pi = ea::ortho<N>(f);
        const auto spec = ea::odds_from_ortho<N>(pi);
        Key k(spec.begin(), spec.end());
        if (rule.td) {
            const std::size_t base = k.size();
            for (unsigned d = 1; d < S; ++d) k.push_back(ea::td<N>(pi, d));
            std::sort(k.begin() + std::ptrdiff_t(base), k.end());
        }
        return k;
    }
    static std::uint64_t fnv(const Key& k) {
        std::uint64_t h = 1469598103934665603ULL;
        for (std::uint32_t v : k)
            for (unsigned b = 0; b < 4; ++b) { h ^= (v >> (8 * b)) & 255u; h *= 1099511628211ULL; }
        return h;
    }
    int store(const Lut& f, int source, std::unique_ptr<ea::Function<N>> polar) {
        Ref r;
        r.table = f;
        r.visited = source > 0;
        r.source = source;
        r.polar = std::move(polar);
        refs.push_back(std::move(r));
        return int(refs.size()) - 1;
    }
    char compare(const Lut& f, int j, std::unique_ptr<ea::Function<N>>& source, NS start, Event& e) {
        const NS deadline = start + Cand;
        Ref& target = refs[std::size_t(j)];
        char out = 'D';
        unsigned attempts = 0;
        if (!target.polar) target.polar = ea::init<N>(target.table);
        if (!source) source = ea::init<N>(f);
        if (ea::cpu_ns() <= deadline) {
            ea::Search<N> search(*source, *target.polar);
            search.limit = Cap;
            search.stop_at = deadline;
            try {
                if (search.solve(0, {})) {
                    e.proof = ea::verify<N>(f, target.table, search);
                    out = ea::cpu_ns() > deadline ? 'D' : 'G';
                } else out = 'U';
            } catch (ea::Search<N>::LimitReached&) { out = 'L'; }
              catch (ea::Search<N>::ClockReached&) { out = 'D'; }
            attempts = search.attempts;
        }
        e.cmps.push_back({j, out, attempts, ea::cpu_ns() - start});
        return out;
    }
    void inspect(const Lut& f, Event& e, NS first) {
        if (!raw.insert(f).second) { e.kind = 'R'; e.y = 0; return; }
        const Key k = key(f);
        e.keyed = true;
        e.key = fnv(k);
        if (ea::cpu_ns() > first + Cand) { e.kind = 'D'; return; }
        auto slot = index.find(k);
        if (slot == index.end()) {
            if (!rule.promote) { e.kind = 'N'; return; }
            e.ref = store(f, int(e.t), nullptr);
            index.emplace(k, std::vector<int>{e.ref});
            e.kind = 'P';
            return;
        }
        auto& ids = slot->second;
        std::unique_ptr<ea::Function<N>> source;
        NS start = first;
        for (std::size_t pos = 0; pos < ids.size(); ++pos) {
            if (pos) start = ea::cpu_ns();
            const int j = ids[pos];
            if (compare(f, j, source, start, e) == 'G') {
                Ref& target = refs[std::size_t(j)];
                e.kind = 'G';
                e.ref = j;
                e.anchor = target.source;
                e.y = !target.visited;
                target.visited = true;
                std::rotate(ids.begin(), ids.begin() + std::ptrdiff_t(pos), ids.begin() + std::ptrdiff_t(pos) + 1);
                return;
            }
        }
        if (!rule.archive) { e.kind = e.cmps.back().out == 'D' ? 'D' : 'U'; return; }
        if (ids.size() >= rule.cap) { e.kind = 'X'; return; }
        e.ref = store(f, int(e.t), std::move(source));
        ids.insert(ids.begin(), e.ref);
        e.kind = 'A';
    }
};

template <class T, class F>
void join(std::ostream& o, const std::vector<T>& v, F field) {
    for (std::size_t i = 0; i < v.size(); ++i) o << (i ? "|" : "") << field(v[i]);
}

void run(unsigned host, unsigned trial, const std::string& arm, const Rule& rule, const std::vector<Lut>& data,
         const std::vector<Lut>& preload, std::ostream& rows, std::ostream& ends) {
    const unsigned horizon = unsigned(data.size());
    std::vector<Event> log;
    log.reserve(horizon);
    unsigned zero = 0, n = 0, ones = 0, next = 0;
    long double capital[3]{1, 1, 1};
    constexpr long double alt[3]{0, .0025L, .005L};
    std::array<Endpoint, 2> ep;
    const NS begin = ea::cpu_ns();
    Policy policy(rule, preload);
    for (unsigned t = 1; t <= horizon; ++t) {
        Event e;
        e.t = t;
        const NS first = ea::cpu_ns();
        policy.inspect(data[t - 1], e, first);
        e.work = ea::cpu_ns() - first;
        e.on = (t > 32 && zero >= 64);
        if (e.on) {
            ++n;
            ones += e.y;
            for (unsigned j = 0; j < 3; ++j) capital[j] *= e.y ? alt[j] / .01L : (1 - alt[j]) / .99L;
        }
        zero = e.y ? 0 : zero + 1;
        e.active = n;
        e.ones = ones;
        const bool crossing = t % 16 == 0 && capital[0] + capital[1] + capital[2] >= 600;
        e.total = ea::cpu_ns() - begin;
        const NS total = e.total;
        log.push_back(std::move(e));
        while (next < 2 && total > Budgets[next]) { ep[next] = {t - 1, total, "cpu"}; ++next; }
        if (next == 2) break;
        if (crossing || t == horizon) {
            while (next < 2) { ep[next] = {t, total, crossing ? "crossing" : "horizon"}; ++next; }
            break;
        }
    }
    for (const auto& e : log) {
        rows << arm << ',' << rule.name << ',' << e.t << ',' << e.kind << ',' << e.anchor << ',' << e.ref << ',';
        if (e.keyed) {
            static const char* hex = "0123456789abcdef";
            for (int b = 60; b >= 0; b -= 4) rows << hex[(e.key >> b) & 15u];
        }
        rows << ',' << e.cmps.size() << ',';
        join(rows, e.cmps, [](const Cmp& c) { return c.out; });
        rows << ',';
        join(rows, e.cmps, [](const Cmp& c) { return c.ref; });
        rows << ',';
        join(rows, e.cmps, [](const Cmp& c) { return c.attempts; });
        rows << ',';
        join(rows, e.cmps, [](const Cmp& c) { return c.ns; });
        rows << ',' << e.y << ',' << e.on << ',' << e.active << ',' << e.ones << ',' << e.work << ',' << e.total << ',';
        if (e.kind == 'G')
            rows << ea::columns<N>(e.proof.a) << ',' << ea::columns<N>(e.proof.b) << ',' << ea::columns<N>(e.proof.c)
                 << ',' << e.proof.c0;
        else
            rows << ",,,";
        rows << '\n';
    }
    for (unsigned i = 0; i < 2; ++i)
        ends << host << ',' << trial << ',' << arm << ',' << rule.name << ',' << Budgets[i] << ',' << ep[i].draws << ','
             << ep[i].actual << ',' << ep[i].reason << '\n';
}

std::vector<Lut> read_tables(const std::string& name) {
    std::ifstream in(name, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + name);
    const std::vector<char> raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (raw.empty() || raw.size() % S) throw std::runtime_error("size of " + name + " is not a positive multiple of 2^N");
    std::vector<Lut> out(raw.size() / S);
    for (std::size_t i = 0; i < out.size(); ++i)
        for (unsigned x = 0; x < S; ++x) {
            const unsigned v = static_cast<unsigned char>(raw[i * S + x]);
            if (v >= S) throw std::runtime_error("entry out of range in " + name);
            out[i][x] = std::uint8_t(v);
        }
    return out;
}

std::vector<Rule> parse_policies(const std::string& text) {
    std::vector<Rule> out;
    std::size_t at = 0;
    while (at <= text.size()) {
        const std::size_t end = std::min(text.find(',', at), text.size());
        const std::string name = text.substr(at, end - at);
        auto it = std::find_if(Rules.begin(), Rules.end(), [&](const Rule& r) { return name.size() == 1 && r.name == name[0]; });
        if (it == Rules.end()) throw std::invalid_argument("unknown policy '" + name + "'");
        for (const auto& r : out)
            if (r.name == it->name) throw std::invalid_argument("duplicate policy '" + name + "'");
        out.push_back(*it);
        at = end + 1;
    }
    return out;
}

int main(int argc, char** argv) {
    if (argc < 6) {
        std::cerr << "usage: " << argv[0] << " HOST TRIAL POLICIES REFS|- ARM [ARM ...]\n";
        return 2;
    }
    try {
        const unsigned host = unsigned(std::stoul(argv[1])), trial = unsigned(std::stoul(argv[2]));
        const auto rules = parse_policies(argv[3]);
        const std::string refs_name = argv[4];
        const std::vector<std::string> arms(argv + 5, argv + argc);
        const auto preload = refs_name == "-" ? std::vector<Lut>{} : read_tables(refs_name);
        std::ofstream out("trace-" + std::to_string(trial) + ".csv"), ends("end-" + std::to_string(trial) + ".csv");
        out << "arm,policy,t,action,anchor,ref,key,comparisons,outcomes,compared,attempts,cmp_ns,y,active,active_n,"
               "active_y,work_ns,elapsed_ns,A,B,C,c0\n";
        ends << "host,trial,arm,policy,limit_ns,draws,actual_ns,reason\n";
        (void)ea::orthogonal_masks<N>();
        for (std::size_t h = 0; h < arms.size(); ++h) {
            const auto& arm = arms[(trial + host + h) % arms.size()];
            const auto data = read_tables(arm + "-" + std::to_string(trial) + ".bin");
            for (std::size_t j = 0; j < rules.size(); ++j)
                run(host, trial, arm, rules[(trial + host + j) % rules.size()], data, preload, out, ends);
        }
        out.close();
        ends.close();
        return (!out || !ends);
    } catch (std::exception& ex) {
        std::cerr << "error: " << ex.what() << '\n';
        return 1;
    }
}

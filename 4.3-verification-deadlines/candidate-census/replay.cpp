#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <vector>

using U64 = std::uint64_t;
constexpr unsigned trials = 8192, horizon = 3744;
constexpr U64 gamma64 = 0x9e3779b97f4a7c15ULL, master = 612120971ULL;
constexpr U64 offset = 14695981039346656037ULL, prime = 1099511628211ULL;

U64 mix(U64 x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
struct Rng {
    U64 state;
    Rng(unsigned id, unsigned purpose): state(mix(master+(4ULL*id+purpose+1)*gamma64)) {}
    unsigned below(unsigned n) {
        const U64 threshold = (U64(0)-n)%n;
        U64 r;
        do { state += gamma64; r=mix(state); } while (r<threshold);
        return unsigned(r%n);
    }
};
struct Entry { char status; unsigned attempts; };
struct Row { unsigned cls=0, weight=0; std::array<Entry,2> effort{}; };
using Rows = std::array<Row,216>;
using Perm = std::array<unsigned,216>;
using Groups = std::array<std::vector<unsigned>,27>;

bool outside(unsigned cls) { return cls==0 || cls==9 || cls==18; }
struct Pool {
    std::vector<unsigned> classes, sums;
    unsigned total() const { return sums.back(); }
    void add(unsigned c,unsigned weight) {
        classes.push_back(c);
        sums.push_back((sums.empty()?0:sums.back())+weight);
    }
    unsigned choose(Rng& rng) const {
        const unsigned v = rng.below(total());
        return classes[std::upper_bound(sums.begin(), sums.end(), v)-sums.begin()];
    }
};
Perm make_permutation(const Rows& rows,Rng& rng) {
    std::vector<unsigned> ids;
    Perm perm{};
    for(unsigned i=0;i<rows.size();++i) {
        perm[i]=i;
        if(!outside(rows[i].cls)) ids.push_back(i);
    }
    auto shuffled=ids;
    for(unsigned i=shuffled.size();i>1;--i) std::swap(shuffled[i-1],shuffled[rng.below(i)]);
    for(unsigned i=0;i<ids.size();++i) perm[ids[i]]=shuffled[i];
    return perm;
}
struct Result {
    unsigned stop=0, draws=0, unresolved=0, negatives=0, bets=0, active_u=0, active_n=0;
    U64 attempts=0;
    void add(unsigned t,const Entry& record,bool active,const std::array<int,horizon+1>& bound) {
        if(stop) return;
        draws=t;
        unresolved+=record.status=='U';
        negatives+=record.status=='N';
        attempts+=record.attempts;
        if(active) {
            ++bets;
            active_u+=record.status=='U';
            active_n+=record.status=='N';
        }
        if(t%16==0 && int(active_u+active_n)<=bound[bets]) stop=t;
    }
};
constexpr const char* names[]={"actual_low","permuted_low","actual_mixed","permuted_mixed","actual_deep"};

int main() {
    Rows rows;
    Groups groups;
    std::ifstream settings("records.txt");
    for(unsigned i=0;i<216;++i) {
        auto& r=rows[i];
        if(!(settings>>r.cls>>r.weight>>r.effort[0].status>>r.effort[0].attempts
                    >>r.effort[1].status>>r.effort[1].attempts) || r.cls>=27)
            throw std::runtime_error("invalid record");
        groups[r.cls].push_back(i);
    }
    for(auto& g:groups) if(g.size()!=8) throw std::runtime_error("invalid class size");
    std::array<int,horizon+1> bound;
    std::ifstream bounds_file("boundary.txt");
    for(auto& b:bound) if(!(bounds_file>>b)) throw std::runtime_error("missing boundary");
    std::ofstream ledger("campaigns.csv"), paths("paths.csv");
    ledger<<"generator,r,trial,policy,gate,stop,draws,total_u,total_n,active,active_u,active_n,assigned_attempts\n";
    paths<<"generator,r,trial,draw_route_fnv64,perm_fnv64,old_weight_denominator,actual_low_u_weight,permuted_low_u_weight\n";
    for(unsigned weighted=0;weighted<2;++weighted) {
        const char* gen=weighted?"archive_weighted":"class_balanced";
        Pool pools[2];
        for(unsigned c=0;c<27;++c) pools[outside(c)].add(c,weighted?rows[groups[c][0]].weight:1);
        for(unsigned law=0;law<2;++law) {
            const char* mass=law?"0.01001":"0.005";
            for(unsigned trial=0;trial<trials;++trial) {
                const unsigned id=(2*weighted+law)*trials+trial;
                Rng draws(id,0),tickets(id,1),shuffles(id,2);
                const auto perm=make_permutation(rows,shuffles);
                U64 stream_hash=offset,perm_hash=offset;
                unsigned real_weight=0,permuted_weight=0;
                for(unsigned i=0;i<rows.size();++i) {
                    perm_hash=(perm_hash^perm[i])*prime;
                    if(outside(rows[i].cls)) continue;
                    const unsigned w=weighted?rows[i].weight:1;
                    if(rows[i].effort[0].status=='U') real_weight+=w;
                    if(rows[perm[i]].effort[0].status=='U') permuted_weight+=w;
                }
                std::array<std::array<Result,2>,5> endpoints{};
                std::array<unsigned,5> last{};
                for(unsigned t=1;t<=horizon;++t) {
                    const bool novel=draws.below(100000)<(law?1001u:500u);
                    const unsigned cls=pools[novel].choose(draws);
                    const unsigned row=groups[cls][draws.below(8)];
                    const bool low=tickets.below(64)==0;
                    stream_hash=(((stream_hash^row)*prime)^unsigned(low))*prime;
                    const auto& real=rows[row].effort;
                    const auto& shuffled=rows[perm[row]].effort;
                    const Entry* chosen[]={&real[0],&shuffled[0],&real[!low],&shuffled[!low],&real[1]};
                    for(unsigned p=0;p<5;++p) {
                        auto& entry=*chosen[p];
                        endpoints[p][0].add(t,entry,t>32,bound);
                        endpoints[p][1].add(t,entry,t>32 && t-last[p]>64,bound);
                        if(entry.status!='W') last[p]=t;
                    }
                }
                paths<<gen<<','<<mass<<','<<trial<<','<<stream_hash<<','<<perm_hash<<','
                     <<8*pools[0].total()<<','<<real_weight<<','<<permuted_weight<<'\n';
                for(unsigned p=0;p<5;++p) for(unsigned g=0;g<2;++g) {
                    const auto& s=endpoints[p][g];
                    ledger<<gen<<','<<mass<<','<<trial<<','<<names[p]<<','<<(g?"on":"off")<<','
                          <<s.stop<<','<<s.draws<<','<<s.unresolved<<','<<s.negatives<<','
                          <<s.bets<<','<<s.active_u<<','<<s.active_n<<','<<s.attempts<<'\n';
                }
            }
        }
    }
    if(!paths || !ledger) throw std::runtime_error("ledger write failed");
}

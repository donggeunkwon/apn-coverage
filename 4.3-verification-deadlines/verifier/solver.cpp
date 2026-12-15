#include <ctime>
#include <fstream>
#include <iomanip>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include "odds.hpp"
#include "polar_search.hpp"

using NS = std::uint64_t;
NS cpu_ns() {
    timespec t{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t)) throw std::runtime_error("thread clock");
    return 1000000000ULL*t.tv_sec+t.tv_nsec;
}
std::vector<qam::Lut> read_tables(const std::string& name, unsigned count) {
    std::ifstream in(name, std::ios::binary);
    std::vector<qam::Lut> out(count);
    for (auto& x:out)
        if (!in.read(reinterpret_cast<char*>(x.data()),x.size())) throw std::runtime_error(name);
    if (in.peek()!=std::char_traits<char>::eof()) throw std::runtime_error("input size");
    return out;
}
std::unique_ptr<Function> init(const qam::Lut& raw) {
    auto f=std::make_unique<Function>();
    std::copy(raw.begin(),raw.end(),f->lut.begin());
    f->initialize();
    return f;
}
Table extend(const Basis& cols) {
    Table lut{};
    for (unsigned i=0;i<8;++i)
        for (unsigned x=0;x<(1u<<i);++x) lut[x+(1u<<i)]=lut[x]^cols[i];
    return lut;
}
struct Proof {
    Basis a{},b{},c{};
    unsigned c0=0;
};
Proof verify(const qam::Lut& f,const qam::Lut& g,const Search& s) {
    Proof p;
    p.a=s.a; p.b=s.b;
    auto a=extend(p.a), b=extend(p.b);
    std::array<bool,256> have_a{},have_b{};
    for(unsigned x=0;x<256;++x) {
        have_a[a[x]]=true; have_b[b[x]]=true;
    }
    if (std::count(have_a.begin(),have_a.end(),true)!=256 ||
        std::count(have_b.begin(),have_b.end(),true)!=256) throw std::runtime_error("singular");
    p.c0=g[0]^b[f[0]];
    for(unsigned i=0;i<8;++i) p.c[i]=g[a[1u<<i]]^b[f[1u<<i]]^p.c0;
    const auto c=extend(p.c);
    for(unsigned x=0;x<256;++x)
        if(g[a[x]]!=(b[f[x]]^c[x]^p.c0)) throw std::runtime_error("false witness");
    return p;
}
struct Decision {
    unsigned attempts=0,mask=0;
    int ref=-1;
    NS screen_ns=0;
    char status='N';
    Proof proof{};
};
struct ReferenceIndex {
    std::vector<qam::Spectrum> spectra;
    std::vector<std::unique_ptr<Function>> polar;
    explicit ReferenceIndex(const std::vector<qam::Lut>& raw){
        for (const auto& f:raw) {
            spectra.push_back(qam::odds(f));
            polar.push_back(init(f));
        }
    }
};
Decision classify(const qam::Lut& row, const std::vector<qam::Lut>& refs,
                  const ReferenceIndex& index, unsigned cap) {
    Decision d;
    const auto start=cpu_ns();
    const auto spectrum=qam::odds(row);
    for(unsigned j=0;j<refs.size();++j)
        if (spectrum==index.spectra[j]) d.mask |= 1u<<j;
    d.screen_ns=cpu_ns()-start;
    if(!d.mask) return d;
    d.status='U';
    const auto f=init(row);
    for(unsigned j=0;j<refs.size();++j) {
        if (!(d.mask & (1u<<j))) continue;
        Search test(*f,*index.polar[j]);
        test.limit=cap-d.attempts;
        bool success=false;
        try { success=test.solve(0,{}); } catch(Search::LimitReached&) {
            d.attempts+=test.attempts;
            return d;
        }
        d.attempts+=test.attempts;
        if(success) {
            d.proof=verify(row,refs[j],test); d.ref=j; d.status='W'; return d;
        }
    }
    return d;
}
std::string columns(const Basis& cols) {
    std::ostringstream text;
    for(unsigned value:cols) text<<std::hex<<std::setfill('0')<<std::setw(2)<<value;
    return text.str();
}
int main(int argc,char** argv) {
    if(argc!=2 || (std::string(argv[1])!="1" && std::string(argv[1])!="2")) return 1;
    const int host=std::stoi(argv[1]);
    const auto rows=read_tables("candidates.bin",566);
    const auto refs=read_tables("references.bin",5);
    auto start=cpu_ns();
    ReferenceIndex index(refs);
    const auto setup=cpu_ns()-start;
    std::cerr<<"reference_setup_ns="<<setup<<"\n";
    constexpr unsigned caps[]={64,1024,16384};
    std::cout<<"blind_index,cap,status,attempts,ref_index,shortlist_mask,row_cpu_ns,screen_cpu_ns,A,B,C,c0\n";
    for(unsigned row=0;row<rows.size();++row) {
        for(unsigned step=0;step<3;++step) {
            const auto cap=caps[(row+(host==1?step:2-step))%3];
            const auto first=cpu_ns();
            const auto res=classify(rows[row],refs,index,cap);
            const auto ns=cpu_ns()-first;
            std::cout<<row<<','<<cap<<','<<res.status<<','<<res.attempts<<','<<res.ref<<','
                     <<res.mask<<','<<ns<<','<<res.screen_ns<<',';
            if(res.status=='W') std::cout<<columns(res.proof.a)<<','<<columns(res.proof.b)<<','
                                       <<columns(res.proof.c)<<','<<res.proof.c0;
            else std::cout<<",,,";
            std::cout<<'\n';
        }
    }
}

#include "solver_pre.hpp"
#include <set>
#include <cmath>

using Lut = qam::Lut;
using Spec = qam::Spectrum;
constexpr unsigned Horizon=8192;
constexpr NS Cand=32000000;
constexpr std::array<NS,2> Budgets{1500000000,45000000000};
const std::array<std::string,3> Arms{"mask","rotation","full"};
const std::array<std::string,4> Policies{"R","K","fixed27","dynamic"};

Lut normal(const Lut& f) {
    Basis cols{};
    for(int i=0;i<8;++i) cols[i]=f[1u<<i]^f[0];
    const auto affine=extend(cols);
    Lut n;
    for(unsigned x=0;x<256;++x) n[x]=f[x]^f[0]^affine[x];
    return n;
}
unsigned rotate8(unsigned x,unsigned r) {return ((x<<r)|(x>>(8-r)))&255;}

struct Code {Lut sig{}, enc{}, dec{};};
Code code_for(const Lut& k,unsigned rot) {
    Code out;
    std::array<bool,256> seen{};
    unsigned size=1;
    seen[0]=true;
    auto extend_if_new=[&](unsigned y) {
        if(seen[y]) return;
        for(unsigned j=0;j<size;++j){
            unsigned v=out.dec[j]^y;
            out.dec[size+j]=v; out.enc[v]=size+j; seen[v]=true;
        }
        size*=2;
    };
    for(unsigned x=0;x<256;++x) {
        unsigned y=k[rotate8(x,rot)];
        extend_if_new(y);
        out.sig[x]=out.enc[y];
    }
    for(unsigned y=1;size<256 && y<256;++y) extend_if_new(y);
    return out;
}
Proof fast_proof(const Lut& f,const Lut& g,unsigned rot,const Lut& enc,const Lut& dec) {
    Search* unused=nullptr; (void)unused;
    Proof p;
    for(unsigned i=0;i<8;++i){
        p.a[i]=rotate8(1u<<i,rot); p.b[i]=dec[enc[1u<<i]];
    }
    auto aa=extend(p.a),bb=extend(p.b);
    auto a=aa, b=bb;
    std::sort(a.begin(),a.end()); std::sort(b.begin(),b.end());
    for(unsigned i=0;i<256;++i) if(a[i]!=i || b[i]!=i) throw std::runtime_error("singular");
    p.c0=g[0]^bb[f[0]];
    for(unsigned i=0;i<8;++i) p.c[i]=g[p.a[i]]^bb[f[1u<<i]]^p.c0;
    auto cc=extend(p.c);
    for(unsigned x=0;x<256;++x) if(g[aa[x]]!=(bb[f[x]]^cc[x]^p.c0)) throw std::runtime_error("fast cert");
    return p;
}
struct Entry {
    Lut table{};
    bool visited=false;
    std::unique_ptr<Function> polar{};
    int source=-1;
};
struct Link {int id; unsigned rotation; Lut decoder;};
struct Archive {
    std::vector<Entry> refs;
    std::map<Spec,int> spectra;
    std::map<Lut,Link> code;
    void add(const Lut& f,const Spec& od,int source) {
        int id=refs.size();
        if(!spectra.emplace(od,id).second) throw std::runtime_error("duplicate anchor spectrum");
        Entry e; e.table=f; e.visited=source>0; e.source=source;
        refs.push_back(std::move(e));
        auto k=normal(f);
        for(unsigned r=0;r<8;++r) {
            auto c=code_for(k,r);
            code.emplace(c.sig,Link{id,r,c.dec});
        }
    }
};
struct Event {
    unsigned t=0,y=1,on=0,active=0,ones=0;
    char kind='1';
    int anchor=-1;
    NS work=0,total=0;
    Proof proof{};
};
struct Endpoint {
    unsigned draws=0; NS actual=0; std::string reason;
};
struct Policy {
    std::set<Lut> raw, affine;
    Archive arc;
    unsigned id;
    explicit Policy(unsigned name,const std::vector<Lut>& refs):id(name) {
        if(id==2) for(const auto& f:refs) arc.add(f,qam::odds(f),-1);
    }
    void matched(const Lut& f,unsigned index,Event& e,NS deadline) {
        auto &target=arc.refs[index];
        if(cpu_ns()>deadline){e.kind='D'; return;}
        e.y=!target.visited; target.visited=true;
        e.anchor=id==2 ? int(index) : target.source;
    }
    void inspect(const Lut& f,Event& e,NS deadline) {
        if(!raw.insert(f).second) {e.kind='R'; e.y=0; return;}
        if(id==0) return;
        const auto k=normal(f);
        if(id==1) {if(!affine.insert(k).second){e.kind='K'; e.y=0;} return;}
        const auto c=code_for(k,0);
        auto shortcut=arc.code.find(c.sig);
        if (shortcut!=arc.code.end()) {
            const auto& link=shortcut->second;
            e.proof=fast_proof(f,arc.refs[link.id].table,link.rotation,c.enc,link.decoder);
            e.kind='C'; matched(f,link.id,e,deadline); return;
        }
        const auto spec=qam::odds(f);
        if(cpu_ns()>deadline){e.kind='D'; return;}
        auto match=arc.spectra.find(spec);
        if(match==arc.spectra.end()) {
            if(id==3){arc.add(f,spec,e.t); e.kind='P';}
            else e.kind='N';
            return;
        }
        const int j=match->second;
        auto &target=arc.refs[j];
        if(!target.polar) target.polar=init(target.table);
        auto source=init(f);
        if(cpu_ns()>deadline){e.kind='D'; return;}
        Search search(*source,*target.polar);
        search.limit=262144; search.stop_at=deadline;
        bool success=false;
        try {success=search.solve(0,{});}
        catch(Search::LimitReached&) {e.kind='U'; return;}
        catch(Search::ClockReached&) {e.kind='D'; return;}
        if(!success){e.kind='U'; return;}
        e.proof=verify(f,target.table,search); e.kind='G'; matched(f,j,e,deadline);
    }
};
void run(unsigned host,unsigned trial,const std::string& arm,unsigned id,const std::vector<Lut>& data,
         const std::vector<Lut>& refs,std::ostream& rows,std::ostream& ends) {
    std::vector<Event> log; log.reserve(Horizon);
    unsigned zero=0,n=0,ones=0,next=0;
    long double capital[3]{1,1,1};
    constexpr long double alt[3]{0,.0025L,.005L};
    std::array<Endpoint,2> ep;
    const NS begin=cpu_ns();
    Policy policy(id,refs);
    for(unsigned t=1;t<=Horizon;++t){
        Event e; e.t=t;
        const NS first=cpu_ns();
        policy.inspect(data[t-1],e,first+Cand);
        e.work=cpu_ns()-first;
        e.on=(t>32 && zero>=64);
        if(e.on){++n; ones+=e.y; for(unsigned j=0;j<3;++j)
                capital[j]*=e.y ? alt[j]/.01L : (1-alt[j])/.99L;}
        zero=e.y ? 0 : zero+1;
        e.active=n; e.ones=ones;
        bool crossing=t%16==0 && capital[0]+capital[1]+capital[2]>=600;
        e.total=cpu_ns()-begin;
        log.push_back(e);
        while(next<2 && e.total>Budgets[next]) {ep[next]={t-1,e.total,"cpu"}; ++next;}
        if(next==2) break;
        if(crossing || t==Horizon) {
            while(next<2){ep[next]={t,e.total,crossing?"crossing":"horizon"}; ++next;}
            break;
        }
    }
    for(auto &e:log){
        rows<<arm<<','<<Policies[id]<<','<<e.t<<','<<e.kind<<','<<e.anchor<<','<<e.y<<','<<e.on<<','<<e.active<<','<<e.ones<<','<<e.work<<','<<e.total<<',';
        if(e.kind=='C' || e.kind=='G') rows<<columns(e.proof.a)<<','<<columns(e.proof.b)<<','<<columns(e.proof.c)<<','<<e.proof.c0;
        else rows<<",,,";
        rows<<'\n';
    }
    for(unsigned i=0;i<2;++i) ends<<host<<','<<trial<<','<<arm<<','<<Policies[id]<<','<<Budgets[i]<<','<<ep[i].draws<<','<<ep[i].actual<<','<<ep[i].reason<<'\n';
}
int main(int argc,char** argv) {
    if(argc!=3)return 1;
    const unsigned host=std::stoul(argv[1]),trial=std::stoul(argv[2]);
    const auto refs=read_tables("references.bin",27);
    std::ofstream out("trace-"+std::to_string(trial)+".csv"),ends("end-"+std::to_string(trial)+".csv");
    out<<"arm,policy,t,action,anchor,y,active,active_n,active_y,work_ns,elapsed_ns,A,B,C,c0\n";
    ends<<"host,trial,arm,policy,limit_ns,draws,actual_ns,reason\n";
    (void)qam::orthogonal_masks();
    for(unsigned h=0;h<3;++h){
        auto &arm=Arms[(trial+host+h)%3];
        const auto data=read_tables(arm+"-"+std::to_string(trial)+".bin",Horizon);
        for(unsigned j=0;j<2;++j) run(host,trial,arm,2+(trial+host+j)%2,data,refs,out,ends);
    }
    return (!out || !ends);
}

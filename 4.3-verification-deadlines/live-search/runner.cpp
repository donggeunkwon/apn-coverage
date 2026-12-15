#include <cstdlib>

constexpr unsigned H = 2048, Trials = 32;
constexpr std::array<NS, 2> CampaignCaps{750000000, 1500000000};
using Stream = std::array<unsigned char,H>;

Decision timed_classify(const qam::Lut& raw, const std::vector<qam::Lut>& refs,
                        const ReferenceIndex& index, NS stop_at) {
    Decision d;
    d.status = 'U';
    const auto spectrum = qam::odds(raw);
    for (unsigned j=0; j<refs.size(); ++j)
        if (spectrum==index.spectra[j]) d.mask |= 1u<<j;
    if (cpu_ns()>stop_at) return d;
    if (!d.mask) { d.status='N'; return d; }
    const auto candidate = init(raw);
    if (cpu_ns()>stop_at) return d;
    for (unsigned j=0; j<refs.size(); ++j) {
        if (!(d.mask & (1u<<j))) continue;
        Search s(*candidate,*index.polar[j]);
        s.limit = 262144-d.attempts;
        s.stop_at = stop_at;
        if (cpu_ns()>stop_at) return d;
        bool found = false;
        try { found = s.solve(0,{}); }
        catch (Search::ClockReached&) {
            d.attempts += s.attempts;
            d.status = d.attempts ? 'D':'U';
            return d;
        } catch (Search::LimitReached&) {
            d.attempts += s.attempts;
            return d;
        }
        d.attempts += s.attempts;
        if (cpu_ns()>stop_at) return d;
        if (found) {
            d.proof = verify(raw, refs[j], s);
            if (cpu_ns()>stop_at) return d;
            d.ref = j;
            d.status = 'W';
            return d;
        }
    }
    return d;
}

struct Draw {
    unsigned row=0, y=0, active=0, active_y=0, active_n=0;
    NS work=0, elapsed=0;
    Decision d{};
};
struct End {
    const char* reason="";
    unsigned admitted=0;
    NS charged=0, actual=0;
};

void campaign(unsigned host, unsigned trial, unsigned ms, const Stream& stream,
              const std::vector<qam::Lut>& bank, const std::vector<qam::Lut>& refs,
              std::ostream& raw_out,std::ostream& endpoint_out) {
    const NS start = cpu_ns();
    std::vector<Draw> trace;
    trace.reserve(H);
    std::array<bool,216> seen{};
    std::array<bool,24> linked{};
    const auto index_begin=cpu_ns();
    ReferenceIndex index(refs);
    const NS index_ns=cpu_ns()-index_begin;
    unsigned zeros=0, active_y=0, active_n=0, next_cap=0;
    std::array<double,3> capital{1,1,1};
    constexpr std::array<double,3> alt{0,.0025,.005};
    std::array<End,2> ends;
    for(unsigned t=1; t<=H; ++t) {
        trace.emplace_back();
        auto& log=trace.back();
        log.row=stream[t-1];
        if (!seen[log.row]) {
            const NS candidate_start=cpu_ns();
            log.d=timed_classify(bank[log.row],refs,index,candidate_start+NS(ms)*1000000);
            log.work=cpu_ns()-candidate_start;
            if (log.work>NS(ms)*1000000 && log.d.status!='D') {
                log.d.status='U';
                log.d.ref=-1;
            }
            seen[log.row]=true;
            if (log.d.status=='W') {
                log.y=!linked[log.d.ref];
                linked[log.d.ref]=true;
            } else {
                log.y=1;
            }
        } else {
            log.d.status='R';
        }
        log.active=t>32 && zeros>=64;
        if (log.active) {
            ++active_n;
            active_y+=log.y;
            for(unsigned j=0;j<3;++j)
                capital[j]*=log.y ? alt[j]/.01 : (1-alt[j])/.99;
        }
        log.active_n=active_n;
        log.active_y=active_y;
        zeros=log.y ? 0 : zeros+1;
        const bool crosses=t>32 && t%16==0 && capital[0]+capital[1]+capital[2]>=600;
        log.elapsed=cpu_ns()-start;
        while(next_cap<2 && log.elapsed>CampaignCaps[next_cap]) {
            ends[next_cap]={"cpu",t-1,CampaignCaps[next_cap],log.elapsed};
            ++next_cap;
        }
        if(next_cap==2) break;
        if(crosses || t==H) {
            while(next_cap<2) {
                ends[next_cap]={crosses ? "crossing":"horizon",t,log.elapsed,log.elapsed};
                ++next_cap;
            }
            break;
        }
    }
    for(unsigned i=0;i<trace.size();++i) {
        const auto& log=trace[i];
        const auto& d=log.d;
        raw_out<<host<<','<<trial<<','<<ms<<','<<(i+1)<<','<<log.row<<','<<d.status<<','<<d.ref<<','
               <<d.mask<<','<<d.attempts<<','<<log.work<<','<<log.y<<','<<log.active<<','<<log.active_y<<','
               <<log.active_n<<','<<log.elapsed<<',';
        if(d.status=='W') raw_out<<columns(d.proof.a)<<','<<columns(d.proof.b)<<','
                                 <<columns(d.proof.c)<<','<<d.proof.c0;
        else raw_out<<",,,";
        raw_out<<'\n';
    }
    for(unsigned i=0;i<2;++i)
        endpoint_out<<host<<','<<trial<<','<<ms<<','<<CampaignCaps[i]<<','<<ends[i].reason<<','
                    <<ends[i].admitted<<','<<ends[i].charged<<','<<ends[i].actual<<','<<index_ns<<'\n';
}

int main(int argc,char** argv) {
    if(argc!=2) return 1;
    const unsigned host=std::stoul(argv[1]);
    if(host<1 || host>2) return 1;
    const auto bank=read_tables("candidates.bin",216), refs=read_tables("references.bin",24);
    auto sorted=bank;
    std::sort(sorted.begin(),sorted.end());
    if (std::adjacent_find(sorted.begin(),sorted.end())!=sorted.end()) return 2;
    (void)qam::orthogonal_masks();
    std::ifstream streams("streams.bin",std::ios::binary);
    std::ofstream rows("draws.csv"), end("endpoints.csv");
    rows<<"host,trial,ms,t,row,action,ref,mask,attempts,work_ns,y,active,active_y,active_n,elapsed_ns,A,B,C,c0\n";
    end<<"host,trial,ms,limit_ns,reason,draws,charged_ns,actual_ns,index_ns\n";
    for (unsigned trial=0; trial<Trials; ++trial) {
        Stream stream;
        if (!streams.read(reinterpret_cast<char*>(stream.data()),H)) return 3;
        if (*std::max_element(stream.begin(),stream.end())>=216) return 4;
        for (unsigned j=0;j<2;++j) {
            const unsigned ms=(host+trial+j)%2 ? 8:32;
            campaign(host,trial,ms,stream,bank,refs,rows,end);
        }
    }
    if(streams.peek()!=std::char_traits<char>::eof()) return 5;
    if(!rows || !end) return 6;
}

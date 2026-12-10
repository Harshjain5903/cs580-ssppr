// Sparse local operations for the Python experiment runner. All CSR indices are int32.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <random>
#include <unordered_map>
#include <vector>
using i64 = int64_t;
using Map = std::unordered_map<int,double>;

struct Target {
    double reserve=0;
    Map residue;
};

// Budget checks are at edge granularity, including high in-degree vertices.
bool backward(int t, int source, double threshold, const int* inptr, const int* pred,
              const int* outptr, double alpha, i64 limit, i64& work, Target& state) {
    std::deque<int> queue;
    state.residue[t]=1;
    if (1>threshold) queue.push_back(t);
    while (!queue.empty()) {
        int v=queue.front(); queue.pop_front();
        double mass=state.residue[v]; state.residue.erase(v);
        if (v==source) state.reserve+=alpha*mass;
        for(int j=inptr[v]; j<inptr[v+1]; ++j) {
            if (++work>limit) return false;
            int u=pred[j];
            double& residual=state.residue[u];
            double previous=residual;
            residual+=(1-alpha)*mass/(outptr[u+1]-outptr[u]);
            if(previous<=threshold && residual>threshold) queue.push_back(u);
        }
    }
    return true;
}

struct Walks {
    std::mt19937_64 rng;
    double alpha;
    const int* ptr;
    const int* dst;
    i64 steps=0;
    int end(int v) {
        while (std::generate_canonical<double,53>(rng)>=alpha) {
            std::uniform_int_distribution<int> pick(ptr[v],ptr[v+1]-1);
            v=dst[pick(rng)]; ++steps;
        }
        return v;
    }
};

extern "C" i64 monte(int source, double alpha, i64 walks, unsigned seed,
                       const int* ptr,const int* dst,i64* counts) {
    Walks w{std::mt19937_64(seed),alpha,ptr,dst};
    for(i64 i=0;i<walks;++i) ++counts[w.end(source)];
    return w.steps;
}

extern "C" void solve(int n,int s,double a,double eps,const int* ptr,const int* dst,
        const int* inptr,const int* pred,const int* candidates,const double* rough,int k,
        int nt,int repeats,int uniform,unsigned seed,double* values,i64* stats) {
    i64 nr=std::ceil(n/eps);
    std::vector<double> threshold(k);
    for(int i=0;i<k;++i) threshold[i]=eps*eps*nr/(6*rough[i]);
    if(uniform && k) std::fill(threshold.begin(),threshold.end(),*std::min_element(threshold.begin(),threshold.end()));
    while(nr>=2) {
        i64 effort=0, budget=std::ceil(nt*(nr/2.0)*(1-a)/a);
        bool finished=true;
        for(int i=0;i<k && finished;++i) {
            Target trial;
            finished=backward(candidates[i],s,threshold[i]/2,inptr,pred,ptr,a,budget,effort,trial);
        }
        stats[0]+=effort;
        if(!finished) break;
        nr/=2;
        for(auto& x:threshold) x/=2;
    }
    std::vector<Target> targets(k);
    for(int i=0;i<k;++i)
        backward(candidates[i],s,threshold[i],inptr,pred,ptr,a,INT64_MAX,stats[1],targets[i]);
    Walks w{std::mt19937_64(seed),a,ptr,dst};
    std::vector<int> counts(n), touched;
    for(int trial=0;trial<repeats;++trial) {
        for(i64 j=0;j<nr;++j) {
            int v=w.end(s);
            if(counts[v]++==0) touched.push_back(v);
        }
        for(int i=0;i<k;++i) {
            double total=0;
            const Map& residual=targets[i].residue;
            if(touched.size()<residual.size()) {
                for(int v:touched) {
                    auto it=residual.find(v);
                    if(it!=residual.end()) total+=counts[v]*it->second;
                }
                stats[2]+=touched.size();
            } else {
                for(auto [v,mass]:residual) total+=counts[v]*mass;
                stats[2]+=residual.size();
            }
            values[trial*k+i]=targets[i].reserve+total/nr;
        }
        for(int v:touched) counts[v]=0;
        touched.clear();
    }
    stats[3]=w.steps; stats[4]=nr;
}

extern "C" i64 forward(int n,int s,double a,double threshold,const int* ptr,const int* dst,double* result) {
    std::vector<double> residual(n); residual[s]=1;
    std::deque<int> queue;
    if(1.0>(ptr[s+1]-ptr[s])*threshold) queue.push_back(s);
    i64 work=0;
    while(!queue.empty()) {
        int v=queue.front(); queue.pop_front();
        double mass=residual[v]; residual[v]=0;
        result[v]+=a*mass;
        double share=(1-a)*mass/(ptr[v+1]-ptr[v]);
        for(int j=ptr[v]; j<ptr[v+1];++j) {
            int u=dst[j]; double previous=residual[u]; residual[u]+=share;
            double cutoff=threshold*(ptr[u+1]-ptr[u]);
            if(previous<=cutoff && residual[u]>cutoff) queue.push_back(u);
            ++work;
        }
    }
    return work;
}

// Exact five-state CPU wavefront. Compiled separately without contraction.
// Each vector contains eight independent cells of one anti-diagonal.
#include <immintrin.h>
#include "muscle.h"
#include "avxpair.h"

namespace {
using V = __m256;
inline V splat(float x) { return _mm256_set1_ps(x); }
inline V load(const float *x) { return _mm256_loadu_ps(x); }
inline void put(float *x, V v) { _mm256_storeu_ps(x, v); }
inline V poly(float a, float b, float c, float d, __m256i index) {
    return _mm256_permutevar8x32_ps(_mm256_setr_ps(a,b,c,d,a,b,c,d),index);
}
inline V logadd(V a, V b) {
    // Match scoretype.h, including the finite LOG_ZERO sentinel.
    const V hi = _mm256_max_ps(a,b), lo = _mm256_min_ps(a,b);
    const V diff = hi-lo;
    const V valid = _mm256_andnot_ps(_mm256_cmp_ps(lo,splat(LOG_ZERO),_CMP_EQ_OQ),
                         _mm256_cmp_ps(diff,splat(LOG_UNDERFLOW_THRESHOLD),_CMP_LT_OQ));
    if (!_mm256_movemask_ps(valid)) return hi;
    const V x = _mm256_and_ps(valid, diff);
    const auto i1 = _mm256_castps_si256(_mm256_cmp_ps(x,splat(1.f),_CMP_GT_OQ));
    const auto i2 = _mm256_castps_si256(_mm256_cmp_ps(x,splat(2.5f),_CMP_GT_OQ));
    const auto i3 = _mm256_castps_si256(_mm256_cmp_ps(x,splat(4.5f),_CMP_GT_OQ));
    const auto idx = _mm256_sub_epi32(_mm256_setzero_si256(),_mm256_add_epi32(i1,_mm256_add_epi32(i2,i3)));
    const V c3 = poly(-0.009350833524763f,-0.014532321752540f,-0.004605031767994f,-0.000458661602210f,idx);
    const V c2 = poly(0.130659527668286f,0.139942324101744f,0.063427417320019f,0.009695946122598f,idx);
    const V c1 = poly(0.498799810682272f,0.495635523139337f,0.695956496475118f,0.930734667215156f,idx);
    const V c0 = poly(0.693203116424741f,0.692140569840976f,0.514272634594009f,0.168037164329057f,idx);
    return _mm256_blendv_ps(hi, ((c3*x+c2)*x+c1)*x+c0+lo, valid);
}
inline V sum5(V a,V b,V c,V d,V e) {
    return logadd(a,logadd(b,logadd(c,logadd(d,e))));
}
struct Plane { float *m,*ix,*jx,*iy,*jy; };
}

void DiagonalPair::Compute(const byte *x, unsigned m, const byte *y, unsigned n) {
#include "hmmscores.h"
    const size_t stride = size_t(m)+10;
    const int M = int(m), N = int(n);
    states.resize(15*stride);
    Plane ring[3];
    for (int i=0;i<3;++i) {
        float *v = states.data()+5*i*stride;
        ring[i] = {v,v+stride,v+2*stride,v+3*stride,v+4*stride};
    }
    // At (i,j), lane t uses x[i+t-1] and y[j-t-1]. Pad the
    // final partial vector. Boundary cells are always written last.
    xindex.assign(stride,0); yindex.assign(size_t(n)+10,0);
    ex.resize(stride); ey.resize(size_t(n)+10);
    for (int i=1;i<=M;++i) {
        ex[i]=InsScore[x[i-1]];
        xindex[i]=256*int(x[i-1]);
    }
    for (int j=1;j<=N;++j) {
        ey[N-j]=InsScore[y[j-1]];
        yindex[N-j]=int(y[j-1]);
    }
    base.resize(M+N+1);
    size_t count=1;
    for (int d=2;d<=M+N;++d) {
        const int first=std::max(1,d-N);
        base[d]=count-first;
        count+=std::min(M,d-1)-first+1+7;
    }
    match.resize(count);
    auto emission = [&](int i,int r) {
        const auto ix = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xindex.data()+i));
        const auto iy = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(yindex.data()+r));
        return _mm256_i32gather_ps(&MatchScore[0][0],_mm256_add_epi32(ix,iy),4);
    };
    const V mm=splat(tMM), mi=splat(tMI), mj=splat(tMJ), ii=splat(tII);
    const V jj=splat(tJJ), im=splat(tIM), jm=splat(tJM);
    for (int d=0;d<=M+N;++d) {
        const Plane &v=ring[d%3], &p=ring[(d+2)%3], &q=ring[(d+1)%3];
        for (int i=std::max(1,d-N);i<=std::min(M,d-1);i+=8) {
            const int r=N-d+i;
            const V ax=load(&ex[i]),ay=load(&ey[r]);
            V a=sum5(load(q.m+i-1)+mm,load(q.ix+i-1)+im,load(q.jx+i-1)+jm,
                     load(q.iy+i-1)+im,load(q.jy+i-1)+jm)+emission(i,r);
            if (d==2) a=splat(tSM + MatchScore[x[0]][y[0]]);
            put(v.m+i,a); put(&match[base[d]+i],a);
            const V u=load(p.m+i-1), l=load(p.m+i);
            put(v.ix+i,logadd(load(p.ix+i-1)+ii,u+mi)+ax);
            put(v.jx+i,logadd(load(p.jx+i-1)+jj,u+mj)+ax);
            put(v.iy+i,logadd(load(p.iy+i)+ii,l+mi)+ay);
            put(v.jy+i,logadd(load(p.jy+i)+jj,l+mj)+ay);
        }
        if (d<=M) {
            v.m[d]=v.iy[d]=v.jy[d]=LOG_ZERO;
            v.ix[d]=!d ? LOG_ZERO : (d==1?tSI:p.ix[d-1]+tII)+ex[d];
            v.jx[d]=!d ? LOG_ZERO : (d==1?tSJ:p.jx[d-1]+tJJ)+ex[d];
        }
        if (d<=N) {
            v.m[0]=v.ix[0]=v.jx[0]=LOG_ZERO;
            v.iy[0]=!d ? LOG_ZERO : (d==1?tSI:p.iy[0]+tII)+ey[N-d];
            v.jy[0]=!d ? LOG_ZERO : (d==1?tSJ:p.jy[0]+tJJ)+ey[N-d];
        }
    }
    const auto &last=ring[(M+N)%3];
    float z=LOG_ZERO;
    LOG_PLUS_EQUALS(z,last.m[M]+tSM);
    LOG_PLUS_EQUALS(z,last.ix[M]+tSI);
    LOG_PLUS_EQUALS(z,last.iy[M]+tSI);
    LOG_PLUS_EQUALS(z,last.jx[M]+tSJ);
    LOG_PLUS_EQUALS(z,last.jy[M]+tSJ);
    for (int d=M+N;d>=2;--d) {
        const Plane &v=ring[d%3], &p=ring[(d+1)%3], &q=ring[(d+2)%3];
        for (int i=std::max(1,d-N+1);i<=std::min(M-1,d-1);i+=8) {
            const int r=N-d+i-1;
            const V ax=load(&ex[i+1]),ay=load(&ey[r]);
            const V a=load(q.m+i+1)+emission(i+1,r);
            const V b=load(p.ix+i+1)+ax,c=load(p.jx+i+1)+ax;
            const V e=load(p.iy+i)+ay,f=load(p.jy+i)+ay;
            put(v.m+i,sum5(mm+a,mi+b,mj+c,mi+e,mj+f));
            put(v.ix+i,logadd(ii+b,im+a)); put(v.jx+i,logadd(jj+c,jm+a));
            put(v.iy+i,logadd(ii+e,im+a)); put(v.jy+i,logadd(jj+f,jm+a));
        }
        if (d==M+N) {
            v.m[M]=tSM;
            v.ix[M]=v.iy[M]=tSI;
            v.jx[M]=v.jy[M]=tSJ;
        } else {
            if (d>N) {
                const int i=d-N;
                const float a=p.ix[i+1]+ex[i+1], b=p.jx[i+1]+ex[i+1];
                v.m[i]=LOG_ADD(tMI+a,tMJ+b);
                v.ix[i]=tII+a; v.jx[i]=tJJ+b;
                v.iy[i]=v.jy[i]=LOG_ZERO;
            }
            if (d>M) {
                const float a=p.iy[M]+ey[N-d+M-1], b=p.jy[M]+ey[N-d+M-1];
                v.m[M]=LOG_ADD(tMI+a,tMJ+b);
                v.iy[M]=tII+a; v.jy[M]=tJJ+b;
                v.ix[M]=v.jx[M]=LOG_ZERO;
            }
        }
        for(int i=std::max(1,d-N);i<=std::min(M,d-1);i+=8) {
            float *f=&match[base[d]+i];
            put(f,(load(f)+load(v.m+i))-splat(z));
        }
    }
}

namespace {
// One stripe covers eight successive destination columns. Missing entries
// have exactly zero weight. Keep extra stripes only when a row spans >8
// columns. No horizontal sums, no FMA, no change to the (z,k) order.
struct Stripe {
    uint32_t start = UINT32_MAX;
    uint32_t next = 0;
    float weight[8] = {};
};
struct Panel {
    std::vector<Stripe> data;
    void Build(const MySparseMx &src, bool transpose, std::vector<uint> &tail) {
        const uint rows = transpose ? src.m_LY : src.m_LX;
        data.clear();
        data.resize(rows);
        tail.resize(rows);
        for (uint i=0;i<rows;++i) tail[i]=i;
        for (uint i=0;i<src.m_LX;++i) {
            for (uint p=src.m_Offsets[i];p<src.m_Offsets[i+1];++p) {
                const uint j=src.GetCol_Offset(p);
                const uint k=transpose ? j : i;
                const uint col=transpose ? i : j;
                uint &slot=tail[k];
                if (data[slot].start == UINT32_MAX)
                    data[slot].start=col;
                else if (col-data[slot].start >= 8) {
                    data[slot].next=uint(data.size());
                    slot=uint(data.size());
                    data.emplace_back();
                    data[slot].start=col;
                }
                data[slot].weight[col-data[slot].start]=src.GetProb_Offset(p);
            }
        }
        for (auto &s : data)
            if (s.start == UINT32_MAX) s.start=0;
    }
};
template<bool Reverse>
void AccumulateRows(float *out, size_t stride, const Stripe *stripes,
                    const MySparseMx &mx, const MySparseMx &entries) {
    for (uint k=0;k<entries.m_LX;++k) {
        uint t=k;
        for (;;) {
            const auto &s=stripes[t];
            float *base=out+s.start;
            const V weights=load(s.weight);
            for (uint p=entries.m_Offsets[k]; p<entries.m_Offsets[k+1]; ++p) {
                const uint idx=entries.GetCol_Offset(p);
                const uint i=Reverse ? idx >> 16 : idx;
                const float a=mx.GetProb_Offset(Reverse ? idx & UINT16_MAX : p);
                float *dst=base+stride*i;
                put(dst, load(dst)+weights*splat(a));
            }
            if (!s.next) break;
            t=s.next;
        }
    }
}
}

void VectorConsistencyForY(MPCFlat &msa, unsigned y) {
    const uint n=msa.GetSeqCount(), ly=msa.GetSeqLength(y);
    const size_t stride=size_t(ly)+7;
    std::vector<Panel> panels(n);
    std::vector<uint> tail;
    for (uint z=0;z<n;++z) {
        if (z==y) continue;
        const uint id=msa.GetPairIndex(std::min(z,y), std::max(z,y));
        panels[z].Build(msa.GetSparsePost(id), z>y, tail);
    }
    std::vector<float> out;
    for (uint x=0;x<y;++x) {
        const uint xy=msa.GetPairIndex(x,y);
        const auto &old=msa.GetSparsePost(xy);
        const uint lx=old.m_LX;
        out.assign(stride*lx,0.0f);
        for (uint i=0;i<lx;++i)
            for (uint p=old.m_Offsets[i];p<old.m_Offsets[i+1];++p)
                out[i*stride+old.GetCol_Offset(p)]=2.0f*old.GetProb_Offset(p);
        for (uint z=0;z<x;++z) {
            const auto &zx=msa.GetSparsePost(msa.GetPairIndex(z,x));
            AccumulateRows<false>(out.data(),stride,panels[z].data.data(),zx,zx);
        }
        for (uint z=x+1;z<n;++z) {
            if (z==y) continue;
            const auto id=msa.GetPairIndex(x,z);
            AccumulateRows<true>(out.data(),stride,panels[z].data.data(),
                                  msa.GetSparsePost(id),msa.GetUpdatedSparsePost(id));
        }
        auto &dst=msa.GetUpdatedSparsePost(xy);
        for (uint i=0;i<lx;++i)
            for (uint p=old.m_Offsets[i];p<old.m_Offsets[i+1];++p)
                dst.SetProb_Offset(p,out[i*stride+old.GetCol_Offset(p)]/float(n));
    }
}

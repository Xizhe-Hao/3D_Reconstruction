// Project calibrated depth onto four vertical faces in 4 mm bins.
#include <array>
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <vector>
using Bucket=std::vector<double>;
constexpr int cells=4*11*49;
extern "C" void measure(const uint16_t* raw,const double* k,const double* bb,double h,float* out){
    static thread_local std::array<Bucket,cells> bins;
    for(auto& b:bins)b.clear();
    constexpr int W=1280,H=720;
    for(int v=0;v<H;v+=2){
        double a[3],r=(v-k[3])/k[1];for(int j=0;j<3;j++)a[j]=r*k[9+j]+k[12+j];
        for(int u=0;u<W;u+=2){
            const auto p=raw+v*W+u;
            if(!*p)continue;
            double d=*p*k[4]+k[5],t=(u-k[2])/k[0];
            double z=(t*k[8]+a[2])*d+k[17];
            if(z<=h-48||z>=h-4)continue;
            double x=(t*k[6]+a[0])*d+k[15],y=(t*k[7]+a[1])*d+k[16];
            if(std::abs(x)>=115||std::abs(y)>=115)continue;
            if(std::max(std::abs(x),std::abs(y))<40)continue;
            unsigned lo=*p,hi=*p;
            for(int j=(v?-1:0);j<=1;j++)for(int i=(u?-1:0);i<=1;i++){
                unsigned value=p[j*W+i];lo=std::min(lo,value);hi=std::max(hi,value);
            }
            if((hi-lo)*40>=*p)continue;
            int level=int((h-z-4)/4);
            for(int face=0;face<4;++face){
                const double across=face<2?x:y, along=face<2?y:x;
                const int side=face<2?2:0;
                if(std::abs(across-bb[face])>15||std::abs(along)>=98
                   ||along<bb[side]+8||along>bb[side+1]-8)continue;
                const int bin=int((along+98)/4);
                if(level>=0&&level<11&&bin>=0&&bin<49)
                    bins[(face*11+level)*49+bin].push_back(across);
            }
        }
    }
    for(int i=0;i<cells;i++){
        auto& q=bins[i];int n=int(q.size());out[i]=NAN;
        if(n<5)continue;
        auto m=q.begin()+n/2;
        std::nth_element(q.begin(),m,q.end());
        out[i]=*m;
    }
}

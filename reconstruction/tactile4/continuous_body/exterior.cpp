// Match the 4 mm/28 strip reference in foam/body_data.py.
#include <array>
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <vector>
using Bucket=std::vector<double>;
constexpr int cells=51*51;
extern "C" void measure(const uint16_t* raw,const double* k,const double* bb,double h,float* out){
    static thread_local std::array<Bucket,cells+28> bins;
    for(auto& b:bins)b.clear();
    constexpr int W=1280,H=720;
    for(int v=0;v<H;v+=2){
        double a[3],r=(v-k[3])/k[1];for(int j=0;j<3;j++)a[j]=r*k[9+j]+k[12+j];
        for(int u=0;u<W;u+=2){
            const auto p=raw+v*W+u;
            if(!*p)continue;
            double d=*p*k[4]+k[5],t=(u-k[2])/k[0];
            double z=(t*k[8]+a[2])*d+k[17];
            if(z<=h-32||z>=h+5)continue;
            double x=(t*k[6]+a[0])*d+k[15],y=(t*k[7]+a[1])*d+k[16];
            if(std::abs(x)>=102||std::abs(y)>=102)continue;
            unsigned lo=*p,hi=*p;
            for(int j=(v?-1:0);j<=1;j++)for(int i=(u?-1:0);i<=1;i++){
                unsigned value=p[j*W+i];lo=std::min(lo,value);hi=std::max(hi,value);
            }
            if((hi-lo)*40>=*p)continue;
            if(std::max(std::abs(x),std::abs(y))>45)
                bins[int(std::nearbyint((y+100)/4))*51+int(std::nearbyint((x+100)/4))].push_back(z);
            if(z>=h-3||z<=h-31)continue;
            for(int side=0;side<4;side++){
                double across=side<2?x:y,along=side<2?y:x;
                if(std::abs(across-bb[side])>=14||std::abs(along)>=42)continue;
                int strip=int((along+42)/12);
                if(strip<7&&std::abs(along+36-strip*12)<6)
                    bins[cells+7*side+strip].push_back(side%2?across:-across);
            }
        }
    }
    for(int i=0;i<cells+28;i++){
        auto& q=bins[i];int n=int(q.size());out[i]=NAN;
        if(n<(i<cells?5:12))continue;
        double idx=i<cells?double(n/2):.94*(n-1);
        auto m=q.begin()+int(idx);std::nth_element(q.begin(),m,q.end());
        double s=*m;
        if(idx>int(idx))s+=(*std::min_element(m+1,q.end())-s)*(idx-int(idx));
        out[i]=s;
    }
}

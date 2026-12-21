// Fast path for the rig's 16-bit grayscale Sub-filter PNGs; other layouts use OpenCV.
#include <libdeflate.h>
#include <immintrin.h>
#include <array>
#include <algorithm>
#include <vector>
#include <cmath>
#include <cstdint>
#include <cstring>
namespace {
constexpr int W=1280,H=720,C=2025;
struct Scratch{
    std::vector<unsigned char> data,packed;
    std::array<std::vector<float>,C> buckets;
    libdeflate_decompressor* dec=libdeflate_alloc_decompressor();
    Scratch():data(H*(1+2*W)){}
    ~Scratch(){libdeflate_free_decompressor(dec);}
};
thread_local Scratch s;
uint32_t big(const uint8_t*p){uint32_t a;memcpy(&a,p,4);return __builtin_bswap32(a);}
float med(float* v,int n){
    for(int i=1;i<n;i++)for(int j=i;j>0&&v[j]<v[j-1];--j)std::swap(v[j],v[j-1]);
    return (v[n/2]+v[(n-1)/2])*.5f;
}
}
extern "C" int decode(const uint8_t*b,size_t n,uint16_t* dest){
    if(n<42||big(b)!=0x89504e47||big(b+16)!=W||big(b+20)!=H||b[24]!=16||b[25]!=0||b[28])return -1;
    auto& z=s.packed;z.clear();
    for(size_t i=8;i+12<=n;){
        size_t l=big(b+i);
        if(i+12+l>n)return -2;
        if(big(b+i+4)==0x49444154)z.insert(z.end(),b+i+8,b+i+8+l);
        i+=l+12;
    }
    if(!s.dec||z.empty()||libdeflate_zlib_decompress(s.dec,z.data(),z.size(),s.data.data(),s.data.size(),nullptr))return -3;
    for(int y=0;y<H;y++){
        auto* src=s.data.data()+y*(1+2*W);
        if(*src++!=1)return -4;
        __m128i last=_mm_setzero_si128();
        for(int x=0;x<W;x+=8){
            __m128i v=_mm_loadu_si128((const __m128i*)(src+2*x));
            v=_mm_add_epi8(v,_mm_slli_si128(v,2));
            v=_mm_add_epi8(v,_mm_slli_si128(v,4));
            v=_mm_add_epi8(v,_mm_slli_si128(v,8));
            v=_mm_add_epi8(v,last);
            last=_mm_set1_epi16(_mm_extract_epi16(v,7));
            _mm_storeu_si128((__m128i*)(dest+y*W+x),_mm_or_si128(_mm_srli_epi16(v,8),_mm_slli_epi16(v,8)));
        }
    }
    return 0;
}
extern "C" void project_mm(const uint16_t*raw,const double* k,float* result){
    auto& b=s.buckets; for(auto& q:b)q.clear();
    for(int v=0;v<H;v+=2){
        double a[3],r=(v-k[3])/k[1];for(int j=0;j<3;j++)a[j]=r*k[9+j]+k[12+j];
        for(int u=0;u<W;u+=2){
            const uint16_t* p=raw+v*W+u;
            if(!*p)continue;
            double d=*p*k[4]+k[5],t=(u-k[2])/k[0];
            double z=(t*k[8]+a[2])*d+k[17];
            if(z<=k[18]||z>=k[19])continue;
            double x=(t*k[6]+a[0])*d+k[15],y=(t*k[7]+a[1])*d+k[16];
            if(std::abs(x)>=45||std::abs(y)>=45)continue;
            unsigned lo=*p,hi=*p;
            for(int j=(v?-1:0);j<=1;j++)for(int i=(u?-1:0);i<=1;i++){
                unsigned value=p[j*W+i];lo=std::min(lo,value);hi=std::max(hi,value);
            }
            if((hi-lo)*40>=*p)continue;
            b[int((y+45)*.5)*45+int((x+45)*.5)].push_back(z);
        }
    }
    for(int i=0;i<C;i++){
        auto& q=b[i];result[i]=NAN;
        if(q.size()>=3){
            auto m=q.begin()+q.size()/2;std::nth_element(q.begin(),m,q.end());
            result[i]=*m;
        }
    }
}
extern "C" void fuse4(const float*drop,int n,float*out,uint8_t*bits){
    for(int t=0;t<n;t++)for(int i=0;i<C;i++){
        int p=t*C+i;
        float v[4];int m=0;
        for(int k=0;k<4;k++){float a=drop[k*n*C+p];if(std::isfinite(a))v[m++]=a;}
        out[p]=NAN;bits[p]=0;
        if(m<2)continue;
        float mid=med(v,m);int cnt=0,mask=0;
        for(int k=0;k<4;k++){
            float a=drop[k*n*C+p];if(a>=-2&&std::abs(a-mid)<=1.5){mask|=1<<k;v[cnt++]=a;}
        }
        if(cnt>=2){out[p]=med(v,cnt);bits[p]=mask;}
    }
}

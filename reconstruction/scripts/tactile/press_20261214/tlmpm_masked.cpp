// Quasi-static total Lagrangian material points on a reference grid.
// From reconstruction/tactile4/foam/tlmpm.cpp (tag foam-web-04), with one change for press_20261214: the driven top nodes are
// given by `mask` (one flag per top node) instead of the fixed 88 mm square, so a rigid indenter footprint can drive the block.
// Also allows a slightly negative Poisson ratio, as fitted there.
// Coordinates are in mm. x and y run along the film, z is up.
// Use normalized Young modulus and pseudo-time for the displacement solve.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
struct V {
    double x=0,y=0,z=0;
    V operator+(V b) const{return {x+b.x,y+b.y,z+b.z};}
    V operator-(V b) const{return {x-b.x,y-b.y,z-b.z};}
    V operator*(double s) const{return {x*s,y*s,z*s};}
    double dot(V b) const{return x*b.x+y*b.y+z*b.z;}
    V cross(V b) const{return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
};
struct Particle {
    int base;
    double volume;
    V grad[8];
};
struct Node {
    V u,v,f;
    double mass=0;
    int fixed=0;
};
extern "C" double solve(int nx,int ny,int nz,const double* x,const double* y,const double* z,
     int frames,const double* input,double* output,double nu,int steps,const unsigned char* mask) {
    const int plane=nx*ny,N=plane*nz;
    if(nx<2||ny<2||nz<2||nu<-.4||nu>=.45||steps<1)return -1;
    const double mu=.5/(1+nu), lambda=2*mu*nu/(1-2*nu);
    int off[8]={0,1,nx,nx+1,plane,plane+1,plane+nx,plane+nx+1};
    std::vector<Node> grid(N);
    std::vector<Particle> points;
    double h=1e9;
    for(int k=0;k<nz;k++)for(int j=0;j<ny;j++)for(int i=0;i<nx;i++){
        int id=k*plane+j*nx+i;
        if(!k)grid[id].fixed=1;
        if(k==nz-1&&mask[j*nx+i])grid[id].fixed=2;
        if(i+1==nx||j+1==ny||k+1==nz)continue;
        double a=x[i+1]-x[i],b=y[j+1]-y[j],c=z[k+1]-z[k];
        h=std::min({h,a,b,c});
        // Eight material points per cell, mass lumped to reference nodes.
        for(int r=0;r<8;r++){
            Particle p; p.base=id;p.volume=a*b*c/8;
            const double g=1/std::sqrt(3.);
            for(int m=0;m<8;m++){
                const double sx=(m&1)?1:-1,sy=(m&2)?1:-1,sz=(m&4)?1:-1;
                double X=(1+sx*((r&1)?g:-g))*.5,Y=(1+sy*((r&2)?g:-g))*.5,Z=(1+sz*((r&4)?g:-g))*.5;
                p.grad[m]={sx*Y*Z/a,sy*X*Z/b,sz*X*Y/c};
                grid[id+off[m]].mass+=p.volume*X*Y*Z;
            }
            points.push_back(p);
        }
    }
    if(h<=0)return -1;
    double minJ=1;
    const double dt=.15*h;      // half the original step: a sharp punch edge needs it
    for(int frame=0;frame<frames;frame++){
        const int count=steps;
        for(int step=1;step<=count;step++){
            for(int id=0;id<N;id++){
                auto& nd=grid[id];nd.f={};
                if(nd.fixed==2){
                    int t=frame*plane+id%plane;
                    double before=frame?input[t-plane]:0.;if(frame==0&&step==1){nd.v={};}
                    nd.u.z=-before-(input[t]-before)*std::min(1.,step/(.65*count));
                }
            }
            for(const auto& p:points){
                auto* nodes=grid.data()+p.base;
                V a{1,0,0}, b{0,1,0}, c{0,0,1};
                for(int i=0;i<8;i++){
                    V u=nodes[off[i]].u,d=p.grad[i];
                    a=a+u*d.x;b=b+u*d.y;c=c+u*d.z;
                }
                // Columns of F and cofactor(F). Compressible Neo-Hookean Piola stress.
                V A=b.cross(c), B=c.cross(a), C=a.cross(b);
                const double J=a.dot(A);
                if(!(J>.004&&J<8))return -2;
                minJ=std::min(J,minJ);
                double factor=(lambda*std::log(J)-mu)/J;
                a=(a*mu+A*factor)*p.volume;
                b=(b*mu+B*factor)*p.volume;
                c=(c*mu+C*factor)*p.volume;
                for(int i=0;i<8;i++){
                    V d=p.grad[i];
                    auto& node=nodes[off[i]];
                    node.f=node.f-(a*d.x+b*d.y+c*d.z);
                }
            }
            for(auto& nd:grid)if(!nd.fixed){
                nd.v=nd.v*.85+nd.f*(dt/nd.mass);
                nd.u=nd.u+nd.v*dt;
            }
        }
        for(int id=0;id<N;id++){
            V v=grid[id].u;
            double* out=output+3*(frame*N+id);
            out[0]=v.x;out[1]=v.y;out[2]=v.z;
        }
    }
    return minJ;
}

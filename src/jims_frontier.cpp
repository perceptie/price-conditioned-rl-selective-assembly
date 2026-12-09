// Non-dominance against every feasible design within each common shift bootstrap sample.
#include <cmath>
#include <cstdint>
extern "C" void frontier_flags(int batches,int points,int dims,const double* data,std::uint8_t* flags){
    for(int b=0;b<batches;b++){
        const double* start=data+b*points*dims;
        for(int i=0;i<points;i++){
            const double* x=start+i*dims;
            bool keep=true;
            for(int d=0;d<dims;d++)keep=keep&&std::isfinite(x[d]);
            for(int j=0;j<points&&keep;j++){
                if(j==i)continue;
                const double* y=start+j*dims;
                bool weak=true,strict=false;
                for(int d=0;d<dims&&weak;d++){
                    weak=std::isfinite(y[d])&&y[d]<=x[d];
                    strict=strict||y[d]<x[d];
                }
                if(weak&&strict)keep=false;
            }
            flags[b*points+i]=keep;
        }
    }
}

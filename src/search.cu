// One block per pair of rows. Launch with exactly 256 threads.
extern "C" __global__ void scores(const float* a,const float* b,float* out,
                                 int n,int d,int cosine) {
    int i=blockIdx.x, t=threadIdx.x;
    const float *x=a+(i/n)*d, *y=b+(i%n)*d;
    float p=0,u=0,v=0;
    for(int j=t;j<d;j+=256){
        float r=x[j],s=y[j];
        p+=r*s;
        if(cosine){u+=r*r;v+=s*s;}
    }
    __shared__ float P[256],U[256],V[256];
    P[t]=p; U[t]=u; V[t]=v;
    __syncthreads();
    for(int k=128;k;k/=2){
        if(t<k){P[t]+=P[t+k];U[t]+=U[t+k];V[t]+=V[t+k];}
        __syncthreads();
    }
    if(!t) out[i]=cosine ? (U[0] && V[0] ? P[0]/sqrtf(U[0]*V[0]) : 0.f) : P[0];
}

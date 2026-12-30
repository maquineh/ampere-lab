// First pass reads dense scores, second pass merges sorted tile winners.
// Order is descending by score, then ascending by original row.
extern "C" __global__ void rank_rows(const float *scores, const int *ids,
    float *values, int *indices, int n, int k, int mode, int stride) {
    bool merge = mode == 1;
    int t=threadIdx.x, row=blockIdx.y, tile=blockIdx.x;
    int start=merge?0:tile*2048, end=merge?n:min(n,start+2048);
    int dst=(row*gridDim.x+tile)*k;
    __shared__ float v[256];
    __shared__ int id[256];
    float last=1.e30f;
    int previous=-1;
    for(int r=0;r<k;++r){
        float best=-1.e30f;
        int winner=2147483647;
        for(int j=start+t;j<end;j+=256){
            int pos = mode == 2 ? ids[j] : j;
            float x = scores[row*stride + pos];
            int i = merge ? ids[row*n+j] : pos;
            if(i==2147483647 || x>last || (x==last && i<=previous)) continue;
            if(x>best || (x==best && i<winner)){best=x;winner=i;}
        }
        v[t]=best; id[t]=winner;
        __syncthreads();
        for(int s=128;s;s>>=1){
            if(t<s && (v[t+s]>v[t] || (v[t+s]==v[t] && id[t+s]<id[t]))){
                v[t]=v[t+s]; id[t]=id[t+s];
            }
            __syncthreads();
        }
        last=v[0];previous=id[0];
        if(!t){values[dst+r]=last;indices[dst+r]=previous;}
        __syncthreads();
    }
}

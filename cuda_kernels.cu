#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <atomic>
#include <vector>
#include <algorithm>

#if defined(_WIN32)
#define VERTYSHKA_EXPORT __declspec(dllexport)
#else
#define VERTYSHKA_EXPORT __attribute__((visibility("default")))
#endif

namespace {
// Count explicit transfers made by this library. CUDA library internals are opaque.
std::atomic<uint64_t> copy_h2d_bytes{0}, copy_d2h_bytes{0};
std::atomic<uint64_t> copy_h2d_calls{0}, copy_d2h_calls{0}, sync_calls{0};
cudaError_t tracked_copy(void* dst, const void* src, size_t bytes,
                         cudaMemcpyKind kind, cudaStream_t stream) {
    cudaError_t e = cudaMemcpyAsync(dst, src, bytes, kind, stream);
    if (e == cudaSuccess) {
        if (kind == cudaMemcpyHostToDevice) { copy_h2d_bytes += bytes; ++copy_h2d_calls; }
        if (kind == cudaMemcpyDeviceToHost) { copy_d2h_bytes += bytes; ++copy_d2h_calls; }
    }
    return e;
}
cudaError_t tracked_sync(cudaStream_t stream) {
    ++sync_calls;
    return cudaStreamSynchronize(stream);
}
#define cudaMemcpyAsync tracked_copy
#define cudaStreamSynchronize tracked_sync
constexpr int THREADS = 256;
constexpr int WARP = 32;
constexpr int WARPS = THREADS / WARP;

float* fb[12] = {};
size_t fc[12] = {};
int* ib = nullptr;
size_t ic = 0;
cudaStream_t stream = nullptr;
std::mutex gate;

int ensure_stream() {
    if (stream) return 0;
    return (int)cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
}
int ensure_f(int id, size_t n) {
    if (id < 0 || id >= 12) return (int)cudaErrorInvalidValue;
    if (fc[id] >= n) return 0;
    if (fb[id]) { cudaFree(fb[id]); fb[id] = nullptr; fc[id] = 0; }
    cudaError_t e = cudaMalloc((void**)&fb[id], n * sizeof(float));
    if (e != cudaSuccess) return (int)e;
    fc[id] = n;
    return 0;
}
int ensure_i(size_t n) {
    if (ic >= n) return 0;
    if (ib) { cudaFree(ib); ib = nullptr; ic = 0; }
    cudaError_t e = cudaMalloc((void**)&ib, n * sizeof(int));
    if (e != cudaSuccess) return (int)e;
    ic = n;
    return 0;
}
int h2d(int id, const float* p, size_t n) {
    int e = ensure_f(id, n); if (e) return e;
    if (n && !p) return (int)cudaErrorInvalidValue;
    return (int)cudaMemcpyAsync(fb[id], p, n*sizeof(float), cudaMemcpyHostToDevice, stream);
}
int d2h(float* p, int id, size_t n) {
    if (n && !p) return (int)cudaErrorInvalidValue;
    return (int)cudaMemcpyAsync(p, fb[id], n*sizeof(float), cudaMemcpyDeviceToHost, stream);
}
int finish() {
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return (int)e;
    return (int)cudaStreamSynchronize(stream);
}

__device__ float warp_sum(float x) {
    for (int delta = 16; delta > 0; delta >>= 1)
        x += __shfl_down_sync(0xffffffffu, x, delta);
    return x;
}

__global__ void rmsnorm_kernel(const float* x, const float* gamma, float* hat,
    float* rstd, float* y, int rows, int dim, float eps) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    if (row >= rows) return;
    __shared__ float sums[THREADS];
    float sum = 0.0f;
    const float* xr = x + (size_t)row * dim;
    for (int d = tid; d < dim; d += blockDim.x) sum += xr[d] * xr[d];
    sums[tid] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) sums[tid] += sums[tid + stride];
        __syncthreads();
    }
    float inv = rsqrtf(sums[0] / (float)dim + eps);
    if (tid == 0) rstd[row] = inv;
    for (int d = tid; d < dim; d += blockDim.x) {
        float h = xr[d] * inv;
        hat[(size_t)row * dim + d] = h;
        y[(size_t)row * dim + d] = h * gamma[d];
    }
}

__global__ void rmsnorm_dx_kernel(const float* gamma, const float* hat,
    const float* rstd, const float* dy, float* dx, int rows, int dim) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    if (row >= rows) return;
    __shared__ float sums[THREADS];
    float sum = 0.0f;
    size_t base = (size_t)row * dim;
    for (int d = tid; d < dim; d += blockDim.x)
        sum += dy[base+d] * gamma[d] * hat[base+d];
    sums[tid] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) sums[tid] += sums[tid + stride];
        __syncthreads();
    }
    float mean = sums[0] / (float)dim;
    float inv = rstd[row];
    for (int d = tid; d < dim; d += blockDim.x) {
        float dh = dy[base+d] * gamma[d];
        dx[base+d] += inv * (dh - hat[base+d] * mean);
    }
}

__global__ void rmsnorm_dgamma_kernel(const float* hat, const float* dy,
    float* grad, int rows, int dim) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dim) return;
    float sum = 0.0f;
    for (int row = 0; row < rows; ++row) {
        size_t i = (size_t)row * dim + d;
        sum += dy[i] * hat[i];
    }
    grad[d] += sum;
}

__global__ void rope_kernel(const float* x, const float* table, float* y,
    int tokens, int heads, int dim, float sign) {
    int half = dim / 2;
    size_t total = (size_t)tokens * heads * half;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int d = (int)(idx % half);
    size_t row = idx / half;
    int token = (int)(row / heads);
    size_t base = row * dim;
    float c = table[((size_t)token * half + d) * 2];
    float s = table[((size_t)token * half + d) * 2 + 1];
    float a = x[base + d];
    float b = x[base + d + half];
    // Match the Rust CPU reference: both rotated components use cos/sin.
    y[base + d] = a*c - sign*s*b;
    y[base + d + half] = sign*s*a + c*b;
}

__global__ void cross_entropy_kernel(const float* logits, const int* targets,
    const float* mask, float* dl, float* row_loss, int rows, int vocab,
    float active, float weight) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    if (row >= rows) return;
    __shared__ float scratch[THREADS];
    float m = mask[row];
    size_t base = (size_t)row * vocab;
    if (m <= 0.0f || active <= 0.0f) {
        for (int j = tid; j < vocab; j += blockDim.x) dl[base+j] = 0.0f;
        if (tid == 0) row_loss[row] = 0.0f;
        return;
    }
    const float* src = logits + base;
    float mx = -3.402823466e+38F;
    for (int j = tid; j < vocab; j += blockDim.x) mx = fmaxf(mx, src[j]);
    scratch[tid] = mx;
    __syncthreads();
    for (int stride = blockDim.x/2; stride > 0; stride >>= 1) {
        if (tid < stride) scratch[tid] = fmaxf(scratch[tid], scratch[tid+stride]);
        __syncthreads();
    }
    mx = scratch[0];
    float sum = 0.0f;
    for (int j = tid; j < vocab; j += blockDim.x) sum += expf(src[j] - mx);
    scratch[tid] = sum;
    __syncthreads();
    for (int stride = blockDim.x/2; stride > 0; stride >>= 1) {
        if (tid < stride) scratch[tid] += scratch[tid+stride];
        __syncthreads();
    }
    sum = scratch[0];
    int target = targets[row];
    // p is already normalized; only scale by the row mask and active-token count.
    // Dividing scale by sum here as well would normalize the softmax gradient twice.
    float scale = weight * m / active;
    for (int j = tid; j < vocab; j += blockDim.x) {
        float p = expf(src[j] - mx) / sum;
        dl[base+j] = scale * p - ((j == target) ? weight*m/active : 0.0f);
    }
    if (tid == 0) row_loss[row] = m * (mx + logf(sum) - src[target]);
}

__global__ void causal_softmax_kernel(float* scores, int rows, int seq, float scale) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    if (row >= rows) return;
    int valid = row % seq + 1;
    size_t base = (size_t)row * seq;
    __shared__ float scratch[THREADS];
    float mx = -3.402823466e+38F;
    for (int j = tid; j < valid; j += blockDim.x)
        mx = fmaxf(mx, scores[base+j] * scale);
    scratch[tid] = mx;
    __syncthreads();
    for (int stride = blockDim.x/2; stride > 0; stride >>= 1) {
        if (tid < stride) scratch[tid] = fmaxf(scratch[tid], scratch[tid+stride]);
        __syncthreads();
    }
    mx = scratch[0];
    float sum = 0.0f;
    for (int j = tid; j < valid; j += blockDim.x)
        sum += expf(scores[base+j] * scale - mx);
    scratch[tid] = sum;
    __syncthreads();
    for (int stride = blockDim.x/2; stride > 0; stride >>= 1) {
        if (tid < stride) scratch[tid] += scratch[tid+stride];
        __syncthreads();
    }
    sum = scratch[0];
    // Causal masking must write the entire row: masked future positions are
    // consumed by the following P*V GEMM and must be exactly zero, not stale QK scores.
    for (int j = tid; j < seq; j += blockDim.x) {
        scores[base+j] = (j < valid)
            ? expf(scores[base+j] * scale - mx) / sum
            : 0.0f;
    }
}

__global__ void attention_softmax_backward_kernel(const float* prob,
    const float* dscore, float* ds, int rows, int seq, float scale) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    if (row >= rows) return;
    int valid = row % seq + 1;
    size_t base = (size_t)row * seq;
    __shared__ float scratch[THREADS];
    float sum = 0.0f;
    for (int j = tid; j < valid; j += blockDim.x)
        sum += prob[base+j] * dscore[base+j];
    scratch[tid] = sum;
    __syncthreads();
    for (int stride = blockDim.x/2; stride > 0; stride >>= 1) {
        if (tid < stride) scratch[tid] += scratch[tid+stride];
        __syncthreads();
    }
    float mean = scratch[0];
    for (int j = tid; j < valid; j += blockDim.x)
        ds[base+j] = prob[base+j] * (dscore[base+j] - mean) * scale;
    // Causal future slots must not retain raw dScore values when ds aliases dScore.
    for (int j = valid + tid; j < seq; j += blockDim.x)
        ds[base+j] = 0.0f;
}

__global__ void swiglu_forward_kernel(const float* gate, const float* up,
    float* act, size_t n, float clamp_value) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = fminf(clamp_value, fmaxf(-clamp_value, gate[i]));
    float u = fminf(clamp_value, fmaxf(-clamp_value, up[i]));
    act[i] = x * (1.0f / (1.0f + expf(-x))) * u;
}

__global__ void split_gate_up_kernel(const float* packed, float* gate, float* up,
    int rows, int width) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t n = (size_t)rows * width;
    if (i >= n) return;
    int row = (int)(i / width);
    int col = (int)(i % width);
    gate[i] = packed[(size_t)row * (2 * width) + col];
    up[i] = packed[(size_t)row * (2 * width) + width + col];
}

__global__ void swiglu_backward_kernel(const float* dact, const float* gate,
    const float* up, float* dgate, float* dup, size_t n, float clamp_value) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float raw = gate[i];
    float x = fminf(clamp_value, fmaxf(-clamp_value, raw));
    float u = fminf(clamp_value, fmaxf(-clamp_value, up[i]));
    float sig = 1.0f / (1.0f + expf(-x));
    dup[i] = (fabsf(up[i]) < clamp_value) ? dact[i] * x * sig : 0.0f;
    dgate[i] = (fabsf(raw) < clamp_value)
        ? dact[i] * u * sig * (1.0f + x * (1.0f - sig)) : 0.0f;
}

__global__ void local_attention_forward_kernel(const float* q, const float* k,
    const float* v, float* att, float* ao, int t, int heads, int kv_heads,
    int dim, int block, int window, float scale) {
    int row = blockIdx.x;
    int h = row / t;
    int i = row - h * t;
    if (h >= heads || i >= t) return;
    int tid = threadIdx.x;
    int pair_heads = heads / kv_heads;
    int kv = h / pair_heads;
    int lo_candidate = i - window + 1;
    int lo = lo_candidate > 0 ? lo_candidate : 0;
    int valid = i - lo + 1;
    __shared__ float scores[32];
    __shared__ float probs[32];

    for (int base = 0; base < valid; base += WARPS) {
        int warp = tid / WARP;
        int lane = tid & (WARP - 1);
        int slot = base + warp;
        float dot = 0.0f;
        if (slot < valid) {
            int j = lo + slot;
            size_t qb = ((size_t)i * heads + h) * dim;
            size_t kb = ((size_t)j * kv_heads + kv) * dim;
            for (int d = lane; d < dim; d += WARP) dot += q[qb+d] * k[kb+d];
            dot = warp_sum(dot);
            if (lane == 0) scores[slot] = dot * scale;
        }
    }
    __syncthreads();
    if (tid == 0) {
        float mx = -3.402823466e+38F;
        for (int j = 0; j < valid; ++j) mx = fmaxf(mx, scores[j]);
        float sum = 0.0f;
        for (int j = 0; j < valid; ++j) { probs[j] = expf(scores[j]-mx); sum += probs[j]; }
        for (int j = 0; j < valid; ++j) probs[j] /= sum;
    }
    __syncthreads();
    size_t att_row = ((size_t)h * block + i) * window;
    for (int j = tid; j < valid; j += blockDim.x) att[att_row+j] = probs[j];
    size_t out_row = ((size_t)i * heads + h) * dim;
    for (int d = tid; d < dim; d += blockDim.x) {
        float sum = 0.0f;
        for (int j = 0; j < valid; ++j) {
            int key_pos = lo + j;
            size_t vb = ((size_t)key_pos * kv_heads + kv) * dim;
            sum += probs[j] * v[vb+d];
        }
        ao[out_row+d] = sum;
    }
}

__global__ void local_attention_ds_dq_kernel(const float* k, const float* v,
    const float* att, const float* dout, float* ds, float* dq,
    int t, int heads, int kv_heads, int dim, int block, int window, float scale) {
    int row = blockIdx.x;
    int h = row / t;
    int i = row - h * t;
    if (h >= heads || i >= t) return;
    int tid = threadIdx.x;
    int pair_heads = heads / kv_heads;
    int kv = h / pair_heads;
    int lo_candidate = i-window+1;
    int lo = lo_candidate > 0 ? lo_candidate : 0;
    int valid = i-lo+1;
    __shared__ float dots[32];
    __shared__ float probs[32];
    __shared__ float mean_value;

    size_t dout_row = ((size_t)i*heads+h)*dim;
    for (int base=0;base<valid;base+=WARPS) {
        int warp=tid/WARP, lane=tid&(WARP-1), slot=base+warp;
        float dot=0.0f;
        if (slot<valid) {
            int j=lo+slot;
            size_t vb=((size_t)j*kv_heads+kv)*dim;
            for (int d=lane;d<dim;d+=WARP) dot+=dout[dout_row+d]*v[vb+d];
            dot=warp_sum(dot);
            if (lane==0) dots[slot]=dot;
        }
    }
    __syncthreads();
    size_t att_row=((size_t)h*block+i)*window;
    if (tid==0) {
        float mean=0.0f;
        for (int j=0;j<valid;++j) {
            probs[j]=att[att_row+j];
            mean+=probs[j]*dots[j];
        }
        mean_value=mean;
    }
    __syncthreads();
    size_t ds_row=((size_t)h*block+i)*window;
    for (int j=tid;j<valid;j+=blockDim.x)
        ds[ds_row+j]=probs[j]*(dots[j]-mean_value)*scale;
    __syncthreads();
    size_t dq_row=((size_t)i*heads+h)*dim;
    for (int d=tid;d<dim;d+=blockDim.x) {
        float sum=0.0f;
        for (int j=0;j<valid;++j) {
            int key_pos=lo+j;
            size_t kb=((size_t)key_pos*kv_heads+kv)*dim;
            sum+=ds[ds_row+j]*k[kb+d];
        }
        dq[dq_row+d]=sum;
    }
}

__global__ void local_attention_dkv_kernel(const float* q, const float* dout,
    const float* att, const float* ds, float* dk, float* dv,
    int t, int heads, int kv_heads, int dim, int block, int window) {
    size_t idx=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
    size_t total=(size_t)t*kv_heads*dim;
    if(idx>=total) return;
    int d=(int)(idx%dim);
    size_t row=idx/dim;
    int kv=(int)(row%kv_heads);
    int j=(int)(row/kv_heads);
    int pair_heads=heads/kv_heads;
    float sumk=0.0f, sumv=0.0f;
    int i_limit=j+window-1;
    int i_end=(t-1 < i_limit) ? (t-1) : i_limit;
    for(int pair=0;pair<pair_heads;++pair) {
        int h=kv*pair_heads+pair;
        for(int i=j;i<=i_end;++i) {
            int lo_candidate=i-window+1;
            int lo=(lo_candidate>0)?lo_candidate:0;
            int slot=j-lo;
            size_t pidx=((size_t)h*block+i)*window+slot;
            size_t xidx=((size_t)i*heads+h)*dim+d;
            sumk+=ds[pidx]*q[xidx];
            sumv+=att[pidx]*dout[xidx];
        }
    }
    dk[idx]=sumk;
    dv[idx]=sumv;
}
} // namespace

extern "C" VERTYSHKA_EXPORT void vk_transfer_stats(uint64_t* out) {
    if (!out) return;
    out[0] = copy_h2d_bytes.load(); out[1] = copy_d2h_bytes.load();
    out[2] = copy_h2d_calls.load(); out[3] = copy_d2h_calls.load();
    out[4] = sync_calls.load();
}

extern "C" VERTYSHKA_EXPORT int vk_rmsnorm(const float* x,const float* gamma,float* hat,
    float* rstd,float* y,int rows,int dim,float eps) {
    std::lock_guard<std::mutex> lock(gate);
    if(rows<=0||dim<=0) return (int)cudaErrorInvalidValue;
    int e=ensure_stream(); if(e)return e;
    size_t n=(size_t)rows*dim;
    if((e=h2d(0,x,n))||(e=h2d(1,gamma,dim))||(e=ensure_f(2,n))||
       (e=ensure_f(3,rows))||(e=ensure_f(4,n))) return e;
    rmsnorm_kernel<<<rows,THREADS,0,stream>>>(fb[0],fb[1],fb[2],fb[3],fb[4],rows,dim,eps);
    if((e=d2h(hat,2,n))||(e=d2h(rstd,3,rows))||(e=d2h(y,4,n)))return e;
    return finish();
}

extern "C" VERTYSHKA_EXPORT int vk_rmsnorm_back(const float* gamma,const float* grad,
    const float* hat,const float* rstd,const float* dy,float* dx,float* grad_out,
    int rows,int dim) {
    std::lock_guard<std::mutex> lock(gate);
    if(rows<=0||dim<=0)return (int)cudaErrorInvalidValue;
    int e=ensure_stream();if(e)return e;
    size_t n=(size_t)rows*dim;
    if((e=h2d(0,gamma,dim))||(e=h2d(1,grad,dim))||(e=h2d(2,hat,n))||
       (e=h2d(3,rstd,rows))||(e=h2d(4,dy,n))||(e=h2d(5,dx,n)))return e;
    rmsnorm_dx_kernel<<<rows,THREADS,0,stream>>>(fb[0],fb[2],fb[3],fb[4],fb[5],rows,dim);
    rmsnorm_dgamma_kernel<<<(dim+127)/128,128,0,stream>>>(fb[2],fb[4],fb[1],rows,dim);
    if((e=d2h(dx,5,n))||(e=d2h(grad_out,1,dim)))return e;
    return finish();
}

extern "C" VERTYSHKA_EXPORT int vk_rope(float* x,const float* table,int tokens,int heads,
    int dim,float sign) {
    std::lock_guard<std::mutex> lock(gate);
    if(tokens<=0||heads<=0||dim<=0||dim%2)return (int)cudaErrorInvalidValue;
    int e=ensure_stream();if(e)return e;
    size_t n=(size_t)tokens*heads*dim, nt=(size_t)tokens*(dim/2)*2;
    if((e=h2d(0,x,n))||(e=h2d(1,table,nt))||(e=ensure_f(2,n)))return e;
    size_t total=(size_t)tokens*heads*(dim/2);
    rope_kernel<<<(unsigned)((total+255)/256),256,0,stream>>>(fb[0],fb[1],fb[2],tokens,heads,dim,sign);
    if((e=d2h(x,2,n)))return e;
    return finish();
}

extern "C" VERTYSHKA_EXPORT int vk_cross_entropy(const float* logits,const int* targets,
    const float* mask,float* dl,float* row_loss,int rows,int vocab,
    float active,float weight) {
    std::lock_guard<std::mutex> lock(gate);
    if(rows<=0||vocab<=0)return (int)cudaErrorInvalidValue;
    int e=ensure_stream();if(e)return e;
    size_t n=(size_t)rows*vocab;
    if((e=h2d(0,logits,n))||(e=h2d(1,mask,rows))||(e=ensure_f(2,n))||
       (e=ensure_f(3,rows))||(e=ensure_i(rows)))return e;
    e=(int)cudaMemcpyAsync(ib,targets,(size_t)rows*sizeof(int),cudaMemcpyHostToDevice,stream);if(e)return e;
    cross_entropy_kernel<<<rows,THREADS,0,stream>>>(fb[0],ib,fb[1],fb[2],fb[3],rows,vocab,active,weight);
    if((e=d2h(dl,2,n))||(e=d2h(row_loss,3,rows)))return e;
    return finish();
}

extern "C" VERTYSHKA_EXPORT int vk_causal_softmax(float* scores,int rows,int seq,float scale) {
    std::lock_guard<std::mutex> lock(gate);
    if(rows<=0||seq<=0)return (int)cudaErrorInvalidValue;
    int e=ensure_stream();if(e)return e;
    size_t n=(size_t)rows*seq;
    if((e=h2d(0,scores,n)))return e;
    causal_softmax_kernel<<<rows,THREADS,0,stream>>>(fb[0],rows,seq,scale);
    if((e=d2h(scores,0,n)))return e;
    return finish();
}

extern "C" VERTYSHKA_EXPORT int vk_attention_softmax_backward(const float* prob,const float* dscore,
    float* ds,int rows,int seq,float scale) {
    std::lock_guard<std::mutex> lock(gate);
    if(rows<=0||seq<=0)return (int)cudaErrorInvalidValue;
    int e=ensure_stream();if(e)return e;
    size_t n=(size_t)rows*seq;
    if((e=h2d(0,prob,n))||(e=h2d(1,dscore,n))||(e=h2d(2,ds,n)))return e;
    attention_softmax_backward_kernel<<<rows,THREADS,0,stream>>>(fb[0],fb[1],fb[2],rows,seq,scale);
    if((e=d2h(ds,2,n)))return e;
    return finish();
}

extern "C" VERTYSHKA_EXPORT int vk_swiglu_forward(const float* gate_host,const float* up_host,
    float* act_host,size_t n,float clamp_value) {
    std::lock_guard<std::mutex> lock(gate);
    if(!n)return 0;
    int e=ensure_stream();if(e)return e;
    if((e=h2d(0,gate_host,n))||(e=h2d(1,up_host,n))||(e=ensure_f(2,n)))return e;
    swiglu_forward_kernel<<<(unsigned)((n+255)/256),256,0,stream>>>(fb[0],fb[1],fb[2],n,clamp_value);
    if((e=d2h(act_host,2,n)))return e;
    return finish();
}

extern "C" VERTYSHKA_EXPORT int vk_swiglu_backward(const float* dact_host,const float* gate_host,
    const float* up_host,float* dgate_host,float* dup_host,size_t n,float clamp_value) {
    std::lock_guard<std::mutex> lock(gate);
    if(!n)return 0;
    int e=ensure_stream();if(e)return e;
    if((e=h2d(0,dact_host,n))||(e=h2d(1,gate_host,n))||(e=h2d(2,up_host,n))||
       (e=ensure_f(3,n))||(e=ensure_f(4,n)))return e;
    swiglu_backward_kernel<<<(unsigned)((n+255)/256),256,0,stream>>>(fb[0],fb[1],fb[2],fb[3],fb[4],n,clamp_value);
    if((e=d2h(dgate_host,3,n))||(e=d2h(dup_host,4,n)))return e;
    return finish();
}

extern "C" VERTYSHKA_EXPORT int vk_local_attention_forward(const float* q,const float* k,
    const float* v,float* att,float* ao,int t,int heads,int kv_heads,int dim,
    int block,int window,float scale) {
    std::lock_guard<std::mutex> lock(gate);
    if(t<=0||heads<=0||kv_heads<=0||heads%kv_heads||dim<=0||window<=0||window>32||t>block)
        return (int)cudaErrorInvalidValue;
    int e=ensure_stream();if(e)return e;
    size_t qn=(size_t)t*heads*dim, kvn=(size_t)t*kv_heads*dim;
    size_t an=(size_t)heads*block*window;
    if((e=h2d(0,q,qn))||(e=h2d(1,k,kvn))||(e=h2d(2,v,kvn))||
       (e=ensure_f(3,an))||(e=ensure_f(4,qn)))return e;
    local_attention_forward_kernel<<<heads*t,THREADS,0,stream>>>(
        fb[0],fb[1],fb[2],fb[3],fb[4],t,heads,kv_heads,dim,block,window,scale);
    if((e=d2h(att,3,an))||(e=d2h(ao,4,qn)))return e;
    return finish();
}

extern "C" VERTYSHKA_EXPORT int vk_local_attention_backward(const float* q,const float* k,
    const float* v,const float* att,const float* dout,float* dq,float* dk,float* dv,
    int t,int heads,int kv_heads,int dim,int block,int window,float scale) {
    std::lock_guard<std::mutex> lock(gate);
    if(t<=0||heads<=0||kv_heads<=0||heads%kv_heads||dim<=0||window<=0||window>32||t>block)
        return (int)cudaErrorInvalidValue;
    int e=ensure_stream();if(e)return e;
    size_t qn=(size_t)t*heads*dim, kvn=(size_t)t*kv_heads*dim;
    size_t an=(size_t)heads*block*window;
    if((e=h2d(0,q,qn))||(e=h2d(1,k,kvn))||(e=h2d(2,v,kvn))||
       (e=h2d(3,att,an))||(e=h2d(4,dout,qn))||(e=ensure_f(5,an))||
       (e=ensure_f(6,qn))||(e=ensure_f(7,kvn))||(e=ensure_f(8,kvn)))return e;
    local_attention_ds_dq_kernel<<<heads*t,THREADS,0,stream>>>(
        fb[1],fb[2],fb[3],fb[4],fb[5],fb[6],t,heads,kv_heads,dim,block,window,scale);
    size_t kv_total=(size_t)t*kv_heads*dim;
    local_attention_dkv_kernel<<<(unsigned)((kv_total+255)/256),256,0,stream>>>(
        fb[0],fb[4],fb[3],fb[5],fb[7],fb[8],t,heads,kv_heads,dim,block,window);
    if((e=d2h(dq,6,qn))||(e=d2h(dk,7,kvn))||(e=d2h(dv,8,kvn)))return e;
    return finish();
}

// Device-pointer variants used by the cuBLAS attention pipeline. All launches are
// queued on the caller's stream; no host staging or synchronization is performed.
extern "C" VERTYSHKA_EXPORT int vk_causal_softmax_device(
    float* device_scores, int rows, int seq, float scale, void* stream_ptr) {
    if (!device_scores || rows <= 0 || seq <= 0 || !stream_ptr)
        return (int)cudaErrorInvalidValue;
    cudaStream_t caller_stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    causal_softmax_kernel<<<rows, THREADS, 0, caller_stream>>>(device_scores, rows, seq, scale);
    return (int)cudaGetLastError();
}

extern "C" VERTYSHKA_EXPORT int vk_attention_softmax_backward_device(
    const float* device_prob, const float* device_dscore, float* device_ds,
    int rows, int seq, float scale, void* stream_ptr) {
    if (!device_prob || !device_dscore || !device_ds || rows <= 0 || seq <= 0 || !stream_ptr)
        return (int)cudaErrorInvalidValue;
    cudaStream_t caller_stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    attention_softmax_backward_kernel<<<rows, THREADS, 0, caller_stream>>>(
        device_prob, device_dscore, device_ds, rows, seq, scale);
    return (int)cudaGetLastError();
}

// Device-pointer FFN primitives; all operations are queued on the caller's stream.
// The host only downloads caches required by backward after the complete FFN pipeline.
extern "C" VERTYSHKA_EXPORT int vk_rmsnorm_device(
    const float* x, const float* gamma, float* hat, float* rstd, float* y,
    int rows, int dim, float eps, void* stream_ptr) {
    if (!x || !gamma || !hat || !rstd || !y || rows <= 0 || dim <= 0 || !stream_ptr)
        return (int)cudaErrorInvalidValue;
    cudaStream_t caller_stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    rmsnorm_kernel<<<rows, THREADS, 0, caller_stream>>>(x, gamma, hat, rstd, y, rows, dim, eps);
    return (int)cudaGetLastError();
}

extern "C" VERTYSHKA_EXPORT int vk_split_gate_up_device(
    const float* packed, float* gate, float* up, int rows, int width, void* stream_ptr) {
    if (!packed || !gate || !up || rows <= 0 || width <= 0 || !stream_ptr)
        return (int)cudaErrorInvalidValue;
    cudaStream_t caller_stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    size_t n = (size_t)rows * width;
    split_gate_up_kernel<<<(unsigned)((n + 255) / 256), 256, 0, caller_stream>>>(
        packed, gate, up, rows, width);
    return (int)cudaGetLastError();
}

extern "C" VERTYSHKA_EXPORT int vk_swiglu_forward_device(
    const float* gate, const float* up, float* act, size_t n, float clamp_value, void* stream_ptr) {
    if (!gate || !up || !act || n == 0 || !stream_ptr)
        return (int)cudaErrorInvalidValue;
    cudaStream_t caller_stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    swiglu_forward_kernel<<<(unsigned)((n + 255) / 256), 256, 0, caller_stream>>>(
        gate, up, act, n, clamp_value);
    return (int)cudaGetLastError();
}



// Persistent GPU Adam state. Moments remain on device between optimizer steps.
namespace {
constexpr int ADAM_THREADS = 256;
constexpr size_t ADAM_ITEMS_PER_BLOCK = 1024;
float* adam_m_buffer = nullptr;
float* adam_v_buffer = nullptr;
float* adam_grad_buffer = nullptr;
double* adam_partial_buffer = nullptr;
float* adam_stats_buffer = nullptr; // [0] global grad norm, [1] clip factor
int* adam_ranges_buffer = nullptr;  // [start0,end0,start1,end1,...]
size_t adam_m_capacity = 0;
size_t adam_v_capacity = 0;
size_t adam_grad_capacity = 0;
size_t adam_partial_capacity = 0;
size_t adam_stats_capacity = 0;
size_t adam_ranges_capacity = 0;
bool adam_initialized = false;
std::vector<int> adam_cached_ranges;
std::mutex adam_gate;

int ensure_adam_buffer(void** ptr, size_t& capacity, size_t bytes) {
    if (*ptr && capacity >= bytes) return 0;
    if (*ptr) { cudaFree(*ptr); *ptr = nullptr; capacity = 0; }
    cudaError_t e = cudaMalloc(ptr, bytes);
    if (e != cudaSuccess) return (int)e;
    capacity = bytes;
    return 0;
}

__global__ void adam_norm_partial_kernel(const float* grad, double* partial, size_t n) {
    __shared__ double sums[ADAM_THREADS];
    const int tid = threadIdx.x;
    const size_t first = (size_t)blockIdx.x * ADAM_ITEMS_PER_BLOCK + tid;
    double sum = 0.0;
    const size_t block_end = ((size_t)(blockIdx.x + 1) * ADAM_ITEMS_PER_BLOCK < n)
        ? (size_t)(blockIdx.x + 1) * ADAM_ITEMS_PER_BLOCK : n;
    for (size_t i = first; i < block_end; i += ADAM_THREADS) {
        const double g = (double)grad[i];
        sum += g * g;
    }
    sums[tid] = sum;
    __syncthreads();
    for (int stride = ADAM_THREADS / 2; stride > 0; stride >>= 1) {
        if (tid < stride) sums[tid] += sums[tid + stride];
        __syncthreads();
    }
    if (tid == 0) partial[blockIdx.x] = sums[0];
}

__global__ void adam_norm_finish_kernel(const double* partial, size_t count,
    float* stats) {
    __shared__ double sums[ADAM_THREADS];
    const int tid = threadIdx.x;
    double sum = 0.0;
    for (size_t i = tid; i < count; i += ADAM_THREADS) sum += partial[i];
    sums[tid] = sum;
    __syncthreads();
    for (int stride = ADAM_THREADS / 2; stride > 0; stride >>= 1) {
        if (tid < stride) sums[tid] += sums[tid + stride];
        __syncthreads();
    }
    if (tid == 0) {
        const double norm = sqrt(sums[0]);
        stats[0] = (float)norm;
        stats[1] = norm > 1.0 ? (float)(1.0 / norm) : 1.0f;
    }
}

__global__ void adam_update_kernel(float* params, const float* grad, float* m,
    float* v, const float* stats, const int* ranges, int range_count, size_t n,
    float lr, float bc1, float bc2, float beta1, float beta2, float eps,
    float decay_factor) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = grad[i] * stats[1];
    const float mi = beta1 * m[i] + (1.0f - beta1) * g;
    const float vi = beta2 * v[i] + (1.0f - beta2) * g * g;
    m[i] = mi;
    v[i] = vi;
    float p = params[i] - lr * (mi / bc1) / (sqrtf(vi / bc2) + eps);

    // Ranges are sorted and disjoint. Binary search avoids scanning every range.
    int lo = 0, hi = range_count;
    bool apply_decay = false;
    while (lo < hi) {
        const int mid = lo + ((hi - lo) >> 1);
        const int begin = ranges[2 * mid];
        const int end = ranges[2 * mid + 1];
        if ((int)i < begin) hi = mid;
        else if ((int)i >= end) lo = mid + 1;
        else { apply_decay = true; break; }
    }
    if (apply_decay) p *= decay_factor;
    params[i] = p;
}
} // namespace

extern "C" VERTYSHKA_EXPORT int vk_adam_step(
    float* device_params, float* host_params, const float* host_grad,
    const float* host_m, const float* host_v, const int* host_ranges,
    int range_count, const int* host_sync_ranges, int sync_range_count,
    size_t n, float lr, float bc1, float bc2,
    float beta1, float beta2, float eps, float decay_factor, int reset_state,
    void* stream_ptr, float* host_norm) {
    if (!device_params || !host_params || !host_grad || !host_m || !host_v ||
        !host_ranges || range_count <= 0 || !host_sync_ranges || sync_range_count <= 0 ||
        n == 0 || !stream_ptr || !host_norm)
        return (int)cudaErrorInvalidValue;
    std::lock_guard<std::mutex> lock(adam_gate);
    cudaStream_t caller_stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const size_t partial_count = (n + ADAM_ITEMS_PER_BLOCK - 1) / ADAM_ITEMS_PER_BLOCK;
    int e = 0;
    if ((e = ensure_adam_buffer((void**)&adam_m_buffer, adam_m_capacity, n * sizeof(float)))) return e;
    if ((e = ensure_adam_buffer((void**)&adam_v_buffer, adam_v_capacity, n * sizeof(float)))) return e;
    if ((e = ensure_adam_buffer((void**)&adam_grad_buffer, adam_grad_capacity, n * sizeof(float)))) return e;
    if ((e = ensure_adam_buffer((void**)&adam_partial_buffer, adam_partial_capacity,
        partial_count * sizeof(double)))) return e;
    if ((e = ensure_adam_buffer((void**)&adam_stats_buffer, adam_stats_capacity,
        2 * sizeof(float)))) return e;
    if ((e = ensure_adam_buffer((void**)&adam_ranges_buffer, adam_ranges_capacity,
        (size_t)range_count * 2 * sizeof(int)))) return e;

    if (reset_state || !adam_initialized) {
        if ((e = (int)cudaMemcpyAsync(adam_m_buffer, host_m, n * sizeof(float),
            cudaMemcpyHostToDevice, caller_stream))) return e;
        if ((e = (int)cudaMemcpyAsync(adam_v_buffer, host_v, n * sizeof(float),
            cudaMemcpyHostToDevice, caller_stream))) return e;
    }
    if ((e = (int)cudaMemcpyAsync(adam_grad_buffer, host_grad, n * sizeof(float),
        cudaMemcpyHostToDevice, caller_stream))) return e;
    // The decay layout is invariant across normal steps. Upload it only on change.
    const size_t range_items = (size_t)range_count * 2;
    if (adam_cached_ranges.size() != range_items ||
        !std::equal(adam_cached_ranges.begin(), adam_cached_ranges.end(), host_ranges)) {
        adam_cached_ranges.clear();
        if ((e = (int)cudaMemcpyAsync(adam_ranges_buffer, host_ranges,
            range_items * sizeof(int), cudaMemcpyHostToDevice, caller_stream))) return e;
    }

    adam_norm_partial_kernel<<<(unsigned)partial_count, ADAM_THREADS, 0, caller_stream>>>(
        adam_grad_buffer, adam_partial_buffer, n);
    if ((e = (int)cudaGetLastError())) return e;
    adam_norm_finish_kernel<<<1, ADAM_THREADS, 0, caller_stream>>>(
        adam_partial_buffer, partial_count, adam_stats_buffer);
    if ((e = (int)cudaGetLastError())) return e;
    adam_update_kernel<<<(unsigned)((n + 255) / 256), 256, 0, caller_stream>>>(
        device_params, adam_grad_buffer, adam_m_buffer, adam_v_buffer, adam_stats_buffer,
        adam_ranges_buffer, range_count, n, lr, bc1, bc2, beta1, beta2, eps, decay_factor);
    if ((e = (int)cudaGetLastError())) return e;

    // Only host-side lookups (embedding table and normalization vectors) are mirrored
    // after each step. Matrix weights remain authoritative in the persistent VRAM buffer.
    for (int r = 0; r < sync_range_count; ++r) {
        const int begin = host_sync_ranges[2 * r];
        const int end = host_sync_ranges[2 * r + 1];
        if (begin < 0 || end <= begin || (size_t)end > n)
            return (int)cudaErrorInvalidValue;
        if ((e = (int)cudaMemcpyAsync(host_params + begin, device_params + begin,
            (size_t)(end - begin) * sizeof(float), cudaMemcpyDeviceToHost, caller_stream))) return e;
    }
    if ((e = (int)cudaMemcpyAsync(host_norm, adam_stats_buffer, sizeof(float),
        cudaMemcpyDeviceToHost, caller_stream))) return e;
    if ((e = (int)cudaStreamSynchronize(caller_stream))) return e;
    adam_cached_ranges.assign(host_ranges, host_ranges + range_items);
    adam_initialized = true;
    return 0;
}

extern "C" VERTYSHKA_EXPORT int vk_adam_snapshot(
    float* host_m, float* host_v, size_t n, void* stream_ptr) {
    if (!host_m || !host_v || n == 0 || !stream_ptr) return (int)cudaErrorInvalidValue;
    std::lock_guard<std::mutex> lock(adam_gate);
    if (!adam_initialized) return (int)cudaErrorNotReady;
    cudaStream_t caller_stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int e = (int)cudaMemcpyAsync(host_m, adam_m_buffer, n * sizeof(float),
        cudaMemcpyDeviceToHost, caller_stream);
    if (e) return e;
    e = (int)cudaMemcpyAsync(host_v, adam_v_buffer, n * sizeof(float),
        cudaMemcpyDeviceToHost, caller_stream);
    if (e) return e;
    return (int)cudaStreamSynchronize(caller_stream);
}

extern "C" VERTYSHKA_EXPORT int vk_adam_reset() {
    std::lock_guard<std::mutex> lock(adam_gate);
    adam_initialized = false;
    adam_cached_ranges.clear();
    return 0;
}

extern "C" VERTYSHKA_EXPORT int vk_cuda_kernels_version() { return 1; }

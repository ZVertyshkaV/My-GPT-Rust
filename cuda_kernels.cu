#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>

#if defined(_WIN32)
#define VERTYSHKA_EXPORT __declspec(dllexport)
#else
#define VERTYSHKA_EXPORT __attribute__((visibility("default")))
#endif

namespace {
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


__global__ void cross_entropy_reduce_loss_kernel(const float* row_loss,
    double* total_loss, int rows, float active) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    double sum = 0.0;
    for (int row = 0; row < rows; ++row) sum += (double)row_loss[row];
    *total_loss = active > 0.0f ? sum / (double)active : 0.0;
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

// Device-resident FFN backward: row-major [dGate | dUp], ready for one GEMM.
__global__ void swiglu_backward_packed_kernel(const float* dact, const float* gate,
    const float* up, float* packed, int rows, int width, float clamp_value) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t n = (size_t)rows * width;
    if (i >= n) return;
    int row = (int)(i / width);
    int col = (int)(i % width);
    float raw = gate[i];
    float x = fminf(clamp_value, fmaxf(-clamp_value, raw));
    float u = fminf(clamp_value, fmaxf(-clamp_value, up[i]));
    float sig = 1.0f / (1.0f + expf(-x));
    float d_up = (fabsf(up[i]) < clamp_value) ? dact[i] * x * sig : 0.0f;
    float d_gate = (fabsf(raw) < clamp_value)
        ? dact[i] * u * sig * (1.0f + x * (1.0f - sig)) : 0.0f;
    size_t base = (size_t)row * (2 * width);
    packed[base + col] = d_gate;
    packed[base + width + col] = d_up;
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



__global__ void embedding_backward_kernel(const int32_t* token_ids,
    const float* d_embedding, float* embedding_grad,
    int tokens, int vocab, int dim, float scale) {
    size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)tokens * dim;
    if (index >= total) return;
    int row = (int)(index / dim);
    int column = (int)(index % dim);
    int token = token_ids[row];
    if (token >= 0 && token < vocab) {
        atomicAdd(&embedding_grad[(size_t)token * dim + column],
            d_embedding[index] * scale);
    }
}

__global__ void embedding_lookup_kernel(const float* embeddings,
    const int32_t* token_ids, float* output, int tokens, int vocab, int dim) {
    size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)tokens * dim;
    if (index >= total) return;
    int row = (int)(index / dim);
    int column = (int)(index % dim);
    int token = token_ids[row];
    output[index] = (token >= 0 && token < vocab)
        ? embeddings[(size_t)token * dim + column]
        : 0.0f;
}


__global__ void add_scaled_kernel(float* destination, const float* source,
    size_t n, float scale) {
    size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (index < n) destination[index] += source[index] * scale;
}

__global__ void adam_norm_partial_kernel(const float* grad, double* partials,
    size_t n, int* finite_flag) {
    int tid = threadIdx.x;
    __shared__ double sums[THREADS];
    double sum = 0.0;
    size_t idx = (size_t)blockIdx.x * blockDim.x + tid;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; idx < n; idx += stride) {
        float value = grad[idx];
        if (!isfinite(value)) {
            atomicExch(finite_flag, 1);
            continue;
        }
        double x = (double)value;
        sum += x * x;
    }
    sums[tid] = sum;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (tid < step) sums[tid] += sums[tid + step];
        __syncthreads();
    }
    if (tid == 0) partials[blockIdx.x] = sums[0];
}

__global__ void adam_norm_finalize_kernel(const double* partials, size_t count,
    double* stats, int* finite_flag) {
    int tid = threadIdx.x;
    __shared__ double sums[THREADS];
    double sum = 0.0;
    for (size_t i = tid; i < count; i += blockDim.x) sum += partials[i];
    sums[tid] = sum;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (tid < step) sums[tid] += sums[tid + step];
        __syncthreads();
    }
    if (tid == 0) {
        double norm = sqrt(sums[0]);
        if (!isfinite(norm)) {
            atomicExch(finite_flag, 1);
            stats[0] = 0.0;
            stats[1] = 1.0;
        } else {
            stats[0] = norm;
            stats[1] = norm > 1.0 ? 1.0 / norm : 1.0;
        }
    }
}

__device__ __forceinline__ bool adam_decay_contains(size_t index,
    const uint64_t* ranges, int range_count) {
    int lo = 0, hi = range_count;
    while (lo < hi) {
        int mid = lo + ((hi - lo) >> 1);
        size_t begin = (size_t)ranges[(size_t)mid * 2];
        size_t end = (size_t)ranges[(size_t)mid * 2 + 1];
        if (index < begin) hi = mid;
        else if (index >= end) lo = mid + 1;
        else return true;
    }
    return false;
}

__global__ void adam_update_kernel(float* params, const float* grad,
    float* moment1, float* moment2, const double* stats, const int* finite_flag,
    const uint64_t* decay_ranges, size_t n, int range_count,
    float lr, float beta1, float beta2, float bc1, float bc2,
    float eps, float decay_factor) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n || *finite_flag != 0) return;
    float g = (float)((double)grad[idx] * stats[1]);
    float m = beta1 * moment1[idx] + (1.0f - beta1) * g;
    float v = beta2 * moment2[idx] + (1.0f - beta2) * g * g;
    moment1[idx] = m;
    moment2[idx] = v;
    params[idx] -= lr * (m / bc1) / (sqrtf(v / bc2) + eps);
    if (decay_factor != 1.0f && adam_decay_contains(idx, decay_ranges, range_count))
        params[idx] *= decay_factor;
}



} // namespace

extern "C" VERTYSHKA_EXPORT int vk_adam_update_device(
    float* device_params, const float* device_grad,
    float* device_m, float* device_v, double* norm_partials,
    double* norm_stats, int* finite_flag, const uint64_t* device_decay_ranges,
    size_t n, size_t partial_count, int range_count,
    float lr, float beta1, float beta2, float bc1, float bc2,
    float eps, float decay_factor, void* stream_ptr) {
    if (!device_params || !device_grad || !device_m || !device_v ||
        !norm_partials || !norm_stats || !finite_flag || !device_decay_ranges ||
        n == 0 || partial_count == 0 || range_count < 0 || !stream_ptr)
        return (int)cudaErrorInvalidValue;
    cudaStream_t caller_stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    adam_norm_partial_kernel<<<(unsigned)partial_count, THREADS, 0, caller_stream>>>(
        device_grad, norm_partials, n, finite_flag);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return (int)e;
    adam_norm_finalize_kernel<<<1, THREADS, 0, caller_stream>>>(
        norm_partials, partial_count, norm_stats, finite_flag);
    e = cudaGetLastError();
    if (e != cudaSuccess) return (int)e;
    adam_update_kernel<<<(unsigned)((n + 255) / 256), 256, 0, caller_stream>>>(
        device_params, device_grad, device_m, device_v, norm_stats, finite_flag,
        device_decay_ranges, n, range_count, lr, beta1, beta2, bc1, bc2, eps, decay_factor);
    return (int)cudaGetLastError();
}


extern "C" VERTYSHKA_EXPORT int vk_embedding_backward_device(
    const int32_t* device_token_ids, const float* device_d_embedding,
    float* device_embedding_grad, int tokens, int vocab, int dim,
    float scale, void* stream_ptr) {
    if (!device_token_ids || !device_d_embedding || !device_embedding_grad ||
        tokens <= 0 || vocab <= 0 || dim <= 0 || !stream_ptr)
        return (int)cudaErrorInvalidValue;
    cudaStream_t caller_stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    size_t total = (size_t)tokens * dim;
    embedding_backward_kernel<<<(unsigned)((total + 255) / 256), 256, 0, caller_stream>>>(
        device_token_ids, device_d_embedding, device_embedding_grad,
        tokens, vocab, dim, scale);
    return (int)cudaGetLastError();
}

extern "C" VERTYSHKA_EXPORT int vk_add_scaled_device(
    float* destination, const float* source, size_t n, float scale, void* stream_ptr) {
    if (!destination || !source || n == 0 || !stream_ptr)
        return (int)cudaErrorInvalidValue;
    cudaStream_t caller_stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    add_scaled_kernel<<<(unsigned)((n + 255) / 256), 256, 0, caller_stream>>>(
        destination, source, n, scale);
    return (int)cudaGetLastError();
}

extern "C" VERTYSHKA_EXPORT int vk_embedding_lookup_device(
    const float* device_embeddings, const int32_t* device_token_ids,
    float* device_output, int tokens, int vocab, int dim, void* stream_ptr) {
    if (!device_embeddings || !device_token_ids || !device_output ||
        tokens <= 0 || vocab <= 0 || dim <= 0 || !stream_ptr)
        return (int)cudaErrorInvalidValue;
    cudaStream_t caller_stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    size_t total = (size_t)tokens * dim;
    embedding_lookup_kernel<<<(unsigned)((total + 255) / 256), 256, 0, caller_stream>>>(
        device_embeddings, device_token_ids, device_output, tokens, vocab, dim);
    return (int)cudaGetLastError();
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

// Device-pointer local-attention variants. Q/K/V and the attention map remain
// in caller-owned buffers; only outputs selected by the Rust caller cross PCIe.
extern "C" VERTYSHKA_EXPORT int vk_local_attention_forward_device(
    const float* q, const float* k, const float* v, float* att, float* ao,
    int t, int heads, int kv_heads, int dim, int block, int window,
    float scale, void* stream_ptr) {
    if (!q || !k || !v || !att || !ao || !stream_ptr ||
        t <= 0 || heads <= 0 || kv_heads <= 0 || heads % kv_heads ||
        dim <= 0 || window <= 0 || window > 32 || t > block)
        return (int)cudaErrorInvalidValue;
    cudaStream_t caller_stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    local_attention_forward_kernel<<<heads * t, THREADS, 0, caller_stream>>>(
        q, k, v, att, ao, t, heads, kv_heads, dim, block, window, scale);
    return (int)cudaGetLastError();
}

extern "C" VERTYSHKA_EXPORT int vk_local_attention_backward_device(
    const float* q, const float* k, const float* v, const float* att,
    const float* dout, float* ds, float* dq, float* dk, float* dv,
    int t, int heads, int kv_heads, int dim, int block, int window,
    float scale, void* stream_ptr) {
    if (!q || !k || !v || !att || !dout || !ds || !dq || !dk || !dv || !stream_ptr ||
        t <= 0 || heads <= 0 || kv_heads <= 0 || heads % kv_heads ||
        dim <= 0 || window <= 0 || window > 32 || t > block)
        return (int)cudaErrorInvalidValue;
    cudaStream_t caller_stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    size_t attention_items = (size_t)heads * block * window;
    cudaError_t e = cudaMemsetAsync(ds, 0, attention_items * sizeof(float), caller_stream);
    if (e != cudaSuccess) return (int)e;
    local_attention_ds_dq_kernel<<<heads * t, THREADS, 0, caller_stream>>>(
        k, v, att, dout, ds, dq, t, heads, kv_heads, dim, block, window, scale);
    e = cudaGetLastError();
    if (e != cudaSuccess) return (int)e;
    size_t kv_total = (size_t)t * kv_heads * dim;
    local_attention_dkv_kernel<<<(unsigned)((kv_total + 255) / 256), 256, 0, caller_stream>>>(
        q, dout, att, ds, dk, dv, t, heads, kv_heads, dim, block, window);
    return (int)cudaGetLastError();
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

extern "C" VERTYSHKA_EXPORT int vk_swiglu_backward_packed_device(
    const float* dact, const float* gate, const float* up, float* packed,
    int rows, int width, float clamp_value, void* stream_ptr) {
    if (!dact || !gate || !up || !packed || rows <= 0 || width <= 0 || !stream_ptr)
        return (int)cudaErrorInvalidValue;
    cudaStream_t caller_stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    size_t n = (size_t)rows * width;
    swiglu_backward_packed_kernel<<<(unsigned)((n + 255) / 256), 256, 0, caller_stream>>>(
        dact, gate, up, packed, rows, width, clamp_value);
    return (int)cudaGetLastError();
}

// Device-only RMSNorm backward. Caller owns buffers; dx and dGamma are reset here.
extern "C" VERTYSHKA_EXPORT int vk_rmsnorm_back_device(
    const float* gamma, const float* hat, const float* rstd, const float* dy,
    float* dx, float* grad_out, int rows, int dim, void* stream_ptr) {
    if (!gamma || !hat || !rstd || !dy || !dx || !grad_out ||
        rows <= 0 || dim <= 0 || !stream_ptr)
        return (int)cudaErrorInvalidValue;
    cudaStream_t caller_stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    cudaError_t e = cudaMemsetAsync(dx, 0, (size_t)rows * dim * sizeof(float), caller_stream);
    if (e != cudaSuccess) return (int)e;
    e = cudaMemsetAsync(grad_out, 0, (size_t)dim * sizeof(float), caller_stream);
    if (e != cudaSuccess) return (int)e;
    rmsnorm_dx_kernel<<<rows, THREADS, 0, caller_stream>>>(gamma, hat, rstd, dy, dx, rows, dim);
    e = cudaGetLastError();
    if (e != cudaSuccess) return (int)e;
    rmsnorm_dgamma_kernel<<<(dim + 127) / 128, 128, 0, caller_stream>>>(hat, dy, grad_out, rows, dim);
    return (int)cudaGetLastError();
}

extern "C" VERTYSHKA_EXPORT int vk_cuda_kernels_version() { return 2; }



extern "C" VERTYSHKA_EXPORT int vk_cross_entropy_device(
    const float* device_logits, const int32_t* device_targets,
    const float* device_mask, float* device_dlogits, float* device_row_loss,
    double* device_total_loss, int rows, int vocab, float active, float weight,
    void* stream_ptr) {
    if (!device_logits || !device_targets || !device_mask || !device_dlogits ||
        !device_row_loss || !device_total_loss || rows <= 0 || vocab <= 0 ||
        active < 0.0f || !stream_ptr)
        return (int)cudaErrorInvalidValue;
    cudaStream_t caller_stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    cross_entropy_kernel<<<rows,THREADS,0,caller_stream>>>(
        device_logits, device_targets, device_mask, device_dlogits,
        device_row_loss, rows, vocab, active, weight);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return (int)e;
    cross_entropy_reduce_loss_kernel<<<1,1,0,caller_stream>>>(
        device_row_loss, device_total_loss, rows, active);
    return (int)cudaGetLastError();
}

extern "C" VERTYSHKA_EXPORT int vk_optimizer_ops_self_test() {
    cudaStream_t test_stream = nullptr;
    int result = (int)cudaStreamCreateWithFlags(&test_stream, cudaStreamNonBlocking);
    if (result != (int)cudaSuccess) return result;

    float *d_params = nullptr, *d_grad = nullptr, *d_m = nullptr, *d_v = nullptr;
    double *d_partials = nullptr, *d_stats = nullptr;
    int *d_finite = nullptr;
    uint64_t *d_ranges = nullptr;
    int32_t *d_ids = nullptr;
    float *d_dx = nullptr, *d_embedding_grad = nullptr, *d_ce_logits = nullptr, *d_ce_mask = nullptr;
    auto cleanup = [&]() {
        if (d_params) cudaFree(d_params);
        if (d_grad) cudaFree(d_grad);
        if (d_m) cudaFree(d_m);
        if (d_v) cudaFree(d_v);
        if (d_partials) cudaFree(d_partials);
        if (d_stats) cudaFree(d_stats);
        if (d_finite) cudaFree(d_finite);
        if (d_ranges) cudaFree(d_ranges);
        if (d_ids) cudaFree(d_ids);
        if (d_dx) cudaFree(d_dx);
        if (d_embedding_grad) cudaFree(d_embedding_grad);
        if (d_ce_logits) cudaFree(d_ce_logits);
        if (d_ce_mask) cudaFree(d_ce_mask);
        cudaStreamDestroy(test_stream);
    };
    auto alloc = [&](void** ptr, size_t bytes) -> int {
        return (int)cudaMalloc(ptr, bytes);
    };
    auto fail = [&](int code) {
        cleanup();
        return code == 0 ? (int)cudaErrorUnknown : code;
    };

    const float h_params[4] = {1.0f, -0.5f, 0.25f, 2.0f};
    const float h_grad[4] = {0.1f, -0.2f, 0.3f, -0.4f};
    const float h_zero[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint64_t h_ranges[2] = {1, 3};
    float out_params[4] = {}, out_m[4] = {}, out_v[4] = {};
    double out_stats[2] = {};
    int out_finite = -1;

    if ((result=alloc((void**)&d_params,sizeof(h_params))) ||
        (result=alloc((void**)&d_grad,sizeof(h_grad))) ||
        (result=alloc((void**)&d_m,sizeof(h_zero))) ||
        (result=alloc((void**)&d_v,sizeof(h_zero))) ||
        (result=alloc((void**)&d_partials,sizeof(double))) ||
        (result=alloc((void**)&d_stats,2*sizeof(double))) ||
        (result=alloc((void**)&d_finite,sizeof(int))) ||
        (result=alloc((void**)&d_ranges,sizeof(h_ranges)))) return fail(result);

    if ((result=(int)cudaMemcpyAsync(d_params,h_params,sizeof(h_params),cudaMemcpyHostToDevice,test_stream)) ||
        (result=(int)cudaMemcpyAsync(d_grad,h_grad,sizeof(h_grad),cudaMemcpyHostToDevice,test_stream)) ||
        (result=(int)cudaMemcpyAsync(d_m,h_zero,sizeof(h_zero),cudaMemcpyHostToDevice,test_stream)) ||
        (result=(int)cudaMemcpyAsync(d_v,h_zero,sizeof(h_zero),cudaMemcpyHostToDevice,test_stream)) ||
        (result=(int)cudaMemcpyAsync(d_ranges,h_ranges,sizeof(h_ranges),cudaMemcpyHostToDevice,test_stream)) ||
        (result=(int)cudaMemsetAsync(d_finite,0,sizeof(int),test_stream))) return fail(result);

    result = vk_adam_update_device(d_params,d_grad,d_m,d_v,d_partials,d_stats,d_finite,
        d_ranges,4,1,1,0.001f,0.9f,0.999f,0.1f,0.001f,1e-8f,0.999f,test_stream);
    if (result != 0) return fail(result);
    if ((result=(int)cudaMemcpyAsync(out_params,d_params,sizeof(out_params),cudaMemcpyDeviceToHost,test_stream)) ||
        (result=(int)cudaMemcpyAsync(out_m,d_m,sizeof(out_m),cudaMemcpyDeviceToHost,test_stream)) ||
        (result=(int)cudaMemcpyAsync(out_v,d_v,sizeof(out_v),cudaMemcpyDeviceToHost,test_stream)) ||
        (result=(int)cudaMemcpyAsync(out_stats,d_stats,sizeof(out_stats),cudaMemcpyDeviceToHost,test_stream)) ||
        (result=(int)cudaMemcpyAsync(&out_finite,d_finite,sizeof(int),cudaMemcpyDeviceToHost,test_stream)) ||
        (result=(int)cudaStreamSynchronize(test_stream))) return fail(result);

    double norm_sq=0.0;
    for (int i=0;i<4;++i) norm_sq+=(double)h_grad[i]*(double)h_grad[i];
    double expected_norm=sqrt(norm_sq);
    if (out_finite != 0 || fabs(out_stats[0]-expected_norm)>1e-12 || fabs(out_stats[1]-1.0)>1e-12)
        return fail((int)cudaErrorUnknown);
    for (int i=0;i<4;++i) {
        float g=h_grad[i];
        float expected_m=0.9f*0.0f+0.1f*g;
        float expected_v=0.999f*0.0f+0.001f*g*g;
        float expected_p=h_params[i]-0.001f*(expected_m/0.1f)/(sqrtf(expected_v/0.001f)+1e-8f);
        if (i>=1 && i<3) expected_p*=0.999f;
        if (fabsf(out_m[i]-expected_m)>1e-7f ||
            fabsf(out_v[i]-expected_v)>1e-7f ||
            fabsf(out_params[i]-expected_p)>2e-6f)
            return fail((int)cudaErrorUnknown);
    }

    const int32_t h_ids[3] = {1,1,2};
    const float h_dx[6] = {0.1f,0.2f,0.3f,0.4f,0.5f,0.6f};
    float out_embedding[8] = {};
    if ((result=alloc((void**)&d_ids,sizeof(h_ids))) ||
        (result=alloc((void**)&d_dx,sizeof(h_dx))) ||
        (result=alloc((void**)&d_embedding_grad,sizeof(out_embedding)))) return fail(result);
    if ((result=(int)cudaMemsetAsync(d_embedding_grad,0,sizeof(out_embedding),test_stream)) ||
        (result=(int)cudaMemcpyAsync(d_ids,h_ids,sizeof(h_ids),cudaMemcpyHostToDevice,test_stream)) ||
        (result=(int)cudaMemcpyAsync(d_dx,h_dx,sizeof(h_dx),cudaMemcpyHostToDevice,test_stream))) return fail(result);
    result = vk_embedding_backward_device(d_ids,d_dx,d_embedding_grad,3,4,2,0.25f,test_stream);
    if (result != 0) return fail(result);
    if ((result=(int)cudaMemcpyAsync(out_embedding,d_embedding_grad,sizeof(out_embedding),cudaMemcpyDeviceToHost,test_stream)) ||
        (result=(int)cudaStreamSynchronize(test_stream))) return fail(result);
    const float expected_embedding[8] = {0.0f,0.0f,0.1f,0.15f,0.125f,0.15f,0.0f,0.0f};
    for (int i=0;i<8;++i) {
        if (fabsf(out_embedding[i]-expected_embedding[i])>2e-6f)
            return fail((int)cudaErrorUnknown);
    }


    // Verify device-side masked cross entropy, weighted gradient and scalar loss.
    const float h_ce_logits[8] = {0.2f,0.4f,-0.1f,0.3f, 0.1f,0.5f,-0.2f,0.8f};
    const int32_t h_ce_targets[2] = {1,3};
    const float h_ce_mask[2] = {0.5f,1.0f};
    float out_ce_grad[8] = {};
    double out_ce_loss = 0.0;
    if ((result=alloc((void**)&d_ce_logits,sizeof(h_ce_logits))) ||
        (result=alloc((void**)&d_ce_mask,sizeof(h_ce_mask)))) return fail(result);
    if ((result=(int)cudaMemcpyAsync(d_ce_logits,h_ce_logits,sizeof(h_ce_logits),cudaMemcpyHostToDevice,test_stream)) ||
        (result=(int)cudaMemcpyAsync(d_ids,h_ce_targets,sizeof(h_ce_targets),cudaMemcpyHostToDevice,test_stream)) ||
        (result=(int)cudaMemcpyAsync(d_ce_mask,h_ce_mask,sizeof(h_ce_mask),cudaMemcpyHostToDevice,test_stream)) ||
        (result=(int)cudaMemsetAsync(d_embedding_grad,0,sizeof(out_ce_grad),test_stream)) ||
        (result=(int)cudaMemsetAsync(d_dx,0,2*sizeof(float),test_stream))) return fail(result);
    result = vk_cross_entropy_device(d_ce_logits,d_ids,d_ce_mask,d_embedding_grad,d_dx,
        d_stats,2,4,1.5f,0.7f,test_stream);
    if (result != 0) return fail(result);
    if ((result=(int)cudaMemcpyAsync(out_ce_grad,d_embedding_grad,sizeof(out_ce_grad),cudaMemcpyDeviceToHost,test_stream)) ||
        (result=(int)cudaMemcpyAsync(&out_ce_loss,d_stats,sizeof(double),cudaMemcpyDeviceToHost,test_stream)) ||
        (result=(int)cudaStreamSynchronize(test_stream))) return fail(result);

    const float ce_weight = 0.7f;
    const float active = 1.5f;
    const int ce_targets[2] = {1,3};
    const float ce_masks[2] = {0.5f,1.0f};
    double expected_ce_loss = 0.0;
    float expected_ce_grad[8] = {};
    for (int row=0; row<2; ++row) {
        const float* logits = h_ce_logits + row*4;
        float maximum = logits[0];
        for (int j=1;j<4;++j) maximum = fmaxf(maximum,logits[j]);
        float sum = 0.0f;
        for (int j=0;j<4;++j) sum += expf(logits[j]-maximum);
        float row_loss = maximum + logf(sum) - logits[ce_targets[row]];
        expected_ce_loss += (double)ce_masks[row] * row_loss;
        for (int j=0;j<4;++j) {
            float probability = expf(logits[j]-maximum)/sum;
            expected_ce_grad[row*4+j] = ce_weight*ce_masks[row]/active *
                (probability - (j==ce_targets[row] ? 1.0f : 0.0f));
        }
    }
    expected_ce_loss /= active;
    if (fabs(out_ce_loss-expected_ce_loss)>2e-6) return fail((int)cudaErrorUnknown);
    for (int i=0;i<8;++i) {
        if (fabsf(out_ce_grad[i]-expected_ce_grad[i])>2e-6f)
            return fail((int)cudaErrorUnknown);
    }

    cleanup();
    return 0;
}







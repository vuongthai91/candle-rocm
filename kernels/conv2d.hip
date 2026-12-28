// im2col + bias_add kernels for GPU conv2d
// Used by candle-rocm's conv2d via im2col + rocBLAS GEMM

#include "hip_utils.h"
#include <hip/hip_fp16.h>

// im2col: (N, C, H, W) -> (N, C*Kh*Kw, H_out*W_out) with batch-major columns.
// One thread per output element (row, col) so small-spatial-output convs
// (e.g. conv weight gradients: N*H_out*W_out = 25, C*Kh*Kw = 36864) still
// saturate the whole GPU instead of running C*Kh*Kw iterations on 25 threads.
// Consecutive threads write consecutive columns of the same row (coalesced).
extern "C" __global__ void im2col_f32(
    const float* __restrict__ input,
    float* __restrict__ output,
    int N, int C, int H, int W,
    int K_h, int K_w,
    int pad, int stride, int dilation,
    int H_out, int W_out
) {
    const int col_hw = H_out * W_out;
    const int col_cols = N * col_hw;
    const int total = C * K_h * K_w * col_cols;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total) return;

    int col = tid % col_cols;
    int row = tid / col_cols;

    int n = col / col_hw;
    int hw = col % col_hw;
    int h_out = hw / W_out;
    int w_out = hw % W_out;

    int kw = row % K_w;
    int tmp = row / K_w;
    int kh = tmp % K_h;
    int c = tmp / K_h;

    int h_in = h_out * stride - pad + kh * dilation;
    int w_in = w_out * stride - pad + kw * dilation;

    float val = 0.0f;
    if (h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
        int inp_idx = ((n * C + c) * H + h_in) * W + w_in;
        val = input[inp_idx];
    }
    output[tid] = val;
}

// F16 version: same element-per-thread layout, half precision
extern "C" __global__ void im2col_f16(
    const __half* __restrict__ input,
    __half* __restrict__ output,
    int N, int C, int H, int W,
    int K_h, int K_w,
    int pad, int stride, int dilation,
    int H_out, int W_out
) {
    const int col_hw = H_out * W_out;
    const int col_cols = N * col_hw;
    const int total = C * K_h * K_w * col_cols;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total) return;

    int col = tid % col_cols;
    int row = tid / col_cols;

    int n = col / col_hw;
    int hw = col % col_hw;
    int h_out = hw / W_out;
    int w_out = hw % W_out;

    int kw = row % K_w;
    int tmp = row / K_w;
    int kh = tmp % K_h;
    int c = tmp / K_h;

    int h_in = h_out * stride - pad + kh * dilation;
    int w_in = w_out * stride - pad + kw * dilation;

    __half val = __float2half(0.0f);
    if (h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
        int inp_idx = ((n * C + c) * H + h_in) * W + w_in;
        val = input[inp_idx];
    }
    output[tid] = val;
}

// bias_add: C_out vector broadcast over (1, C_out, H, W) tensor
extern "C" __global__ void bias_add_f32(
    float* __restrict__ tensor,
    const float* __restrict__ bias,
    int C_out, int spatial
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = C_out * spatial;
    if (tid >= total) return;
    int c = tid / spatial;
    tensor[tid] += bias[c];
}

extern "C" __global__ void bias_add_f16(
    __half* __restrict__ tensor,
    const __half* __restrict__ bias,
    int C_out, int spatial
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = C_out * spatial;
    if (tid >= total) return;
    int c = tid / spatial;
    tensor[tid] = __hadd(tensor[tid], bias[c]);
}

// col2im: the scatter half of conv_transpose2d (inverse of im2col).
//
// T is [N*IH*IW, CO*KH*KW] row-major — produced by a strided-batched GEMM
// (one [IH*IW, CO*KH*KW] block per batch item). Each output element sums the
// kernel taps that scatter into it:
//   out[n,co,a,b] = Σ_{u,v} T[(n*IH+i)*IW + j, co*KH*KW + u*KW + v]
//     where i = (a + pad - u*dilation)/stride when divisible and in range,
//     and likewise j for b. Positions never reached (e.g. output_padding
//     rows) correctly stay 0 because every thread writes its accumulator.
#define COL2IM_BODY(TY_READ, ACC_T)                                                 \
    int tid = blockIdx.x * blockDim.x + threadIdx.x;                                \
    int total = N * CO * OH * OW;                                                   \
    if (tid >= total) return;                                                       \
    int b = tid % OW;                                                               \
    int a = (tid / OW) % OH;                                                        \
    int co = (tid / (OW * OH)) % CO;                                                \
    int n = tid / (OW * OH * CO);                                                   \
    ACC_T acc = 0;                                                                  \
    for (int u = 0; u < KH; u++) {                                                  \
        int ra = a + pad - u * dilation;                                            \
        if (ra < 0 || (ra % stride) != 0) continue;                                 \
        int i = ra / stride;                                                        \
        if (i >= IH) continue;                                                      \
        const TY_READ* t_row = T + ((size_t)(n * IH + i) * IW) * (CO * KH * KW)     \
                             + co * KH * KW + u * KW;                               \
        for (int v = 0; v < KW; v++) {                                              \
            int rb = b + pad - v * dilation;                                        \
            if (rb < 0 || (rb % stride) != 0) continue;                             \
            int j = rb / stride;                                                    \
            if (j >= IW) continue;                                                  \
            acc += (ACC_T)(float)t_row[(size_t)j * (CO * KH * KW) + v];             \
        }                                                                           \
    }

extern "C" __global__ void col2im_f32(
    const float* __restrict__ T,
    float* __restrict__ out,
    int N, int CO, int IH, int IW, int OH, int OW,
    int KH, int KW, int pad, int stride, int dilation
) {
    COL2IM_BODY(float, float)
    out[tid] = acc;
}

extern "C" __global__ void col2im_f16(
    const __half* __restrict__ T,
    __half* __restrict__ out,
    int N, int CO, int IH, int IW, int OH, int OW,
    int KH, int KW, int pad, int stride, int dilation
) {
    COL2IM_BODY(__half, float)
    out[tid] = __float2half(acc);
}
// Split-K reduction: out[i] = sum_s scratch[s * mn + i].
// Used when the conv weight-gradient GEMM has a tiny M*N but a huge K
// (e.g. [25, 36864] x [36864, 32]): rocBLAS runs that shape on a handful of
// CUs, so it is split over K into `splits` independent strided-batched GEMMs
// and the partials are summed here.
extern "C" __global__ void reduce_splitk_f32(
    const float* __restrict__ scratch,
    float* __restrict__ out,
    int splits, int mn
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= mn) return;
    float acc = 0.f;
    for (int s = 0; s < splits; s++) acc += scratch[s * mn + tid];
    out[tid] = acc;
}

extern "C" __global__ void reduce_splitk_f16(
    const __half* __restrict__ scratch,
    __half* __restrict__ out,
    int splits, int mn
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= mn) return;
    float acc = 0.f;
    for (int s = 0; s < splits; s++) acc += __half2float(scratch[s * mn + tid]);
    out[tid] = __float2half(acc);
}

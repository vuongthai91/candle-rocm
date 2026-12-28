// im2col + bias_add kernels for GPU conv2d
// Used by candle-rocm's conv2d via im2col + rocBLAS GEMM

#include "hip_utils.h"
#include <hip/hip_fp16.h>

// im2col: (N, C, H, W) -> (N, C*Kh*Kw, H_out*W_out)
// Each thread: one (n, h_out, w_out) -> harvest C*Kh*Kw input values
extern "C" __global__ void im2col_f32(
    const float* __restrict__ input,
    float* __restrict__ output,
    int N, int C, int H, int W,
    int K_h, int K_w,
    int pad, int stride, int dilation,
    int H_out, int W_out
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * H_out * W_out;
    if (tid >= total) return;

    int w_out = tid % W_out;
    int h_out = (tid / W_out) % H_out;
    int n = tid / (H_out * W_out);

    int h_start = h_out * stride - pad;
    int w_start = w_out * stride - pad;

    const int col_hw = H_out * W_out;
    // Batch-major columns: batch n owns columns [n*col_hw, (n+1)*col_hw).
    // (Without the n term every batch item collided on the same columns and
    // the GEMM read uninitialized memory for n >= 1.)
    int col_stride = N * col_hw;  // stride in output for each row

    for (int c = 0; c < C; c++) {
        for (int kh = 0; kh < K_h; kh++) {
            for (int kw = 0; kw < K_w; kw++) {
                int h_in = h_start + kh * dilation;
                int w_in = w_start + kw * dilation;
                int row = c * K_h * K_w + kh * K_w + kw;
                int col_idx = row * col_stride + n * col_hw + (h_out * W_out + w_out);

                float val = 0.0f;
                if (h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
                    int inp_idx = ((n * C + c) * H + h_in) * W + w_in;
                    val = input[inp_idx];
                }
                output[col_idx] = val;
            }
        }
    }
}

// F16 version: same logic, half precision
extern "C" __global__ void im2col_f16(
    const __half* __restrict__ input,
    __half* __restrict__ output,
    int N, int C, int H, int W,
    int K_h, int K_w,
    int pad, int stride, int dilation,
    int H_out, int W_out
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * H_out * W_out;
    if (tid >= total) return;

    int w_out = tid % W_out;
    int h_out = (tid / W_out) % H_out;
    int n = tid / (H_out * W_out);

    int h_start = h_out * stride - pad;
    int w_start = w_out * stride - pad;

    const int col_hw = H_out * W_out;
    int col_stride = N * col_hw;  // batch-major columns, see im2col_f32

    for (int c = 0; c < C; c++) {
        for (int kh = 0; kh < K_h; kh++) {
            for (int kw = 0; kw < K_w; kw++) {
                int h_in = h_start + kh * dilation;
                int w_in = w_start + kw * dilation;
                int row = c * K_h * K_w + kh * K_w + kw;
                int col_idx = row * col_stride + n * col_hw + (h_out * W_out + w_out);

                __half val = __float2half(0.0f);
                if (h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
                    int inp_idx = ((n * C + c) * H + h_in) * W + w_in;
                    val = input[inp_idx];
                }
                output[col_idx] = val;
            }
        }
    }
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
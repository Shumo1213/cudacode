#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include "settings.h"

// --- 辅助：Double AtomicAdd ---
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 600
#else
__device__ double atomicAdd(double* address, double val) {
    unsigned long long int* address_as_ull = (unsigned long long int*)address;
    unsigned long long int old = *address_as_ull, assumed;
    do {
        assumed = old;
        old = atomicCAS(address_as_ull, assumed,
                        __double_as_longlong(val + __longlong_as_double(assumed)));
    } while (assumed != old);
    return __longlong_as_double(old);
}
#endif

__device__ __forceinline__ bool is_in_D(double x, double y) {
    return (fabs(x) + fabs(y) < 2.0) && (y < 1.0);
}

// --- 初始化 ---
__global__ void init_kernel(double* A_coef, double* B_coef, double* RHS,
                            int M_loc, int N_loc, 
                            int start_i, int start_j,
                            double h1, double h2, double eps) 
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= M_loc || j >= N_loc) return;

    double x = X_MIN + (start_i + i + 0.5) * h1;
    double y = Y_MIN + (start_j + j + 0.5) * h2;

    double x_a = x - 0.5 * h1; 
    double y_a = y;
    double x_b = x;
    double y_b = y - 0.5 * h2;

    double val_a = is_in_D(x_a, y_a) ? 1.0 : (1.0 / eps);
    double val_b = is_in_D(x_b, y_b) ? 1.0 : (1.0 / eps);

    int idx = j * M_loc + i;
    A_coef[idx] = val_a;
    B_coef[idx] = val_b;

    // 显式置 0，防止未初始化内存
    RHS[idx] = is_in_D(x, y) ? 1.0 : 0.0;
}

// --- 计算对角预处理器 ---
__global__ void calc_diag_inv_kernel(double* inv_D, const double* __restrict__ A_coef, const double* __restrict__ B_coef,
                                     int M_loc, int N_loc,
                                     int start_i, int start_j,
                                     double h1, double h2, double eps,
                                     double h1_sq_inv, double h2_sq_inv)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= M_loc || j >= N_loc) return;
    
    int idx = j * M_loc + i;
    double a_i = A_coef[idx];
    double b_j = B_coef[idx];
    
    double a_ip1, b_jp1;

    if (i < M_loc - 1) {
        a_ip1 = A_coef[idx + 1];
    } else {
        double x_right = X_MIN + (start_i + i + 1.0) * h1;
        double y_right = Y_MIN + (start_j + j + 0.5) * h2;
        a_ip1 = is_in_D(x_right, y_right) ? 1.0 : (1.0 / eps);
    }
    
    if (j < N_loc - 1) {
        b_jp1 = B_coef[idx + M_loc];
    } else {
        double x_top = X_MIN + (start_i + i + 0.5) * h1;
        double y_top = Y_MIN + (start_j + j + 1.0) * h2;
        b_jp1 = is_in_D(x_top, y_top) ? 1.0 : (1.0 / eps);
    }
    
    double val = (a_ip1 + a_i) * h1_sq_inv + (b_jp1 + b_j) * h2_sq_inv;
    if (fabs(val) < 1e-20) val = 1.0; 

    inv_D[idx] = 1.0 / val;
}

// --- MatVec ---
__global__ void matvec_kernel(const double* __restrict__ u, double* w,
                              const double* __restrict__ A_coef, const double* __restrict__ B_coef,
                              int M_loc, int N_loc,
                              int start_i, int start_j, 
                              double h1, double h2, double eps,
                              double h1_sq_inv, double h2_sq_inv)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= M_loc || j >= N_loc) return;

    int idx_res = j * M_loc + i; 
    int lda_u = M_loc + 2;
    int idx_u_c = (j + 1) * lda_u + (i + 1); 
    
    double a_ij = A_coef[idx_res];
    double b_ij = B_coef[idx_res];
    
    double a_ip1;
    if (i < M_loc - 1) {
        a_ip1 = A_coef[idx_res + 1]; 
    } else {
        double x_r = X_MIN + (start_i + i + 1.0) * h1;
        double y_r = Y_MIN + (start_j + j + 0.5) * h2;
        a_ip1 = is_in_D(x_r, y_r) ? 1.0 : (1.0 / eps);
    }

    double b_jp1;
    if (j < N_loc - 1) {
        b_jp1 = B_coef[idx_res + M_loc]; 
    } else {
        double x_t = X_MIN + (start_i + i + 0.5) * h1;
        double y_t = Y_MIN + (start_j + j + 1.0) * h2;
        b_jp1 = is_in_D(x_t, y_t) ? 1.0 : (1.0 / eps);
    }
    
    double val_u_c = u[idx_u_c];
    double val_u_r = u[idx_u_c + 1];
    double val_u_l = u[idx_u_c - 1];
    double val_u_t = u[idx_u_c + lda_u];
    double val_u_b = u[idx_u_c - lda_u];
    
    double term_x = (a_ip1 * (val_u_r - val_u_c) - a_ij * (val_u_c - val_u_l)) * h1_sq_inv;
    double term_y = (b_jp1 * (val_u_t - val_u_c) - b_ij * (val_u_c - val_u_b)) * h2_sq_inv;

    w[idx_res] = -(term_x + term_y);
}

// --- Dot Product ---
__global__ void dot_product_kernel(const double* __restrict__ a, const double* __restrict__ b, double* d_res, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    double local_sum = 0.0;
    for (int i = idx; i < n; i += stride) {
        local_sum += a[i] * b[i];
    }

    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        local_sum += __shfl_down_sync(0xffffffff, local_sum, offset);
    }

    if ((threadIdx.x & 31) == 0) {
        atomicAdd(d_res, local_sum);
    }
}

// --- 向量操作 ---
__global__ void mult_kernel(double* z, const double* __restrict__ r, const double* __restrict__ inv_D, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int i = idx; i < n; i += stride) {
        z[i] = r[i] * inv_D[i];
    }
}

// 普通 axpy (用于 r, p 等紧凑数组)
__global__ void axpy_kernel(double* y, const double* __restrict__ x, double alpha, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int i = idx; i < n; i += stride) {
        y[i] += alpha * x[i];
    }
}

// 专门用于 u 的 axpy (处理 Halo 偏移)
// u: (M+2) x (N+2), p: M x N
__global__ void update_u_kernel(double* u, const double* __restrict__ p, double alpha, int M_loc, int N_loc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= M_loc || j >= N_loc) return;

    int idx_p = j * M_loc + i;            // p 是紧凑的
    int lda_u = M_loc + 2;
    int idx_u = (j + 1) * lda_u + (i + 1); // u 有 ghost 边框

    u[idx_u] += alpha * p[idx_p];
}

__global__ void xpay_kernel(double* y, const double* __restrict__ x, double beta, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int i = idx; i < n; i += stride) {
        y[i] = x[i] + beta * y[i];
    }
}

// --- Halo Packing ---
__global__ void pack_halo_kernel(const double* __restrict__ u, double* buf, int M_loc, int N_loc, int dir) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int lda = M_loc + 2;
    int limit = (dir < 2) ? N_loc : M_loc;
    
    if (idx < limit) {
        if (dir == 0) buf[idx] = u[(idx + 1) * lda + 1];
        else if (dir == 1) buf[idx] = u[(idx + 1) * lda + M_loc];
        else if (dir == 2) buf[idx] = u[1 * lda + (idx + 1)];
        else if (dir == 3) buf[idx] = u[N_loc * lda + (idx + 1)];
    }
}

__global__ void unpack_halo_kernel(double* u, const double* __restrict__ buf, int M_loc, int N_loc, int dir) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int lda = M_loc + 2;
    int limit = (dir < 2) ? N_loc : M_loc;

    if (idx < limit) {
        if (dir == 0) u[(idx + 1) * lda + 0] = buf[idx];
        else if (dir == 1) u[(idx + 1) * lda + M_loc + 1] = buf[idx];
        else if (dir == 2) u[0 * lda + (idx + 1)] = buf[idx];
        else if (dir == 3) u[(N_loc + 1) * lda + (idx + 1)] = buf[idx];
    }
}

// --- C Wrappers ---
extern "C" void launch_init(double* A, double* B, double* R, int M, int N, int si, int sj, double h1, double h2, double eps) {
    dim3 block(16, 16);
    dim3 grid((M + block.x - 1) / block.x, (N + block.y - 1) / block.y);
    init_kernel<<<grid, block>>>(A, B, R, M, N, si, sj, h1, h2, eps);
}

extern "C" void launch_diag_inv(double* inv_D, double* A, double* B, int M, int N, int si, int sj, double h1, double h2, double eps, double h1i, double h2i) {
    dim3 block(16, 16);
    dim3 grid((M + block.x - 1) / block.x, (N + block.y - 1) / block.y);
    calc_diag_inv_kernel<<<grid, block>>>(inv_D, A, B, M, N, si, sj, h1, h2, eps, h1i, h2i);
}

extern "C" void launch_mult(double* z, double* r, double* inv_D, int n) {
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    mult_kernel<<<blocks, threads>>>(z, r, inv_D, n);
}

extern "C" void launch_matvec(double* u, double* w, double* A, double* B, int M, int N, int si, int sj, double h1, double h2, double eps, double h1i, double h2i) {
    dim3 block(16, 16);
    dim3 grid((M + block.x - 1) / block.x, (N + block.y - 1) / block.y);
    matvec_kernel<<<grid, block>>>(u, w, A, B, M, N, si, sj, h1, h2, eps, h1i, h2i);
}

extern "C" void launch_dot(double* a, double* b, double* res, int n) {
    cudaMemset(res, 0, sizeof(double)); 
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    if (blocks > 256) blocks = 256; 
    dot_product_kernel<<<blocks, threads>>>(a, b, res, n);
}

extern "C" void launch_axpy(double* y, double* x, double alpha, int n) {
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    axpy_kernel<<<blocks, threads>>>(y, x, alpha, n);
}

// 新增 Wrapper
extern "C" void launch_update_u(double* u, double* p, double alpha, int M, int N) {
    dim3 block(16, 16);
    dim3 grid((M + block.x - 1) / block.x, (N + block.y - 1) / block.y);
    update_u_kernel<<<grid, block>>>(u, p, alpha, M, N);
}

extern "C" void launch_xpay(double* y, double* x, double beta, int n) {
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    xpay_kernel<<<blocks, threads>>>(y, x, beta, n);
}

extern "C" void launch_pack(double* u, double* buf, int M, int N, int dir) {
    int count = (dir < 2) ? N : M;
    int threads = 256;
    int blocks = (count + threads - 1) / threads;
    pack_halo_kernel<<<blocks, threads>>>(u, buf, M, N, dir);
}

extern "C" void launch_unpack(double* u, double* buf, int M, int N, int dir) {
    int count = (dir < 2) ? N : M;
    int threads = 256;
    int blocks = (count + threads - 1) / threads;
    unpack_halo_kernel<<<blocks, threads>>>(u, buf, M, N, dir);
}
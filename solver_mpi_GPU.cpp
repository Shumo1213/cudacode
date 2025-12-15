#include "solver_mpi_GPU.h"
#include <cuda_runtime.h>
#include <vector>
#include <cmath>
#include <iostream>
#include <fstream>
#include <algorithm>
#include <iomanip>

using std::vector;
using std::string;

// =======================================================
// Forward declarations: GPU kernels (.cu)
// =======================================================
void apply_A_cuda_device(int nx, int ny, int halo_nx,
                         const double* d_u_halo,
                         double* d_Ap,
                         double coeff, 
                         cudaStream_t stream);

double dot_cuda_device(const double* d_a, const double* d_b,
                       int n, cudaStream_t stream);

void axpy_cuda(double* d_y, const double* d_x,
               double a, int n, cudaStream_t stream);

void scale_cuda(double* d_x, double a, int n, cudaStream_t stream);

void diag_solve_cuda(double* d_z, const double* d_r,
                     const double* d_D, int n, cudaStream_t stream);

void vec_copy_cuda(double* d_y, const double* d_x,
                   int n, cudaStream_t stream);

void build_halo_interior_cuda(double* d_u_halo, const double* d_u,
                              int nx, int ny, int halo_nx, int halo_ny,
                              cudaStream_t stream);

void pack_halo_cuda(const double* d_u, int nx, int ny,
                    double* d_left, double* d_right,
                    double* d_bottom, double* d_top,
                    cudaStream_t stream);

void unpack_halo_cuda(double* d_u_halo,
                      const double* d_left, const double* d_right,
                      const double* d_bottom, const double* d_top,
                      int nx, int ny, int halo_nx, int halo_ny,
                      cudaStream_t stream);

// =======================================================
// 系数矩阵与源项构建
// =======================================================
void MPISolver2D::build_ab_F_D() {
    int Kloc = nx_ * ny_;
    F_.assign(Kloc, 0.0);
    Ddiag_.assign(Kloc, 0.0);
    
    double sum_F = 0.0;
    long long non_zero_count = 0;

    if (rank_ == 0) {
        std::cout << "\n=== build_ab_F_D (Modified for Geometry) ===\n";
        std::cout << "Condition: |x| + |y| < 2 AND y < 1\n";
        std::cout << "Bounding Box: [" << A1_ << ", " << B1_ << "] x [" 
                  << A2_ << ", " << B2_ << "]\n";
    }
    
    double diag_coeff = 4.0 * inv_h2_;
    
    for (int jj = 0; jj < ny_; ++jj) {
        int j = sub_.j0 + jj;
        for (int ii = 0; ii < nx_; ++ii) {
            int i = sub_.i0 + ii;
            
            double x = A1_ + i * h1_;
            double y = A2_ + j * h2_;
            
            int id = id_interior(ii, jj);

            bool inside = false;
            if ( (std::abs(x) + std::abs(y) < 2.0) && (y < 1.0) ) {
                inside = true;
            }

            if (inside) {
                F_[id] = 1.0; 
                Ddiag_[id] = diag_coeff;
                sum_F += F_[id];
                non_zero_count++;
            } 
            else {
                F_[id] = 0.0;
                Ddiag_[id] = diag_coeff; 
            }
        }
    }
    
    if (rank_ == 0) {
        std::cout << "F_ statistics:\n";
        std::cout << "  sum(F_) = " << sum_F << "\n";
        std::cout << "  average(F_) = " << (sum_F / Kloc) << "\n";
        std::cout << "  non-zero points = " << non_zero_count 
                  << " out of " << Kloc << " (" 
                  << (100.0 * non_zero_count / Kloc) << "%)\n";
        
        std::cout << "Sample F values:\n";
        for (int sample = 0; sample < 5; ++sample) {
            int ii = sample * nx_ / 5;
            int jj = sample * ny_ / 5;
            int id = id_interior(ii, jj);
            double x = A1_ + (sub_.i0 + ii) * h1_;
            double y = A2_ + (sub_.j0 + jj) * h2_;
            std::cout << "  (" << x << ", " << y << ") -> F=" << F_[id] << "\n";
        }
    }
}

// =======================================================
// 构造 / 析构
// =======================================================
MPISolver2D::MPISolver2D(int M, int N, MPI_Comm comm,
                         const DomainDecomposer& decomp)
    : M_(M), N_(N), comm_(comm),
      A1_(-2.0), B1_(2.0), 
      A2_(-2.0), B2_(2.0), 
      h1_(0.0), h2_(0.0), h_(0.0), eps_(0.0), inv_h2_(0.0)
{
    MPI_Comm_rank(comm_, &rank_);
    MPI_Comm_size(comm_, &size_);

    sub_ = decomp.subdomain_for_rank(rank_);
    nx_  = sub_.nx();
    ny_  = sub_.ny();

    halo_nx_ = nx_ + 2;
    halo_ny_ = ny_ + 2;

    h1_ = (B1_ - A1_) / M_;
    h2_ = (B2_ - A2_) / N_;
    h_  = std::max(h1_, h2_);
    eps_ = h_ * h_;
    inv_h2_ = 1.0 / (h_ * h_);

    setup_neighbors(decomp);
    gpu_allocated_ = false;

    cudaStreamCreate(&stream_);

    stats_.M = M_;
    stats_.N = N_;
    stats_.P = size_;
    
    if (rank_ == 0) {
        std::cout << "DEBUG: nx_=" << nx_ << " halo_nx_=" << halo_nx_ << std::endl;
    }
}

MPISolver2D::~MPISolver2D()
{
    free_gpu_vectors();
    cudaStreamDestroy(stream_);
}

// =======================================================
// 邻居关系设置
// =======================================================
void MPISolver2D::setup_neighbors(const DomainDecomposer& decomp)
{
    int Px = decomp.Px();
    int Py = decomp.Py();

    int ix = sub_.px;
    int iy = sub_.py;

    nbr_left_   = (ix > 0)    ?  iy      * Px + (ix - 1) : MPI_PROC_NULL;
    nbr_right_  = (ix < Px-1) ?  iy      * Px + (ix + 1) : MPI_PROC_NULL;
    nbr_bottom_ = (iy > 0)    ? (iy - 1) * Px + ix       : MPI_PROC_NULL;
    nbr_top_    = (iy < Py-1) ? (iy + 1) * Px + ix       : MPI_PROC_NULL;
}

// =======================================================
// GPU 内存分配 / 释放 - 修复版本
// =======================================================
void MPISolver2D::allocate_gpu_vectors()
{
    if (gpu_allocated_) return;

    int Kloc = nx_ * ny_;
    int Hloc = halo_nx_ * halo_ny_;

    cudaMalloc(&d_w_,    Kloc * sizeof(double));
    cudaMalloc(&d_r_,    Kloc * sizeof(double));
    cudaMalloc(&d_p_,    Kloc * sizeof(double));
    cudaMalloc(&d_Ap_,   Kloc * sizeof(double));
    cudaMalloc(&d_z_,    Kloc * sizeof(double));
    cudaMalloc(&d_znew_, Kloc * sizeof(double));
    cudaMalloc(&d_F_,    Kloc * sizeof(double));
    cudaMalloc(&d_D_,    Kloc * sizeof(double));
    cudaMalloc(&d_u_halo_, Hloc * sizeof(double));

    cudaMalloc(&d_left_send_,   ny_ * sizeof(double));
    cudaMalloc(&d_right_send_,  ny_ * sizeof(double));
    cudaMalloc(&d_bottom_send_, nx_ * sizeof(double));
    cudaMalloc(&d_top_send_,    nx_ * sizeof(double));
    cudaMalloc(&d_left_recv_,   ny_ * sizeof(double));
    cudaMalloc(&d_right_recv_,  ny_ * sizeof(double));
    cudaMalloc(&d_bottom_recv_, nx_ * sizeof(double));
    cudaMalloc(&d_top_recv_,    nx_ * sizeof(double));

    gpu_allocated_ = true;
}

// 【修复】添加空指针检查，防止 Segmentation Fault
void MPISolver2D::free_gpu_vectors()
{
    if (!gpu_allocated_) return;

    // 添加空指针检查
    if (d_w_) { cudaFree(d_w_); d_w_ = nullptr; }
    if (d_r_) { cudaFree(d_r_); d_r_ = nullptr; }
    if (d_p_) { cudaFree(d_p_); d_p_ = nullptr; }
    if (d_Ap_) { cudaFree(d_Ap_); d_Ap_ = nullptr; }
    if (d_z_) { cudaFree(d_z_); d_z_ = nullptr; }
    if (d_znew_) { cudaFree(d_znew_); d_znew_ = nullptr; }
    if (d_F_) { cudaFree(d_F_); d_F_ = nullptr; }
    if (d_D_) { cudaFree(d_D_); d_D_ = nullptr; }
    if (d_u_halo_) { cudaFree(d_u_halo_); d_u_halo_ = nullptr; }
    
    if (d_left_send_) { cudaFree(d_left_send_); d_left_send_ = nullptr; }
    if (d_right_send_) { cudaFree(d_right_send_); d_right_send_ = nullptr; }
    if (d_bottom_send_) { cudaFree(d_bottom_send_); d_bottom_send_ = nullptr; }
    if (d_top_send_) { cudaFree(d_top_send_); d_top_send_ = nullptr; }
    if (d_left_recv_) { cudaFree(d_left_recv_); d_left_recv_ = nullptr; }
    if (d_right_recv_) { cudaFree(d_right_recv_); d_right_recv_ = nullptr; }
    if (d_bottom_recv_) { cudaFree(d_bottom_recv_); d_bottom_recv_ = nullptr; }
    if (d_top_recv_) { cudaFree(d_top_recv_); d_top_recv_ = nullptr; }
    
    gpu_allocated_ = false;
}

// =======================================================
// Halo 交换 - 带计时版本
// =======================================================
void MPISolver2D::exchange_halo_gpu(const double* d_u)
{
    double t_start = MPI_Wtime();
    
    if (!gpu_allocated_) allocate_gpu_vectors();

    pack_halo_cuda(d_u, nx_, ny_,
                   d_left_send_, d_right_send_,
                   d_bottom_send_, d_top_send_,
                   stream_);

    host_left_send_.resize(ny_);
    host_right_send_.resize(ny_);
    host_bottom_send_.resize(nx_);
    host_top_send_.resize(nx_);

    cudaMemcpyAsync(host_left_send_.data(), d_left_send_, ny_ * sizeof(double), cudaMemcpyDeviceToHost, stream_);
    cudaMemcpyAsync(host_right_send_.data(), d_right_send_, ny_ * sizeof(double), cudaMemcpyDeviceToHost, stream_);
    cudaMemcpyAsync(host_bottom_send_.data(), d_bottom_send_, nx_ * sizeof(double), cudaMemcpyDeviceToHost, stream_);
    cudaMemcpyAsync(host_top_send_.data(), d_top_send_, nx_ * sizeof(double), cudaMemcpyDeviceToHost, stream_);
    cudaStreamSynchronize(stream_);

    host_left_recv_.resize(ny_);
    host_right_recv_.resize(ny_);
    host_bottom_recv_.resize(nx_);
    host_top_recv_.resize(nx_);

    if (nbr_left_ != MPI_PROC_NULL) {
        MPI_Sendrecv(host_left_send_.data(), ny_, MPI_DOUBLE, nbr_left_, 0,
                     host_left_recv_.data(), ny_, MPI_DOUBLE, nbr_left_, 1,
                     comm_, MPI_STATUS_IGNORE);
    } else std::fill(host_left_recv_.begin(), host_left_recv_.end(), 0.0);

    if (nbr_right_ != MPI_PROC_NULL) {
        MPI_Sendrecv(host_right_send_.data(), ny_, MPI_DOUBLE, nbr_right_, 1,
                     host_right_recv_.data(), ny_, MPI_DOUBLE, nbr_right_, 0,
                     comm_, MPI_STATUS_IGNORE);
    } else std::fill(host_right_recv_.begin(), host_right_recv_.end(), 0.0);

    if (nbr_bottom_ != MPI_PROC_NULL) {
        MPI_Sendrecv(host_bottom_send_.data(), nx_, MPI_DOUBLE, nbr_bottom_, 2,
                     host_bottom_recv_.data(), nx_, MPI_DOUBLE, nbr_bottom_, 3,
                     comm_, MPI_STATUS_IGNORE);
    } else std::fill(host_bottom_recv_.begin(), host_bottom_recv_.end(), 0.0);

    if (nbr_top_ != MPI_PROC_NULL) {
        MPI_Sendrecv(host_top_send_.data(), nx_, MPI_DOUBLE, nbr_top_, 3,
                     host_top_recv_.data(), nx_, MPI_DOUBLE, nbr_top_, 2,
                     comm_, MPI_STATUS_IGNORE);
    } else std::fill(host_top_recv_.begin(), host_top_recv_.end(), 0.0);

    cudaMemcpyAsync(d_left_recv_, host_left_recv_.data(), ny_ * sizeof(double), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_right_recv_, host_right_recv_.data(), ny_ * sizeof(double), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_bottom_recv_, host_bottom_recv_.data(), nx_ * sizeof(double), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_top_recv_, host_top_recv_.data(), nx_ * sizeof(double), cudaMemcpyHostToDevice, stream_);

    unpack_halo_cuda(d_u_halo_,
                     d_left_recv_, d_right_recv_,
                     d_bottom_recv_, d_top_recv_,
                     nx_, ny_, halo_nx_, halo_ny_, stream_);

    build_halo_interior_cuda(d_u_halo_, d_u, nx_, ny_, halo_nx_, halo_ny_, stream_);

    cudaStreamSynchronize(stream_);

    double t_end = MPI_Wtime();
    t_halo += (t_end - t_start);
}

// =======================================================
// apply_A_GPU - 带计时版本
// =======================================================
void MPISolver2D::apply_A_GPU(const double* d_u, double* d_Au)
{
    exchange_halo_gpu(d_u);

    double t_start = MPI_Wtime();
    
    apply_A_cuda_device(nx_, ny_, halo_nx_, d_u_halo_, d_Au, inv_h2_, stream_);
    cudaStreamSynchronize(stream_);
    
    double t_end = MPI_Wtime();
    t_laplace += (t_end - t_start);
}

// =======================================================
// 辅助函数：带计时的全局点积
// =======================================================
double MPISolver2D::global_dot_product(const double* d_a, const double* d_b) {
    int Kloc = nx_ * ny_;
    
    double t0 = MPI_Wtime();
    
    double local_dot = dot_cuda_device(d_a, d_b, Kloc, stream_);
    
    double t1 = MPI_Wtime();
    t_reduce_loc += (t1 - t0);

    double global_dot = 0.0;
    MPI_Allreduce(&local_dot, &global_dot, 1, MPI_DOUBLE, MPI_SUM, comm_);
    
    double t2 = MPI_Wtime();
    t_allreduce += (t2 - t1);

    return global_dot;
}

// =======================================================
// PCG求解 - 带详细计时版本
// =======================================================
int MPISolver2D::pcg(double tol, double rtol, int maxIt, bool verbose)
{
    t_init = 0.0;
    t_laplace = 0.0;
    t_updates = 0.0;
    t_reduce_loc = 0.0;
    t_halo = 0.0;
    t_allreduce = 0.0;
    t_total = 0.0;

    double t_start_total = MPI_Wtime();
    
    const int Kloc = nx_ * ny_;
    if (!gpu_allocated_) allocate_gpu_vectors();
    
    verbose = true;
    
    if (verbose && rank_ == 0) {
        std::cout << "\n=== PCG START ===\n";
    }
    
    double t_init_start = MPI_Wtime();
    
    cudaMemcpyAsync(d_F_, F_.data(), Kloc * sizeof(double), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_D_, Ddiag_.data(), Kloc * sizeof(double), cudaMemcpyHostToDevice, stream_);
    cudaStreamSynchronize(stream_);
    
    cudaMemsetAsync(d_w_, 0, Kloc * sizeof(double), stream_);
    vec_copy_cuda(d_r_, d_F_, Kloc, stream_);
    cudaStreamSynchronize(stream_);
    
    t_init = MPI_Wtime() - t_init_start;
    
    double rr_glob = global_dot_product(d_r_, d_r_);
    double normF = std::sqrt(rr_glob);  
    
    if (verbose && rank_ == 0) {
        std::cout << "\nInitial residual calculation:\n";
        std::cout << "rr_glob = " << rr_glob << "\n";
        std::cout << "sqrt(rr_glob) = " << normF << "\n";
        std::cout << "tol = " << tol << "\n";
        
        if (normF < 1e-10) {
            std::cout << "WARNING: normF too small! Setting to 1.0 for relative tolerance.\n";
            normF = 1.0;
        }
    }
    
    double t_up_start = MPI_Wtime();
    diag_solve_cuda(d_z_, d_r_, d_D_, Kloc, stream_);
    vec_copy_cuda(d_p_, d_z_, Kloc, stream_);
    cudaStreamSynchronize(stream_);
    t_updates += (MPI_Wtime() - t_up_start);
    
    double zr_glob = global_dot_product(d_z_, d_r_);
    
    if (verbose && rank_ == 0) {
        std::cout << "\nPCG initialization:\n";
        std::cout << "zr_glob = " << zr_glob << "\n";
        std::cout << "Starting iterations...\n";
    }
    
    int it = 0;
    for (; it < maxIt; ++it) {
        apply_A_GPU(d_p_, d_Ap_);
        
        double pAp_glob = global_dot_product(d_p_, d_Ap_);
        
        if (std::abs(pAp_glob) < 1e-15) {
            if (verbose && rank_ == 0) {
                std::cout << "ERROR: pAp_glob = " << pAp_glob << " (too small)\n";
            }
            break;
        }
        
        double alpha = zr_glob / pAp_glob;
        
        t_up_start = MPI_Wtime();
        axpy_cuda(d_w_, d_p_, alpha, Kloc, stream_);
        axpy_cuda(d_r_, d_Ap_, -alpha, Kloc, stream_);
        cudaStreamSynchronize(stream_);
        t_updates += (MPI_Wtime() - t_up_start);
        
        double rr_glob2 = global_dot_product(d_r_, d_r_);
        double norm_r = std::sqrt(rr_glob2);
        
        if (verbose && rank_ == 0 && (it < 10 || it % 100 == 0)) {
            std::cout << "[PCG] iter=" << it 
                      << " ||r||=" << norm_r 
                      << " rel=" << norm_r/normF
                      << " alpha=" << alpha 
                      << " pAp=" << pAp_glob << "\n";
        }
        
        if (norm_r / normF < rtol) { 
            ++it; 
            if (verbose && rank_ == 0) {
                std::cout << "\nConverged! iter=" << it 
                          << ", ||r||/||F|| = " << (norm_r/normF) 
                          << " < " << rtol << "\n";
            }
            break; 
        }
        
        t_up_start = MPI_Wtime();
        diag_solve_cuda(d_znew_, d_r_, d_D_, Kloc, stream_);
        cudaStreamSynchronize(stream_);
        t_updates += (MPI_Wtime() - t_up_start);
        
        double zr_new_glob = global_dot_product(d_znew_, d_r_);
        
        double beta = zr_new_glob / zr_glob;
        
        t_up_start = MPI_Wtime();
        scale_cuda(d_p_, beta, Kloc, stream_);
        axpy_cuda(d_p_, d_znew_, 1.0, Kloc, stream_);
        vec_copy_cuda(d_z_, d_znew_, Kloc, stream_);
        cudaStreamSynchronize(stream_);
        t_updates += (MPI_Wtime() - t_up_start);
        
        zr_glob = zr_new_glob;
    }
    
    w_.resize(Kloc);
    cudaMemcpyAsync(w_.data(), d_w_, Kloc * sizeof(double), cudaMemcpyDeviceToHost, stream_);
    cudaStreamSynchronize(stream_);
    
    stats_.iters = it;
    
    if (verbose && rank_ == 0) {
        std::cout << "\n=== PCG FINISHED ===\n";
        std::cout << "Total iterations: " << it << "\n";
    }
    
    t_total = MPI_Wtime() - t_start_total;
    double t_finalize = t_total - (t_init + t_laplace + t_updates + t_reduce_loc + t_halo + t_allreduce);

    if (rank_ == 0) {
        std::cout << "\n=======================================================\n";
        std::cout << "Performance Profile (Matching PDF Report Table 10)\n";
        std::cout << "Grid: " << stats_.M << " x " << stats_.N 
                  << " | Procs: " << stats_.P << " | Iterations: " << stats_.iters << "\n";
        std::cout << "-------------------------------------------------------\n";
        std::cout << std::left << std::setw(25) << "Category" 
                  << std::setw(15) << "Time (s)" 
                  << std::setw(10) << "Percentage" << "\n";
        std::cout << "-------------------------------------------------------\n";
        
        auto print_row = [&](const char* name, double t) {
            std::cout << std::left << std::setw(25) << name 
                      << std::fixed << std::setprecision(4) << std::setw(15) << t
                      << std::fixed << std::setprecision(2) << (t / t_total * 100.0) << " %\n";
        };

        print_row("Initialization", t_init);
        print_row("Laplace Operator", t_laplace);
        print_row("Update Operators", t_updates);
        print_row("Local Reductions", t_reduce_loc);
        print_row("MPI Halo Exchange", t_halo);
        print_row("MPI Allreduce", t_allreduce);
        print_row("Finalize/Other", t_finalize);
        std::cout << "-------------------------------------------------------\n";
        print_row("Total Time", t_total);
        std::cout << "=======================================================\n";
    }
    
    return it;
}

// =======================================================
// 收集并保存解
// =======================================================
void MPISolver2D::gather_and_save(const std::string& fname) const
{
    int Kloc = nx_ * ny_;
    std::vector<double> loc(Kloc);
    for (int jj = 0; jj < ny_; ++jj)
        for (int ii = 0; ii < nx_; ++ii)
            loc[id_interior(ii, jj)] = w_[id_interior(ii, jj)];

    int locCount = Kloc;
    std::vector<int> counts(size_), displs(size_);
    MPI_Gather(&locCount, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, comm_);
    if (rank_ == 0) {
        displs[0] = 0;
        for (int i = 1; i < size_; ++i)
            displs[i] = displs[i - 1] + counts[i - 1];
    }

    std::vector<double> global;
    int totalCount = 0;
    if (rank_ == 0) {
        totalCount = displs[size_ - 1] + counts[size_ - 1];
        global.resize(totalCount);
    }

    MPI_Gatherv(loc.data(), locCount, MPI_DOUBLE,
                global.data(), counts.data(), displs.data(),
                MPI_DOUBLE, 0, comm_);

    if (rank_ == 0) {
        std::ofstream f(fname);
        if (!f) { std::cerr << "[Error] Cannot open file: " << fname << "\n"; return; }
        for (double v : global) f << v << "\n";
        std::cerr << "[Info] Solution saved to " << fname << "\n";
    }
}
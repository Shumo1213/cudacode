#pragma once

#include <vector>
#include <string>
#include <mpi.h>
#include <cuda_runtime.h>

#include "domain_decomp_GPU.h"

// 用于记录统计信息（迭代次数等）
struct SolverStats {
    int M = 0;
    int N = 0;
    int P = 0;
    int iters = 0;
};

class MPISolver2D {
public:
    MPISolver2D(int M, int N, MPI_Comm comm,
                const DomainDecomposer& decomp);
    ~MPISolver2D();

    // === 新增：详细性能计时器 ===
    double t_init;          // Инициализация (Initialization)
    double t_laplace;       // Оператор Лапласа (Laplace Operator - 计算部分)
    double t_updates;       // Операторы обновления (Update Operators - AXPY等)
    double t_reduce_loc;    // Локальные редукции (Local Reductions - GPU内求和)
    double t_halo;          // MPI halo exchange (边界交换)
    double t_allreduce;     // MPI Allreduce (全局归约)
    double t_total;         // Всего (Total Loop Time)

    // 组装系数矩阵（对角预条件）、右端项等（你原来的函数）
    void build_ab_F_D();

    // PCG 求解
    int pcg(double tol, double rtol, int maxIt, bool verbose);

    // 收集并输出解到文件
    void gather_and_save(const std::string& fname) const;

    const SolverStats& stats() const { return stats_; }

private:
    // ====== 基本 MPI / 网格信息 ======
    int M_;          // 全局网格节点数（含边界）
    int N_;
    MPI_Comm comm_;
    int rank_ = 0;
    int size_ = 1;

    Subdomain sub_;  // 本进程子域
    int nx_ = 0;     // 本子域内部点数（x 方向）
    int ny_ = 0;     // 本子域内部点数（y 方向）

    int halo_nx_ = 0;  // = nx_ + 2
    int halo_ny_ = 0;  // = ny_ + 2

    // 物理参数 / 网格步长（与你原代码保持一致）
    double A1_ = 0.0, B1_ = 1.0;
    double A2_ = 0.0, B2_ = 1.0;
    double h1_ = 0.0, h2_ = 0.0, h_ = 0.0;
    double eps_ = 0.0;
    double inv_h2_ = 0.0; 
    
    // 邻居进程号（无邻居则 MPI_PROC_NULL）
    int nbr_left_   = MPI_PROC_NULL;
    int nbr_right_  = MPI_PROC_NULL;
    int nbr_bottom_ = MPI_PROC_NULL;
    int nbr_top_    = MPI_PROC_NULL;

    // ====== CPU 端向量 ======
    std::vector<double> F_;      // 右端项
    std::vector<double> Ddiag_;  // 对角预条件
    std::vector<double> w_;      // 解向量（本子域内部）

    // ====== GPU 端向量（device pointers） ======
    double* d_w_    = nullptr;
    double* d_r_    = nullptr;
    double* d_p_    = nullptr;
    double* d_Ap_   = nullptr;
    double* d_z_    = nullptr;
    double* d_znew_ = nullptr;
    double* d_F_    = nullptr;
    double* d_D_    = nullptr;

    // halo 区
    double* d_u_halo_ = nullptr;

    // halo 发送 / 接收缓冲（device）
    double* d_left_send_   = nullptr;
    double* d_right_send_  = nullptr;
    double* d_bottom_send_ = nullptr;
    double* d_top_send_    = nullptr;

    double* d_left_recv_   = nullptr;
    double* d_right_recv_  = nullptr;
    double* d_bottom_recv_ = nullptr;
    double* d_top_recv_    = nullptr;

    // halo 发送 / 接收缓冲（host）
    std::vector<double> host_left_send_;
    std::vector<double> host_right_send_;
    std::vector<double> host_bottom_send_;
    std::vector<double> host_top_send_;

    std::vector<double> host_left_recv_;
    std::vector<double> host_right_recv_;
    std::vector<double> host_bottom_recv_;
    std::vector<double> host_top_recv_;

    // ====== CUDA stream / 标志 ======
    cudaStream_t stream_;
    bool gpu_allocated_ = false;

    // 统计
    SolverStats stats_;

private:
    // 计算本子域邻居
    void setup_neighbors(const DomainDecomposer& decomp);

    // 1D 编号 (ii, jj) -> idx, 对应 nx_ x ny_ 内部网格
    inline int id_interior(int ii, int jj) const {
        return jj * nx_ + ii;
    }

    // GPU 内存管理
    void allocate_gpu_vectors();
    void free_gpu_vectors();

    // 在 GPU 上进行 halo 交换（与 .cu 中的 pack/unpack/build 配合）
    void exchange_halo_gpu(const double* d_u);

    // 在 GPU 上应用矩阵 A：给定 d_u，返回 d_Au
    void apply_A_GPU(const double* d_u, double* d_Au);
    
    // 辅助函数：带计时的全局点积
    double global_dot_product(const double* d_a, const double* d_b);
};
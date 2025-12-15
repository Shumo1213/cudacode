#include <mpi.h>
#include <omp.h>
#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <iomanip>
#include <string>
#include <fstream> // 用于文件输出

// =================================================================
// 1. 配置与几何定义 (Variant 6: 切角正方形)
// =================================================================

// 物理区域 D: |x| + |y| < 2  AND  y < 1
// 虚构矩形 Π: 使用 [-2.0, 2.0] x [-2.0, 2.0] 包围它
const double PHY_X_MIN = -2.0;
const double PHY_X_MAX =  2.0;
const double PHY_Y_MIN = -2.0;
const double PHY_Y_MAX =  2.0;

const double SOLVER_TOL = 1e-6;
const int MAX_ITER = 20000; 

// 判断点是否在区域 D 内 (线程安全)
inline bool is_in_domain(double x, double y) {
    // 1. 基本菱形: |x| + |y| < 2
    // 2. 切顶条件: y < 1
    return (std::abs(x) + std::abs(y) < 2.0) && (y < 1.0);
}

// 解析计算线段在区域 D 内的长度比例 (区间重叠法)
// 线程安全，用于计算系数
double get_fraction_analytic(double x1, double y1, double x2, double y2) {
    // 1. 如果两端点都在内，比例为 1.0
    if (is_in_domain(x1, y1) && is_in_domain(x2, y2)) return 1.0;

    // 2. 计算线段所在的直线与区域 D 的交集区间 [valid_min, valid_max]
    double valid_min = 1e9, valid_max = -1e9;
    
    // 情况 A: 垂直线段 (x 固定, y 变化)
    if (std::abs(x1 - x2) < 1e-12) {
        double x = x1;
        // 边界1: |x| + |y| < 2  =>  |y| < 2 - |x|
        double limit = 2.0 - std::abs(x);
        
        if (limit <= 0) return 0.0; // 直线完全在菱形外
        
        double y_bottom = -limit;
        double y_top_rhombus = limit;
        
        // 边界2: y < 1
        double y_top = std::min(y_top_rhombus, 1.0);
        
        if (y_bottom >= y_top) return 0.0; // 有效区间为空
        
        valid_min = y_bottom;
        valid_max = y_top;
    }
    // 情况 B: 水平线段 (y 固定, x 变化)
    else {
        double y = y1;
        // 边界1: y < 1
        if (y >= 1.0) return 0.0;
        
        // 边界2: |x| + |y| < 2
        double limit = 2.0 - std::abs(y);
        
        if (limit <= 0) return 0.0;
        
        valid_min = -limit;
        valid_max = limit;
    }

    // 3. 计算线段区间与有效区间的重叠
    double p_start = (std::abs(x1 - x2) < 1e-12) ? y1 : x1;
    double p_end   = (std::abs(x1 - x2) < 1e-12) ? y2 : x2;
    
    double seg_min = std::min(p_start, p_end);
    double seg_max = std::max(p_start, p_end);
    double seg_len = seg_max - seg_min;
    
    if (seg_len < 1e-12) return 0.0;

    double overlap_min = std::max(seg_min, valid_min);
    double overlap_max = std::min(seg_max, valid_max);
    
    if (overlap_min >= overlap_max) return 0.0; // 无重叠
    
    return (overlap_max - overlap_min) / seg_len;
}

// =================================================================
// 2. 求解器类
// =================================================================

class ParallelSolver {
    int rank, size;
    int M, N;           
    int px, py;         
    int cx, cy;         
    int sx, ex, len_x;  
    int sy, ey, len_y;  
    int ldim_x, ldim_y; 

    double h1, h2;
    double epsilon;

    int left, right, down, up;

    std::vector<double> a_coef;
    std::vector<double> b_coef;
    std::vector<double> F_rhs;
    std::vector<double> diag_precond; 

public:
    ParallelSolver(int GM, int GN) : M(GM), N(GN) {
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &size);

        // 自动计算拓扑 (MPI_Dims_create)
        std::vector<int> dims(2, 0); // 使用 vector(size, val) 初始化以兼容旧标准
        MPI_Dims_create(size, 2, dims.data());
        px = dims[0]; py = dims[1];
        
        cx = rank % px;
        cy = rank / px;

        // 区域分解逻辑 (处理余数)
        // 局部 lambda 替代方案：直接在构造函数内计算
        {
            // X 方向分解
            int base = M / px;
            int rem = M % px;
            if (cx < rem) { len_x = base + 1; sx = cx * len_x; } 
            else { len_x = base; sx = rem * (base + 1) + (cx - rem) * base; }
            ex = sx + len_x;

            // Y 方向分解
            base = N / py;
            rem = N % py;
            if (cy < rem) { len_y = base + 1; sy = cy * len_y; } 
            else { len_y = base; sy = rem * (base + 1) + (cy - rem) * base; }
            ey = sy + len_y;
        }

        ldim_x = len_x + 2; 
        ldim_y = len_y + 2;

        left  = (cx > 0)      ? rank - 1 : MPI_PROC_NULL;
        right = (cx < px - 1) ? rank + 1 : MPI_PROC_NULL;
        down  = (cy > 0)      ? rank - px : MPI_PROC_NULL;
        up    = (cy < py - 1) ? rank + px : MPI_PROC_NULL;

        h1 = (PHY_X_MAX - PHY_X_MIN) / M;
        h2 = (PHY_Y_MAX - PHY_Y_MIN) / N;
        double h_max = std::max(h1, h2);
        epsilon = h_max * h_max; 

        int sz = ldim_x * ldim_y;
        
        // OpenMP First Touch 优化: 并行初始化内存以将其绑定到对应核心的 NUMA 节点
        #pragma omp parallel for schedule(static)
        for(int i=0; i<sz; ++i) {
            // 仅仅是写入操作，实际值稍后覆盖
        }
        
        a_coef.resize(sz); b_coef.resize(sz); F_rhs.resize(sz); diag_precond.resize(sz);

        setup_coefficients();
        setup_preconditioner(); 
    }

    inline int idx(int i, int j) { return j * ldim_x + i; }

    void setup_coefficients() {
        // 使用 collapse(2) 将两层循环合并，增加 OpenMP 并行度
        #pragma omp parallel for collapse(2)
        for (int j = 1; j <= len_y; ++j) {
            for (int i = 1; i <= len_x + 1; ++i) {
                double x_edge = PHY_X_MIN + (sx + i - 1 - 0.5) * h1;
                double y_bot  = PHY_Y_MIN + (sy + j - 1 - 0.5) * h2;
                double y_top  = PHY_Y_MIN + (sy + j - 0.5) * h2;
                double l = get_fraction_analytic(x_edge, y_bot, x_edge, y_top);
                a_coef[idx(i, j)] = l + (1.0 - l) / epsilon;
            }
        }
        
        #pragma omp parallel for collapse(2)
        for (int j = 1; j <= len_y + 1; ++j) {
            for (int i = 1; i <= len_x; ++i) {
                double y_edge = PHY_Y_MIN + (sy + j - 1 - 0.5) * h2;
                double x_left = PHY_X_MIN + (sx + i - 1 - 0.5) * h1;
                double x_right= PHY_X_MIN + (sx + i - 0.5) * h1;
                double l = get_fraction_analytic(x_left, y_edge, x_right, y_edge);
                b_coef[idx(i, j)] = l + (1.0 - l) / epsilon;
            }
        }

        #pragma omp parallel for collapse(2)
        for (int j = 1; j <= len_y; ++j) {
            for (int i = 1; i <= len_x; ++i) {
                // 简单的 2x2 子采样计算面积占比
                int in_count = 0;
                double x_base = PHY_X_MIN + (sx + i - 1 - 0.5) * h1;
                double y_base = PHY_Y_MIN + (sy + j - 1 - 0.5) * h2;
                for(int si=0; si<2; ++si) {
                    for(int sj=0; sj<2; ++sj) {
                        double xx = x_base + (si+0.5)*0.5*h1;
                        double yy = y_base + (sj+0.5)*0.5*h2;
                        if(is_in_domain(xx, yy)) in_count++;
                    }
                }
                double area_frac = in_count / 4.0;
                // Variant 6: f(x,y) = 1
                F_rhs[idx(i, j)] = (area_frac > 0) ? (1.0 * area_frac) : 0.0;
            }
        }
    }

    void setup_preconditioner() {
        double h1_sq = h1 * h1;
        double h2_sq = h2 * h2;
        
        #pragma omp parallel for collapse(2)
        for (int j = 1; j <= len_y; ++j) {
            for (int i = 1; i <= len_x; ++i) {
                double val = (a_coef[idx(i+1, j)] + a_coef[idx(i, j)]) / h1_sq 
                           + (b_coef[idx(i, j+1)] + b_coef[idx(i, j)]) / h2_sq;
                diag_precond[idx(i, j)] = 1.0 / val;
            }
        }
    }

    // Halo Exchange: 必须由主线程调用 (MPI_THREAD_FUNNELED)
    void exchange(std::vector<double>& u) {
        MPI_Status status;
        std::vector<double> s_buf(std::max(len_x, len_y)), r_buf(std::max(len_x, len_y));

        if (right != MPI_PROC_NULL) {
             for(int k=0; k<len_y; ++k) s_buf[k] = u[idx(len_x, k+1)];
             MPI_Sendrecv(s_buf.data(), len_y, MPI_DOUBLE, right, 0, r_buf.data(), len_y, MPI_DOUBLE, right, 0, MPI_COMM_WORLD, &status);
             for(int k=0; k<len_y; ++k) u[idx(len_x+1, k+1)] = r_buf[k];
        }
        if (left != MPI_PROC_NULL) {
             for(int k=0; k<len_y; ++k) s_buf[k] = u[idx(1, k+1)];
             MPI_Sendrecv(s_buf.data(), len_y, MPI_DOUBLE, left, 0, r_buf.data(), len_y, MPI_DOUBLE, left, 0, MPI_COMM_WORLD, &status);
             for(int k=0; k<len_y; ++k) u[idx(0, k+1)] = r_buf[k];
        }
        if (up != MPI_PROC_NULL)
            MPI_Sendrecv(&u[idx(1, len_y)], len_x, MPI_DOUBLE, up, 1, &u[idx(1, len_y+1)], len_x, MPI_DOUBLE, up, 1, MPI_COMM_WORLD, &status);
        if (down != MPI_PROC_NULL)
            MPI_Sendrecv(&u[idx(1, 1)], len_x, MPI_DOUBLE, down, 1, &u[idx(1, 0)], len_x, MPI_DOUBLE, down, 1, MPI_COMM_WORLD, &status);
    }

    void apply_operator(std::vector<double>& u, std::vector<double>& w) {
        // 1. 通信 (Serial/Master thread)
        exchange(u);
        
        double h1_sq = h1 * h1;
        double h2_sq = h2 * h2;

        // 2. 计算 (OpenMP Parallel)
        #pragma omp parallel for collapse(2)
        for (int j = 1; j <= len_y; ++j) {
            for (int i = 1; i <= len_x; ++i) {
                double term_x = (a_coef[idx(i+1, j)] * (u[idx(i+1, j)] - u[idx(i, j)]) 
                               - a_coef[idx(i, j)]   * (u[idx(i, j)] - u[idx(i-1, j)])) / h1_sq;
                double term_y = (b_coef[idx(i, j+1)] * (u[idx(i, j+1)] - u[idx(i, j)]) 
                               - b_coef[idx(i, j)]   * (u[idx(i, j)] - u[idx(i, j-1)])) / h2_sq;
                w[idx(i, j)] = - (term_x + term_y);
            }
        }
    }

    double dot_product(const std::vector<double>& v1, const std::vector<double>& v2) {
        double local = 0.0;
        
        // OpenMP 归约
        #pragma omp parallel for reduction(+:local)
        for (int j = 1; j <= len_y; ++j) {
            for (int i = 1; i <= len_x; ++i) {
                local += v1[idx(i, j)] * v2[idx(i, j)];
            }
        }
        
        local *= (h1 * h2);
        double global;
        MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        return global;
    }

    // [新增功能] 将本进程的结果写入独立文件，供可视化使用
    void save_partial_result(const std::vector<double>& u) {
        std::string fname = "solution_rank_" + std::to_string(rank) + ".txt";
        std::ofstream outfile(fname.c_str());
        
        if (!outfile.is_open()) {
            std::cerr << "Rank " << rank << ": Error opening file " << fname << std::endl;
            return;
        }

        outfile << std::fixed << std::setprecision(6);
        
        for (int j = 1; j <= len_y; ++j) {
            for (int i = 1; i <= len_x; ++i) {
                // 计算全局物理坐标
                double x = PHY_X_MIN + (sx + i - 1 + 0.5) * h1;
                double y = PHY_Y_MIN + (sy + j - 1 + 0.5) * h2;
                double val = u[idx(i, j)];
                
                // 格式: x y u
                outfile << x << " " << y << " " << val << "\n";
            }
        }
        outfile.close();
    }

    void solve() {
        int sz = ldim_x * ldim_y;
        std::vector<double> u(sz, 0.0);
        std::vector<double> r = F_rhs; 
        std::vector<double> z(sz), p(sz), w(sz);

        // 初始化预处理向量
        #pragma omp parallel for
        for(int k=0; k<sz; ++k) z[k] = diag_precond[k] * r[k];
        
        p = z;
        double rho = dot_product(r, z);
        
        double start_time = MPI_Wtime();
        int k;
        double final_residual = 0.0;

        for (k = 0; k < MAX_ITER; ++k) {
            apply_operator(p, w);
            double alpha = rho / dot_product(p, w);

            double r2_local = 0.0;
            
            // 向量更新与残差计算合并 (OpenMP)
            #pragma omp parallel for reduction(+:r2_local)
            for (int j = 1; j <= len_y; ++j) {
                for (int i = 1; i <= len_x; ++i) {
                    int id = idx(i, j);
                    u[id] += alpha * p[id];
                    r[id] -= alpha * w[id];
                    r2_local += r[id] * r[id];
                }
            }
            
            double r2_global;
            MPI_Allreduce(&r2_local, &r2_global, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            final_residual = std::sqrt(r2_global * h1 * h2);

            if (final_residual < SOLVER_TOL) break;

            #pragma omp parallel for
            for(int id=0; id<sz; ++id) z[id] = diag_precond[id] * r[id];
            
            double rho_new = dot_product(r, z);
            double beta = rho_new / rho;
            rho = rho_new;
            
            #pragma omp parallel for
            for(int id=0; id<sz; ++id) p[id] = z[id] + beta * p[id];
        }
        double end_time = MPI_Wtime();

        if (rank == 0) {
            std::cout << "Hybrid MPI+OpenMP | Grid: " << M << "x" << N 
                      << " | MPI Procs: " << size 
                      << " | OMP Threads: " << omp_get_max_threads() << std::endl;
            std::cout << "  Iterations: " << k << std::endl;
            std::cout << "  Residual:   " << final_residual << std::endl;
            std::cout << "  Time:       " << (end_time - start_time) << " s" << std::endl;
        }

        // 保存结果供可视化 (Task 9)
        save_partial_result(u);
    }
};

int main(int argc, char** argv) {
    int provided;
    // 请求 MPI_THREAD_FUNNELED 支持
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    
    if (provided < MPI_THREAD_FUNNELED) {
        if (MPI_COMM_WORLD == 0) std::cerr << "Warning: MPI implementation does not support MPI_THREAD_FUNNELED" << std::endl;
    }

    int M = 40, N = 40;
    if (argc > 2) { M = atoi(argv[1]); N = atoi(argv[2]); }
    
    ParallelSolver solver(M, N);
    solver.solve();
    
    MPI_Finalize();
    return 0;
}
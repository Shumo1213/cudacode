#include <mpi.h>
#include <omp.h> // [NEW] 引入 OpenMP
#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <iomanip>

// =================================================================
// 1. 配置与几何定义 (Variant 6: 切角正方形)
// =================================================================

const double PHY_X_MIN = -2.0;
const double PHY_X_MAX =  2.0;
const double PHY_Y_MIN = -2.0;
const double PHY_Y_MAX =  2.0;

const double SOLVER_TOL = 1e-6;
const int MAX_ITER = 20000; 

// 纯函数，线程安全
inline bool is_in_domain(double x, double y) {
    return (std::abs(x) + std::abs(y) < 2.0) && (y < 1.0);
}

// 纯函数，线程安全
double get_fraction_analytic(double x1, double y1, double x2, double y2) {
    if (is_in_domain(x1, y1) && is_in_domain(x2, y2)) return 1.0;

    double valid_min = 1e9, valid_max = -1e9;
    
    if (std::abs(x1 - x2) < 1e-12) { // 垂直
        double x = x1;
        double limit = 2.0 - std::abs(x);
        if (limit <= 0) return 0.0;
        
        double y_bottom = -limit;
        double y_top_rhombus = limit;
        double y_top = std::min(y_top_rhombus, 1.0);
        
        if (y_bottom >= y_top) return 0.0;
        valid_min = y_bottom;
        valid_max = y_top;
    }
    else { // 水平
        double y = y1;
        if (y >= 1.0) return 0.0;
        
        double limit = 2.0 - std::abs(y);
        if (limit <= 0) return 0.0;
        
        valid_min = -limit;
        valid_max = limit;
    }

    double p_start = (std::abs(x1 - x2) < 1e-12) ? y1 : x1;
    double p_end   = (std::abs(x1 - x2) < 1e-12) ? y2 : x2;
    double seg_min = std::min(p_start, p_end);
    double seg_max = std::max(p_start, p_end);
    double seg_len = seg_max - seg_min;
    
    if (seg_len < 1e-12) return 0.0;

    double overlap_min = std::max(seg_min, valid_min);
    double overlap_max = std::min(seg_max, valid_max);
    
    if (overlap_min >= overlap_max) return 0.0;
    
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

        // 自动计算拓扑
        std::vector<int> dims = {0, 0};
        MPI_Dims_create(size, 2, dims.data());
        px = dims[0]; py = dims[1];
        cx = rank % px; cy = rank / px;

        auto decompose = [](int total, int P, int coord) {
            int base = total / P;
            int rem = total % P;
            int s, len;
            if (coord < rem) { len = base + 1; s = coord * len; } 
            else { len = base; s = rem * (base + 1) + (coord - rem) * base; }
            return std::make_pair(s, len);
        };

        auto x_info = decompose(M, px, cx);
        sx = x_info.first; len_x = x_info.second; ex = sx + len_x;
        auto y_info = decompose(N, py, cy);
        sy = y_info.first; len_y = y_info.second; ey = sy + len_y;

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
        
        // 使用 First Touch 策略初始化内存 (可选优化)
        #pragma omp parallel for schedule(static)
        for(int i=0; i<sz; ++i) {
            // 只是为了触碰内存页，具体值会在后面 setup 中覆盖
        }
        
        a_coef.resize(sz); b_coef.resize(sz); F_rhs.resize(sz); diag_precond.resize(sz);

        setup_coefficients();
        setup_preconditioner(); 
    }

    inline int idx(int i, int j) { return j * ldim_x + i; }

    void setup_coefficients() {
        // [NEW] OpenMP 并行化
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
        
        // [NEW] OpenMP 并行化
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

        // [NEW] OpenMP 并行化
        #pragma omp parallel for collapse(2)
        for (int j = 1; j <= len_y; ++j) {
            for (int i = 1; i <= len_x; ++i) {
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
                F_rhs[idx(i, j)] = (area_frac > 0) ? (1.0 * area_frac) : 0.0;
            }
        }
    }

    void setup_preconditioner() {
        double h1_sq = h1 * h1;
        double h2_sq = h2 * h2;
        // [NEW] OpenMP 并行化
        #pragma omp parallel for collapse(2)
        for (int j = 1; j <= len_y; ++j) {
            for (int i = 1; i <= len_x; ++i) {
                double val = (a_coef[idx(i+1, j)] + a_coef[idx(i, j)]) / h1_sq 
                           + (b_coef[idx(i, j+1)] + b_coef[idx(i, j)]) / h2_sq;
                diag_precond[idx(i, j)] = 1.0 / val;
            }
        }
    }

    void exchange(std::vector<double>& u) {
        // 通信部分必须由主线程执行 (FUNNELED 模式)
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
        // 先通信 (主线程)
        exchange(u);
        
        double h1_sq = h1 * h1;
        double h2_sq = h2 * h2;

        // 后计算 (多线程)
        // [NEW] OpenMP 并行化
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
        
        // [NEW] OpenMP 归约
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

    void solve() {
        int sz = ldim_x * ldim_y;
        std::vector<double> u(sz, 0.0);
        std::vector<double> r = F_rhs; 
        std::vector<double> z(sz), p(sz), w(sz);

        // PCG Init
        // [NEW] OpenMP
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
            
            // [NEW] 合并向量更新与残差计算，使用 OpenMP 归约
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

            // [NEW] OpenMP
            #pragma omp parallel for
            for(int id=0; id<sz; ++id) z[id] = diag_precond[id] * r[id];
            
            double rho_new = dot_product(r, z);
            double beta = rho_new / rho;
            rho = rho_new;
            
            // [NEW] OpenMP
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
    }
};

int main(int argc, char** argv) {
    int provided;
    // [NEW] 初始化 MPI 线程支持
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    
    if (provided < MPI_THREAD_FUNNELED) {
        if (MPI_COMM_WORLD == 0) std::cerr << "Warning: MPI implementation does not support MPI_THREAD_FUNNELED" << std::endl;
    }

    int M = 400, N = 600;
    if (argc > 2) { M = atoi(argv[1]); N = atoi(argv[2]); }
    
    ParallelSolver solver(M, N);
    solver.solve();
    
    MPI_Finalize();
    return 0;
}
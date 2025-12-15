#include <mpi.h>
#include <omp.h>
#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <iomanip>
#include <string>

// =================================================================
// 0. 性能统计结构体
// =================================================================
struct SystemStats {
    double t_init = 0.0;          // 初始化 (Setup)
    double t_laplace = 0.0;       // 算子计算 (纯计算部分)
    double t_update = 0.0;        // 向量更新 (u+=p, r-=w 等)
    double t_reduce_local = 0.0;  // 本地归约 (OpenMP reduction)
    double t_halo = 0.0;          // 边界交换 (MPI Sendrecv)
    double t_allreduce = 0.0;     // 全局归约 (MPI Allreduce)
    double t_total = 0.0;         // 总循环时间
};

// =================================================================
// 1. 配置与几何定义
// =================================================================

const double PHY_X_MIN = -2.0;
const double PHY_X_MAX =  2.0;
const double PHY_Y_MIN = -2.0;
const double PHY_Y_MAX =  2.0;

const double SOLVER_TOL = 1e-6;
const int MAX_ITER = 20000; 

inline bool is_in_domain(double x, double y) {
    return (std::abs(x) + std::abs(y) < 2.0) && (y < 1.0);
}

double get_fraction_analytic(double x1, double y1, double x2, double y2) {
    if (is_in_domain(x1, y1) && is_in_domain(x2, y2)) return 1.0;

    double valid_min = 1e9, valid_max = -1e9;
    
    if (std::abs(x1 - x2) < 1e-12) { // 垂直
        double x = x1;
        double limit = 2.0 - std::abs(x);
        if (limit <= 0) return 0.0;
        double y_bottom = -limit;
        double y_top = std::min(limit, 1.0);
        if (y_bottom >= y_top) return 0.0;
        valid_min = y_bottom; valid_max = y_top;
    }
    else { // 水平
        double y = y1;
        if (y >= 1.0) return 0.0;
        double limit = 2.0 - std::abs(y);
        if (limit <= 0) return 0.0;
        valid_min = -limit; valid_max = limit;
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

    SystemStats stats; // 统计对象

public:
    ParallelSolver(int GM, int GN) : M(GM), N(GN) {
        double t_start = MPI_Wtime(); // <--- 计时: 初始化开始

        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &size);

        std::vector<int> dims(2, 0);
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
        
        // OpenMP First Touch
        #pragma omp parallel for schedule(static)
        for(int i=0; i<sz; ++i) { }
        
        a_coef.resize(sz); b_coef.resize(sz); F_rhs.resize(sz); diag_precond.resize(sz);

        setup_coefficients();
        setup_preconditioner(); 

        stats.t_init = MPI_Wtime() - t_start; // <--- 计时: 初始化结束
    }

    inline int idx(int i, int j) { return j * ldim_x + i; }

    void setup_coefficients() {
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
        #pragma omp parallel for collapse(2)
        for (int j = 1; j <= len_y; ++j) {
            for (int i = 1; i <= len_x; ++i) {
                double val = (a_coef[idx(i+1, j)] + a_coef[idx(i, j)]) / h1_sq 
                           + (b_coef[idx(i, j+1)] + b_coef[idx(i, j)]) / h2_sq;
                diag_precond[idx(i, j)] = 1.0 / val;
            }
        }
    }

    // [Shift Mode] 修复后的安全通信函数
    void exchange(std::vector<double>& u) {
        double t0 = MPI_Wtime(); // <--- 计时: 通信开始

        MPI_Status status;
        // 确保 buffer 始终有效
        std::vector<double> s_buf(std::max(len_x, len_y) + 1); 
        std::vector<double> r_buf(std::max(len_x, len_y) + 1);

        // 1. 右发左收
        if (right != MPI_PROC_NULL) { for(int k=0; k<len_y; ++k) s_buf[k] = u[idx(len_x, k+1)]; }
        MPI_Sendrecv(s_buf.data(), len_y, MPI_DOUBLE, right, 0,
                     r_buf.data(), len_y, MPI_DOUBLE, left,  0, MPI_COMM_WORLD, &status);
        if (left != MPI_PROC_NULL) { for(int k=0; k<len_y; ++k) u[idx(0, k+1)] = r_buf[k]; }

        // 2. 左发右收
        if (left != MPI_PROC_NULL) { for(int k=0; k<len_y; ++k) s_buf[k] = u[idx(1, k+1)]; }
        MPI_Sendrecv(s_buf.data(), len_y, MPI_DOUBLE, left,  1,
                     r_buf.data(), len_y, MPI_DOUBLE, right, 1, MPI_COMM_WORLD, &status);
        if (right != MPI_PROC_NULL) { for(int k=0; k<len_y; ++k) u[idx(len_x+1, k+1)] = r_buf[k]; }

        // 3. 上发下收
        double* send_ptr = (up   != MPI_PROC_NULL) ? &u[idx(1, len_y)] : s_buf.data(); 
        double* recv_ptr = (down != MPI_PROC_NULL) ? &u[idx(1, 0)]     : r_buf.data();
        MPI_Sendrecv(send_ptr, len_x, MPI_DOUBLE, up,   2,
                     recv_ptr, len_x, MPI_DOUBLE, down, 2, MPI_COMM_WORLD, &status);

        // 4. 下发上收
        send_ptr = (down != MPI_PROC_NULL) ? &u[idx(1, 1)]       : s_buf.data();
        recv_ptr = (up   != MPI_PROC_NULL) ? &u[idx(1, len_y+1)] : r_buf.data();
        MPI_Sendrecv(send_ptr, len_x, MPI_DOUBLE, down, 3,
                     recv_ptr, len_x, MPI_DOUBLE, up,   3, MPI_COMM_WORLD, &status);

        stats.t_halo += MPI_Wtime() - t0; // <--- 计时: 通信结束
    }

    void apply_operator(std::vector<double>& u, std::vector<double>& w) {
        // Exchange 内部有自己的计时
        exchange(u);
        
        double t0 = MPI_Wtime(); // <--- 计时: 计算开始

        double h1_sq = h1 * h1;
        double h2_sq = h2 * h2;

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
        stats.t_laplace += MPI_Wtime() - t0; // <--- 计时: 计算结束
    }

    double dot_product(const std::vector<double>& v1, const std::vector<double>& v2) {
        double t0 = MPI_Wtime(); // <--- 计时: 本地归约开始
        double local = 0.0;
        #pragma omp parallel for reduction(+:local)
        for (int j = 1; j <= len_y; ++j) {
            for (int i = 1; i <= len_x; ++i) {
                local += v1[idx(i, j)] * v2[idx(i, j)];
            }
        }
        local *= (h1 * h2);
        stats.t_reduce_local += MPI_Wtime() - t0; // <--- 计时: 本地归约结束

        double t1 = MPI_Wtime(); // <--- 计时: 全局归约开始
        double global;
        MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        stats.t_allreduce += MPI_Wtime() - t1; // <--- 计时: 全局归约结束
        
        return global;
    }

    void solve() {
        int sz = ldim_x * ldim_y;
        std::vector<double> u(sz, 0.0);
        std::vector<double> r = F_rhs; 
        std::vector<double> z(sz), p(sz), w(sz);

        // 初始化预处理 (算作 Update)
        double t_up = MPI_Wtime();
        #pragma omp parallel for
        for(int k=0; k<sz; ++k) z[k] = diag_precond[k] * r[k];
        stats.t_update += MPI_Wtime() - t_up;
        
        p = z;
        double rho = dot_product(r, z); // 包含计时
        
        double start_time = MPI_Wtime();
        int k;
        double final_residual = 0.0;

        for (k = 0; k < MAX_ITER; ++k) {
            // 1. 算子 (含 Halo 和 Laplace 计时)
            apply_operator(p, w);
            
            // 2. 内积 (含 Reduce 计时)
            double pw = dot_product(p, w);
            double alpha = rho / pw;

            // 3. 向量更新 (纯计算)
            double t_up_start = MPI_Wtime();
            double r2_local = 0.0;
            #pragma omp parallel for reduction(+:r2_local)
            for (int j = 1; j <= len_y; ++j) {
                for (int i = 1; i <= len_x; ++i) {
                    int id = idx(i, j);
                    u[id] += alpha * p[id];
                    r[id] -= alpha * w[id];
                    r2_local += r[id] * r[id];
                }
            }
            stats.t_update += MPI_Wtime() - t_up_start;

            // 4. 残差 Allreduce
            double t_red_start = MPI_Wtime();
            double r2_global;
            MPI_Allreduce(&r2_local, &r2_global, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            stats.t_allreduce += MPI_Wtime() - t_red_start;
            
            final_residual = std::sqrt(r2_global * h1 * h2);

            if (rank == 0 && k % 100 == 0) {
                 std::cout << "Iter " << k << " Res: " << final_residual << std::endl;
            }
            if (final_residual < SOLVER_TOL) break;

            // 5. 预处理应用 (Update)
            t_up_start = MPI_Wtime();
            #pragma omp parallel for
            for(int id=0; id<sz; ++id) z[id] = diag_precond[id] * r[id];
            stats.t_update += MPI_Wtime() - t_up_start;

            // 6. 内积
            double rho_new = dot_product(r, z);
            double beta = rho_new / rho;
            rho = rho_new;
            
            // 7. P向量更新 (Update)
            t_up_start = MPI_Wtime();
            #pragma omp parallel for
            for(int id=0; id<sz; ++id) p[id] = z[id] + beta * p[id];
            stats.t_update += MPI_Wtime() - t_up_start;
        }
        
        stats.t_total = MPI_Wtime() - start_time;

        // 打印详细报表 (仅 Rank 0)
        if (rank == 0) {
            std::cout << "\n=======================================================\n";
            std::cout << "Hybrid Performance | Grid: " << M << "x" << N << " | P=" << size << " | T=" << omp_get_max_threads() << "\n";
            std::cout << "-------------------------------------------------------\n";
            std::cout << "Category            | Time (s) | Percentage (%)\n";
            std::cout << "-------------------------------------------------------\n";
            
            auto print_row = [&](std::string name, double t) {
                double pct = (t / stats.t_total) * 100.0;
                std::cout << std::left << std::setw(20) << name 
                          << "| " << std::fixed << std::setprecision(4) << t 
                          << "   | " << std::setprecision(2) << pct << " %\n";
            };

            std::cout << std::left << std::setw(20) << "Initialization" 
                      << "| " << std::fixed << std::setprecision(4) << stats.t_init 
                      << "   | " << " - \n";
            
            print_row("Laplace Operator", stats.t_laplace);
            print_row("Update Operators", stats.t_update);
            print_row("Local Reductions", stats.t_reduce_local);
            print_row("MPI halo exchange", stats.t_halo);
            print_row("MPI Allreduce", stats.t_allreduce);
            
            std::cout << "-------------------------------------------------------\n";
            std::cout << std::left << std::setw(20) << "Total Loop Time" 
                      << "| " << std::fixed << std::setprecision(4) << stats.t_total 
                      << "   | 100.00 %\n";
            std::cout << "=======================================================\n";
        }
    }
};

int main(int argc, char** argv) {
    int provided;
    // 请求多线程支持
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
#include <mpi.h>
#include <omp.h>
#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <iomanip>
#include <string>
#include <fstream>

// =================================================================
// 0. 性能统计结构体 (新增)
// =================================================================
struct SystemStats {
    double t_init = 0.0;          // Initialization
    double t_laplace = 0.0;       // Laplace Operator (Computation)
    double t_update = 0.0;        // Update Operators (Vector updates)
    double t_reduce_local = 0.0;  // Local Reductions (Dot products local part)
    double t_halo = 0.0;          // MPI halo exchange
    double t_allreduce = 0.0;     // MPI Allreduce
    double t_total = 0.0;         // Total loop time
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
    
    if (std::abs(x1 - x2) < 1e-12) {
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
    else {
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

    // 统计对象
    SystemStats stats;

public:
    ParallelSolver(int GM, int GN) : M(GM), N(GN) {
        double t_start = MPI_Wtime(); // <--- 计时: 初始化开始

        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &size);

        std::vector<int> dims(2, 0);
        MPI_Dims_create(size, 2, dims.data());
        px = dims[0]; py = dims[1];
        
        cx = rank % px;
        cy = rank / px;

        {
            int base = M / px;
            int rem = M % px;
            if (cx < rem) { len_x = base + 1; sx = cx * len_x; } 
            else { len_x = base; sx = rem * (base + 1) + (cx - rem) * base; }
            ex = sx + len_x;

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
        
        #pragma omp parallel for schedule(static)
        for(int i=0; i<sz; ++i) { }
        
        a_coef.resize(sz); b_coef.resize(sz); F_rhs.resize(sz); diag_precond.resize(sz);

        setup_coefficients();
        setup_preconditioner(); 

        stats.t_init = MPI_Wtime() - t_start; // <--- 计时: 初始化结束
    }

    inline int idx(int i, int j) { return j * ldim_x + i; }

    void setup_coefficients() {
        // 省略代码，与之前相同，因为是在构造函数中计时，会被归入 t_init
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

    // 修复后的 exchange 函数：使用 Shift 模式且避免 NULL 指针
    void exchange(std::vector<double>& u) {
        double t0 = MPI_Wtime(); // <--- 计时开始

        MPI_Status status;
        // 确保缓冲区始终有大小，避免 .data() 返回 nullptr (虽然 len_y > 0 通常成立)
        std::vector<double> s_buf(std::max(len_x, len_y) + 1); 
        std::vector<double> r_buf(std::max(len_x, len_y) + 1);

        // ---------------------------------------------------------
        // 1. X 方向: 向右发送 (Dest=Right)，从左接收 (Src=Left)
        // ---------------------------------------------------------
        // 打包: 发送给右边的数据是本地最右列 (len_x)
        if (right != MPI_PROC_NULL) {
            for(int k=0; k<len_y; ++k) s_buf[k] = u[idx(len_x, k+1)];
        }
        
        // 通信: 始终传入 s_buf.data()，即使 right 是 MPI_PROC_NULL
        MPI_Sendrecv(s_buf.data(), len_y, MPI_DOUBLE, right, 0,
                     r_buf.data(), len_y, MPI_DOUBLE, left,  0,
                     MPI_COMM_WORLD, &status);
        
        // 解包: 从左边收到的数据放在本地最左 ghost 列 (0)
        if (left != MPI_PROC_NULL) {
            for(int k=0; k<len_y; ++k) u[idx(0, k+1)] = r_buf[k];
        }

        // ---------------------------------------------------------
        // 2. X 方向: 向左发送 (Dest=Left)，从右接收 (Src=Right)
        // ---------------------------------------------------------
        // 打包: 发送给左边的数据是本地最左列 (1)
        if (left != MPI_PROC_NULL) {
            for(int k=0; k<len_y; ++k) s_buf[k] = u[idx(1, k+1)];
        }

        MPI_Sendrecv(s_buf.data(), len_y, MPI_DOUBLE, left,  1,
                     r_buf.data(), len_y, MPI_DOUBLE, right, 1,
                     MPI_COMM_WORLD, &status);

        // 解包: 从右边收到的数据放在本地最右 ghost 列 (len_x + 1)
        if (right != MPI_PROC_NULL) {
            for(int k=0; k<len_y; ++k) u[idx(len_x+1, k+1)] = r_buf[k];
        }

        // ---------------------------------------------------------
        // 3. Y 方向: 向上发送 (Dest=Up)，从下接收 (Src=Down)
        // ---------------------------------------------------------
        // Y 方向内存连续，可以直接传指针，无需打包到 buffer
        // 但为了防止 MPI_PROC_NULL 时指针越界或为 NULL，我们做个简单的判断指针
        
        double* send_ptr = (up   != MPI_PROC_NULL) ? &u[idx(1, len_y)] : s_buf.data(); 
        double* recv_ptr = (down != MPI_PROC_NULL) ? &u[idx(1, 0)]     : r_buf.data();

        MPI_Sendrecv(send_ptr, len_x, MPI_DOUBLE, up,   2,
                     recv_ptr, len_x, MPI_DOUBLE, down, 2,
                     MPI_COMM_WORLD, &status);

        // ---------------------------------------------------------
        // 4. Y 方向: 向下发送 (Dest=Down)，从上接收 (Src=Up)
        // ---------------------------------------------------------
        send_ptr = (down != MPI_PROC_NULL) ? &u[idx(1, 1)]       : s_buf.data();
        recv_ptr = (up   != MPI_PROC_NULL) ? &u[idx(1, len_y+1)] : r_buf.data();

        MPI_Sendrecv(send_ptr, len_x, MPI_DOUBLE, down, 3,
                     recv_ptr, len_x, MPI_DOUBLE, up,   3,
                     MPI_COMM_WORLD, &status);

        stats.t_halo += MPI_Wtime() - t0; // <--- 计时结束
    }


    void apply_operator(std::vector<double>& u, std::vector<double>& w) {
        // 注意：exchange 内部有自己的计时，不应计入 t_laplace
        exchange(u);
        
        double t0 = MPI_Wtime(); // <--- 计时: 算子计算开始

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

        stats.t_laplace += MPI_Wtime() - t0; // <--- 计时: 算子计算结束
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

        // 初始化预处理，算作 Update 或 Init 均可，这里暂不计入主循环统计，或计入 Update
        #pragma omp parallel for
        for(int k=0; k<sz; ++k) z[k] = diag_precond[k] * r[k];
        
        p = z;
        double rho = dot_product(r, z);
        
        double start_time = MPI_Wtime();
        int k;
        double final_residual = 0.0;

        for (k = 0; k < MAX_ITER; ++k) {
            // 1. 算子应用 (内部包含 t_halo 和 t_laplace)
            apply_operator(p, w);

            // 2. 内积 (内部包含 t_reduce_local 和 t_allreduce)
            double pw = dot_product(p, w);
            double alpha = rho / pw;

            // 3. 向量更新与残差计算 (主要算作 t_update)
            // 虽然这里计算了 r2_local，但因为是融合循环，主要开销是内存读写，故归类为 Update
            double t_up_start = MPI_Wtime(); // <--- 计时: 向量更新开始
            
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
            stats.t_update += MPI_Wtime() - t_up_start; // <--- 计时: 向量更新结束

            // 4. 残差范数归约 (全局部分)
            double t_red_start = MPI_Wtime();
            double r2_global;
            MPI_Allreduce(&r2_local, &r2_global, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            stats.t_allreduce += MPI_Wtime() - t_red_start; // <--- 计时: Allreduce
            
            final_residual = std::sqrt(r2_global * h1 * h2);

            if (rank == 0 && k % 100 == 0) {
                 std::cout << "Iter " << k << " Res: " << final_residual << std::endl;
            }
            if (final_residual < SOLVER_TOL) break;

            // 5. 预处理应用 (算作 Update，因为是向量对向量的操作)
            double t_prec_start = MPI_Wtime();
            #pragma omp parallel for
            for(int id=0; id<sz; ++id) z[id] = diag_precond[id] * r[id];
            stats.t_update += MPI_Wtime() - t_prec_start;

            // 6. 内积计算 Beta
            double rho_new = dot_product(r, z);
            double beta = rho_new / rho;
            rho = rho_new;
            
            // 7. 更新方向向量 P (算作 Update)
            double t_p_start = MPI_Wtime();
            #pragma omp parallel for
            for(int id=0; id<sz; ++id) p[id] = z[id] + beta * p[id];
            stats.t_update += MPI_Wtime() - t_p_start;
        }
        
        stats.t_total = MPI_Wtime() - start_time;

        // 打印详细的性能分析表 (仅 Rank 0)
        if (rank == 0) {
            std::cout << "\n=======================================================\n";
            std::cout << "Performance Analysis | Grid: " << M << "x" << N << " | P=" << size << "\n";
            std::cout << "-------------------------------------------------------\n";
            std::cout << "Category            | Time (s) | Percentage (%)\n";
            std::cout << "-------------------------------------------------------\n";
            
            auto print_row = [&](std::string name, double t) {
                // 总时间分母使用 t_total (不包含 init)
                // 初始化单独列出，不计入 100% 的循环时间中，或者你可以选择包含
                // 这里我们按照通常的 profiling 习惯，以 Total Loop Time 为基准
                double pct = (t / stats.t_total) * 100.0;
                std::cout << std::left << std::setw(20) << name 
                          << "| " << std::fixed << std::setprecision(4) << t 
                          << "   | " << std::setprecision(2) << pct << " %\n";
            };

            std::cout << std::left << std::setw(20) << "Initialization" 
                      << "| " << std::fixed << std::setprecision(4) << stats.t_init 
                      << "   | " << " - \n"; // 初始化不计入循环占比
            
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
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

    int M = 400, N = 600;
    if (argc > 2) { M = atoi(argv[1]); N = atoi(argv[2]); }
    
    ParallelSolver solver(M, N);
    solver.solve();
    
    MPI_Finalize();
    return 0;
}
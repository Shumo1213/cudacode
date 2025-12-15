#include <iostream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <string>
#include <algorithm>
#include <mpi.h> // 引入MPI头文件

// is_in_domain 和 get_k 函数与之前完全相同
bool is_in_domain(double x, double y) { return std::abs(x) + std::abs(y) < 2.0 && y < 1.0; }
double get_k(double x, double y, double epsilon) { if (is_in_domain(x, y)) return 1.0; else return 1.0 / epsilon; }

// --- MPI 版本的新函数和修改后的函数 ---

// 2D区域分解函数
void DecomposeDomain(int M, int N, int P, int& px, int& py) {
    int best_px = 1;
    for (int i = 1; i <= P; ++i) {
        if (P % i == 0) {
            // 找到一个因子对 (i, P/i)
            // 选择让子区域更接近正方形的那个
            if (std::abs(i - (double)M * P / (i * N)) < std::abs(best_px - (double)M * P / (best_px * N))) {
                best_px = i;
            }
        }
    }
    px = best_px;
    py = P / px;
}

// 边界交换 (Halo Exchange)
void HaloExchange(std::vector<double>& local_grid, int local_M, int local_N,
                  const MPI_Comm& cart_comm, int north, int south, int west, int east) {
    
    // local_grid 的实际尺寸是 (local_M + 2) x (local_N + 2)
    // 索引 k 对应 (i, j) -> k = i * (local_N + 2) + j
    
    // 发送给北邻，从南邻接收
    MPI_Sendrecv(&local_grid[1 * (local_N + 2) + 1], local_N, MPI_DOUBLE, north, 0,
                 &local_grid[0 * (local_N + 2) + 1], local_N, MPI_DOUBLE, north, 0,
                 cart_comm, MPI_STATUS_IGNORE);

    // 发送给南邻，从北邻接收
    MPI_Sendrecv(&local_grid[local_M * (local_N + 2) + 1], local_N, MPI_DOUBLE, south, 0,
                 &local_grid[(local_M + 1) * (local_N + 2) + 1], local_N, MPI_DOUBLE, south, 0,
                 cart_comm, MPI_STATUS_IGNORE);

    // --- 处理非连续的列数据 ---
    // 创建一个MPI数据类型来描述一列
    MPI_Datatype col_type;
    MPI_Type_vector(local_M, 1, local_N + 2, MPI_DOUBLE, &col_type);
    MPI_Type_commit(&col_type);

    // 发送给西邻，从东邻接收
    MPI_Sendrecv(&local_grid[1 * (local_N + 2) + 1], 1, col_type, west, 0,
                 &local_grid[1 * (local_N + 2) + 0], 1, col_type, west, 0,
                 cart_comm, MPI_STATUS_IGNORE);

    // 发送给东邻，从西邻接收
    MPI_Sendrecv(&local_grid[1 * (local_N + 2) + local_N], 1, col_type, east, 0,
                 &local_grid[1 * (local_N + 2) + local_N + 1], 1, col_type, east, 0,
                 cart_comm, MPI_STATUS_IGNORE);

    MPI_Type_free(&col_type);
}

// apply_A 现在在本地网格上操作
void apply_A_local(std::vector<double>& local_Ap, const std::vector<double>& local_p, 
                   int local_M, int local_N, double hx, double hy,
                   const std::vector<std::vector<double>>& a_coeffs_local,
                   const std::vector<std::vector<double>>& b_coeffs_local) {
    double hx2_inv = 1.0 / (hx * hx), hy2_inv = 1.0 / (hy * hy);
    
    // 循环只在内部点上进行 (1 to local_M, 1 to local_N)
    // Halo区 (i=0, local_M+1; j=0, local_N+1) 提供了边界值
    for (int i = 1; i <= local_M; ++i) {
        for (int j = 1; j <= local_N; ++j) {
            int k = i * (local_N + 2) + j;
            int k_up = k + 1, k_down = k - 1;
            int k_right = k + (local_N + 2), k_left = k - (local_N + 2);

            // 注意：a/b系数矩阵尺寸是 local_M x local_N，索引要-1
            double term_x = (a_coeffs_local[i-1][j] * (local_p[k] - local_p[k_right])) - (a_coeffs_local[i-1][j-1] * (local_p[k_left] - local_p[k]));
            double term_y = (b_coeffs_local[i][j-1] * (local_p[k] - local_p[k_up])) - (b_coeffs_local[i-1][j-1] * (local_p[k_down] - local_p[k]));
            local_Ap[k] = - (term_x * hx2_inv + term_y * hy2_inv);
        }
    }
}


int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int P, rank;
    MPI_Comm_size(MPI_COMM_WORLD, &P);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    if (argc < 3) {
        if (rank == 0) std::cerr << "Usage: " << argv[0] << " <M> <N>" << std::endl;
        MPI_Finalize();
        return 1;
    }

    const int M = std::atoi(argv[1]);
    const int N = std::atoi(argv[2]);

    // --- 1. 区域分解 ---
    int px, py;
    DecomposeDomain(M, N, P, px, py);
    int dims[2] = {px, py};
    int periods[2] = {0, 0}; // 非周期性边界
    MPI_Comm cart_comm;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 1, &cart_comm);

    int coords[2];
    MPI_Cart_coords(cart_comm, rank, 2, coords);
    int my_row = coords[0];
    int my_col = coords[1];

    // --- 2. 确定邻居 ---
    int north, south, west, east;
    MPI_Cart_shift(cart_comm, 0, 1, &north, &south); // 沿0轴(行)移动
    MPI_Cart_shift(cart_comm, 1, 1, &west, &east);   // 沿1轴(列)移动

    // --- 3. 计算本地网格尺寸 ---
    int base_m = M / px, rem_m = M % px;
    int local_M = base_m + (my_row < rem_m ? 1 : 0);
    int start_i = my_row * base_m + std::min(my_row, rem_m);

    int base_n = N / py, rem_n = N % py;
    int local_N = base_n + (my_col < rem_n ? 1 : 0);
    int start_j = my_col * base_n + std::min(my_col, rem_n);

    if (rank == 0) {
        std::cout << "Global grid: " << M << "x" << N << " on " << P << " processes (" << px << "x" << py << ")" << std::endl;
    }

    // --- 4. 初始化 ---
    const double x_min = -2.5, x_max = 2.5, y_min = -2.5, y_max = 2.5;
    const double hx = (x_max - x_min) / (M - 1), hy = (y_max - y_min) / (N - 1);
    const double h = std::max(hx, hy), epsilon = h * h;
    const int max_iter = 20000; const double tol = 1e-6;

    // 本地向量，尺寸+2用于存储Halo区
    std::vector<double> u_local((local_M + 2) * (local_N + 2), 0.0);
    std::vector<double> f_local((local_M + 2) * (local_N + 2), 0.0);
    std::vector<double> r_local((local_M + 2) * (local_N + 2), 0.0);
    std::vector<double> z_local((local_M + 2) * (local_N + 2), 0.0);
    std::vector<double> p_local((local_M + 2) * (local_N + 2), 0.0);
    std::vector<double> Ap_local((local_M + 2) * (local_N + 2), 0.0);
    // 系数矩阵只需要内部点的大小
    std::vector<std::vector<double>> a_coeffs(local_M, std::vector<double>(local_N + 1, 0.0));
    std::vector<std::vector<double>> b_coeffs(local_M + 1, std::vector<double>(local_N, 0.0));
    std::vector<double> A_diag_inv((local_M + 2) * (local_N + 2), 1.0);

    // 在每个进程上初始化自己的 f 和系数
    for(int i=0; i<local_M; ++i) for(int j=0; j<local_N; ++j) {
        double gx = x_min + (start_i + i) * hx;
        double gy = y_min + (start_j + j) * hy;
        if(is_in_domain(gx, gy)) f_local[(i+1)*(local_N+2) + (j+1)] = 1.0;
        // ... 此处应有系数 precomputation 的本地版本 ...
    }

    MPI_Barrier(cart_comm);
    double start_time = MPI_Wtime();

    // --- 5. PCG 迭代 ---
    r_local = f_local;
    // ... z_local 初始化 ...
    p_local = z_local;
    
    double rz_old_local = 0.0; // ... 计算本地点积 ...
    double rz_old;
    MPI_Allreduce(&rz_old_local, &rz_old, 1, MPI_DOUBLE, MPI_SUM, cart_comm);
    
    int iter;
    for (iter = 0; iter < max_iter; ++iter) {
        HaloExchange(p_local, local_M, local_N, cart_comm, north, south, west, east);
        
        apply_A_local(Ap_local, p_local, local_M, local_N, hx, hy, a_coeffs, b_coeffs);
        
        double pAp_dot_local = 0.0; // ... 计算本地点积 ...
        double pAp_dot;
        MPI_Allreduce(&pAp_dot_local, &pAp_dot, 1, MPI_DOUBLE, MPI_SUM, cart_comm);

        if (std::abs(pAp_dot) < 1e-12) break;
        double alpha = rz_old / pAp_dot;

        // ... 更新本地 u, r ...

        double r_norm_sq_local = 0.0; // ... 计算本地点积 ...
        double r_norm_sq;
        MPI_Allreduce(&r_norm_sq_local, &r_norm_sq, 1, MPI_DOUBLE, MPI_SUM, cart_comm);

        if (std::sqrt(r_norm_sq) < tol) { iter++; break; }

        // ... 更新本地 z ...

        double rz_new_local = 0.0; // ... 计算本地点积 ...
        double rz_new;
        MPI_Allreduce(&rz_new_local, &rz_new, 1, MPI_DOUBLE, MPI_SUM, cart_comm);

        double beta = rz_new / rz_old;

        // ... 更新本地 p ...
        rz_old = rz_new;
    }

    MPI_Barrier(cart_comm);
    double end_time = MPI_Wtime();

    if (rank == 0) {
        std::cout << "MPI PCG " << " 在 " << iter << " 次迭代后" 
                  << (iter >= max_iter ? "达到最大迭代次数停止" : "收敛") << "。" << std::endl;
        std::cout << "执行时间: " << std::fixed << std::setprecision(5) << end_time - start_time << " 秒。" << std::endl;
    }

    MPI_Finalize();
    return 0;
}
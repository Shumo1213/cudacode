#include <iostream>
#include <vector>
#include <cmath>
#include <fstream>
#include <chrono>
#include <iomanip>
#include <string>
#include <algorithm> // For std::max

// 函数：检查一个点是否在计算区域 D 内: |x| + |y| < 2, y < 1
bool is_in_domain(double x, double y) {
    return std::abs(x) + std::abs(y) < 2.0 && y < 1.0;
}

// 讲义新增：根据点的位置返回 k(x,y) 的值
double get_k(double x, double y, double epsilon) {
    if (is_in_domain(x, y)) {
        return 1.0;
    } else {
        return 1.0 / epsilon;
    }
}

// 函数：计算两个向量的点积
double dot(const std::vector<double>& a, const std::vector<double>& b) {
    double result = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        result += a[i] * b[i];
    }
    return result;
}

// 讲义核心修改：预计算变系数 a_ij, b_ij 以及对角预条件子
void precompute_coefficients_and_preconditioner(
    std::vector<std::vector<double>>& a_coeffs,
    std::vector<std::vector<double>>& b_coeffs,
    std::vector<double>& A_diag_inv,
    int M, int N, double x_min, double y_min, double hx, double hy, double epsilon)
{
    // a_coeffs 对应垂直于x轴的边 (在 x_{i-1/2} 处)
    // b_coeffs 对应垂直于y轴的边 (在 y_{j-1/2} 处)
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            // 计算 a_{i,j}，对应 x_{i-1/2}, y_j
            if (i > 0) {
                double x_half = x_min + (i - 0.5) * hx;
                double y_full = y_min + j * hy;
                a_coeffs[i][j] = get_k(x_half, y_full, epsilon);
            }
            // 计算 b_{i,j}，对应 x_i, y_{j-1/2}
            if (j > 0) {
                double x_full = x_min + i * hx;
                double y_half = y_min + (j - 0.5) * hy;
                b_coeffs[i][j] = get_k(x_full, y_half, epsilon);
            }
        }
    }
    
    // 计算对角预条件子 (A对角线元素的倒数)
    double hx2_inv = 1.0 / (hx * hx);
    double hy2_inv = 1.0 / (hy * hy);
    for (int i = 1; i < M - 1; ++i) {
        for (int j = 1; j < N - 1; ++j) {
            int k = i * N + j;
            double diag_val = (a_coeffs[i+1][j] + a_coeffs[i][j]) * hx2_inv +
                              (b_coeffs[i][j+1] + b_coeffs[i][j]) * hy2_inv;
            if (std::abs(diag_val) > 1e-12) {
                A_diag_inv[k] = 1.0 / diag_val;
            } else {
                A_diag_inv[k] = 1.0; // 避免除零
            }
        }
    }
}


// 讲义核心修改：应用变系数算子 A，对应公式 (10)
void apply_A(std::vector<double>& Aw, const std::vector<double>& w, int M, int N, double hx, double hy,
             const std::vector<std::vector<double>>& a_coeffs,
             const std::vector<std::vector<double>>& b_coeffs)
{
    Aw.assign(M * N, 0.0);
    double hx2_inv = 1.0 / (hx * hx);
    double hy2_inv = 1.0 / (hy * hy);

    for (int i = 1; i < M - 1; ++i) {
        for (int j = 1; j < N - 1; ++j) {
            int k = i * N + j;
            int k_up = i * N + (j + 1);
            int k_down = i * N + (j - 1);
            int k_right = (i + 1) * N + j;
            int k_left = (i - 1) * N + j;
            
            double term_x = (a_coeffs[i+1][j] * (w[k] - w[k_right])) - (a_coeffs[i][j] * (w[k_left] - w[k]));
            double term_y = (b_coeffs[i][j+1] * (w[k] - w[k_up])) - (b_coeffs[i][j] * (w[k_down] - w[k]));
            
            // 注意符号，原方程是 -div(k grad u)，所以这里符号为正
            Aw[k] = - (term_x * hx2_inv + term_y * hy2_inv);
        }
    }
}

/**
 * @brief 运行指定网格大小的泊松方程求解器
 * @param M x方向的网格点数
 * @param N y方向的网格点数
 */
void run_simulation(int M, int N) {
    std::cout << "-----------------------------------------" << std::endl;
    std::cout << "开始计算，网格大小: " << M << " x " << N << std::endl;

    // --- 1. 参数设置 ---
    const double x_min = -2.5, x_max = 2.5;
    const double y_min = -2.5, y_max = 2.5;
    const double hx = (x_max - x_min) / (M - 1);
    const double hy = (y_max - y_min) / (N - 1);
    const double h = std::max(hx, hy);
    const double epsilon = h * h; // 讲义要求
    const int max_iter = 20000;
    const double tol = 1e-6;

    std::cout << "网格步长 hx=" << hx << ", hy=" << hy << ". Epsilon=" << epsilon << std::endl;

    // --- 2. 初始化 ---
    std::vector<double> u(M * N, 0.0);
    std::vector<double> f(M * N, 0.0);
    std::vector<std::vector<double>> a_coeffs(M, std::vector<double>(N, 0.0));
    std::vector<std::vector<double>> b_coeffs(M, std::vector<double>(N, 0.0));
    std::vector<double> A_diag_inv(M * N, 1.0);

    // 设置右端项 f (只在区域D内为1)
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            double x = x_min + i * hx;
            double y = y_min + j * hy;
            if (is_in_domain(x, y)) {
                f[i * N + j] = 1.0;
            }
        }
    }

    // 预计算系数和预条件子
    precompute_coefficients_and_preconditioner(a_coeffs, b_coeffs, A_diag_inv, M, N, x_min, y_min, hx, hy, epsilon);
    
    // --- 3. 带对角预处理的共轭梯度法 (PCG) 求解 Au = f ---
    auto start_time = std::chrono::high_resolution_clock::now();
    
    // r = f - A*u (由于 u 初始为0, r = f)
    std::vector<double> r = f;
    std::vector<double> z(M * N);
    
    // 预处理步骤： z = M⁻¹r
    for(size_t i = 0; i < r.size(); ++i) {
        z[i] = A_diag_inv[i] * r[i];
    }
    
    std::vector<double> p = z;
    double rz_old = dot(r, z);
    int iter;

    for (iter = 0; iter < max_iter; ++iter) {
        std::vector<double> Ap(M * N);
        apply_A(Ap, p, M, N, hx, hy, a_coeffs, b_coeffs);

        double pAp_dot = dot(p, Ap);
        if (std::abs(pAp_dot) < 1e-12) {
             std::cout << "警告: pAp_dot 接近于零。" << std::endl;
             break;
        }

        double alpha = rz_old / pAp_dot;

        for(size_t i = 0; i < u.size(); ++i) {
            u[i] += alpha * p[i];
            r[i] -= alpha * Ap[i];
        }

        double r_norm_sq = dot(r,r);
        if (std::sqrt(r_norm_sq) < tol) {
            break;
        }
        
        // 新的预处理步骤: z_new = M⁻¹r_new
        std::vector<double> z_new(M*N);
        for(size_t i = 0; i < r.size(); ++i) {
            z_new[i] = A_diag_inv[i] * r[i];
        }

        double rz_new = dot(r, z_new);
        double beta = rz_new / rz_old;
        
        for(size_t i = 0; i < p.size(); ++i) {
            p[i] = z_new[i] + beta * p[i];
        }

        rz_old = rz_new;
        z = z_new;
    }

    auto end_time = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed = end_time - start_time;

    std::cout << "串行PCG在 " << iter + 1 << " 次迭代后收敛。" << std::endl;
    std::cout << "执行时间: " << std::fixed << std::setprecision(5) << elapsed.count() << " 秒。" << std::endl;

    // --- 4. 将结果保存到文件 ---
    std::string filename = "solution_serial_fic_" + std::to_string(M) + "x" + std::to_string(N) + ".dat";
    std::ofstream outfile(filename);
    outfile << std::fixed << std::setprecision(5);
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            outfile << (x_min + i * hx) << " " << (y_min + j * hy) << " " << u[i * N + j] << "\n";
        }
    }
    outfile.close();
    std::cout << "结果已保存到 " << filename << std::endl;
    std::cout << "-----------------------------------------" << std::endl << std::endl;
}

int main() {
    run_simulation(10, 10);
    run_simulation(20, 20);
    run_simulation(40, 40);

    return 0;
}
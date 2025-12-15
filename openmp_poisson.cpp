#include <iostream>
#include <vector>
#include <cmath>
#include <fstream>
#include <chrono>
#include <iomanip>
#include <string>
#include <algorithm>
#include <omp.h>

// is_in_domain, get_k, precompute... 这几个函数与之前正确收敛的版本完全相同
bool is_in_domain(double x, double y) { return std::abs(x) + std::abs(y) < 2.0 && y < 1.0; }
double get_k(double x, double y, double epsilon) { if (is_in_domain(x, y)) return 1.0; else return 1.0 / epsilon; }

void precompute_coefficients_and_preconditioner(
    std::vector<std::vector<double>>& a_coeffs, std::vector<std::vector<double>>& b_coeffs, std::vector<double>& A_diag_inv,
    int M, int N, double x_min, double y_min, double hx, double hy, double epsilon)
{
    #pragma omp parallel for collapse(2)
    for (int i = 0; i < M; ++i) for (int j = 0; j < N; ++j) {
        if (i > 0) a_coeffs[i][j] = get_k(x_min + (i - 0.5) * hx, y_min + j * hy, epsilon);
        if (j > 0) b_coeffs[i][j] = get_k(x_min + i * hx, y_min + (j - 0.5) * hy, epsilon);
    }
    double hx2_inv = 1.0 / (hx * hx), hy2_inv = 1.0 / (hy * hy);
    #pragma omp parallel for collapse(2)
    for (int i = 1; i < M - 1; ++i) for (int j = 1; j < N - 1; ++j) {
        int k = i * N + j;
        double diag_val = (a_coeffs[i+1][j] + a_coeffs[i][j]) * hx2_inv + (b_coeffs[i][j+1] + b_coeffs[i][j]) * hy2_inv;
        A_diag_inv[k] = (std::abs(diag_val) > 1e-12) ? 1.0 / diag_val : 1.0;
    }
}

// 并行化的 apply_A
void apply_A(std::vector<double>& Aw, const std::vector<double>& w, int M, int N, double hx, double hy,
             const std::vector<std::vector<double>>& a_coeffs, const std::vector<std::vector<double>>& b_coeffs)
{
    double hx2_inv = 1.0 / (hx * hx), hy2_inv = 1.0 / (hy * hy);
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i = 1; i < M - 1; ++i) for (int j = 1; j < N - 1; ++j) {
        int k = i * N + j;
        double term_x = (a_coeffs[i+1][j] * (w[k] - w[(i + 1) * N + j])) - (a_coeffs[i][j] * (w[(i - 1) * N + j] - w[k]));
        double term_y = (b_coeffs[i][j+1] * (w[k] - w[i * N + (j + 1)])) - (b_coeffs[i][j] * (w[i * N + (j - 1)] - w[k]));
        Aw[k] = - (term_x * hx2_inv + term_y * hy2_inv);
    }
}

// 并行化点积
double dot_parallel(const std::vector<double>& a, const std::vector<double>& b) {
    double res = 0.0;
    #pragma omp parallel for reduction(+:res)
    for (size_t i = 0; i < a.size(); ++i) res += a[i] * b[i];
    return res;
}

void run_simulation(int M, int N, int num_threads) {
    omp_set_num_threads(num_threads);
    std::cout << "-----------------------------------------" << std::endl;
    std::cout << "开始计算, 网格大小: " << M << " x " << N << ", 线程数: " << num_threads << std::endl;

    const double x_min = -2.5, x_max = 2.5, y_min = -2.5, y_max = 2.5;
    const double hx = (x_max - x_min) / (M - 1), hy = (y_max - y_min) / (N - 1);
    const double h = std::max(hx, hy), epsilon = h * h;
    const int max_iter = 20000; const double tol = 1e-6;

    // 为了处理更大的网格，使用动态内存分配
    auto u = new std::vector<double>(M * N, 0.0);
    auto f = new std::vector<double>(M * N, 0.0);
    auto r = new std::vector<double>(M*N);
    auto z = new std::vector<double>(M*N);
    auto p = new std::vector<double>(M*N);
    auto Ap = new std::vector<double>(M*N);
    auto a_coeffs = new std::vector<std::vector<double>>(M, std::vector<double>(N, 0.0));
    auto b_coeffs = new std::vector<std::vector<double>>(M, std::vector<double>(N, 0.0));
    auto A_diag_inv = new std::vector<double>(M * N, 1.0);


    for (int i = 0; i < M; ++i) for (int j = 0; j < N; ++j) if (is_in_domain(x_min + i * hx, y_min + j * hy)) (*f)[i * N + j] = 1.0;
    precompute_coefficients_and_preconditioner(*a_coeffs, *b_coeffs, *A_diag_inv, M, N, x_min, y_min, hx, hy, epsilon);
    
    double start_time = omp_get_wtime();
    *r = *f;
    
    #pragma omp parallel for
    for(int k=0; k<M*N; ++k) (*z)[k] = (*A_diag_inv)[k] * (*r)[k];
    *p = *z;
    double rz_old = dot_parallel(*r, *z);
    int iter;

    for (iter = 0; iter < max_iter; ++iter) {
        apply_A(*Ap, *p, M, N, hx, hy, *a_coeffs, *b_coeffs);
        
        double pAp_dot = dot_parallel(*p, *Ap);
        if (std::abs(pAp_dot) < 1e-12) break;
        double alpha = rz_old / pAp_dot;

        #pragma omp parallel for
        for(int k=0; k<M*N; ++k) {
            (*u)[k] += alpha * (*p)[k];
            (*r)[k] -= alpha * (*Ap)[k];
        }
        
        if (std::sqrt(dot_parallel(*r, *r)) < tol) {
            iter++; 
            break;
        }

        #pragma omp parallel for
        for(int k=0; k<M*N; ++k) (*z)[k] = (*A_diag_inv)[k] * (*r)[k];
        
        double rz_new = dot_parallel(*r, *z);
        double beta = rz_new / rz_old;
        
        #pragma omp parallel for
        for(int k=0; k<M*N; ++k) (*p)[k] = (*z)[k] + beta * (*p)[k];
        rz_old = rz_new;
    }

    double elapsed_time = omp_get_wtime() - start_time;
    if (iter > max_iter) iter = max_iter;
    
    std::cout << "OpenMP PCG " << " 在 " << iter << " 次迭代后" 
              << (iter >= max_iter ? "达到最大迭代次数停止" : "收敛") << "。" << std::endl;
    std::cout << "执行时间: " << std::fixed << std::setprecision(5) << elapsed_time << " 秒。" << std::endl;

    // 释放动态分配的内存
    delete u; delete f; delete r; delete z; delete p; delete Ap;
    delete a_coeffs; delete b_coeffs; delete A_diag_inv;
}

int main() {
    // --- 第一组测试: 400x600 网格 ---
    std::cout << "===== 开始第一组测试: 400x600 网格 =====" << std::endl << std::endl;
    const int M1 = 400;
    const int N1 = 600;
    run_simulation(M1, N1, 2);
    run_simulation(M1, N1, 4);
    run_simulation(M1, N1, 8);
    run_simulation(M1, N1, 16);
    
    // --- 第二组测试: 800x1200 网格 ---
    std::cout << std::endl << "===== 开始第二组测试: 800x1200 网格 =====" << std::endl << std::endl;
    const int M2 = 800;
    const int N2 = 1200;
    run_simulation(M2, N2, 4);
    run_simulation(M2, N2, 8);
    run_simulation(M2, N2, 16);
    run_simulation(M2, N2, 32);

    return 0;
}
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>
#include "settings.h"

// settings.h 兜底
#ifndef DEFAULT_M
#define DEFAULT_M 2400
#endif
#ifndef DEFAULT_N
#define DEFAULT_N 2400
#endif
#ifndef TOLERANCE
#define TOLERANCE 1e-8
#endif

extern "C" void launch_init(double* A, double* B, double* R, int M, int N, int si, int sj, double h1, double h2, double eps);
extern "C" void launch_diag_inv(double* inv_D, double* A, double* B, int M, int N, int si, int sj, double h1, double h2, double eps, double h1i, double h2i);
extern "C" void launch_mult(double* z, double* r, double* inv_D, int n);
extern "C" void launch_matvec(double* u, double* w, double* A, double* B, int M, int N, int si, int sj, double h1, double h2, double eps, double h1i, double h2i);
extern "C" void launch_dot(double* a, double* b, double* res, int n);
extern "C" void launch_axpy(double* y, double* x, double alpha, int n);
extern "C" void launch_update_u(double* u, double* p, double alpha, int M, int N); // 新函数
extern "C" void launch_xpay(double* y, double* x, double beta, int n);
extern "C" void launch_pack(double* u, double* buf, int M, int N, int dir);
extern "C" void launch_unpack(double* u, double* buf, int M, int N, int dir);

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int num_devices;
    cudaGetDeviceCount(&num_devices);
    cudaSetDevice(rank % num_devices);

    int M = DEFAULT_M;
    int N = DEFAULT_N;
    if (argc > 2) {
        M = atoi(argv[1]);
        N = atoi(argv[2]);
    }

    int Px = 0, Py = 0;
    int min_diff = size;
    for (int i = 1; i <= sqrt(size); ++i) {
        if (size % i == 0) {
            int j = size / i;
            if (abs(i - j) < min_diff) {
                Px = i; Py = j; min_diff = abs(i - j);
            }
        }
    }
    
    int px = rank % Px;
    int py = rank / Px;

    int left   = (px == 0)      ? MPI_PROC_NULL : rank - 1;
    int right  = (px == Px - 1) ? MPI_PROC_NULL : rank + 1;
    int bottom = (py == 0)      ? MPI_PROC_NULL : rank - Px;
    int top    = (py == Py - 1) ? MPI_PROC_NULL : rank + Px;

    int M_loc = M / Px;
    int N_loc = N / Py;
    if (px == Px - 1) M_loc += M % Px;
    if (py == Py - 1) N_loc += N % Py;

    int start_i = (M / Px) * px;
    int start_j = (N / Py) * py;

    double h1 = (X_MAX - X_MIN) / M;
    double h2 = (Y_MAX - Y_MIN) / N;
    double eps = fmax(h1, h2) * fmax(h1, h2);

    if (rank == 0) {
        printf("Grid: %dx%d, Processes: %dx%d (Px=%d, Py=%d)\n", M, N, size, 1, Px, Py);
        printf("Local Grid: ~%dx%d, Epsilon: %e\n", M_loc, N_loc, eps);
    }

    int num_elems = M_loc * N_loc;
    int halo_elems = (M_loc + 2) * (N_loc + 2);

    double *d_u, *d_r, *d_p, *d_z, *d_invD, *d_Ap, *d_A_coef, *d_B_coef, *d_dot_res;
    cudaMalloc(&d_u, halo_elems * sizeof(double));
    cudaMalloc(&d_r, num_elems * sizeof(double));
    cudaMalloc(&d_p, num_elems * sizeof(double));
    cudaMalloc(&d_z, num_elems * sizeof(double));
    cudaMalloc(&d_invD, num_elems * sizeof(double));
    cudaMalloc(&d_Ap, num_elems * sizeof(double));
    cudaMalloc(&d_A_coef, num_elems * sizeof(double));
    cudaMalloc(&d_B_coef, num_elems * sizeof(double));
    cudaMalloc(&d_dot_res, sizeof(double));

    cudaMemset(d_u, 0, halo_elems * sizeof(double));
    cudaMemset(d_p, 0, num_elems * sizeof(double));

    double *d_send_l, *d_send_r, *d_send_b, *d_send_t;
    double *d_recv_l, *d_recv_r, *d_recv_b, *d_recv_t;
    double *h_send_l, *h_send_r, *h_send_b, *h_send_t;
    double *h_recv_l, *h_recv_r, *h_recv_b, *h_recv_t;
    
    int size_lr = N_loc * sizeof(double);
    int size_bt = M_loc * sizeof(double);

    cudaMalloc(&d_send_l, size_lr); cudaMalloc(&d_recv_l, size_lr);
    cudaMalloc(&d_send_r, size_lr); cudaMalloc(&d_recv_r, size_lr);
    cudaMalloc(&d_send_b, size_bt); cudaMalloc(&d_recv_b, size_bt);
    cudaMalloc(&d_send_t, size_bt); cudaMalloc(&d_recv_t, size_bt);

    cudaMallocHost(&h_send_l, size_lr); cudaMallocHost(&h_recv_l, size_lr);
    cudaMallocHost(&h_send_r, size_lr); cudaMallocHost(&h_recv_r, size_lr);
    cudaMallocHost(&h_send_b, size_bt); cudaMallocHost(&h_recv_b, size_bt);
    cudaMallocHost(&h_send_t, size_bt); cudaMallocHost(&h_recv_t, size_bt);

    double *h_dot_res;
    cudaMallocHost(&h_dot_res, sizeof(double));

    launch_init(d_A_coef, d_B_coef, d_r, M_loc, N_loc, start_i, start_j, h1, h2, eps);
    launch_diag_inv(d_invD, d_A_coef, d_B_coef, M_loc, N_loc, start_i, start_j, h1, h2, eps, 1.0/(h1*h1), 1.0/(h2*h2));

    MPI_Barrier(MPI_COMM_WORLD);
    double time_start = MPI_Wtime();
    double time_comm = 0.0;
    double time_copy = 0.0;

    launch_mult(d_z, d_r, d_invD, num_elems);
    cudaMemcpy(d_p, d_z, num_elems * sizeof(double), cudaMemcpyDeviceToDevice);

    launch_dot(d_r, d_z, d_dot_res, num_elems);
    double rho, rho_local;
    cudaMemcpy(h_dot_res, d_dot_res, sizeof(double), cudaMemcpyDeviceToHost);
    rho_local = *h_dot_res;
    MPI_Allreduce(&rho_local, &rho, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

    if (rank == 0) printf("Initial rho: %e\n", rho);

    int k;
    for (k = 0; k < MAX_ITER; ++k) {
        
        // --- Halo Exchange Start ---
        double t_comm_start = MPI_Wtime();
        
        if (left != MPI_PROC_NULL)   launch_pack(d_u, d_send_l, M_loc, N_loc, 0);
        if (right != MPI_PROC_NULL)  launch_pack(d_u, d_send_r, M_loc, N_loc, 1);
        if (bottom != MPI_PROC_NULL) launch_pack(d_u, d_send_b, M_loc, N_loc, 2);
        if (top != MPI_PROC_NULL)    launch_pack(d_u, d_send_t, M_loc, N_loc, 3);
        
        double t_cp1 = MPI_Wtime();
        if (left != MPI_PROC_NULL)   cudaMemcpy(h_send_l, d_send_l, size_lr, cudaMemcpyDeviceToHost);
        if (right != MPI_PROC_NULL)  cudaMemcpy(h_send_r, d_send_r, size_lr, cudaMemcpyDeviceToHost);
        if (bottom != MPI_PROC_NULL) cudaMemcpy(h_send_b, d_send_b, size_bt, cudaMemcpyDeviceToHost);
        if (top != MPI_PROC_NULL)    cudaMemcpy(h_send_t, d_send_t, size_bt, cudaMemcpyDeviceToHost);
        time_copy += MPI_Wtime() - t_cp1;

        MPI_Request reqs[8];
        MPI_Irecv(h_recv_r, N_loc, MPI_DOUBLE, right, 0, MPI_COMM_WORLD, &reqs[0]);
        MPI_Irecv(h_recv_l, N_loc, MPI_DOUBLE, left,  1, MPI_COMM_WORLD, &reqs[1]);
        MPI_Irecv(h_recv_t, M_loc, MPI_DOUBLE, top,   2, MPI_COMM_WORLD, &reqs[2]);
        MPI_Irecv(h_recv_b, M_loc, MPI_DOUBLE, bottom,3, MPI_COMM_WORLD, &reqs[3]);
        
        MPI_Isend(h_send_l, N_loc, MPI_DOUBLE, left,  0, MPI_COMM_WORLD, &reqs[4]);
        MPI_Isend(h_send_r, N_loc, MPI_DOUBLE, right, 1, MPI_COMM_WORLD, &reqs[5]);
        MPI_Isend(h_send_b, M_loc, MPI_DOUBLE, bottom,2, MPI_COMM_WORLD, &reqs[6]);
        MPI_Isend(h_send_t, M_loc, MPI_DOUBLE, top,   3, MPI_COMM_WORLD, &reqs[7]);
        
        MPI_Waitall(8, reqs, MPI_STATUSES_IGNORE);

        t_cp1 = MPI_Wtime();
        if (left != MPI_PROC_NULL) {
            cudaMemcpy(d_recv_l, h_recv_l, size_lr, cudaMemcpyHostToDevice);
            launch_unpack(d_u, d_recv_l, M_loc, N_loc, 0);
        }
        if (right != MPI_PROC_NULL) {
            cudaMemcpy(d_recv_r, h_recv_r, size_lr, cudaMemcpyHostToDevice);
            launch_unpack(d_u, d_recv_r, M_loc, N_loc, 1);
        }
        if (bottom != MPI_PROC_NULL) {
            cudaMemcpy(d_recv_b, h_recv_b, size_bt, cudaMemcpyHostToDevice);
            launch_unpack(d_u, d_recv_b, M_loc, N_loc, 2);
        }
        if (top != MPI_PROC_NULL) {
            cudaMemcpy(d_recv_t, h_recv_t, size_bt, cudaMemcpyHostToDevice);
            launch_unpack(d_u, d_recv_t, M_loc, N_loc, 3);
        }
        time_copy += MPI_Wtime() - t_cp1;
        time_comm += MPI_Wtime() - t_comm_start;
        // --- Halo Exchange End ---

        launch_matvec(d_u, d_Ap, d_A_coef, d_B_coef, M_loc, N_loc, start_i, start_j, h1, h2, eps, 1.0/(h1*h1), 1.0/(h2*h2));

        launch_dot(d_p, d_Ap, d_dot_res, num_elems);
        double pq_local, pq;
        cudaMemcpy(h_dot_res, d_dot_res, sizeof(double), cudaMemcpyDeviceToHost);
        pq_local = *h_dot_res;
        
        double t_red1 = MPI_Wtime();
        MPI_Allreduce(&pq_local, &pq, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        time_comm += MPI_Wtime() - t_red1;

        if (fabs(pq) < 1e-20) pq = 1e-20;
        double alpha = rho / pq;

        launch_axpy(d_r, d_Ap, -alpha, num_elems);
        
        // 关键修复：使用 2D 理解的 kernel 更新 u
        launch_update_u(d_u, d_p, alpha, M_loc, N_loc);

        launch_dot(d_r, d_r, d_dot_res, num_elems);
        double r_norm2_local, r_norm2;
        cudaMemcpy(h_dot_res, d_dot_res, sizeof(double), cudaMemcpyDeviceToHost);
        r_norm2_local = *h_dot_res;

        t_red1 = MPI_Wtime();
        MPI_Allreduce(&r_norm2_local, &r_norm2, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        time_comm += MPI_Wtime() - t_red1;

        if (rank == 0 && k % 1000 == 0) {
            printf("Iter %d, Residual: %e\n", k, sqrt(r_norm2));
            fflush(stdout);
        }

        if (sqrt(r_norm2) < TOLERANCE) {
            if (rank == 0) printf("Converged at iter %d, Final Residual: %e\n", k, sqrt(r_norm2));
            break;
        }

        launch_mult(d_z, d_r, d_invD, num_elems);

        launch_dot(d_r, d_z, d_dot_res, num_elems);
        double rho_new_local, rho_new;
        cudaMemcpy(h_dot_res, d_dot_res, sizeof(double), cudaMemcpyDeviceToHost);
        rho_new_local = *h_dot_res;

        t_red1 = MPI_Wtime();
        MPI_Allreduce(&rho_new_local, &rho_new, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        time_comm += MPI_Wtime() - t_red1;

        double beta = rho_new / rho;
        rho = rho_new;

        launch_xpay(d_p, d_z, beta, num_elems);
    }

    double time_total = MPI_Wtime() - time_start;
    if (rank == 0) {
        printf("========================================\n");
        printf("Performance Results (Processes: %d)\n", size);
        printf("Total Time      : %.4f s\n", time_total);
        printf("Communication   : %.4f s\n", time_comm);
        printf("PCIe Copy       : %.4f s\n", time_copy);
        printf("Calculation     : %.4f s\n", time_total - time_comm);
        printf("========================================\n");
    }

    cudaFreeHost(h_send_l); cudaFreeHost(h_recv_l);
    cudaFreeHost(h_send_r); cudaFreeHost(h_recv_r);
    cudaFreeHost(h_send_b); cudaFreeHost(h_recv_b);
    cudaFreeHost(h_send_t); cudaFreeHost(h_recv_t);
    cudaFreeHost(h_dot_res);

    cudaFree(d_u); cudaFree(d_r); cudaFree(d_p); cudaFree(d_z); cudaFree(d_invD);
    cudaFree(d_Ap); cudaFree(d_A_coef); cudaFree(d_B_coef); cudaFree(d_dot_res);
    cudaFree(d_send_l); cudaFree(d_recv_l);
    cudaFree(d_send_r); cudaFree(d_recv_r);
    cudaFree(d_send_b); cudaFree(d_recv_b);
    cudaFree(d_send_t); cudaFree(d_recv_t);

    MPI_Finalize();
    return 0;
}
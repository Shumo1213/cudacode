import matplotlib.pyplot as plt
import numpy as np

# 设置绘图风格
plt.style.use('seaborn-v0_8-whitegrid')
# 尝试设置支持俄语的字体，如果没有安装 DejaVu Sans，可能会显示乱码
# 如果出现乱码，请将标签改为英语或安装相应字体
plt.rcParams['font.family'] = 'DejaVu Sans' 

# ==========================================
# 1. OpenMP 加速比 (对应 Section 5.3 / Table 2)
# ==========================================
def plot_openmp():
    plt.figure(figsize=(8, 6))
    
    # Grid 400x600 (Base: 2 threads)
    threads_small = np.array([2, 4, 8, 16])
    speedup_small = np.array([1.00, 2.11, 3.83, 4.46])
    
    # Grid 800x1200 (Base: 4 threads)
    threads_large = np.array([4, 8, 16, 32])
    speedup_large = np.array([1.00, 2.08, 2.75, 3.23])

    plt.plot(threads_small, speedup_small, 'o-', label='Grid 400x600 (Base: 2 threads)', linewidth=2, markersize=8)
    plt.plot(threads_large, speedup_large, 's-', label='Grid 800x1200 (Base: 4 threads)', linewidth=2, markersize=8)
    
    # 理想线 (Ideal linear scaling from base)
    # plt.plot(threads_small, threads_small/2, '--', color='gray', alpha=0.5, label='Ideal')

    plt.title('OpenMP Speedup (Ускорение)', fontsize=14)
    plt.xlabel('Number of Threads (Число нитей)', fontsize=12)
    plt.ylabel('Speedup (Ускорение)', fontsize=12)
    plt.legend()
    plt.grid(True, which='both', linestyle='--')
    plt.xticks([2, 4, 8, 16, 32])
    plt.savefig('plot_openmp.png', dpi=300)
    plt.close()

# ==========================================
# 2. MPI 加速比 (对应 Section 7.3 / Table 4 & 5)
# ==========================================
def plot_mpi():
    plt.figure(figsize=(8, 6))
    
    # Grid 400x600 (Strong Scaling, Base: 1 proc)
    procs_small = np.array([1, 2, 4, 8, 16, 32])
    speedup_small = np.array([1.00, 2.02, 3.24, 7.19, 11.08, 15.09])
    
    # Grid 800x1200 (Base: 4 procs)
    procs_large = np.array([4, 8, 16, 32])
    speedup_large = np.array([1.00, 1.96, 2.90, 4.93])

    # 绘制
    plt.plot(procs_small, speedup_small, 'o-', label='Grid 400x600 (Relative to 1 proc)', linewidth=2)
    plt.plot(procs_large, speedup_large, 's-', label='Grid 800x1200 (Relative to 4 procs)', linewidth=2)
    
    # 绘制 Ideal Line for Small Grid (作为参考)
    plt.plot(procs_small, procs_small, 'k--', alpha=0.3, label='Ideal Linear')

    plt.title('MPI Speedup (Ускорение)', fontsize=14)
    plt.xlabel('Number of Processes (Число процессов)', fontsize=12)
    plt.ylabel('Speedup (Ускорение)', fontsize=12)
    plt.legend()
    plt.grid(True, which='both', linestyle='--')
    plt.xticks([1, 2, 4, 8, 16, 32])
    plt.savefig('plot_mpi.png', dpi=300)
    plt.close()

# ==========================================
# 3. Hybrid 加速比 (对应 Section 9.3 / Table 6)
# ==========================================
def plot_hybrid():
    plt.figure(figsize=(8, 6))
    
    # Config A: 2 MPI processes
    threads_A = np.array([1, 2, 4, 8])
    speedup_A = np.array([1.00, 2.10, 4.91, 7.93])
    
    # Config B: 4 MPI processes
    threads_B = np.array([1, 2, 4, 8])
    speedup_B = np.array([1.00, 1.70, 3.08, 9.65])
    
    # Ideal
    ideal = threads_A 

    plt.plot(threads_A, speedup_A, 'o-', label='Config A: 2 MPI Procs (400x600)', linewidth=2)
    plt.plot(threads_B, speedup_B, 's-', label='Config B: 4 MPI Procs (800x1200)', linewidth=2)
    plt.plot(threads_A, ideal, 'k--', alpha=0.3, label='Ideal Linear')

    plt.title('Hybrid MPI+OpenMP Speedup', fontsize=14)
    plt.xlabel('OpenMP Threads per MPI Process', fontsize=12)
    plt.ylabel('Speedup (relative to 1 thread)', fontsize=12)
    plt.legend()
    plt.grid(True, which='both', linestyle='--')
    plt.xticks([1, 2, 4, 8])
    plt.savefig('plot_hybrid.png', dpi=300)
    plt.close()

# 运行生成函数
plot_openmp()
plot_mpi()
plot_hybrid()
print("Images generated: plot_openmp.png, plot_mpi.png, plot_hybrid.png")
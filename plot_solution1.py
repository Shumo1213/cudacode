import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import glob
import numpy as np

def plot_3d_surface():
    """
    读取 solution_rank_*.txt 文件，绘制并保存 3D 曲面图。
    """
    # 1. 查找数据文件
    files = glob.glob("solution_rank_*.txt")
    if not files:
        print("错误：未找到 solution_rank_*.txt 文件！请先运行 MPI 程序生成数据。")
        return

    print(f"\n--- 正在生成 3D 曲面图 ---")
    print(f"正在读取 {len(files)} 个文件...")
    
    # 2. 读取并合并数据
    df_list = []
    for f in files:
        # 使用 C engine 读取速度更快
        df = pd.read_csv(f, sep=" ", names=["x", "y", "u"], engine="c")
        df_list.append(df)
    
    data = pd.concat(df_list, ignore_index=True)
    total_points = len(data)
    print(f"原始数据点总数: {total_points}")

    # 3. 降采样 (重要！)
    # 如果点数超过 20000，matplotlib 的 3D 绘图会非常卡。
    # 我们根据总点数计算一个步长 (stride)，保持绘图点数在 10000-20000 左右。
    if total_points > 20000:
        step = int(total_points / 15000)
        print(f"数据量过大，执行降采样 (每 {step} 个点取 1 个)...")
        data = data.iloc[::step, :]
    
    print(f"绘图数据点数: {len(data)}")

    # 4. 创建 3D 图形
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection='3d')

    # 使用 plot_trisurf (三角剖分曲面)
    # 这种方法不需要数据是规则网格，非常适合 MPI 输出的散乱数据
    surf = ax.plot_trisurf(data['x'], data['y'], data['u'], 
                           cmap='viridis',  # 颜色映射: viridis, plasma, jet 等
                           edgecolor='none', # 不显示网格线，使曲面更平滑
                           linewidth=0,
                           antialiased=True)

    # 5. 添加装饰
    ax.set_title('3D Solution for Variant 6 (Cut-off Square)', fontsize=15)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('U(x,y)')
    
    # 添加颜色条
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10, label='Value of u')

    # 调整视角 (高度, 方位角) - 可以根据需要修改
    ax.view_init(elev=30, azim=-60)

    # 6. 保存与显示
    output_filename = 'solution_3d_surface.png'
    plt.savefig(output_filename, dpi=300)
    print(f"3D 曲面图已保存为 {output_filename}")
    plt.show()

def plot_heatmap():
    """
    读取 solution_rank_*.txt 文件，绘制并保存 2D 热力图。
    """
    # 1. 查找数据文件
    files = glob.glob("solution_rank_*.txt")
    if not files:
        print("错误：未找到 solution_rank_*.txt 文件！请先运行 MPI 程序生成数据。")
        return
    
    print(f"\n--- 正在生成 2D 热力图 ---")
    print(f"正在读取 {len(files)} 个文件...")

    # 2. 读取并合并数据 (与 3D 图部分类似，但这里不需要降采样，因为 2D 图对点数不那么敏感)
    df_list = []
    for f in files:
        df = pd.read_csv(f, sep=" ", names=["x", "y", "u"], engine="c")
        df_list.append(df)
    data = pd.concat(df_list, ignore_index=True)
    total_points = len(data)
    print(f"原始数据点总数: {total_points}")
    print(f"绘图数据点数: {len(data)}") # 2D 热力图通常不需要像 3D 曲面图那样严格的降采样

    # 3. 创建 2D 图形
    plt.figure(figsize=(10, 8))
    
    # 使用 tricontourf 绘制平滑的等高线填充图（即热力图）
    # levels=100 让颜色过渡更平滑，可以根据数据分布调整
    cntr = plt.tricontourf(data['x'], data['y'], data['u'], levels=100, cmap='viridis')
    
    # 4. 添加颜色条
    plt.colorbar(cntr, label='Value of u')
    
    # 5. 设置标签和标题
    plt.title('Heatmap of Solution (Projected on XY Plane)', fontsize=15)
    plt.xlabel('X')
    plt.ylabel('Y')
    
    # 保持坐标轴比例一致（正方形），防止图像变形
    plt.axis('equal')
    
    # 6. 保存与显示
    output_filename = 'solution_heatmap.png'
    plt.savefig(output_filename, dpi=300, bbox_inches='tight') # bbox_inches='tight' 确保所有元素都包含在内
    print(f"热力图已保存为 {output_filename}")
    plt.show()

if __name__ == "__main__":
    # 确保在当前目录下有 solution_rank_*.txt 文件
    # 如果没有，请先运行你的 MPI 程序生成这些数据文件。
    
    plot_3d_surface()  # 调用函数生成 3D 曲面图
    plot_heatmap()     # 调用函数生成 2D 热力图
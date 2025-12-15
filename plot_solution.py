# plot_solution.py
import numpy as np
import matplotlib.pyplot as plt
import argparse
from mpl_toolkits.mplot3d import Axes3D  # for 3D

def load_grid(filename):
    data = np.loadtxt(filename)  # blank lines are fine
    xs = np.unique(data[:,0])
    ys = np.unique(data[:,1])
    nx, ny = xs.size, ys.size
    print(f"unique x: {nx}, unique y: {ny}, total points: {data.shape[0]}")
    if nx * ny != data.shape[0]:
        raise RuntimeError("Data size doesn't match a full grid (nx*ny != total rows).")
    # file is arranged as x-blocks: reshape row-major by (nx, ny)
    Z = data[:,2].reshape((nx, ny))
    X, Y = np.meshgrid(xs, ys, indexing='ij')  # shapes (nx,ny)
    return X, Y, Z

def plot_heatmap(X, Y, Z, out='heatmap.png'):
    plt.figure(figsize=(8,6))
    pcm = plt.pcolormesh(X, Y, Z, shading='auto', cmap='viridis')
    plt.colorbar(pcm, label='value')
    plt.xlabel('x'); plt.ylabel('y'); plt.title('Heatmap')
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    print("Saved", out)

def plot_contour(X, Y, Z, out='contour.png'):
    plt.figure(figsize=(8,6))
    cs = plt.contourf(X, Y, Z, levels=30, cmap='viridis')
    plt.colorbar(cs, label='value')
    plt.contour(X, Y, Z, levels=10, colors='k', linewidths=0.5)
    plt.xlabel('x'); plt.ylabel('y'); plt.title('Contour')
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    print("Saved", out)

def plot_surface(X, Y, Z, out='surface.png'):
    fig = plt.figure(figsize=(9,7))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot_surface(X, Y, Z, cmap='viridis', edgecolor='none')
    ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('value')
    ax.set_title('Surface')
    plt.tight_layout()
    fig.savefig(out, dpi=150)
    print("Saved", out)

def main():
    parser = argparse.ArgumentParser(description='Plot solution file')
    parser.add_argument('file', nargs='?', default='solution_serial.dat')
    parser.add_argument('--type', choices=['heatmap','contour','surface','all'], default='all')
    parser.add_argument('--out', default=None)
    args = parser.parse_args()

    X, Y, Z = load_grid(args.file)

    if args.type in ('heatmap','all'):
        out = args.out or 'solution_heatmap.png'
        plot_heatmap(X, Y, Z, out=out)

    if args.type in ('contour','all'):
        out = args.out or 'solution_contour.png'
        plot_contour(X, Y, Z, out=out)

    if args.type in ('surface','all'):
        out = args.out or 'solution_surface.png'
        plot_surface(X, Y, Z, out=out)

if __name__ == '__main__':
    main()
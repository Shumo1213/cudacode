#include <iostream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <algorithm>

// ==========================================
// 核心算法实现 (Core Logic)
// ==========================================

// 1. 寻找最佳二维拓扑 (Find Best 2D Topology)
// 要求：子域长宽比 (Aspect Ratio) 在 [0.5, 2.0] 之间
void find_best_topology(int num_procs, int global_m, int global_n, int &best_px, int &best_py) {
    double min_metric = 1e9;
    best_px = 1;
    best_py = num_procs;

    // 遍历进程数的所有因子
    for (int px = 1; px <= num_procs; ++px) {
        if (num_procs % px == 0) {
            int py = num_procs / px;

            // 计算平均局部尺寸
            double local_m = (double)global_m / px;
            double local_n = (double)global_n / py;

            // 计算长宽比
            double ratio = local_m / local_n;
            
            // 目标是让 ratio 接近 1.0 (正方形子域)
            // metric 越小越好
            double metric = std::abs(ratio - 1.0);

            if (metric < min_metric) {
                min_metric = metric;
                best_px = px;
                best_py = py;
            }
        }
    }
}

// 2. 一维区间分解 (1D Decomposition)
// 要求：任意两段长度之差 <= 1
std::pair<int, int> decompose_1d(int total_len, int n_chunks, int chunk_index) {
    int base = total_len / n_chunks;
    int remainder = total_len % n_chunks;
    int start, length;

    // 余数分配算法：前 'remainder' 个进程多拿 1 个节点
    if (chunk_index < remainder) {
        length = base + 1;
        start = chunk_index * length;
    } else {
        length = base;
        start = remainder * (base + 1) + (chunk_index - remainder) * base;
    }
    return std::make_pair(start, length);
}

// ==========================================
// 测试框架 (Test Framework)
// ==========================================

struct TestCase {
    int procs; // 进程数
    int M;     // 网格 X 轴
    int N;     // 网格 Y 轴
    std::string desc; // 描述
};

void run_test(const TestCase& t) {
    std::cout << ">>> Testing: " << t.desc << " [Procs=" << t.procs 
              << ", Grid=" << t.M << "x" << t.N << "]" << std::endl;

    // 步骤 1: 计算拓扑
    int px, py;
    find_best_topology(t.procs, t.M, t.N, px, py);

    double avg_local_m = (double)t.M / px;
    double avg_local_n = (double)t.N / py;
    double ratio = avg_local_m / avg_local_n;

    std::cout << "    Topology: " << px << " x " << py << std::endl;
    std::cout << "    Avg Aspect Ratio: " << std::fixed << std::setprecision(2) << ratio;

    // 验证要求 1: 长宽比范围
    bool ratio_pass = (ratio >= 0.5 && ratio <= 2.0);
    if (ratio_pass) std::cout << " [PASS]" << std::endl;
    else std::cout << " [FAIL] (Must be in [0.5, 2.0])" << std::endl;

    // 步骤 2: 模拟所有进程的划分，检查负载均衡
    int min_lx = t.M, max_lx = 0;
    int min_ly = t.N, max_ly = 0;

    for (int r = 0; r < t.procs; ++r) {
        int coords_x = r % px;
        int coords_y = r / px;

        std::pair<int, int> x_info = decompose_1d(t.M, px, coords_x);
        std::pair<int, int> y_info = decompose_1d(t.N, py, coords_y);

        int lx = x_info.second;
        int ly = y_info.second;

        if (lx < min_lx) min_lx = lx;
        if (lx > max_lx) max_lx = lx;
        if (ly < min_ly) min_ly = ly;
        if (ly > max_ly) max_ly = ly;
    }

    // 验证要求 2: 尺寸差值 <= 1
    int diff_x = max_lx - min_lx;
    int diff_y = max_ly - min_ly;

    std::cout << "    Diff X: " << diff_x << " (Limit: 1) -> " << (diff_x <= 1 ? "[PASS]" : "[FAIL]") << std::endl;
    std::cout << "    Diff Y: " << diff_y << " (Limit: 1) -> " << (diff_y <= 1 ? "[PASS]" : "[FAIL]") << std::endl;
    std::cout << "-----------------------------------------------------" << std::endl;
}

int main() {
    // 根据 PDF 第 7 页和 第 9 页 (Table 1, 2) 定义的测试集
    std::vector<TestCase> tests = {
        {4, 40, 40, "Debug Small Case"},
        
        // Table 2: 400 x 600 组
        {2, 400, 600, "Table 2 Case A1"},
        {4, 400, 600, "Table 2 Case A2"},
        {8, 400, 600, "Table 2 Case A3"},
        {16, 400, 600, "Table 2 Case A4"},
        
        // Table 2: 800 x 1200 组
        {4, 800, 1200, "Table 2 Case B1"},
        {8, 800, 1200, "Table 2 Case B2"},
        {16, 800, 1200, "Table 2 Case B3"},
        {32, 800, 1200, "Table 2 Case B4"} 
    };

    std::cout << "=== Task 4 Verification Suite ===" << std::endl;
    for (size_t i = 0; i < tests.size(); ++i) {
        run_test(tests[i]);
    }

    return 0;
}
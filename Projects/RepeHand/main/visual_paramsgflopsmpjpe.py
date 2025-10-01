import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

# 设置学术图表格式
rcParams['font.family'] = 'Times New Roman'
rcParams['font.serif'] = 'Times New Roman'
rcParams['font.size'] = 20
rcParams['axes.linewidth'] = 1.5

# 数据保持不变
params = [47.31, 143.37, 56.51, 75.08, 36.83, 72.81, 42.00, 30.11,  136.22, 36.99, 6.99, 13.88,25.74]
gflops = [46.52, 65.54,  25.08, 46.36, 17.40, 58.46, 25.65, 102.80, 28.49,  12.97, 2.52, 4.08, 8.62]
mpjpe =  [14.22, 11.58,  13.82, 10.97, 9.21,  13.65, 9.63,  7.87,   5.73,   5.49,  7.87, 6.54, 6.28]
methods = ['InterNet', 'InterShape', 'Keypoint Transformer', 'HDR', 'IntagHand', 'InterWild', 'A2J-Transformer', 'ACR',
           'EANet', 'VM-BHINet', 'RepeHand-S','RepeHand-M','RepeHand-L']

# 设置颜色方案
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728',
          '#9467bd', '#8c564b', '#e377c2', '#7f7f7f',
          '#bcbd22', '#17becf', '#FF4D7F','#FF4D7F','#FF4D7F']

# 创建单个画布
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111)

# 计算点的大小（基于参数量）
min_size = 100
max_size = 1000
sizes = [min_size + (p - min(params)) / (max(params) - min(params)) * (max_size - min_size) for p in params]

# 绘制散点图
for i in range(len(gflops)):
    scatter = ax.scatter(gflops[i], mpjpe[i],
                         s=sizes[i],
                         marker='o',
                         c=colors[i],
                         alpha=0.7,
                         label=methods[i],
                         zorder=1 if i < len(gflops) - 1 else 2)

    # 添加方法名标签
    if i in [2]:
        ax.annotate(methods[i],
                    (gflops[i], mpjpe[i]),
                    xytext=(-150, 14),
                    textcoords='offset points',
                    fontsize=14,
                    fontweight='bold')
    elif i in [1]:
        ax.annotate(methods[i],
                    (gflops[i], mpjpe[i]),
                    xytext=(-84, 8),
                    textcoords='offset points',
                    fontsize=14,
                    fontweight='bold')
    elif i in [4]:
        ax.annotate(methods[i],
                    (gflops[i], mpjpe[i]),
                    xytext=(72, 22),
                    textcoords='offset points',
                    fontsize=14,
                    fontweight='bold')
    elif i in [5]:
        ax.annotate(methods[i],
                    (gflops[i], mpjpe[i]),
                    xytext=(6, 17),
                    textcoords='offset points',
                    fontsize=14,
                    fontweight='bold')
    elif i in [12]:
        ax.annotate(methods[i],
                    (gflops[i], mpjpe[i]),
                    xytext=(10, 6),
                    textcoords='offset points',
                    fontsize=14,
                    fontweight='bold')
    elif i in [10]:
        ax.annotate(methods[i],
                    (gflops[i], mpjpe[i]),
                    xytext=(10, 6),
                    textcoords='offset points',
                    fontsize=14,
                    fontweight='bold')
    elif i in [6]:
        ax.annotate(methods[i],
                    (gflops[i], mpjpe[i]),
                    xytext=(-176, -10),
                    textcoords='offset points',
                    fontsize=14,
                    fontweight='bold')
    elif i in [7]:
        ax.annotate(methods[i],
                    (gflops[i], mpjpe[i]),
                    xytext=(-46, 8),
                    textcoords='offset points',
                    fontsize=14,
                    fontweight='bold')
    elif i in [8]:
        ax.annotate(methods[i],
                    (gflops[i], mpjpe[i]),
                    xytext=(16, 12),
                    textcoords='offset points',
                    fontsize=14,
                    fontweight='bold')
    else:
        ax.annotate(methods[i],
                    (gflops[i], mpjpe[i]),
                    xytext=(10, 10),
                    textcoords='offset points',
                    fontsize=14,
                    fontweight='bold')

# 创建两个不同大小的圆圈作为图例
legend_elements = [
    plt.Line2D([0], [0], marker='o', color='w',
               markerfacecolor='gray',
               markersize=32,  # 150M - 最大圆圈
               label='150M'),
    plt.Line2D([0], [0], marker='o', color='w',
               markerfacecolor='gray',
               markersize=28,  # 100M
               label='100M'),
    plt.Line2D([0], [0], marker='o', color='w',
              markerfacecolor='gray',
              markersize=20,  # 50M
              label='50M'),
    plt.Line2D([0], [0], marker='o', color='w',
              markerfacecolor='gray',
              markersize=15,  # 10M - 最小圆圈
              label='10M')
]

# 设置标签和网格
ax.set_xlabel('Computational Complexity (GFLOPS)', fontweight='bold',fontsize=16)
ax.set_ylabel('MPJPE (mm)', fontweight='bold',fontsize=16)
ax.grid(True, ls='--', alpha=0.3)

# 添加图例
ax.legend(handles=legend_elements,loc='center',
bbox_to_anchor=(0.85, 0.9),
          ncol=2,  # 设置列数为2，使图例更紧凑
          frameon=True,  # 显示图例框
          framealpha=0.8,  # 设置图例框的透明度
          fontsize=17,  # 设置字体大小
          handletextpad=0.5,  # 设置图例标记和文本之间的间距
          columnspacing=0.9,  # 设置列间距
          borderpad=0.7,  # 设置图例框的内边距
          labelspacing=1.4)

# 调整布局并保存
plt.tight_layout()
plt.savefig('scatter_plot.png', dpi=300, bbox_inches='tight', pad_inches=0.1)
plt.show()
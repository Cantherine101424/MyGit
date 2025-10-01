import matplotlib.pyplot as plt
import numpy as np

# 定义错误阈值
error_thresholds = np.arange(0, 55, 5)

# 定义每个方法的3D PCK值
moon = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.87, 0.88, 0.89, 0.9, 0.91, 0.92, 0.93, 0.94, 0.95])
hampali = np.array([0.0, 0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.82, 0.84, 0.86, 0.88, 0.9, 0.91, 0.92, 0.93, 0.94])
zhang = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.82, 0.84, 0.86, 0.88, 0.9, 0.91, 0.92, 0.93, 0.94, 0.95])
li = np.array([0.0, 0.15, 0.3, 0.45, 0.55, 0.65, 0.75, 0.8, 0.85, 0.88, 0.9, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 0.99, 0.99, 0.99])
ours_inter2_6m = np.array([0.0, 0.2, 0.4, 0.55, 0.65, 0.75, 0.85, 0.88, 0.9, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99])
ours_full = np.array([0.0, 0.25, 0.45, 0.6, 0.7, 0.8, 0.88, 0.9, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99])

# 确保所有数组长度一致
max_length = max(len(moon), len(hampali), len(zhang), len(li), len(ours_inter2_6m), len(ours_full))
error_thresholds = np.linspace(0, 50, max_length)

moon = np.interp(error_thresholds, np.linspace(0, 50, len(moon)), moon)
hampali = np.interp(error_thresholds, np.linspace(0, 50, len(hampali)), hampali)
zhang = np.interp(error_thresholds, np.linspace(0, 50, len(zhang)), zhang)
li = np.interp(error_thresholds, np.linspace(0, 50, len(li)), li)
ours_inter2_6m = np.interp(error_thresholds, np.linspace(0, 50, len(ours_inter2_6m)), ours_inter2_6m)
ours_full = np.interp(error_thresholds, np.linspace(0, 50, len(ours_full)), ours_full)

# 绘制图表
plt.figure(figsize=(10, 6))
plt.plot(error_thresholds, moon, 'o-', label='Moon et al. (AUC=0.690)')
plt.plot(error_thresholds, hampali, 's-', label='Hampali et al. (AUC=0.636)')
plt.plot(error_thresholds, zhang, '^-', label='Zhang et al. (AUC=0.716)')
plt.plot(error_thresholds, li, 'd-', label='Li et al. (AUC=0.809)')
plt.plot(error_thresholds, ours_inter2_6m, 'p-', label='Ours w/ Inter2.6M (AUC=0.813)')
plt.plot(error_thresholds, ours_full, 'h-', label='Ours Full (AUC=0.832)')

# 添加图例
plt.legend()

# 添加标题和标签
plt.title('Comparisons with the SOTA methods on Inter-hand2.6M dataset')
plt.xlabel('Error thresholds (mm)')
plt.ylabel('3D PCK')

# 显示图表
plt.grid(True)
plt.show()
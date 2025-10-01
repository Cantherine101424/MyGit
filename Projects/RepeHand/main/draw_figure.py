import matplotlib.pyplot as plt

# 初始化字典来存储每个指标的数据
metrics = {
    'MPVPE-all': [],
    'MPVPE-s': [],
    'MPVPE-i': [],
    'MPJPE-all': [],
    'MPJPE-s': [],
    'MPJPE-i': []
}

# 初始化epoch列表
epochs = []

# 读取TXT文件并解析数据
file_path = '/data/users/fr/MyProjects/InterWild-main/output/log/results.txt'  # 替换为你的文件路径
with open(file_path, 'r') as file:
    lines = file.readlines()

for line in lines:
    # 提取epoch
    if 'test_epoch' in line:
        epoch = int(line.split('test_epoch: ')[1].strip())
        epochs.append(epoch)
    # 提取指标和值
    else:
        for metric in metrics:
            if metric in line:
                value = float(line.split(metric + ': ')[1].split(' mm')[0])
                metrics[metric].append(value)

# 绘制折线图
plt.figure(figsize=(10, 8))
# 绘制每个指标的折线图
for metric, values in metrics.items():
    plt.plot(epochs, values, label=metric)

# 设置x轴刻度为整数
plt.xticks(epochs)  # 设置x轴刻度为epochs中的所有整数值

plt.title('Metrics over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Value (mm)')
plt.legend()
# plt.legend(loc='lower right')
plt.grid(True)
plt.savefig('/data/users/fr/MyProjects/InterWild-main/output/log/filename.png')
plt.show()
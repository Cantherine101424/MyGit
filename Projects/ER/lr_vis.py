import torch
import torch.optim as optim
import matplotlib.pyplot as plt
from timm.scheduler import CosineLRScheduler

# 假设你有一个模型和优化器
model = torch.nn.Linear(10, 2) 
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# 配置
cfg = {
    'end_epoch': 50 
}

scheduler = CosineLRScheduler(
    optimizer,
    t_initial=cfg['end_epoch'],
    lr_min=1e-6,
    cycle_limit=1,
    t_in_epochs=True
)

# 存储学习率
lrs = []

# 模拟训练过程
for epoch in range(cfg['end_epoch']):
    scheduler.step(epoch)  # 更新学习率
    lrs.append(optimizer.param_groups[0]['lr'])
    print(f'Epoch {epoch}: Learning Rate = {optimizer.param_groups[0]["lr"]}')

# 继续训练30轮
extra_epochs = 30
total_epochs = cfg['end_epoch'] + extra_epochs
extra_lrs = [] 
for epoch in range(cfg['end_epoch'], total_epochs):
    scheduler.step(epoch)  # 更新学习率
    extra_lrs.append(optimizer.param_groups[0]['lr'])
    print(f'Epoch {epoch}: Learning Rate = {optimizer.param_groups[0]["lr"]}')

# 绘制学习率曲线
plt.figure(figsize=(10, 6))
# 绘制前50轮的学习率曲线
plt.plot(lrs[:cfg['end_epoch']], label='Learning Rate (First 50 epochs)', color='blue')
# 绘制后30轮的学习率曲线
plt.plot(range(cfg['end_epoch'], total_epochs), extra_lrs, label='Learning Rate (Extra 30 epochs)', color='red')
plt.xlabel('Epoch')
plt.ylabel('Learning Rate')
plt.title('CosineLRScheduler Learning Rate Curve')
plt.legend()
plt.grid(True)
plt.show()
import torch
import time
from thop import profile, clever_format
import numpy as np
from fvcore.nn import FlopCountAnalysis, flop_count_table
# Import only what's needed from hamer.configs and hamer.utils
from hamer.configs import CACHE_DIR_HAMER
from hamer.utils import recursive_to


def count_parameters(model):
    """计算模型参数量"""
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    non_trainable_params = sum(p.numel() for p in model.parameters() if not p.requires_grad)

    return {
        'total': total_params,
        'trainable': trainable_params,
        'non_trainable': non_trainable_params
    }


def count_macs_and_params(model, batch):
    """计算模型MACs和参数量

    Args:
        model: 待测试的模型
        batch: 输入数据

    Returns:
        tuple: (macs, params) - MACs和参数量
    """
    # 使用thop计算MACs和参数量
    macs, params = profile(model, inputs=(batch,), verbose=False)
    macs_str, params_str = clever_format([macs, params], "%.3f")

    # 使用fvcore进行更详细的分析
    flops = FlopCountAnalysis(model, batch)
    flops_table = flop_count_table(flops)

    return {
        'macs': macs,
        'macs_str': macs_str,
        'params': params,
        'params_str': params_str,
        'flops_table': flops_table
    }


def measure_memory_usage(model, batch, num_runs=10):
    """测量模型GPU内存使用情况

    Args:
        model: 待测试的模型
        batch: 输入数据
        num_runs: 测试运行次数

    Returns:
        dict: 包含内存统计信息的字典
    """
    if not torch.cuda.is_available():
        return {
            'allocated': 0,
            'allocated_str': '0B',
            'reserved': 0,
            'reserved_str': '0B',
            'max_allocated': 0,
            'max_allocated_str': '0B',
            'max_reserved': 0,
            'max_reserved_str': '0B',
            'current_allocated': 0,
            'current_allocated_str': '0B',
            'current_reserved': 0,
            'current_reserved_str': '0B'
        }

    model.eval()
    device = next(model.parameters()).device

    # 确保输入数据在正确的设备上
    if isinstance(batch, torch.Tensor) and batch.device != device:
        batch = batch.to(device)
    elif isinstance(batch, dict):
        for k, v in batch.items():
            if isinstance(v, torch.Tensor) and v.device != device:
                batch[k] = v.to(device)

    # 清空缓存
    torch.cuda.empty_cache()

    # 初始化统计
    allocated_list = []
    reserved_list = []
    max_allocated_list = []
    max_reserved_list = []

    def format_bytes(size):
        """将字节数转换为易读的格式"""
        for unit in ['B', 'KB', 'MB', 'GB']:
            if size < 1024.0:
                return f"{size:.2f}{unit}"
            size /= 1024.0
        return f"{size:.2f}TB"

    with torch.no_grad():
        for _ in range(num_runs):
            # 清空缓存并重置统计
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

            # 记录初始内存状态
            initial_allocated = torch.cuda.memory_allocated(device)
            initial_reserved = torch.cuda.memory_reserved(device)

            # 前向传播
            _ = model(batch)

            # 记录内存使用情况
            allocated = torch.cuda.memory_allocated(device) - initial_allocated
            reserved = torch.cuda.memory_reserved(device) - initial_reserved
            max_allocated = torch.cuda.max_memory_allocated(device) - initial_allocated
            max_reserved = torch.cuda.max_memory_reserved(device) - initial_reserved

            allocated_list.append(allocated)
            reserved_list.append(reserved)
            max_allocated_list.append(max_allocated)
            max_reserved_list.append(max_reserved)

    # 计算平均值
    avg_allocated = np.mean(allocated_list)
    avg_reserved = np.mean(reserved_list)
    avg_max_allocated = np.mean(max_allocated_list)
    avg_max_reserved = np.mean(max_reserved_list)

    # 获取当前内存状态
    current_allocated = torch.cuda.memory_allocated(device)
    current_reserved = torch.cuda.memory_reserved(device)

    return {
        'allocated': avg_allocated,
        'allocated_str': format_bytes(avg_allocated),
        'reserved': avg_reserved,
        'reserved_str': format_bytes(avg_reserved),
        'max_allocated': avg_max_allocated,
        'max_allocated_str': format_bytes(avg_max_allocated),
        'max_reserved': avg_max_reserved,
        'max_reserved_str': format_bytes(avg_max_reserved),
        'current_allocated': current_allocated,
        'current_allocated_str': format_bytes(current_allocated),
        'current_reserved': current_reserved,
        'current_reserved_str': format_bytes(current_reserved),
        'allocated_list': allocated_list,
        'reserved_list': reserved_list,
        'max_allocated_list': max_allocated_list,
        'max_reserved_list': max_reserved_list
    }


def measure_latency(model, batch, num_runs=100, warmup_runs=10):
    """测量模型推理时延

    Args:
        model: 待测试的模型
        batch: 输入数据
        num_runs: 测试运行次数
        warmup_runs: 预热运行次数

    Returns:
        dict: 包含时延统计信息的字典
    """
    model.eval()
    device = next(model.parameters()).device

    # 确保输入数据在正确的设备上
    if isinstance(batch, torch.Tensor) and batch.device != device:
        batch = batch.to(device)
    elif isinstance(batch, dict):
        for k, v in batch.items():
            if isinstance(v, torch.Tensor) and v.device != device:
                batch[k] = v.to(device)

    # 预热
    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model(batch)
            torch.cuda.synchronize() if torch.cuda.is_available() else None

    # 测量时延
    latencies = []
    with torch.no_grad():
        for _ in range(num_runs):
            # 确保GPU操作完成
            torch.cuda.synchronize() if torch.cuda.is_available() else None

            start_time = time.time()
            _ = model(batch)

            # 确保GPU操作完成
            torch.cuda.synchronize() if torch.cuda.is_available() else None

            end_time = time.time()
            latencies.append((end_time - start_time) * 1000)  # 转换为毫秒

    return {
        'mean_latency': np.mean(latencies),
        'std_latency': np.std(latencies),
        'min_latency': np.min(latencies),
        'max_latency': np.max(latencies),
        'median_latency': np.median(latencies),
        'p95_latency': np.percentile(latencies, 95),
        'p99_latency': np.percentile(latencies, 99),
        'all_latencies': latencies
    }


def measure_fps(model, batch, num_runs=100, warmup_runs=10):
    """测量模型FPS
    Args:
        model: 待测试的模型
        batch: 输入数据
        num_runs: 测试运行次数
        warmup_runs: 预热运行次数
    Returns:
        dict: 包含FPS统计信息的字典
    """
    model.eval()
    device = next(model.parameters()).device

    # 确保输入数据在正确的设备上
    if isinstance(batch, torch.Tensor) and batch.device != device:
        batch = batch.to(device)
    elif isinstance(batch, dict):
        for k, v in batch.items():
            if isinstance(v, torch.Tensor) and v.device != device:
                batch[k] = v.to(device)

    # 预热
    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model(batch)
            torch.cuda.synchronize() if torch.cuda.is_available() else None

    # 测量FPS
    total_time = 0
    with torch.no_grad():
        for _ in range(num_runs):
            # 确保GPU操作完成
            torch.cuda.synchronize() if torch.cuda.is_available() else None

            start_time = time.time()
            _ = model(batch)

            # 确保GPU操作完成
            torch.cuda.synchronize() if torch.cuda.is_available() else None

            end_time = time.time()
            total_time += (end_time - start_time)

    # 计算FPS
    avg_time = total_time / num_runs
    fps = 1.0 / avg_time

    return {
        'fps': fps,
        'avg_time_per_frame': avg_time * 1000,  # 转换为毫秒
        'total_time': total_time,
        'num_runs': num_runs
    }


def analyze_model(model, batch):
    """综合分析模型性能指标"""
    print("\n" + "=" * 50)
    print("模型性能分析")
    print("=" * 50)

    # 计算参数量
    params_info = count_parameters(model)
    print(f"\n参数统计:")
    print(f"总参数量: {params_info['total']:,}")
    print(f"可训练参数: {params_info['trainable']:,}")
    print(f"不可训练参数: {params_info['non_trainable']:,}")

    # 计算MACs和参数
    print("\n计算MACs和参数...")
    macs_info = count_macs_and_params(model, batch)
    print(f"MACs: {macs_info['macs_str']}")
    print(f"参数量 (thop): {macs_info['params_str']}")
    print("\nFLOPs详细分析:")
    print(macs_info['flops_table'])

    # 测量内存使用情况
    if torch.cuda.is_available():
        print("\n测量GPU内存使用情况...")
        memory_info = measure_memory_usage(model, batch)
        print("\n内存使用统计:")
        print(f"平均分配内存: {memory_info['allocated_str']}")
        print(f"平均保留内存: {memory_info['reserved_str']}")
        print(f"平均峰值分配内存: {memory_info['max_allocated_str']}")
        print(f"平均峰值保留内存: {memory_info['max_reserved_str']}")
        print(f"\n当前内存状态:")
        print(f"当前分配内存: {memory_info['current_allocated_str']}")
        print(f"当前保留内存: {memory_info['current_reserved_str']}")
    else:
        print("\nGPU不可用，跳过内存测量")

    # 测量时延
    print("\n测量时延...")
    latency_stats = measure_latency(model, batch)
    print("\n时延统计 (ms):")
    print(f"平均时延: {latency_stats['mean_latency']:.2f}")
    print(f"中位数时延: {latency_stats['median_latency']:.2f}")
    print(f"标准差: {latency_stats['std_latency']:.2f}")
    print(f"最小时延: {latency_stats['min_latency']:.2f}")
    print(f"最大时延: {latency_stats['max_latency']:.2f}")
    print(f"P95时延: {latency_stats['p95_latency']:.2f}")
    print(f"P99时延: {latency_stats['p99_latency']:.2f}")

    # 测量FPS
    print("\n测量FPS...")
    fps_stats = measure_fps(model, batch)
    print("\nFPS统计:")
    print(f"FPS: {fps_stats['fps']:.2f}")
    print(f"平均每帧时间: {fps_stats['avg_time_per_frame']:.2f} ms")
    print(f"总测试时间: {fps_stats['total_time']:.2f} s")
    print(f"测试帧数: {fps_stats['num_runs']}")
    print("\n" + "=" * 50)


if __name__ == "__main__":
    # 设置设备
    device = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')
    print(f"使用设备: {device}")

    # 下载模型文件
    print("正在下载模型文件...")
    # Import download_models only when needed
    from hamer.models import download_models

    download_models(CACHE_DIR_HAMER)

    # 加载模型
    print("正在加载模型...")
    # Import load_hamer only when needed
    from hamer.models import load_hamer

    model, model_cfg = load_hamer()

    # 将模型移动到指定设备
    model = model.to(device)
    model.eval()

    # 创建测试数据
    print("创建测试数据...")
    # 创建一个示例图像和边界框，使用正确的尺寸
    # 注意：输入图像需要是 256x256，因为模型会裁剪左右各 32 像素
    img = torch.randn(1, 3, 256, 256)  # 修改为 256x256
    boxes = torch.tensor([[0, 0, 256, 256]])  # 修改边界框尺寸
    right = torch.tensor([0])  # 示例右手标志

    # 创建输入字典
    batch = {
        'img': img,
        'boxes': boxes,
        'right': right,
        'personid': torch.tensor([0])
    }
    batch = recursive_to(batch, device)

    # 分析模型
    print("开始分析模型性能...")
    analyze_model(model, batch)
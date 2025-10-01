import torch,os
import coremltools as ct
import numpy as np

# 导入您的模型定义和配置
# 请确保 'common' 和 'main' 目录在 Python 的搜索路径中
try:
    from main.model import get_tinyvit_model # 或 get_rcvit_model, get_resnet_model
    from main.config import cfg
    from common.utils.human_models import mano # 导入 mano 用于理解输出结构
except ImportError as e:
    print(f"导入模块失败: {e}")
    print("请确保 'common' 和 'main' 目录在您的 Python 路径中，并且 config.py 和 mano.py 文件存在。")
    print("您可能需要在运行此脚本前设置 PYTHONPATH 或将这些目录复制到脚本所在位置。")
    exit()


# --- 配置模型和加载预训练权重 ---
# 根据您实际训练并希望导出的模型类型进行设置
# 这里以 tinyvit_model 为例
cfg.hand_tinyvit_type = '5m_ft' # 或其他您使用的 tinyvit 类型
# cfg.pretrained_path = '/path/to/your/trained_model.pth' # *** 替换为您的预训练模型权重文件路径 ***
# 如果没有预训练权重，模型将使用随机初始化权重导出，这通常不是您想要的
cfg.pretrained_path = '/data/users/fr/MyProjects/InterWild-main/output/model/tiny_vit_5m_22kto1k_distill.pth' # 如果您没有预训练权重文件，请将此行设置为 None 或注释掉

# 确保配置中的输入尺寸与模型匹配
input_img_size = (224, 224) # 模型的输入图片高宽
cfg.input_img_shape = input_img_size
cfg.output_hm_shape = (input_img_size[0] // 32, input_img_size[1] // 32, input_img_size[1] // 32) # 根据您模型需要调整

print("正在加载模型...")
# 实例化模型，并设置为评估模式
model = get_tinyvit_model(mode='eval') # 使用您实际的模型加载函数
# 如果有预训练权重，加载权重
if cfg.pretrained_path and os.path.exists(cfg.pretrained_path):
     print(f"正在加载预训练权重: {cfg.pretrained_path}")
     # 根据您保存模型时使用的格式进行加载
     # 通常是 state_dict
     state_dict = torch.load(cfg.pretrained_path, map_location='cpu')
     # 如果 state_dict 中包含 model 键，说明保存的是整个模型字典
     if 'model' in state_dict:
          state_dict = state_dict['model']
     # 从并行模型中加载权重 (如果训练时使用了DataParallel或DistributedDataParallel)
     # 移除 'module.' 前缀
     state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
     model.load_state_dict(state_dict, strict=True)
     print("预训练权重加载成功。")
elif cfg.pretrained_path:
    print(f"警告: 未找到预训练权重文件: {cfg.pretrained_path}。将导出未训练的模型。")


model.eval() # 设置模型为评估模式 (禁用 dropout 等)
print("模型加载完成。")

# --- 创建一个 dummy 输入 tensor ---
# Core ML Conversion 需要一个示例输入
# 形状是 (batch_size, channels, height, width)
# 数据类型通常是 Float32
# 注意这里的 batch_size 必须是 1，因为 Core ML 默认不支持动态 batch size
dummy_input = torch.randn(1, 3, input_img_size[0], input_img_size[1]).float()

# --- 将 PyTorch 模型转换为 TorchScript ---
# coremltools 通常需要一个 TorchScript 模型作为输入
print("正在转换为 TorchScript...")
# 使用 torch.jit.trace 来跟踪模型的执行
# 我们需要传递 forward 方法期望的输入格式，即一个字典
traced_model = torch.jit.trace(model, {'img': dummy_input})
print("TorchScript 转换完成。")

# --- 使用 coremltools 转换为 Core ML ---
print("正在转换为 Core ML (.mlmodel)...")

# 定义模型的输入描述
# 'img' 是 PyTorch 模型 forward 方法中 inputs 字典的键
# input_img 是 Core ML 模型中这个输入的名称 (可以自定义)
# shape 必须与 dummy_input 的形状一致，并指定 dtype
input_name = 'input_image'
input_description = ct.TensorType(name=input_name, shape=dummy_input.shape, dtype=np.float32)


# 定义模型的输出描述 (可选，但推荐)
# 查看 main/model.py 中的 forward 方法在 mode != 'train' 时返回的 out 字典
# 找到您希望在 Core ML 模型中得到的输出的键，例如 'joint_proj'
# joint_proj 的形状是 (batch_size, num_joints, 2)，num_joints 根据 mano 可能为 42
# 您可能还需要其他输出，例如 'rjoint_img', 'ljoint_img', 'mano_pose', 'mano_shape' 等
# 请根据您的应用需求确定需要导出的输出
output_names = [
    'joint_proj', # 2D 投影关节点坐标 (batch_size, 42, 2)
    'mano_pose',  # MANO 姿态参数 (batch_size, 6+15*2)
    'mano_shape', # MANO 形状参数 (batch_size, 20)
    'joint_cam'   # 相机坐标系下的 3D 关节点坐标 (batch_size, 42, 3)
    # 添加您需要的其他输出名称
]

# 转换模型
mlmodel = ct.converters.mil.convert(
    traced_model,
    inputs=[input_description],
    outputs=[ct.TensorType(name=name) for name in output_names], # 为每个输出名称创建一个 TensorType 描述
    # source='pytorch', # coremltools 会自动检测源框架
    # convert_to="mlprogram", # 默认通常是 mlprogram，性能更好
    minimum_deployment_target=ct.target.iOS14 # 设置最低部署目标，根据您的需求调整 (例如 iOS13, iOS14, iOS15, iOS16)
)

# --- 保存 Core ML 模型 ---
output_mlmodel_path = 'HandPoseModel.mlmodel' # 您希望保存的 .mlmodel 文件名
mlmodel.save(output_mlmodel_path)

print(f"Core ML 模型已成功导出到: {output_mlmodel_path}")

# --- 可选：打印模型信息 ---
# print("\nCore ML Model Information:")
# print(mlmodel)
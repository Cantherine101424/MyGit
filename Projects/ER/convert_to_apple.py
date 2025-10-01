import torch
import coremltools as ct
import os
from main.config import cfg
from common.base import Tester

def convert_to_coreml(model, save_path, input_shape=(1, 3, 256, 256)):
    """
    将PyTorch模型转换为Core ML格式
    """
    model.eval()
    
    # 创建示例输入
    example_input = torch.randn(input_shape)
    
    # 定义输入类型
    input_shape = ct.Shape(shape=input_shape)
    input_tensor = ct.TensorType(name="input", shape=input_shape)
    
    # 转换为Core ML模型
    mlmodel = ct.convert(
        model,
        inputs=[input_tensor],
        minimum_deployment_target=ct.target.iOS16,  # 设置最低部署目标为iOS 16
        compute_units=ct.ComputeUnit.ALL,  # 使用所有可用的计算单元（CPU、GPU、Neural Engine）
        compute_precision=ct.precision.FLOAT16  # 使用FP16精度
    )
    
    # 添加元数据
    mlmodel.author = "Your Name"
    mlmodel.license = "Your License"
    mlmodel.short_description = "Hand Pose Estimation Model"
    mlmodel.version = "1.0"
    
    # 保存模型
    mlmodel.save(save_path)
    print(f"Core ML模型已保存到: {save_path}")

def main():
    # 加载训练好的模型
    tester = Tester(cfg.test_default_epoch)
    tester._make_model()
    model = tester.model
    
    # 创建输出目录
    os.makedirs("apple_models", exist_ok=True)
    
    # 转换为Core ML
    coreml_path = "apple_models/model.mlpackage"
    convert_to_coreml(model, coreml_path)

if __name__ == "__main__":
    main() 
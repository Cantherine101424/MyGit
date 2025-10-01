import torch
import onnx
import tensorflow as tf
import os
from main.config import cfg
from common.base import Tester

def convert_to_onnx(model, save_path, input_shape=(1, 3, 256, 256)):
    """
    将PyTorch模型转换为ONNX格式
    """
    model.eval()
    dummy_input = torch.randn(input_shape)
    
    # 导出ONNX模型
    torch.onnx.export(model,
                     dummy_input,
                     save_path,
                     export_params=True,
                     opset_version=11,
                     do_constant_folding=True,
                     input_names=['input'],
                     output_names=['output'],
                     dynamic_axes={'input': {0: 'batch_size'},
                                 'output': {0: 'batch_size'}})
    
    # 验证ONNX模型
    onnx_model = onnx.load(save_path)
    onnx.checker.check_model(onnx_model)
    print(f"ONNX模型已保存到: {save_path}")

def convert_to_tflite(onnx_path, tflite_path):
    """
    将ONNX模型转换为TFLite格式
    """
    # 使用tf-onnx转换器
    import tf2onnx
    import onnx2tf
    
    # 首先将ONNX转换为TF SavedModel
    onnx2tf.convert(
        input_onnx_file_path=onnx_path,
        output_folder_path="tf_model",
        output_format="saved_model"
    )
    
    # 然后转换为TFLite
    converter = tf.lite.TFLiteConverter.from_saved_model("tf_model")
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    tflite_model = converter.convert()
    
    # 保存TFLite模型
    with open(tflite_path, 'wb') as f:
        f.write(tflite_model)
    print(f"TFLite模型已保存到: {tflite_path}")

def main():
    # 加载训练好的模型
    tester = Tester(cfg.test_default_epoch)
    tester._make_model()
    model = tester.model
    
    # 创建输出目录
    os.makedirs("android_models", exist_ok=True)
    
    # 转换为ONNX
    onnx_path = "android_models/model.onnx"
    convert_to_onnx(model, onnx_path)
    
    # 转换为TFLite
    tflite_path = "android_models/model.tflite"
    convert_to_tflite(onnx_path, tflite_path)

if __name__ == "__main__":
    main() 
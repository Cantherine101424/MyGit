import torch
import argparse
from tqdm import tqdm
import numpy as np
import torch.backends.cudnn as cudnn
from main.config import cfg
from common.base import Tester
from common.utils.preprocessing import load_img, process_bbox, augmentation


def calc_pck_3d(pred_joints, gt_joints, valid_mask, threshold_mm):
    """
    计算3D PCK指标（绝对毫米阈值）

    Args:
        pred_joints: [N, K, 3] 预测关节点坐标
        gt_joints:   [N, K, 3] 真实关节点坐标
        valid_mask:  [N, K]    有效掩码（1有效，0无效）
        threshold_mm: 阈值（毫米）

    Returns:
        pck: 所有有效关节点的PCK值
    """
    # 确保输入为numpy数组
    pred_joints = np.asarray(pred_joints)
    gt_joints = np.asarray(gt_joints)
    valid_mask = np.asarray(valid_mask).astype(bool)

    # 计算欧氏距离（毫米单位）
    diff = pred_joints - gt_joints  # [N, K, 3]
    distances = np.linalg.norm(diff, axis=-1)  # [N, K]

    # 应用有效掩码，过滤无效关节点
    valid_distances = distances[valid_mask]  # [M]

    # 打印距离统计信息
    if len(valid_distances) > 0:
        print(f'[DEBUG] 有效关节点距离统计 || 最小值: {np.min(valid_distances):.2f}mm | 最大值: {np.max(valid_distances):.2f}mm')
    else:
        print('[WARNING] 没有有效关节点用于计算PCK')

    # 计算PCK：距离<=阈值的比例
    correct = (valid_distances <= threshold_mm).astype(float)
    pck = np.mean(correct) if len(valid_distances) > 0 else 0.0
    return pck


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=str, dest='gpu_ids',default='2')
    args = parser.parse_args()

    if not args.gpu_ids:
        assert 0, "Please set propoer gpu ids"

    if '-' in args.gpu_ids:
        gpus = args.gpu_ids.split('-')
        gpus[0] = int(gpus[0])
        gpus[1] = int(gpus[1]) + 1
        args.gpu_ids = ','.join(map(lambda x: str(x), list(range(*gpus))))

    return args

def test(test_epoch):
    args = parse_args()
    cfg.set_args(args.gpu_ids)
    cudnn.benchmark = True
    tester = Tester(test_epoch)
    tester._make_batch_generator()
    tester._make_model()

    # 初始化存储容器
    pred_joints_list = []
    gt_joints_list = []
    valid_mask_list = []

    eval_result = {}
    pck_results = {}
    # 计算不同阈值下的PCK
    thresholds = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50]  # 单位：毫米
    cur_sample_idx = 0
    for itr, (inputs, targets, meta_info) in enumerate(tqdm(tester.batch_generator)):
        # forward
        with torch.no_grad():
            out = tester.model(inputs, targets, meta_info, 'test')

            # # 合并左右手关键点 [B, 42, 3]
            # pred_ljoint = out['lmano_joint_cam'].cpu().numpy() * 1000 # [B, 21, 3] m -> mm
            # pred_rjoint = out['rmano_joint_cam'].cpu().numpy() * 1000 # [B, 21, 3] m -> mm
            # pred_joints = np.concatenate([pred_rjoint, pred_ljoint], axis=1)
            #
            # # 获取真实值
            # gt_joints = targets['joint_cam'].cpu().numpy() * 1000 # [B, 42, 3] m -> mm
            #
            # # 获取原始数据
            # joint_valid_np = meta_info['joint_valid'].cpu().numpy()  # [B, 42, 1]
            # mano_valid_np = meta_info['mano_joint_valid'].cpu().numpy()  # [B, 42, 3]
            #
            # # 处理有效性掩码
            # joint_valid = joint_valid_np.squeeze(axis=-1)  # [B, 42]
            # mano_valid = np.all(mano_valid_np, axis=2)  # [B, 42]
            # valid_mask = joint_valid.astype(bool) & mano_valid.astype(bool)  # [B, 42]
            #
            # # 保存结果
            # pred_joints_list.append(pred_joints)
            # gt_joints_list.append(gt_joints)
            # valid_mask_list.append(valid_mask)

        # save output
        out = {k: v.cpu().numpy() for k, v in out.items()}
        for k, v in out.items(): batch_size = out[k].shape[0]
        out = [{k: v[bid] for k, v in out.items()} for bid in range(batch_size)]

        # evaluate
        cur_eval_result = tester._evaluate(out, cur_sample_idx)
        for k, v in cur_eval_result.items():
            if k in eval_result:
                eval_result[k] += v
            else:
                eval_result[k] = v
        cur_sample_idx += len(out)

    # # 合并所有batch数据
    # pred_joints_all = np.concatenate(pred_joints_list, axis=0)  # [N, 42, 3]
    # gt_joints_all = np.concatenate(gt_joints_list, axis=0)  # [N, 42, 3]
    # valid_mask_all = np.concatenate(valid_mask_list, axis=0)  # [N, 42]
    # # 计算PCK
    # for thresh in thresholds:
    #     pck = calc_pck_3d(pred_joints_all, gt_joints_all, valid_mask_all, thresh)
    #     pck_results[f'PCK@{thresh}mm'] = pck * 100
    #     print(f'PCK@{thresh}mm: {pck * 100:.2f}%')

    out_eval_result=tester._print_eval_result(eval_result)

    return out_eval_result

def main():
    eval_result=test(48)
if __name__ == "__main__":
    main()

# if __name__ == "__main__":
#     import matplotlib.pyplot as plt
#     import torchvision.transforms as transforms
#     import torch, os, cv2
#     import numpy as np
#     transform = transforms.ToTensor()
#     img = load_img('../render/068.png')
#     height, width = img.shape[:2]
#     bbox = [0, 0, width, height]
#     bbox = process_bbox(bbox, width, height)
#     img_cropped, img2bb_trans, bb2img_trans, rot, do_flip = augmentation(img, bbox, 'test')
#     img = transform(img_cropped.astype(np.float32)) / 255.
#     img = img.cuda()[None, :, :, :]
#     # 保存最终处理后的张量图像
#
#     # 构造测试所需的输入数据
#     batch_size = 1
#     inputs = {
#         'img': img
#     }
#     targets = {}
#     meta_info = {}
#
#     tester = Tester('Full_29')
#     tester._make_model()
#
#     # 获取基础模型（不是DataParallel包装的模型）
#     model = tester.model
#     if isinstance(model, torch.nn.DataParallel):
#         model = model.module
#
#     # 修改钩子函数以处理元组输出
#     activations = {}
#
#     def get_activation(name):
#         def hook(model, input, output):
#             if isinstance(output, tuple):
#                 activations[name + '_left'] = output[0].detach()
#                 activations[name + '_right'] = output[1].detach()
#             else:
#                 activations[name] = output.detach()
#         return hook
#     # 注册钩子到基础模型
#     model.prior_feat.register_forward_hook(get_activation("prior_feat"))
#
#     # 前向传播
#     with torch.no_grad():
#         try:
#             # 确保所有输入都在正确的设备上
#             inputs = {k: v.cuda() for k, v in inputs.items()}
#             output = model(inputs, targets, meta_info, mode='test')
#         except Exception as e:
#             print(f"前向传播出错: {e}")
#             exit(1)
#
#     # 分别可视化左右手的特征图
#     for side in ['left', 'right']:
#         feat_name = f"prior_feat_{side}"
#         if feat_name in activations:
#             feat = activations[feat_name]
#
#             # 生成热力图（取通道均值）
#             heatmap = feat[0].mean(dim=0).cpu().numpy()
#
#             # 可视化
#             plt.figure(figsize=(8, 6))  # 设置图片大小
#
#             # 绘制热力图
#             im = plt.imshow(heatmap, cmap="viridis")
#
#             # 添加颜色条
#             colorbar = plt.colorbar(im)
#             colorbar.set_label('Feature Activation', fontsize=12)  # 设置颜色条标签
#
#             # 设置标题
#             plt.title(f'{side.capitalize()} Hand Feature Map', fontsize=14, pad=10)
#
#             # 调整布局，确保颜色条不会被裁剪
#             plt.tight_layout()
#
#             # 保存图片，设置更高的DPI以获得更好的质量
#             plt.savefig(f"{feat_name}_heatmap.png",
#                         dpi=300,
#                         bbox_inches='tight',
#                         pad_inches=0.1)
#
#             plt.close()
#         else:
#             print(f"未能获取{side}手的特征图")
    # main()

# if __name__ == "__main__":
#     import matplotlib.pyplot as plt
#     import torchvision.transforms as transforms
#     import torch, os, cv2
#     import numpy as np
#
#     # 图像加载与预处理（保持不变）
#     transform = transforms.ToTensor()
#     img = load_img('../render/068.png')
#     height, width = img.shape[:2]
#     bbox = [0, 0, width, height]
#     bbox = process_bbox(bbox, width, height)
#     img_cropped, img2bb_trans, bb2img_trans, rot, do_flip = augmentation(img, bbox, 'test')
#     img = transform(img_cropped.astype(np.float32)) / 255.
#     img = img.cuda()[None, :, :, :]
#
#     # 构造测试输入
#     inputs = {'img': img}
#     targets = {}
#     meta_info = {}
#
#     tester = Tester('Full_29')
#     tester._make_model()
#
#     # 获取基础模型（非DataParallel）
#     model = tester.model
#     if isinstance(model, torch.nn.DataParallel):
#         model = model.module
#
#     # 定义存储注意力权重的字典
#     attention_weights = {}
#
#     # 钩子函数：捕获注意力权重
#     def get_attention(name):
#         def hook(module, input, output):
#             # 假设注意力权重保存在模块的 `attn_weights` 属性中
#             if hasattr(module, 'attn_weights'):
#                 attention_weights[name] = module.attn_weights.detach()
#             # 或从输出元组中提取（根据实际模型结构）
#             # 例如：output = (feature, attn_weights)
#             elif isinstance(output, tuple) and len(output) >= 2:
#                 attention_weights[name] = output[1].detach()
#         return hook
#
#     # 注册钩子到注意力层（假设注意力层在 model.extract_module.deocc 中）
#     target_layer = model.prior_feat  # 根据实际模型结构调整路径
#     target_layer.register_forward_hook(get_attention("deocc_attention"))
#
#     # 前向传播
#     with torch.no_grad():
#         try:
#             inputs = {k: v.cuda() for k, v in inputs.items()}
#             output = model(inputs, targets, meta_info, mode='test')
#         except Exception as e:
#             print(f"前向传播出错: {e}")
#             exit(1)
#
#     # 可视化注意力权重
#     if 'deocc_attention' in attention_weights:
#         attn = attention_weights['deocc_attention']
#         # 处理注意力权重（示例：取批次首样本、平均多头）
#         attn = attn[0].mean(dim=0).cpu().numpy()  # [Heads, SeqLen, SeqLen] → [SeqLen, SeqLen]
#
#         # 上采样注意力权重到原图分辨率（可选）
#         attn_upsampled = cv2.resize(attn, (img.shape[3], img.shape[2]), interpolation=cv2.INTER_LINEAR)
#
#         # 可视化
#         plt.figure(figsize=(10, 8))
#         plt.imshow(attn_upsampled, cmap="viridis", alpha=0.8)
#         plt.colorbar(label='Attention Weight')
#         plt.title("DeOcc Module Attention Weights (Averaged over Heads)", fontsize=14)
#         plt.savefig("deocc_attention_heatmap.png", dpi=300, bbox_inches='tight')
#         plt.close()
#     else:
#         print("未捕获到注意力权重")
# if __name__ == "__main__":
#     import matplotlib.pyplot as plt
#     import torchvision.transforms as transforms
#     import torch, os, cv2
#     import numpy as np
#     from sklearn.manifold import TSNE  # 新增：导入TSNE库
#
#     # 图像加载与预处理（保持不变）
#     transform = transforms.ToTensor()
#     img = load_img('../render/068.png')
#     height, width = img.shape[:2]
#     bbox = [0, 0, width, height]
#     bbox = process_bbox(bbox, width, height)
#     img_cropped, img2bb_trans, bb2img_trans, rot, do_flip = augmentation(img, bbox, 'test')
#     img = transform(img_cropped.astype(np.float32)) / 255.
#     img = img.cuda()[None, :, :, :]
#
#     # 构造测试输入
#     inputs = {'img': img}
#     targets = {}
#     meta_info = {}
#
#     tester = Tester('Full_29')
#     tester._make_model()
#
#     # 获取基础模型（非DataParallel）
#     model = tester.model
#     if isinstance(model, torch.nn.DataParallel):
#         model = model.module
#
#     # 修改钩子函数以处理元组输出
#     activations = {}
#
#
#     def get_activation(name):
#         def hook(model, input, output):
#             if isinstance(output, tuple):
#                 activations[name + '_left'] = output[0].detach()
#                 activations[name + '_right'] = output[1].detach()
#             else:
#                 activations[name] = output.detach()
#
#         return hook
#
#     # 注册钩子到 prior_feat 层
#     model.prior_feat.register_forward_hook(get_activation("prior_feat"))
#
#     # 前向传播
#     with torch.no_grad():
#         try:
#             inputs = {k: v.cuda() for k, v in inputs.items()}
#             output = model(inputs, targets, meta_info, mode='test')
#         except Exception as e:
#             print(f"前向传播出错: {e}")
#             exit(1)
#
#     # 提取左右手特征并准备t-SNE输入
#     features = []
#     labels = []
#     for side in ['left', 'right']:
#         feat_name = f"prior_feat_{side}"
#         if feat_name in activations:
#             feat = activations[feat_name]
#
#             # 特征形状处理: [B, C, H, W] → [B*H*W, C]
#             feat = feat.permute(0, 2, 3, 1).reshape(-1, feat.shape[1]).cpu().numpy()
#             features.append(feat)
#
#             # 生成标签（0:左手, 1:右手）
#             labels.extend([side] * feat.shape[0])
#         else:
#             print(f"未能获取{side}手的特征图")
#             exit(1)
#
#     # 合并特征和标签
#     features = np.concatenate(features, axis=0)
#     labels = np.array(labels)
#
#     # 随机采样部分点（避免计算量过大）
#     num_samples = 1000  # 控制采样数量
#     indices = np.random.choice(features.shape[0], num_samples, replace=True)
#     features_sampled = features[indices]
#     labels_sampled = labels[indices]
#
#     # 执行t-SNE降维
#     tsne = TSNE(n_components=2, perplexity=30, random_state=42)
#     projected = tsne.fit_transform(features_sampled)
#
#     # 可视化
#     plt.figure(figsize=(10, 8))
#     colors = {'left': 'blue', 'right': 'red'}
#     for label in np.unique(labels_sampled):
#         idx = labels_sampled == label
#         plt.scatter(projected[idx, 0], projected[idx, 1],
#                     c=colors[label], label=label.capitalize(), alpha=0.6)
#
#     plt.title("t-SNE Projection of Left/Right Hand Features", fontsize=14)
#     plt.xlabel("t-SNE Dimension 1", fontsize=12)
#     plt.ylabel("t-SNE Dimension 2", fontsize=12)
#     plt.legend()
#     plt.grid(True, alpha=0.3)
#     plt.savefig("tsne_prior_feat.png", dpi=300, bbox_inches='tight')
#     plt.close()
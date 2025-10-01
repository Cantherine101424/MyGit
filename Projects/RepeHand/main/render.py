# # Copyright (c) Facebook, Inc. and its affiliates.
# import open3d as o3d
# import os
# import numpy as np
# import cv2
# import json
# from glob import glob
# import os.path as osp
#
# os.environ["PYOPENGL_PLATFORM"] = "egl"
# from common.utils.smplx import smplx
# from main.config import cfg
# import torch
# from pytorch3d.structures import Meshes
# from pytorch3d.renderer import (
#     PointLights,
#     DirectionalLights,
#     PerspectiveCameras,
#     Materials,
#     SoftPhongShader,
#     RasterizationSettings,
#     MeshRenderer,
#     MeshRendererWithFragments,
#     MeshRasterizer,
#     TexturesVertex)
#
#
# def save_obj(v, f, file_name='output.obj'):
#     obj_file = open(file_name, 'w')
#     for i in range(len(v)):
#         obj_file.write('v ' + str(v[i][0]) + ' ' + str(v[i][1]) + ' ' + str(v[i][2]) + '\n')
#     for i in range(len(f)):
#         obj_file.write('f ' + str(f[i][0] + 1) + '/' + str(f[i][0] + 1) + ' ' + str(f[i][1] + 1) + '/' + str(
#             f[i][1] + 1) + ' ' + str(f[i][2] + 1) + '/' + str(f[i][2] + 1) + '\n')
#     obj_file.close()
#
#
# def render_mesh(mesh, face, cam_param, render_shape, hand_type):
#     batch_size, vertex_num = mesh.shape[:2]
#     mesh = mesh / 1000  # milimeter to meter
#
#     textures = TexturesVertex(verts_features=torch.ones((batch_size, vertex_num, 3)).float().cuda())
#     mesh = torch.stack((-mesh[:, :, 0], -mesh[:, :, 1], mesh[:, :, 2]),
#                        2)  # reverse x- and y-axis following PyTorch3D axis direction
#     mesh = Meshes(mesh, face, textures)
#
#     cameras = PerspectiveCameras(focal_length=cam_param['focal'],
#                                  principal_point=cam_param['princpt'],
#                                  device='cuda',
#                                  in_ndc=False,
#                                  image_size=torch.LongTensor(render_shape).cuda().view(1, 2))
#     raster_settings = RasterizationSettings(image_size=render_shape, blur_radius=0.0, faces_per_pixel=1,
#                                             perspective_correct=True)
#     rasterizer = MeshRasterizer(cameras=cameras, raster_settings=raster_settings).cuda()
#     lights = PointLights(device='cuda')
#     shader = SoftPhongShader(device='cuda', cameras=cameras, lights=lights)
#     if hand_type == 'right':
#         color = ((1.0, 0.0, 0.0),)
#     else:
#         color = ((0.0, 1.0, 0.0),)
#     materials = Materials(
#         device='cuda',
#         specular_color=color,
#         shininess=0
#     )
#
#     # render
#     with torch.no_grad():
#         renderer = MeshRendererWithFragments(rasterizer=rasterizer, shader=shader)
#         images, fragments = renderer(mesh, materials=materials)
#         images = images[:, :, :, :3] * 255
#         depthmaps = fragments.zbuf
#
#     return images, depthmaps
#
#
# # mano layer
# smplx_path = 'SMPLX_PATH'
# mano_layer = {'right': smplx.create(cfg.human_model_path, 'mano', is_rhand=True, use_pca=False),
#               'left': smplx.create(cfg.human_model_path, 'mano', is_rhand=False, use_pca=False)}
#
# # fix MANO shapedirs of the left hand bug (https://github.com/vchoutas/smplx/issues/48)
# if torch.sum(torch.abs(mano_layer['left'].shapedirs[:, 0, :] - mano_layer['right'].shapedirs[:, 0, :])) < 1:
#     print('Fix shapedirs bug of MANO')
#     mano_layer['left'].shapedirs[:, 0, :] *= -1
#
# # 设置HIC数据集路径
# data_path = osp.join('/data/users/fr/datasets/', 'HIC', 'data')
# save_path = osp.join('../output/vis/')
#
# # 加载HIC数据集标注
# with open(osp.join(data_path, 'HIC.json')) as f:
#     hic_anns = json.load(f)
#
# # 选择要处理的图像ID（这里选择第一张图像作为示例）
# img_id = hic_anns['images'][0]['id']
# img_info = hic_anns['images'][0]
# img_path = osp.join(data_path, img_info['file_name'])
#
# # 获取该图像对应的标注
# anns = [ann for ann in hic_anns['annotations'] if ann['image_id'] == img_id]
#
# def load_ply(file_path):
#     """加载ply文件"""
#     mesh = o3d.io.read_triangle_mesh(file_path)
#     vertices = np.asarray(mesh.vertices)
#     faces = np.asarray(mesh.triangles)
#     return vertices, faces
#
# # 处理每只手
# for ann in anns:
#     hand_type = ann['hand_type']
#
#     # 处理interacting类型
#     if hand_type == 'interacting':
#         # 处理右手
#         if ann['right_mano_path'] is not None:
#             mano_path = osp.join(data_path, ann['right_mano_path'])
#             mano_mesh = load_ply(mano_path)
#             mesh = mano_mesh
#             face = mano_layer['right'].faces
#             # 保存右手mesh到obj文件
#             save_obj(mesh, face, osp.join(save_path, osp.basename(img_path)[:-4] + '_right.obj'))
#             print(f'Saved right hand mesh to:', osp.join(save_path, osp.basename(img_path)[:-4] + '_right.obj'))
#
#         # 处理左手
#         if ann['left_mano_path'] is not None:
#             mano_path = osp.join(data_path, ann['left_mano_path'])
#             mano_mesh = load_ply(mano_path)
#             mesh = mano_mesh
#             face = mano_layer['left'].faces
#             # 保存左手mesh到obj文件
#             save_obj(mesh, face, osp.join(save_path, osp.basename(img_path)[:-4] + '_left.obj'))
#             print(f'Saved left hand mesh to:', osp.join(save_path, osp.basename(img_path)[:-4] + '_left.obj'))
#
#     # 处理单只手的情况
#     else:
#         if hand_type == 'right' and ann['right_mano_path'] is not None:
#             mano_path = osp.join(data_path, ann['right_mano_path'])
#             mano_mesh = load_ply(mano_path)
#             mesh = mano_mesh
#             face = mano_layer['right'].faces
#         elif hand_type == 'left' and ann['left_mano_path'] is not None:
#             mano_path = osp.join(data_path, ann['left_mano_path'])
#             mano_mesh = load_ply(mano_path)
#             mesh = mano_mesh
#             face = mano_layer['left'].faces
#         else:
#             continue
#
#         # 保存mesh到obj文件
#         save_obj(mesh, face, osp.join(save_path, osp.basename(img_path)[:-4] + '_' + hand_type + '.obj'))
#         print(f'Saved {hand_type} hand mesh to:',
#               osp.join(save_path, osp.basename(img_path)[:-4] + '_' + hand_type + '.obj'))
#
# print('Done!')


#
# import os
# import torch
# from data.HIC.HIC import HIC
# from data.InterHand26M import InterHand26M
# from common.utils.vis import save_obj
# from common.utils.human_models import mano
# import numpy as np
# import torchvision.transforms as transforms
# import json
#
# # 1. 创建数据集实例
# transform = transforms.ToTensor()
# dataset = HIC(transform=transform, data_split='test')
#
# # 2. 加载标注文件
# anno_path = os.path.join(dataset.data_path, 'HIC.json')
# with open(anno_path, 'r') as f:
#     anno = json.load(f)
#
# # 3. 通过图片路径查找对应的图片ID
# datapath = '16/1/rgb/185.png'  # 目标图片路径
# target_img_id = None
# for img_info in anno['images']:
#     if img_info['file_name'] == datapath:
#         target_img_id = img_info['id']
#         break
#
# if target_img_id is None:
#     raise ValueError(f"找不到路径为 {datapath} 的图片")
#
# # 4. 查找对应的标注ID
# target_ann_id = None
# for ann in anno['annotations']:
#     if ann['image_id'] == target_img_id:
#         target_ann_id = ann['id']
#         break
#
# if target_ann_id is None:
#     raise ValueError(f"找不到图片ID {target_img_id} 对应的标注")
#
# # 5. 在数据集中查找对应的索引
# target_idx = None
# for idx, data in enumerate(dataset.datalist):
#     if data['aid'] == target_ann_id:
#         target_idx = idx
#         break
#
# if target_idx is None:
#     raise ValueError(f"找不到标注ID {target_ann_id} 对应的数据索引")
#
# # 6. 获取数据
# inputs, targets, meta_info = dataset[target_idx]
#
# # 7. 获取mesh数据
# mano_mesh_cam = targets['mano_mesh_cam']  # 获取相机坐标系下的mesh数据
#
# # 8. 分离左右手的mesh数据
# rhand_mesh = mano_mesh_cam[:mano.vertex_num]  # 右手mesh
# lhand_mesh = mano_mesh_cam[mano.vertex_num:]  # 左手mesh
#
# # 9. 保存为obj文件
# save_obj(rhand_mesh, mano.face['right'], 'right_hand.obj')  # 保存右手mesh
# save_obj(lhand_mesh, mano.face['left'], 'left_hand.obj')    # 保存左手mesh
#
# print(f"已保存右手mesh到 right_hand.obj")
# print(f"已保存左手mesh到 left_hand.obj")

import os
import torch
from data.InterHand26M.InterHand26M import InterHand26M
from common.utils.vis import save_obj
from common.utils.human_models import mano
import torchvision.transforms as transforms


def find_sample_by_path(datalist, target_path):
    """优化的路径查找函数"""
    target_basename = os.path.basename(target_path)
    for idx, data in enumerate(datalist):
        # 使用basename比较提高匹配效率
        if os.path.basename(data['img_path']) == target_basename:
            return idx
    return None


def main():
    # 1. 创建数据集实例（只需一次）
    transform = transforms.ToTensor()
    dataset = InterHand26M(transform=transform, data_split='test')

    # 2. 设置目标路径（示例）
    target_path = 'image22259.jpg'  # 只需要文件名即可，无需完整路径

    # 3. 查找样本索引（优化后的查找方式）
    target_idx = find_sample_by_path(dataset.datalist, target_path)
    if target_idx is None:
        raise ValueError(f"找不到包含 {target_path} 的样本")

    # 4. 获取数据
    _, targets, _ = dataset[target_idx]

    # 5. 提取并保存mesh数据
    mano_mesh_cam = targets['mano_mesh_cam']
    save_obj(mano_mesh_cam[:mano.vertex_num], mano.face['right'], 'right_hand.obj')
    save_obj(mano_mesh_cam[mano.vertex_num:], mano.face['left'], 'left_hand.obj')

    print("Mesh保存完成:")
    print(f"- 右手: right_hand.obj")
    print(f"- 左手: left_hand.obj")


if __name__ == '__main__':
    main()
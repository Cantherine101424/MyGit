# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# 
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# 

import torch
import torch.nn as nn
import torch
from pytorch3d.transforms import rotation_6d_to_matrix


# 替换原来的 matrix_to_axis_angle 导入
def matrix_to_axis_angle(rotation_matrix):
    """
    将旋转矩阵转换为轴角表示
    """
    # 使用PyTorch内置函数
    if rotation_matrix.shape[-2:] == (3, 3):
        # 使用 Rodrigues 公式
        trace = torch.diagonal(rotation_matrix, dim1=-2, dim2=-1).sum(-1)
        angle = torch.acos(torch.clamp((trace - 1) / 2, -1, 1))

        # 计算旋转轴
        axis = torch.stack([
            rotation_matrix[..., 2, 1] - rotation_matrix[..., 1, 2],
            rotation_matrix[..., 0, 2] - rotation_matrix[..., 2, 0],
            rotation_matrix[..., 1, 0] - rotation_matrix[..., 0, 1]
        ], dim=-1)

        axis_norm = torch.norm(axis, dim=-1, keepdim=True)
        axis = axis / (axis_norm + 1e-8)

        axis_angle = axis * angle.unsqueeze(-1)
        return axis_angle
    else:
        raise ValueError("Rotation matrix must have shape (..., 3, 3)")

class CoordLoss(nn.Module):
    def __init__(self):
        super(CoordLoss, self).__init__()

    def forward(self, coord_out, coord_gt, valid, is_3D):
        loss = torch.abs(coord_out - coord_gt) * valid
        loss_z = loss[:,:,2:] * is_3D[:,None,None].float()
        loss = torch.cat((loss[:,:,:2], loss_z),2)
        return loss

class PoseLoss(nn.Module):
    def __init__(self):
        super(PoseLoss, self).__init__()

    def forward(self, pose_out, pose_gt, pose_valid):
        batch_size = pose_out.shape[0]

        pose_out = pose_out.view(batch_size,-1,3)
        pose_gt = pose_gt.view(batch_size,-1,3)

        #pose_out = matrix_to_axis_angle(axis_angle_to_matrix(pose_out))
        #pose_gt = matrix_to_axis_angle(axis_angle_to_matrix(pose_gt))

        #loss = torch.abs(pose_out - pose_gt) * pose_valid[:,:,None]

        pose_out = axis_angle_to_matrix(pose_out)
        pose_gt = axis_angle_to_matrix(pose_gt)

        loss = torch.abs(pose_out - pose_gt) * pose_valid[:,:,None,None]
        return loss


       

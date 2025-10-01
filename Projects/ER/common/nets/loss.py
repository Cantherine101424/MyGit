# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import torch
import torch.nn as nn
from torch.nn import functional as F

class ParamBCELoss(nn.Module):
    def __init__(self):
        super(ParamBCELoss, self).__init__()
        self.loss = nn.BCELoss(reduction='none')

    def forward(self, param_out, param_gt, valid):
        loss = self.loss(param_out, param_gt) * valid
        # prevent NaN loss
        loss[torch.isnan(loss)] = 0
        return loss

class CoordBCELoss(nn.Module):
    def __init__(self):
        super(CoordBCELoss, self).__init__()
        self.loss = nn.BCELoss(reduction='none')

    def forward(self, coord_out, coord_gt, valid, is_3D=None):
        loss = self.loss(coord_out, coord_gt) * valid
        if is_3D is not None:
            loss_z = loss[:,:,2:] * is_3D[:,None,None].float()
            loss = torch.cat((loss[:,:,:2], loss_z),2)
        # prevent NaN loss
        loss[torch.isnan(loss)] = 0
        return loss

class CoordLossL1(nn.Module):
    def __init__(self):
        super(CoordLossL1, self).__init__()

    def forward(self, coord_out, coord_gt, valid, is_3D=None):
        loss = torch.abs(coord_out - coord_gt) * valid
        if is_3D is not None:
            loss_z = loss[:,:,2:] * is_3D[:,None,None].float()
            loss = torch.cat((loss[:,:,:2], loss_z),2)
        # prevent NaN loss
        loss[torch.isnan(loss)] = 0
        return loss

class ParamLossL1(nn.Module):
    def __init__(self):
        super(ParamLossL1, self).__init__()

    def forward(self, param_out, param_gt, valid):
        loss = torch.abs(param_out - param_gt) * valid
        # prevent NaN loss
        loss[torch.isnan(loss)] = 0
        return loss

class CoordLossL2(nn.Module):
    def __init__(self):
        super(CoordLossL2, self).__init__()

    def forward(self, coord_out, coord_gt, valid, is_3D=None):
        loss = ((coord_out - coord_gt) ** 2) * valid
        if is_3D is not None:
            loss_z = loss[:,:,2:] * is_3D[:,None,None].float()
            loss = torch.cat((loss[:,:,:2], loss_z),2)
        # prevent NaN loss
        loss[torch.isnan(loss)] = 0
        return loss

class ParamLossL2(nn.Module):
    def __init__(self):
        super(ParamLossL2, self).__init__()

    def forward(self, param_out, param_gt, valid):
        loss = ((param_out - param_gt) ** 2) * valid
        # prevent NaN loss
        loss[torch.isnan(loss)] = 0
        return loss

class JointHeatmapLoss(nn.Module):
    def __ini__(self):
        super(JointHeatmapLoss, self).__init__()

    def forward(self, joint_out, joint_gt, joint_valid):
        loss = (joint_out - joint_gt)**2 * joint_valid[:,:,None,None,None]
        return loss

class HandTypeLoss(nn.Module):
    def __init__(self):
        super(HandTypeLoss, self).__init__()

    def forward(self, hand_type_out, hand_type_gt, hand_type_valid):
        loss = F.binary_cross_entropy(hand_type_out, hand_type_gt, reduction='none')
        loss = loss.mean(1)
        loss = loss * hand_type_valid

        return loss

class RelRootDepthLoss(nn.Module):
    def __init__(self):
        super(RelRootDepthLoss, self).__init__()

    def forward(self, root_depth_out, root_depth_gt, root_valid):
        print('RelRootDepthLoss_root_valid::::',root_valid)
        loss = torch.abs(root_depth_out - root_depth_gt) * root_valid
        return loss





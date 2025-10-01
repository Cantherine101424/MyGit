# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import os
import os.path as osp
import numpy as np
from main.config import cfg
import copy
import json
import cv2
import torch
from pycocotools.coco import COCO
from common.utils.human_models import mano
from common.utils.preprocessing import load_img, sanitize_bbox, process_bbox, augmentation, transform_db_data, \
    transform_mano_data, get_mano_data, get_iou
from common.utils.transforms import transform_joint_to_other_db
from common.utils.vis import vis_keypoints, save_obj

class Jr():
    def __init__(self, J_regressor,
                 device='cuda'):
        self.device = device
        self.process_J_regressor(J_regressor)

    def process_J_regressor(self, J_regressor):
        J_regressor = J_regressor.clone().detach()
        tip_regressor = torch.zeros_like(J_regressor[:5])
        tip_regressor[0, 745] = 1.0
        tip_regressor[1, 317] = 1.0
        tip_regressor[2, 444] = 1.0
        tip_regressor[3, 556] = 1.0
        tip_regressor[4, 673] = 1.0
        J_regressor = torch.cat([J_regressor, tip_regressor], dim=0)
        new_order = [0, 13, 14, 15, 16,
                     1, 2, 3, 17,
                     4, 5, 6, 18,
                     10, 11, 12, 19,
                     7, 8, 9, 20]
        self.J_regressor = J_regressor[new_order].contiguous().to(self.device)

    def __call__(self, v):
        return torch.matmul(self.J_regressor, v)


class MSCOCO(torch.utils.data.Dataset):
    def __init__(self, transform, data_split):
        self.transform = transform
        self.data_split = 'train'
        self.img_path = osp.join('/data/users/fr/datasets/MSCOCO/', 'images')
        self.annot_path = osp.join('/data/users/fr/datasets/MSCOCO/', 'annotations')

        self.regressorR = Jr(copy.deepcopy(mano.layer['right'].J_regressor))
        self.regressorL = Jr(copy.deepcopy(mano.layer['left'].J_regressor))

        # mscoco joint set
        self.joint_set = {
                        'joint_num': 42,
                        'joints_name': ('L_Wrist', 'L_Thumb_1', 'L_Thumb_2', 'L_Thumb_3', 'L_Thumb_4', 'L_Index_1', 'L_Index_2', 'L_Index_3', 'L_Index_4', 'L_Middle_1', 'L_Middle_2', 'L_Middle_3', 'L_Middle_4', 'L_Ring_1', 'L_Ring_2', 'L_Ring_3', 'L_Ring_4', 'L_Pinky_1', 'L_Pinky_2', 'L_Pinky_3', 'L_Pinky_4', 'R_Wrist', 'R_Thumb_1', 'R_Thumb_2', 'R_Thumb_3', 'R_Thumb_4', 'R_Index_1', 'R_Index_2', 'R_Index_3', 'R_Index_4', 'R_Middle_1', 'R_Middle_2', 'R_Middle_3', 'R_Middle_4', 'R_Ring_1', 'R_Ring_2', 'R_Ring_3', 'R_Ring_4', 'R_Pinky_1', 'R_Pinky_2', 'R_Pinky_3', 'R_Pinky_4'),
                        'flip_pairs': [ (i,i+21) for i in range(21)],
                        }
        self.joint_set['joint_type'] = {'left': np.arange(0,self.joint_set['joint_num']//2), 'right': np.arange(self.joint_set['joint_num']//2,self.joint_set['joint_num'])}
        self.joint_set['root_joint_idx'] = {'left': self.joint_set['joints_name'].index('L_Wrist'), 'right': self.joint_set['joints_name'].index('R_Wrist')}
        self.datalist = self.load_data()

    def load_data(self):
        # if self.data_split == 'train':
        # db = COCO(osp.join(self.annot_path, 'coco_wholebody_train_v1.0.json'))
        # with open(osp.join(self.annot_path, 'MSCOCO_train_MANO_NeuralAnnot.json')) as f:
        #     mano_params = json.load(f)
        # else:
        #     db = COCO(osp.join(self.annot_path, 'coco_wholebody_val_v1.0.json'))
        db = COCO(osp.join(self.annot_path, 'coco_wholebody_train_v1.0.json'))
        with open(osp.join(self.annot_path, 'MSCOCO_train_MANO_NeuralAnnot.json')) as f:
            mano_params = json.load(f)
        datalist = []
        for aid in db.anns.keys():
            ann = db.anns[aid]
            img = db.loadImgs(ann['image_id'])[0]
            imgname = osp.join('train2017', img['file_name'])
            # if self.data_split == 'train':
            #     imgname = osp.join('train2017', img['file_name'])
            # else:
            #     imgname = osp.join('val2017', img['file_name'])
            img_path = osp.join(self.img_path, imgname)

            if ann['iscrowd'] or (ann['num_keypoints'] == 0):
                continue
            if ann['lefthand_valid'] is False and ann['righthand_valid'] is False:
                continue

            # 初始化 hand_bbox
            hand_bbox = None
            hand_type = 'none'

            # 检查左右手边界框的有效性
            if ann['lefthand_valid'] and ann['righthand_valid']:
                # 如果左右手边界框都有效
                hand_type = 'interacting'
                lhand_bbox = np.array(ann['lefthand_box'], dtype=np.float32)
                rhand_bbox = np.array(ann['righthand_box'], dtype=np.float32)
                lhand_bbox = sanitize_bbox(lhand_bbox, img['width'], img['height'])
                rhand_bbox = sanitize_bbox(rhand_bbox, img['width'], img['height'])

                if lhand_bbox is not None and rhand_bbox is not None:
                    # 转换为 xyxy 格式
                    lhand_bbox[2:] += lhand_bbox[:2]
                    rhand_bbox[2:] += rhand_bbox[:2]

                    # 计算最小外接矩形
                    x1 = min(lhand_bbox[0], rhand_bbox[0])
                    y1 = min(lhand_bbox[1], rhand_bbox[1])
                    x2 = max(lhand_bbox[2], rhand_bbox[2])
                    y2 = max(lhand_bbox[3], rhand_bbox[3])
                    # 转换回 xywh 格式
                    hand_bbox = [x1, y1, x2 - x1, y2 - y1]
            elif ann['lefthand_valid']:
                # 只有左手边界框有效
                hand_type = 'left'
                lhand_bbox = np.array(ann['lefthand_box'], dtype=np.float32)
                lhand_bbox = sanitize_bbox(lhand_bbox, img['width'], img['height'])
                if lhand_bbox is not None:
                    hand_bbox = lhand_bbox
            elif ann['righthand_valid']:
                # 只有右手边界框有效
                hand_type = 'right'
                rhand_bbox = np.array(ann['righthand_box'], dtype=np.float32)
                rhand_bbox = sanitize_bbox(rhand_bbox, img['width'], img['height'])
                if rhand_bbox is not None:
                    hand_bbox = rhand_bbox

            # 如果 hand_bbox 有效，调用 process_bbox 函数
            if hand_bbox is not None:
                bbox = process_bbox(hand_bbox, img['width'], img['height'])
            else:
                bbox = None

            joint_img = np.concatenate((
                                np.array(ann['lefthand_kpts'], dtype=np.float32).reshape(-1,3),
                                np.array(ann['righthand_kpts'], dtype=np.float32).reshape(-1,3)))
            joint_valid = (joint_img[:,2].copy().reshape(-1, 1) > 0).astype(np.float32)
            joint_img = joint_img[:,:2]

            if self.data_split == 'train' and str(aid) in mano_params:
                mano_param = mano_params[str(aid)]
            else:
                mano_param = {'right': None, 'left': None}

            datalist.append({
                        'img_path': img_path,
                        'img_shape': (img['height'],img['width']),
                        'bbox': bbox,
                        'joint_img': joint_img,
                        'joint_valid': joint_valid,
                        'mano_param': mano_param,
                        'hand_type': hand_type})
        return datalist

    def process_hand_bbox(self, bbox, do_flip, img_shape, img2bb_trans):
        if bbox is None:
            bbox = np.array([0,0,1,1], dtype=np.float32).reshape(2,2) # dummy value
            bbox_valid = float(False) # dummy value
        else:
            # reshape to top-left (x,y) and bottom-right (x,y)
            bbox = bbox.reshape(2,2)

            # flip augmentation
            if do_flip:
                bbox[:,0] = img_shape[1] - bbox[:,0] - 1
                bbox[0,0], bbox[1,0] = bbox[1,0].copy(), bbox[0,0].copy() # xmin <-> xmax swap

            # make four points of the bbox
            bbox = bbox.reshape(4).tolist()
            xmin, ymin, xmax, ymax = bbox
            bbox = np.array([[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax]], dtype=np.float32).reshape(4,2)

            # affine transformation (crop, rotation, scale)
            bbox_xy1 = np.concatenate((bbox, np.ones_like(bbox[:,:1])),1)
            bbox = np.dot(img2bb_trans, bbox_xy1.transpose(1,0)).transpose(1,0)[:,:2]
            bbox[:,0] = bbox[:,0] / cfg.input_img_shape[1] * cfg.output_body_hm_shape[2]
            bbox[:,1] = bbox[:,1] / cfg.input_img_shape[0] * cfg.output_body_hm_shape[1]

            # make box a rectangle without rotation
            xmin = np.min(bbox[:,0]); xmax = np.max(bbox[:,0]);
            ymin = np.min(bbox[:,1]); ymax = np.max(bbox[:,1]);
            bbox = np.array([xmin, ymin, xmax, ymax], dtype=np.float32)

            bbox_valid = float(True)
            bbox = bbox.reshape(2,2)

        return bbox, bbox_valid

    def __len__(self):
        return len(self.datalist)

    def __getitem__(self, idx):
        data = copy.deepcopy(self.datalist[idx])
        img_path, img_shape, bbox = data['img_path'], data['img_shape'], data['bbox']

        # image load
        img = load_img(img_path)
        img, img2bb_trans, bb2img_trans, rot, do_flip = augmentation(img, bbox, self.data_split)
        img = self.transform(img.astype(np.float32))/255.

        # coco gt
        joint_img = np.concatenate((data['joint_img'], np.zeros_like(data['joint_img'][:,:1])),1)
        dummy_coord = np.zeros((self.joint_set['joint_num'],3), dtype=np.float32)
        dummy_trans = np.zeros((3), dtype=np.float32)
        rel_trans_valid = np.zeros((1), dtype=np.float32)
        joint_img, joint_cam, joint_valid, joint_trunc, rel_trans = transform_db_data(joint_img, dummy_coord, data['joint_valid'], dummy_trans, do_flip, img_shape, self.joint_set['flip_pairs'], img2bb_trans, rot, self.joint_set['joints_name'], mano.th_joints_name)

        # mano coordinates (right hand)
        mano_param = data['mano_param']

        if mano_param['right'] is not None:
            mano_param['right']['mano_param']['hand_type'] = 'right'
            rmano_joint_img, rmano_joint_cam, rmano_mesh_cam, rmano_pose, rmano_shape = get_mano_data(mano_param['right']['mano_param'], mano_param['right']['cam_param'], do_flip, img_shape)
            rmano_joint_valid = np.ones((mano.sh_joint_num,3), dtype=np.float32)
            rmano_mesh_valid = np.ones((mano.vertex_num,1), dtype=np.float32)
            rmano_pose_valid = np.ones((mano.orig_joint_num), dtype=np.float32)
            rmano_shape_valid = np.ones((mano.shape_param_dim), dtype=np.float32)
            rmano_param_valid = np.ones((mano.orig_joint_num * 3), dtype=np.float32)
        else:
            # dummy values
            rmano_joint_img = np.zeros((mano.sh_joint_num,2), dtype=np.float32)
            rmano_joint_cam = np.zeros((mano.sh_joint_num,3), dtype=np.float32)
            rmano_mesh_cam = np.zeros((mano.vertex_num,3), dtype=np.float32)
            rmano_pose = np.zeros((mano.orig_joint_num*3), dtype=np.float32)
            rmano_shape = np.zeros((mano.shape_param_dim), dtype=np.float32)
            rmano_joint_valid = np.zeros((mano.sh_joint_num,3), dtype=np.float32)
            rmano_mesh_valid = np.zeros((mano.vertex_num,1), dtype=np.float32)
            rmano_pose_valid = np.zeros((mano.orig_joint_num), dtype=np.float32)
            rmano_shape_valid = np.zeros((mano.shape_param_dim), dtype=np.float32)
            rmano_param_valid = np.zeros((mano.orig_joint_num * 3), dtype=np.float32)

        # mano coordinates (left hand)
        if mano_param['left'] is not None:
            mano_param['left']['mano_param']['hand_type'] = 'left'
            lmano_joint_img, lmano_joint_cam, lmano_mesh_cam, lmano_pose, lmano_shape = get_mano_data(mano_param['left']['mano_param'], mano_param['left']['cam_param'], do_flip, img_shape)
            lmano_joint_valid = np.ones((mano.sh_joint_num,3), dtype=np.float32)
            lmano_mesh_valid = np.ones((mano.vertex_num,1), dtype=np.float32)
            lmano_pose_valid = np.ones((mano.orig_joint_num), dtype=np.float32)
            lmano_shape_valid = np.ones((mano.shape_param_dim), dtype=np.float32)
            lmano_param_valid = np.ones((mano.orig_joint_num * 3), dtype=np.float32)
        else:
            # dummy values
            lmano_joint_img = np.zeros((mano.sh_joint_num,2), dtype=np.float32)
            lmano_joint_cam = np.zeros((mano.sh_joint_num,3), dtype=np.float32)
            lmano_mesh_cam = np.zeros((mano.vertex_num,3), dtype=np.float32)
            lmano_pose = np.zeros((mano.orig_joint_num*3), dtype=np.float32)
            lmano_shape = np.zeros((mano.shape_param_dim), dtype=np.float32)
            lmano_joint_valid = np.zeros((mano.sh_joint_num,3), dtype=np.float32)
            lmano_mesh_valid = np.zeros((mano.vertex_num,1), dtype=np.float32)
            lmano_pose_valid = np.zeros((mano.orig_joint_num), dtype=np.float32)
            lmano_shape_valid = np.zeros((mano.shape_param_dim), dtype=np.float32)
            lmano_param_valid = np.zeros((mano.orig_joint_num * 3), dtype=np.float32)

        # change name when flip
        if do_flip:
            rmano_joint_img, lmano_joint_img = lmano_joint_img, rmano_joint_img
            rmano_joint_cam, lmano_joint_cam = lmano_joint_cam, rmano_joint_cam
            rmano_mesh_cam, lmano_mesh_cam = lmano_mesh_cam, rmano_mesh_cam
            rmano_pose, lmano_pose = lmano_pose, rmano_pose
            rmano_shape, lmano_shape = lmano_shape, rmano_shape
            rmano_joint_valid, lmano_joint_valid = lmano_joint_valid, rmano_joint_valid
            rmano_mesh_valid, lmano_mesh_valid = lmano_mesh_valid, rmano_mesh_valid
            rmano_pose_valid, lmano_pose_valid = lmano_pose_valid, rmano_pose_valid
            rmano_shape_valid, lmano_shape_valid = lmano_shape_valid, rmano_shape_valid
            rmano_param_valid, lmano_param_valid = lmano_param_valid,rmano_param_valid

        # aggregate two-hand data
        mano_joint_img = np.concatenate((rmano_joint_img, lmano_joint_img))
        mano_joint_cam = np.concatenate((rmano_joint_cam, lmano_joint_cam))
        mano_mesh_cam = np.concatenate((rmano_mesh_cam, lmano_mesh_cam))
        mano_pose = np.concatenate((rmano_pose, lmano_pose))
        mano_shape = np.concatenate((rmano_shape, lmano_shape))
        mano_joint_valid = np.concatenate((rmano_joint_valid, lmano_joint_valid))
        mano_mesh_valid = np.concatenate((rmano_mesh_valid, lmano_mesh_valid))
        mano_pose_valid = np.concatenate((rmano_pose_valid, lmano_pose_valid))
        mano_shape_valid = np.concatenate((rmano_shape_valid, lmano_shape_valid))
        mano_param_valid = np.concatenate((rmano_param_valid, lmano_param_valid))

        # make all depth root-relative and transform data
        mano_joint_img = np.concatenate((mano_joint_img, mano_joint_cam[:,2:]),1) # 2.5D joint coordinates
        mano_joint_img[mano.th_joint_type['right'],2] -= mano_joint_cam[mano.th_root_joint_idx['right'],2]
        mano_joint_img[mano.th_joint_type['left'],2] -= mano_joint_cam[mano.th_root_joint_idx['left'],2]
        mano_mesh_cam[:mano.vertex_num,:] -= mano_joint_cam[mano.th_root_joint_idx['right'],None,:]
        mano_mesh_cam[mano.vertex_num:,:] -= mano_joint_cam[mano.th_root_joint_idx['left'],None,:]
        mano_joint_cam[mano.th_joint_type['right'],:] -= mano_joint_cam[mano.th_root_joint_idx['right'],None,:]
        mano_joint_cam[mano.th_joint_type['left'],:] -= mano_joint_cam[mano.th_root_joint_idx['left'],None,:]
        dummy_trans = np.zeros((3), dtype=np.float32)
        # print("Initial mano_mesh_cam:", mano_mesh_cam)
        mano_joint_img, mano_joint_cam, mano_mesh_cam, mano_joint_trunc, rel_trans, mano_pose = transform_mano_data(mano_joint_img, mano_joint_cam, mano_mesh_cam, mano_joint_valid, dummy_trans, mano_pose, img2bb_trans, rot)

        inputs = {'img': img}
        targets = {'joint_img': joint_img, 'mano_joint_img': mano_joint_img,
                   'joint_cam': joint_cam, 'mano_joint_cam': mano_joint_cam,
                   'mano_mesh_cam': mano_mesh_cam,'rel_trans': rel_trans,
                   'mano_pose': mano_pose, 'mano_shape': mano_shape}
        meta_info = {'do_flip': do_flip,'bb2img_trans': bb2img_trans,
                     'joint_valid': joint_valid,
                     'joint_trunc': joint_trunc, 'mano_joint_trunc': mano_joint_trunc,
                     'mano_joint_valid': mano_joint_valid,'rel_trans_valid': rel_trans_valid,
                     'mano_param_valid': mano_param_valid, 'mano_shape_valid': mano_shape_valid,
                     'is_3D': float(False)}
        # print('MSCOCO:')
        # print(img.shape)
        # print(joint_img.shape)
        # print(mano_joint_img.shape)
        # print(joint_cam.shape)
        # print(mano_joint_cam.shape)
        # print(mano_mesh_cam.shape)
        # print(rel_trans.shape)
        # print(mano_pose.shape)
        # print(mano_shape.shape)
        #
        # print(do_flip)
        # print(bb2img_trans.shape)
        # print(joint_valid.shape)
        # print(joint_trunc.shape)
        # print(mano_joint_trunc.shape)
        # print(mano_joint_valid.shape)
        # print(rel_trans_valid.shape)
        # print(mano_param_valid.shape)
        # print(mano_shape_valid.shape)

        return inputs, targets, meta_info


    def evaluate(self, outs, cur_sample_idx):
        annots = self.datalist
        sample_num = len(outs)
        eval_result = {
            'mpjpe_sh': [[None for _ in range(self.joint_set['joint_num'])] for _ in range(sample_num)],
            'mpjpe_ih': [[None for _ in range(self.joint_set['joint_num'])] for _ in range(sample_num)],
            'mpvpe_sh': [None for _ in range(sample_num)],
            'mpvpe_ih': [None for _ in range(sample_num)]
        }
        for n in range(sample_num):
            annot = annots[cur_sample_idx + n]
            out = outs[n]

            ## Intag style (joint alignment & scale alignment)
            vert_pred_r = torch.from_numpy(out['rmano_mesh_cam']).cuda() * 1000
            vert_pred_l = torch.from_numpy(out['lmano_mesh_cam']).cuda() * 1000
            vert_gt_r = torch.from_numpy(out['mano_mesh_cam_target'][:778]).cuda() * 1000
            vert_gt_l = torch.from_numpy(out['mano_mesh_cam_target'][-778:]).cuda() * 1000

            pred_joint_proj_r = self.regressorR(vert_pred_r)
            pred_joint_proj_l = self.regressorL(vert_pred_l)
            target_gt_r = self.regressorR(vert_gt_r)
            target_gt_l = self.regressorL(vert_gt_l)

            root_r = pred_joint_proj_r[9:10, :]
            root_l = pred_joint_proj_l[9:10, :]
            scale_r = torch.linalg.norm(pred_joint_proj_r[9, :] - pred_joint_proj_r[0, :])
            scale_l = torch.linalg.norm(pred_joint_proj_l[9, :] - pred_joint_proj_l[0, :])
            scale_r_gt = torch.linalg.norm(target_gt_r[9, :] - target_gt_r[0, :])
            scale_l_gt = torch.linalg.norm(target_gt_l[9, :] - target_gt_l[0, :])
            root_r_gt = target_gt_r[9:10, :]
            root_l_gt = target_gt_l[9:10, :]

            vert_pred_r = ((vert_pred_r - root_r) * (scale_r_gt / scale_r)).cpu().detach()
            vert_pred_l = ((vert_pred_l - root_l) * (scale_l_gt / scale_l)).cpu().detach()
            vert_gt_r = ((vert_gt_r - root_r_gt)).cpu().detach()
            vert_gt_l = ((vert_gt_l - root_l_gt)).cpu().detach()

            pred_joint_proj_r = ((pred_joint_proj_r - root_r) * (scale_r_gt / scale_r)).cpu().detach()
            pred_joint_proj_l = ((pred_joint_proj_l - root_l) * (scale_l_gt / scale_l)).cpu().detach()

            target_gt_r = (target_gt_r - root_r_gt).cpu().detach()
            target_gt_l = (target_gt_l - root_l_gt).cpu().detach()
            pred_joint_proj = np.concatenate((pred_joint_proj_r, pred_joint_proj_l))
            target_gt = np.concatenate((target_gt_r, target_gt_l))
            vert_gt = np.concatenate((vert_gt_r, vert_gt_l))
            vert_pred = np.concatenate((vert_pred_r, vert_pred_l))

            # mpjpe
            for j in range(self.joint_set['joint_num']):
                if annot['hand_type'] == 'right' or annot['hand_type'] == 'left':
                    eval_result['mpjpe_sh'][n][j] = np.sqrt(np.sum((pred_joint_proj[j] - target_gt[j]) ** 2))
                else:
                    eval_result['mpjpe_ih'][n][j] = np.sqrt(np.sum((pred_joint_proj[j] - target_gt[j]) ** 2))

            # mpvpe
            if annot['hand_type'] == 'right' and annot['mano_param']['right'] is not None:
                eval_result['mpvpe_sh'][n] = np.sqrt(
                    np.sum((vert_gt[:mano.vertex_num, :] - vert_pred[:mano.vertex_num, :]) ** 2, 1)).mean()
            elif annot['hand_type'] == 'left' and annot['mano_param']['left'] is not None:
                eval_result['mpvpe_sh'][n] = np.sqrt(
                    np.sum((vert_gt[mano.vertex_num:, :] - vert_pred[mano.vertex_num:, :]) ** 2, 1)).mean()
            elif annot['hand_type'] == 'interacting' and annot['mano_param']['right'] is not None and \
                    annot['mano_param']['left'] is not None:
                eval_result['mpvpe_ih'][n] = (np.sqrt(
                    np.sum((vert_gt[:mano.vertex_num, :] - vert_pred[:mano.vertex_num, :]) ** 2, 1)).mean() + \
                                              np.sqrt(np.sum(
                                                  (vert_gt[mano.vertex_num:, :] - vert_pred[mano.vertex_num:,
                                                                                  :]) ** 2,
                                                  1)).mean()) / 2.
        return eval_result

    def print_eval_result(self, eval_result):
        tot_eval_result = {
            'mpjpe_sh': [[] for _ in range(self.joint_set['joint_num'])],
            'mpjpe_ih': [[] for _ in range(self.joint_set['joint_num'])],
            'mpvpe_sh': [],
            'mpvpe_ih': []
        }
        # mpjpe (average all samples)
        for mpjpe_sh in eval_result['mpjpe_sh']:
            for j in range(self.joint_set['joint_num']):
                if mpjpe_sh[j] is not None:
                    tot_eval_result['mpjpe_sh'][j].append(mpjpe_sh[j])
        tot_eval_result['mpjpe_sh'] = [np.mean(result) for result in tot_eval_result['mpjpe_sh']]
        for mpjpe_ih in eval_result['mpjpe_ih']:
            for j in range(self.joint_set['joint_num']):
                if mpjpe_ih[j] is not None:
                    tot_eval_result['mpjpe_ih'][j].append(mpjpe_ih[j])
        tot_eval_result['mpjpe_ih'] = [np.mean(result) for result in tot_eval_result['mpjpe_ih']]

        # mpvpe (average all samples)
        for mpvpe_sh in eval_result['mpvpe_sh']:
            if mpvpe_sh is not None:
                tot_eval_result['mpvpe_sh'].append(mpvpe_sh)
        for mpvpe_ih in eval_result['mpvpe_ih']:
            if mpvpe_ih is not None:
                tot_eval_result['mpvpe_ih'].append(mpvpe_ih)

        eval_result = tot_eval_result

        return eval_result
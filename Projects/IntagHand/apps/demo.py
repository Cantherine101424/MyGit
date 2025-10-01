import numpy as np
import torch
import cv2 as cv
import glob
import os
import argparse


import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models.model import load_model
from utils.config import load_cfg
from utils.utils import get_mano_path, imgUtils
from utils.human_models import mano

from core.test_utils import InterRender


def cut_img(img, bbox):
    cut = img[max(int(bbox[2]), 0):min(int(bbox[3]), img.shape[0]),
              max(int(bbox[0]), 0):min(int(bbox[1]), img.shape[1])]
    cut = cv.copyMakeBorder(cut,
                            max(int(-bbox[2]), 0),
                            max(int(bbox[3] - img.shape[0]), 0),
                            max(int(-bbox[0]), 0),
                            max(int(bbox[1] - img.shape[1]), 0),
                            borderType=cv.BORDER_CONSTANT,
                            value=(0, 0, 0))
    return cut


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", type=str, default='../misc/model/config.yaml')
    parser.add_argument("--model", type=str, default='../misc/model/wild_demo.pth')
    parser.add_argument("--live_demo", action='store_true',default=False)
    parser.add_argument("--img_path", type=str, default='../demo/')
    parser.add_argument("--save_path", type=str, default='../demo/')
    parser.add_argument("--render_size", type=int, default=256)
    opt = parser.parse_args()

    model = InterRender(cfg_path=opt.cfg,
                        model_path=opt.model,
                        render_size=opt.render_size)


    def save_obj(v, f, file_name='output.obj'):
        obj_file = open(file_name, 'w')
        for i in range(len(v)):
            obj_file.write('v ' + str(v[i][0]) + ' ' + str(v[i][1]) + ' ' + str(v[i][2]) + '\n')
        for i in range(len(f)):
            obj_file.write('f ' + str(f[i][0] + 1) + '/' + str(f[i][0] + 1) + ' ' + str(f[i][1] + 1) + '/' + str(
                f[i][1] + 1) + ' ' + str(f[i][2] + 1) + '/' + str(f[i][2] + 1) + '\n')
        obj_file.close()

    img_path_list = glob.glob(os.path.join(opt.img_path, '*.jpg')) + glob.glob(os.path.join(opt.img_path, '*.png'))
    for img_path in img_path_list:
        img_name = os.path.basename(img_path)
        if img_name.find('output.jpg') != -1:
            continue
        img_name = img_name[:img_name.find('.')]
        img = cv.imread(img_path)
        params = model.run_model(img)
        verts_right = params['v3d_right'][0].detach().cpu().numpy()
        verts_left = params['v3d_left'][0].detach().cpu().numpy()


        save_obj(verts_right, mano.face['right'], os.path.join(opt.save_path, img_name + '_right.obj'))
        save_obj(verts_left, mano.face['left'], os.path.join(opt.save_path, img_name + '_left.obj'))
        print('Done!')


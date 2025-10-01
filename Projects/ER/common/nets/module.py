import torch.nn as nn
import torch
from main.config import cfg
from common.nets.layer import make_linear_layers, make_conv_layers
from common.nets.resnet import ResNetBackbone
from common.utils.transforms import soft_argmax_3d,fusion_joint_feat
from einops import rearrange
from common.nets.crosstransformer import CrossTransformer,SubBlock,Mlp
from common.utils.human_models import mano
import numpy as np

def init_weights(m):
    try:
        if type(m) == nn.ConvTranspose2d:
            nn.init.normal_(m.weight,std=0.001)
        elif type(m) == nn.Conv2d:
            nn.init.normal_(m.weight,std=0.001)
            nn.init.constant_(m.bias, 0)
        elif type(m) == nn.BatchNorm2d:
            nn.init.constant_(m.weight,1)
            nn.init.constant_(m.bias,0)
        elif type(m) == nn.Linear:
            nn.init.normal_(m.weight,std=0.01)
            nn.init.constant_(m.bias,0)
    except AttributeError:
        pass


class Fusion_feats_Transformer(nn.Module):
    def __init__(self, in_chans=512,  depth=4, num_heads=8,
                 mlp_ratio=4., norm_layer=nn.LayerNorm):
        super().__init__()
        self.blocks = nn.ModuleList([
            SubBlock(in_chans, num_heads, mlp_ratio, qkv_bias=False, norm_layer=norm_layer)
            for i in range(depth)])
    def forward(self, x):
        for blk in self.blocks:
            x = blk(x,x)
        return x


class EarlyStopping:
    def __init__(self, patience=10, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = np.inf
        self.patience_counter = 0

    def check_early_stop(self, current_loss):
        if current_loss < self.best_loss - self.min_delta:
            self.best_loss = current_loss
            self.patience_counter = 0
            return False  # No early stop
        else:
            self.patience_counter += 1
            if self.patience_counter >= self.patience:
                return True  # Early stop
            else:
                return False  # No early stop


class BackboneNet(nn.Module):
    def __init__(self):
        super(BackboneNet, self).__init__()
        self.resnet = ResNetBackbone(cfg.resnet_type)

    def init_weights(self):
        self.resnet.init_weights()

    def forward(self, img):
        img_feat = self.resnet(img)
        return img_feat


class Extra_hand_feature(nn.Module):
    def __init__(self):
        super(Extra_hand_feature, self).__init__()
        self.feature_dim=2048
        self.hand_feat_l = make_conv_layers([self.feature_dim, self.feature_dim//2, self.feature_dim//4], kernel=1, stride=1, padding=0)
        self.hand_feat_r = make_conv_layers([self.feature_dim, self.feature_dim//2, self.feature_dim//4], kernel=1, stride=1, padding=0)
        self.joint_num = mano.sh_joint_num

        self.conv_r = make_conv_layers([self.feature_dim//4, self.joint_num * cfg.output_hm_shape[2]], kernel=1, stride=1,
                                        padding=0, bnrelu_final=False)
        self.conv_l = make_conv_layers([self.feature_dim//4, self.joint_num * cfg.output_hm_shape[2]], kernel=1, stride=1,
                                        padding=0, bnrelu_final=False)

    def forward(self, img_feat):
        hand_feat_l = self.hand_feat_l(img_feat)
        hand_feat_r = self.hand_feat_r(img_feat)

        rhand_hm = self.conv_r(hand_feat_r)
        rhand_hm = rhand_hm.view(-1, self.joint_num, cfg.output_hm_shape[2], cfg.output_hm_shape[0],
                                 cfg.output_hm_shape[1])


        rhand_coord = soft_argmax_3d(rhand_hm)

        lhand_hm = self.conv_l(hand_feat_l)
        lhand_hm = lhand_hm.view(-1, self.joint_num, cfg.output_hm_shape[2], cfg.output_hm_shape[0],
                                 cfg.output_hm_shape[1])

        lhand_coord = soft_argmax_3d(lhand_hm)

        return hand_feat_l, hand_feat_r, lhand_coord, rhand_coord


class RotationNet(nn.Module):
    def __init__(self):
        super(RotationNet, self).__init__()
        self.joint_num=21
        self.feature_dim=512
        self.rshape_out = make_linear_layers([self.feature_dim, mano.shape_param_dim], relu_final=False)
        self.rcam_out = make_linear_layers([self.feature_dim, 3], relu_final=False)
        self.lshape_out = make_linear_layers([self.feature_dim, mano.shape_param_dim], relu_final=False)
        self.lcam_out = make_linear_layers([self.feature_dim, 3], relu_final=False)

        self.FFT_r = Fusion_feats_Transformer(in_chans=self.feature_dim,  depth=4, num_heads=8, mlp_ratio=4.,
                                         norm_layer=nn.LayerNorm)
        self.FFT_l = Fusion_feats_Transformer(in_chans=self.feature_dim,  depth=4, num_heads=8, mlp_ratio=4.,
                                         norm_layer=nn.LayerNorm)

        # relative translation
        self.root_relative = make_linear_layers([2 * (self.feature_dim), 3], relu_final=False)

        self.rroot_pose_out = make_linear_layers([self.joint_num*(self.feature_dim+3), 3], relu_final=False)
        self.rpose_out = make_linear_layers([self.joint_num*(self.feature_dim+3), (mano.orig_joint_num - 1) * 3],
                                            relu_final=False)  # without root joint
        self.lroot_pose_out = make_linear_layers([self.joint_num*(self.feature_dim+3), 3], relu_final=False)
        self.lpose_out = make_linear_layers([self.joint_num*(self.feature_dim+3), (mano.orig_joint_num - 1) * 3],
                                            relu_final=False)  # without root joint

    def forward(self, l_feat, r_feat, ljoint_img, rjoint_img, l_proir, r_proir):
        r_hand_feat = r_feat
        l_hand_feat = l_feat

        batch_size = r_hand_feat.shape[0]

        rhand_feat = r_hand_feat + r_proir
        lhand_feat = l_hand_feat + l_proir

        # shape and camera parameters
        rshape_param = self.rshape_out(rhand_feat.mean((2, 3)))
        rcam_param = self.rcam_out(rhand_feat.mean((2, 3)))
        lshape_param = self.lshape_out(lhand_feat.mean((2, 3)))
        lcam_param = self.lcam_out(lhand_feat.mean((2, 3)))

        rel_trans = self.root_relative(torch.cat((rhand_feat, lhand_feat), dim=1).mean((2, 3)))

        rhand_feat = fusion_joint_feat(rhand_feat, rjoint_img[:, :, :2])
        lhand_feat = fusion_joint_feat(lhand_feat, ljoint_img[:, :, :2])
        # FF_T
        rhand_feat = self.FFT_r(rhand_feat)
        lhand_feat = self.FFT_l(lhand_feat)

        # Relative Translation
        rhand_feat = torch.cat((rhand_feat, rjoint_img), 2).view(batch_size, -1)
        lhand_feat = torch.cat((lhand_feat, ljoint_img), 2).view(batch_size, -1)

        rroot_pose = self.rroot_pose_out(rhand_feat)
        rpose_param = self.rpose_out(rhand_feat)
        lroot_pose = self.lroot_pose_out(lhand_feat)
        lpose_param = self.lpose_out(lhand_feat)

        return rroot_pose, rpose_param, rshape_param, rcam_param, lroot_pose, lpose_param, lshape_param, lcam_param, rel_trans


class Exact_Prior_feature(nn.Module):
    def __init__(self):
        super(Exact_Prior_feature, self).__init__()
        self.feature_dim = 512
        self.pos_embed = nn.Parameter(torch.randn(1, (2 * 8 * 8), self.feature_dim))
        self.L_SA_T = nn.ModuleList([
            SubBlock(self.feature_dim, 4, 4.0, qkv_bias=False, norm_layer=nn.LayerNorm)
            for i in range(4)])
        self.R_SA_T = nn.ModuleList([
            SubBlock(self.feature_dim, 4, 4.0, qkv_bias=False, norm_layer=nn.LayerNorm)
            for i in range(4)])
        self.FC_L = nn.Linear(self.feature_dim, self.feature_dim)
        self.FC_R = nn.Linear(self.feature_dim, self.feature_dim)

        self.norml = nn.LayerNorm(self.feature_dim)
        self.normr = nn.LayerNorm(self.feature_dim)

        self.mlpl = Mlp(in_features=self.feature_dim, hidden_features=int(self.feature_dim * 4.), act_layer=nn.GELU, drop=0.)
        self.mlpr = Mlp(in_features=self.feature_dim, hidden_features=int(self.feature_dim * 4.),act_layer=nn.GELU, drop=0.)

        self.CA_T = CrossTransformer(in_chans1=self.feature_dim, depth=4, num_heads=8, mlp_ratio=4., norm_layer=nn.LayerNorm)

        self.FC2 = nn.Linear(self.feature_dim, self.feature_dim)
        self.FC3 = nn.Linear(self.feature_dim, self.feature_dim)


    def forward(self, hand_feature_l, hand_feature_r):
        B, C, H, W = hand_feature_l.shape
        l_token = rearrange(hand_feature_l, 'B C H W -> B (H W) C')
        r_token = rearrange(hand_feature_r, 'B C H W -> B (H W) C')

        token_l=l_token
        token_r=r_token

        # SA_T
        for l_blk in self.L_SA_T:
            token_l = l_blk(token_l,token_l)
        token_l = self.FC_L(token_l)
        token_l = self.mlpl(self.norml(token_l))

        for r_blk in self.R_SA_T:
            token_r = r_blk(token_r,token_r)
        token_r = self.FC_R(token_r)
        token_r = self.mlpr(self.normr(token_r))

        # # CA_T
        l_proir,r_proir = self.CA_T(token_l, token_r)
        # l_proir, r_proir=token_l, token_r

        r_proir = self.FC2(r_proir)
        r_proir = rearrange(r_proir, 'B (H W) C -> B C H W', H=H, W=W)

        l_proir = self.FC3(l_proir)
        l_proir = rearrange(l_proir, 'B (H W) C -> B C H W', H=H, W=W)


        return l_proir,r_proir





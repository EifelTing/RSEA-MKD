import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import norm
import scipy

import math
from einops import rearrange
from torch import einsum
from torch.nn.modules import loss
import logging
'''Set up a module logger'''
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class Embed(nn.Module):
    def __init__(self, dim_in=256, dim_out=128):
        super(Embed, self).__init__()
        self.conv2d = nn.Conv2d(dim_in, dim_out, kernel_size=1, stride=1, padding=0, bias=False)
        self.norm = nn.BatchNorm2d(dim_out)#Normalize(2)        
    def forward(self, x):
        x = self.conv2d(x)
        x = self.norm(x)
        return x

class Distiller(nn.Module):
    def __init__(self, t_nets, s_net):
        super(Distiller, self).__init__()
        self.beta  = 0.5
        self.gamma = 0.5
        #assert (self.beta >0.0 or self.gamma >0.0), \
        #    'If you really want to train model without distillation,\
        #    comment this assertation or use other file.'
        if self.beta == 0.0:
            logger.info("***Important Note: Seq Distillation Has Been Removed!")
        if self.gamma == 0.0:
            logger.info("***Important Note: Anchor Distillation Has Been Removed!")
        # heads最好和t_channels最后一位相等
        self.heads = 256
        self.n     = 8
        self.m     = 8
        self.sp_h  = 0
        self.sp_w  = 0
        self.sp_hs = 0
        self.sp_ws = 0
        self.anchor_h = 2
        self.anchor_w = 2
        self.attn_type = 'stack_attn'
        t_channels = [32, 64, 128, 256]
        # s_channels = [64, 128, 256, 512] vgg
        s_channels = [32, 64, 128, 256]

        #***** Embedding Function*****#
        self.embed_query = Embed(s_channels[-1], t_channels[-1])
        self.embed_key   = Embed(t_channels[-1], t_channels[-1])
        # For different architecture
        # self.embed_key = nn.Sequential(nn.Conv2d(opt.t_dim,opt.t_dim,2,2,0,bias=False),nn.BatchNorm2d(opt.t_dim))
        self.embed_value = Embed(s_channels[-1], t_channels[-1])

        self.t_nets = t_nets
        self.teacher_number = len(t_nets)

        for t_net in self.t_nets:
            t_net.cuda()

        self.s_net = s_net
        self.loss_divider = [8, 4, 2, 1, 1, 4*4]

    def forward(self, x, feat_s, feat_t_list, cal_weight, criterion_kd, target):
        # 拿到学生特征
        s_feats = feat_s[-2]
        bsz = target.shape[0]
        # 拿到教师特征
        mid_feat_t_list = [feat_t[-2] for feat_t in feat_t_list]

        trans_feat_s_list, output_feat_t_list = cal_weight(s_feats, mid_feat_t_list, self.t_nets)
        weight = criterion_kd(trans_feat_s_list, mid_feat_t_list, output_feat_t_list, target)

        num_teacher = len(trans_feat_s_list)

        loss_distill_all = []
        for mid_feat_s, mid_feat_t in zip(trans_feat_s_list, mid_feat_t_list):
            loss_distill = [self.distillation_loss_all(mid_feat_s, mid_feat_t.detach())]
            if type(loss_distill) == list:
                loss_distill = sum([i for i in loss_distill])
            loss_distill_all.append(loss_distill)
        loss_st = torch.stack(loss_distill_all, dim=0)

        loss_distill = torch.mul(weight, loss_st).sum()
        loss_distill /= (1.0 * bsz * num_teacher)

        return loss_distill

    def sub_loss(self,q,k,v,f_t,heads):
        if self.attn_type=='spatial_attn':
            heads = ((self.n-self.sp_h)//self.sp_hs+1)*\
                    ((self.m-self.sp_w)//self.sp_ws+1)

        b,c,h,w = v.shape
        q = rearrange(q,'b (h d) x y -> b h (x y) d', h=heads) #(b,heads,hw,d)
        k = rearrange(k,'b (h d) x y -> b h (x y) d', h=heads) #(b,heads,hw,d)
        v = rearrange(v,'b (h d) x y -> b h (x y) d', h=heads) #(b,heads,hw,d)
        sim = einsum('b h i d, b h j d -> b h i j', q,k) #(b,heads,hw,hw)
        sim = sim.softmax(dim=-1)
        out = einsum('b h i j, b h j d -> b h i d', sim,v)#(b,heads,hw,d)
        out = rearrange(out, 'b h (x y) d ->b (h d) x y',x=h,y=w) #(b,c,h,w)
        q   = rearrange(q,   'b h (x y) d ->b (h d) x y',x=h,y=w) #(b,c,h,w)
        k   = rearrange(k,   'b h (x y) d ->b (h d) x y',x=h,y=w) #(b,c,h,w)
        # loss = nn.MSELoss()(out,k) # student as out, teacher key
        loss = nn.MSELoss(reduction='none')(out,f_t).reshape(b, -1).mean(-1) # student as out, teacher feature
        return loss

    def distillation_patchgroup(self,q,k,v,f_t):
        ''' f_t: B,N,H,W
            n: n patches along h axis
            m: m patches along w axis
        '''

        ''' Slice tensor'''
        all_final_loss = 0.0
        # cnt = 1.0
        # tot = 1.0
        t_num = 0
        for l in [256, 128]:
            # n,m表示横多少块，竖多少块
            # heads_c为分为多少组
            n_c = 2
            m_c = 2
            heads_c = l
            # heads表示分割的块数
            if self.attn_type == 'spatial_attn':
                q_c   = self.grid_tensor_spatial(q,n_c,m_c,self.sp_h,self.sp_w,self.sp_hs,self.sp_ws)
                k_c   = self.grid_tensor_spatial(k,n_c,m_c,self.sp_h,self.sp_w,self.sp_hs,self.sp_ws)
                v_c  = self.grid_tensor_spatial(v,n_c,m_c,self.sp_h,self.sp_w,self.sp_hs,self.sp_ws)
                f_t_c = self.grid_tensor_spatial(f_t,n_c,m_c,self.sp_h,self.sp_w,self.sp_hs,self.sp_ws)
            else:
                # 这里
                q_c   = self.grid_tensor_seq(q,n_c,m_c)
                k_c  = self.grid_tensor_seq(k,n_c,m_c)
                v_c   = self.grid_tensor_seq(v,n_c,m_c)
                f_t_c = self.grid_tensor_seq(f_t,n_c,m_c)
            if self.attn_type == 'stack_attn' or self.attn_type == 'spatial_attn':
                ''' Patch-group distillation'''
                q_c = q_c.permute(0, 2, 1, 3, 4).reshape(q_c.size(0), -1, q_c.size(3), q_c.size(4))
                # print('============3', q_c.shape)
                k_c = k_c.permute(0, 2, 1, 3, 4).reshape(k_c.size(0), -1, k_c.size(3), k_c.size(4))
                v_c = v_c.permute(0, 2, 1, 3, 4).reshape(v_c.size(0), -1, v_c.size(3), v_c.size(4))
                f_t_c = f_t_c.permute(0, 2, 1, 3, 4).reshape(f_t_c.size(0), -1, f_t_c.size(3), f_t_c.size(4))
                total_loss = self.sub_loss(q_c, k_c, v_c, f_t_c, heads_c)
            elif self.attn_type == 'batch_attn':
                q_c = q_c.permute(0, 2, 1, 3, 4).reshape(-1, q_c.size(1), q_c.size(3), q_c.size(4))
                k_c = k_c.permute(0, 2, 1, 3, 4).reshape(-1, k_c.size(1), k_c.size(3), k_c.size(4))
                v_c = v_c.permute(0, 2, 1, 3, 4).reshape(-1, v_c.size(1), v_c.size(3), v_c.size(4))
                f_t_c = f_t_c.permute(0, 2, 1, 3, 4).reshape(-1, f_t_c.size(1), f_t_c.size(3), f_t_c.size(4))
                # print(q.shape)
                total_loss = self.sub_loss(q_c, k_c, v_c, f_t_c, heads_c)
            elif self.attn_type == None or self.attn_type == 'None':
                # forward patch-level feat n*m times
                total_loss = 0
                for i in range(q.size(2)):
                    total_loss += self.sub_loss(q_c[:, :, i], k_c[:, :, i], v_c[:, :, i], f_t_c[:, :, i], heads_c)
            all_final_loss += total_loss
            t_num+=1
        all_final_loss = all_final_loss / t_num
        return all_final_loss

    def distillation_anchorpoint(self,q,k,v,f_t):

        # Anchor point
        anchor_loss = 0.0
        # cnt = 1.0
        # tot = 1.0
        t_num = 0
        # 8, 4, 2
        for l in [8,4,2]:
            kernel_size = [q.size(2) // l, q.size(3) // l]
            stride_size = kernel_size
            q_c = torch.nn.AvgPool2d(kernel_size, stride_size)(q)
            k_c = torch.nn.AvgPool2d(kernel_size, stride_size)(k)
            v_c = torch.nn.AvgPool2d(kernel_size, stride_size)(v)
            f_t_c = torch.nn.AvgPool2d(kernel_size, stride_size)(f_t)
            anchor_loss += self.sub_loss(q_c, k_c, v_c, f_t_c, heads=1)
            t_num += 1
        anchor_loss = anchor_loss / t_num
        return anchor_loss

    def distillation_loss_all(self,f_s,f_t):

        if len(f_s.size())==3:
            f_s = f_s.unsqueeze(0)
        if len(f_t.size())==3:
            f_t = f_t.unsqueeze(0)
        q = self.embed_query(f_s) #(b,c,h,w)
        k = self.embed_key(f_t)   #(b,c,h,w)
        v = self.embed_value(f_s) #(b,c,h,w), student
        nxm_loss = self.distillation_patchgroup(q, k, v, f_t)
        anchor_loss = self.distillation_anchorpoint(q, k, v, f_t)
        return self.beta * nxm_loss + self.gamma * anchor_loss
        # return anchor_loss

    def get_embed_params(self):
        m=[]
        m.append(self.embed_key)
        m.append(self.embed_query)
        m.append(self.embed_value)
        return m
    
    def grid_tensor_seq(self,x,n,m):
        '''
            Return a sequence of patches.
        '''
        b,c,h,w = x.shape
        k_size_h = h//n
        stride_h = k_size_h

        k_size_w = w//m
        stride_w = k_size_w

        temp = x.unfold(2,k_size_h,stride_h).unfold(3,k_size_w,stride_w)
        return temp.contiguous().view(temp.size(0),temp.size(1),-1,temp.size(4),temp.size(5))

    def grid_tensor_spatial(self,x,n,m,sp_h,sp_w,sp_hs,sp_ws):
        '''
            Not used by this work.
        '''
        b,c,h,w = x.shape
        kernel_h = h//n
        stride_h = kernel_h

        kernel_w = w//m
        stride_w = kernel_w

        temp = x.unfold(2,kernel_h,stride_h).unfold(3,kernel_w,stride_w)

        temp = temp.permute(0,1,4,5,2,3)
        temp = temp.unfold(4,sp_h,sp_hs).unfold(5,sp_w,sp_ws)
        temp = temp.permute(0,1,4,5,6,7,2,3)
        temp = temp.contiguous().view(temp.size(0),temp.size(1),-1,temp.size(6),temp.size(7))
        return temp



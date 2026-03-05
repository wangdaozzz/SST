# Cell
from typing import Callable, Optional
import torch
from torch import nn
from torch import Tensor
import torch.nn.functional as F
import numpy as np

from layers.LWT_layers import *
from layers.RevIN import RevIN
from mamba_ssm import Mamba


# Cell
class Long_encoder(nn.Module):
    def __init__(self, c_in:int, long_context_window:int, target_window:int, m_patch_len:int, m_stride:int,
                 m_layers:int=3, d_model=128,
                 d_ff:int=256, norm:str='BatchNorm', dropout:float=0., act:str="gelu",
                 pre_norm:bool=False,
                 d_state:int=16, d_conv:int=4,
                 fc_dropout:float=0., head_dropout = 0, padding_patch = None,
                 pretrain_head:bool=False, head_type = 'flatten', individual = False, revin = True, affine = True, subtract_last = False,
                 verbose:bool=False, **kwargs):
        
        super().__init__()
        # Patching
        self.m_patch_len = m_patch_len
        self.m_stride = m_stride
        self.padding_patch = padding_patch
        m_patch_num = int((long_context_window - m_patch_len)/m_stride + 1)
        if padding_patch == 'end': # can be modified to general case
            self.padding_patch_layer = nn.ReplicationPad1d((0, m_stride)) 
            m_patch_num += 1

        # Backbone 
        self.backbone = Mamba_Encoder(c_in, m_layers, d_model, d_ff, dropout, act, d_state, d_conv, m_patch_len) 
        
    
    def forward(self, z):                                                                   # z: [bs x nvars x seq_len]
        if self.padding_patch == 'end':
            z = self.padding_patch_layer(z)
        z = z.unfold(dimension=-1, size=self.m_patch_len, step=self.m_stride)               # z: [bs x nvars x m_patch_num x m_patch_len]
        z = z.permute(0,1,3,2)                                                              # z: [bs x nvars x m_patch_len x m_patch_num]
        z = self.backbone(z)                                                                # z: [bs x nvars x d_model x m_patch_num]

        return z

class Mamba_Encoder(nn.Module):
    def __init__(self, c_in, m_layers, d_model, d_ff, dropout, act, d_state, d_conv, m_patch_len):
        super().__init__()

        W_inp_len = m_patch_len
        self.W_P = nn.Linear(W_inp_len, d_model)
        self.m_layers = m_layers

        self.mamba_layers = nn.ModuleList([Mamba_Encoder_Layer(d_model, d_ff, dropout, act, d_state, d_conv, m_patch_len) for i in range(m_layers)])
    
    def forward(self, x):
        bs, nvars, m_patch_len, m_patch_num = x.shape
        x = x.permute(0,1,3,2) 
        x = x.view(bs*nvars, m_patch_num, m_patch_len) 
        # Input encoding
        x = self.W_P(x) # x: [(bs*nvars) x m_patch_num x d_model]

        for i in range(self.m_layers):
            x = self.mamba_layers[i](x)

        x = x.view(bs, nvars, m_patch_num, -1) 
        x = x.permute(0,1,3,2) # x: [bs x nvars x d_model x m_patch_num]

        return x


class Mamba_Encoder_Layer(nn.Module):
    def __init__(self, d_model, d_ff, dropout, act, d_state, d_conv, m_patch_len):
        super().__init__()
        self.mamba_forward = Mamba(d_model, d_state=d_state, d_conv=d_conv)
        self.mamba_backward = Mamba(d_model, d_state=d_state, d_conv=d_conv)
        self.mamba = Mamba(d_model, d_state=d_state, d_conv=d_conv)
        self.lin1 = nn.Linear(d_model, d_ff)
        self.lin2 = nn.Linear(d_ff, d_model)
        self.ln = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.act = F.relu if act == "relu" else F.gelu

    def forward(self, x):
        x = self.mamba(x)
        x = self.lin2(self.act(self.lin1(x)))

        return x
    # def forward(self, x):
    #     # 前向处理
    #     x_forward = self.mamba_forward(x)
    #     # 后向处理
    #     x_backward = self.mamba_backward(x.flip(dims=[1])).flip(dims=[1])
    #     # 融合
    #     x = x_forward + x_backward + x  # 残差连接
    #     x = self.lin2(self.act(self.lin1(x)))
    #     return x
    
class S_Mamba_Encoder_Layer(nn.Module):
    def __init__(self, d_model, d_ff, dropout, act, d_state, d_conv):
        super().__init__()
        # 这里的 Mamba 是用来扫描变量 (nvars) 的
        self.mamba = Mamba(d_model, d_state=d_state, d_conv=d_conv)
        self.lin1 = nn.Linear(d_model, d_ff)
        self.lin2 = nn.Linear(d_ff, d_model)
        self.ln = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.act = F.relu if act == "relu" else F.gelu

    def forward(self, x):
        # x shape: [bs, nvars, d_model]
        x_res = self.mamba(x)
        x = self.ln(self.dropout(x_res) + x)
        x = self.lin2(self.act(self.lin1(x)))
        return x

class S_Mamba_Encoder(nn.Module):
    def __init__(self, c_in, m_layers, d_model, d_ff, dropout, act, d_state, d_conv, m_patch_len, m_patch_num):
        super().__init__()
        self.m_patch_num = m_patch_num
        self.m_patch_len = m_patch_len
        self.d_model = d_model
        # 1. 空间Mamba第一步：把时间维度完全拉平，映射到特征维度
        # 输入原本是 patch_num * patch_len 的时间点
        self.W_P_spatial = nn.Linear(m_patch_num * m_patch_len, d_model)
        
        # 2. 空间Mamba层
        self.m_layers = m_layers
        self.mamba_layers = nn.ModuleList([
            S_Mamba_Encoder_Layer(d_model, d_ff, dropout, act, d_state, d_conv) 
            for _ in range(m_layers)
        ])
        
        # 3. 维度复原层：为了能和后续的 KAN Fusion Head 完美对接
        # Fusion Head 期待的输出形状里包含了 m_patch_num，所以我们需要把它展回原来的时序形状
        self.W_Out = nn.Linear(d_model, d_model * m_patch_num)

    def forward(self, x):
        # 原始输入 x: [bs, nvars, m_patch_len, m_patch_num]
        bs, nvars, m_patch_len, m_patch_num = x.shape
        
        # 展平所有时间维度，准备提取空间特征
        x = x.permute(0, 1, 3, 2).contiguous() # [bs, nvars, m_patch_num, m_patch_len]
        x = x.view(bs, nvars, -1)              # [bs, nvars, m_patch_num * m_patch_len]
        
        # 映射到 Mamba 的隐层维度
        x = self.W_P_spatial(x)                # [bs, nvars, d_model]
        
        # 此时，让 Mamba 在 nvars (不同变量/通道) 之间进行扫描提取空间依赖！
        for i in range(self.m_layers):
            x = self.mamba_layers[i](x)        # 输出保持 [bs, nvars, d_model]
            
        # 映射回 SST 后续融合模块期待的形状
        x = self.W_Out(x)                      # [bs, nvars, d_model * m_patch_num]
        x = x.view(bs, nvars, m_patch_num, self.d_model) 
        x = x.permute(0, 1, 3, 2)              # 恢复为: [bs, nvars, d_model, m_patch_num]
        
        return x
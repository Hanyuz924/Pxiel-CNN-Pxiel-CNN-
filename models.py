import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import weight_norm

def _kw_ky(kernel_size):
    if isinstance(kernel_size, int):
        return kernel_size, kernel_size
    else:
        assert len(kernel_size) == 2
        return kernel_size[0], kernel_size[1]

class MaskedConv2d_V(nn.Conv2d):
    def __init__(self, in_channels, out_channels, kernel_size, color_condition = True, **kwargs):
        kH, kW = _kw_ky(kernel_size)
        assert kH % 2 == 1 and kW % 2 == 1, "kernel_size must be odd"
        kwargs.setdefault("stride", 1)
        kwargs.setdefault("padding", (kH // 2, kW // 2))
        kwargs.setdefault("bias", True)
        super().__init__(in_channels, out_channels, (kH, kW), **kwargs)

        yc = kH // 2
        xc = kW // 2
        mask = torch.zeros_like(self.weight)
        mask[:, :, :yc, :] = 1 
        self.register_buffer("mask", mask)

    def forward(self, x):
        return F.conv2d(x, self.weight * self.mask, self.bias,
                        self.stride, self.padding, self.dilation, self.groups)
class MaskedConv2d_H(nn.Conv2d):
    def __init__(self, in_channels, out_channels, kernel_size,
                 mask_type="B", color_condition=True, **kwargs):
        assert mask_type in ("A", "B")
        kH, kW = _kw_ky(kernel_size)
        assert kH % 2 == 1 and kW % 2 == 1, "kernel_size must be odd"

        kwargs.setdefault("stride", 1)
        kwargs.setdefault("padding", (kH // 2, kW // 2))
        kwargs.setdefault("bias", True)

        super().__init__(in_channels, out_channels, (kH, kW), **kwargs)

        O, I, _, _ = self.weight.shape
        yc, xc = kH // 2, kW // 2

        mask = torch.zeros_like(self.weight)

        # --- H（水平）空间掩码：只允许“当前行左侧” ---
        mask[:, :, yc, :xc] = 1  # 注意：不包含中心 (yc, xc)

        # --- 中心位置的处理 ---
        if color_condition:
            assert I % 3 == 0 and O % 3 == 0, "in/out channels 必须是 3 的倍数"

            if mask_type == "A":
                C = torch.tensor([[0,0,0],
                                  [1,0,0],
                                  [1,1,0]], dtype=mask.dtype, device=mask.device)
            else:  # "B"
                C = torch.tensor([[1,0,0],
                                  [1,1,0],
                                  [1,1,1]], dtype=mask.dtype, device=mask.device)

            oc_mod = (torch.arange(O, device=mask.device) % 3)[:, None]  # [O,1]
            ic_mod = (torch.arange(I, device=mask.device) % 3)[None, :]  # [1,I]
            center_mask = C[oc_mod, ic_mod]                              # [O,I]
            mask[:, :, yc, xc] = center_mask
        else:
            mask[:, :, yc, xc] = 0 if mask_type == "A" else 1

        self.register_buffer("mask", mask)

    def forward(self, x):
        return F.conv2d(x, self.weight * self.mask, self.bias,
                        self.stride, self.padding, self.dilation, self.groups)


class Gatedlayer(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size,
                 color_condition=True, first_horizontal=False):
        super().__init__()
        # 给所有卷积加 weight norm（含 masked conv & 1x1）
        self.V_preact = weight_norm(MaskedConv2d_V(in_channels, 2*out_channels, kernel_size))
        self.V_out    = weight_norm(nn.Conv2d(out_channels, in_channels, 1))

        mask_type = "A" if first_horizontal else "B"
        self.H_preact = weight_norm(MaskedConv2d_H(in_channels, 2*out_channels, kernel_size,
                                                   mask_type, color_condition))
        self.H_out    = weight_norm(nn.Conv2d(out_channels, in_channels, 1))

        self.v_to_h   = weight_norm(nn.Conv2d(out_channels, 2*out_channels, 1))
    def forward(self, h_in, v_in):
        # --- Vertical stack uses v_in, not h_in ---
        v_u = self.V_preact(v_in)              # [B, 2p, H, W]
        v_f, v_g = v_u.chunk(2, dim=1)
        v_gate = torch.tanh(v_f) * torch.sigmoid(v_g)
        v_out  = v_in + self.V_out(v_gate)     # residual on vertical state

        # --- Horizontal stack uses h_in plus v->h conditioning ---
        u = self.H_preact(h_in) + self.v_to_h(v_gate)   # [B, 2p, H, W]
        f, g = u.chunk(2, dim=1)
        h_gate = torch.tanh(f) * torch.sigmoid(g)
        h_out  = h_in + self.H_out(h_gate)      # residual on horizontal state
        return h_out, v_out

class PixelCNN(nn.Module):
    def __init__(self, in_channels, hidden_channels, kernel_size, total_layers,
                 color_condition=True, classes_per_chan=256):
        super().__init__()
        self.classes_per_chan = classes_per_chan
        blocks = []
        if isinstance(hidden_channels, int):
            p = hidden_channels
            for i in range(total_layers):
                blocks.append(Gatedlayer(in_channels, p, kernel_size,
                                         color_condition=color_condition,
                                         first_horizontal=(i == 0)))
        else:
            assert len(hidden_channels) == total_layers
            for i, p in enumerate(hidden_channels):
                blocks.append(Gatedlayer(in_channels, p, kernel_size,
                                         color_condition=color_condition,
                                         first_horizontal=(i == 0)))
        self.blocks = nn.ModuleList(blocks)
        self.proj = nn.Conv2d(in_channels, 3 * classes_per_chan, kernel_size=1)

    def forward(self, x):
        h = x
        v = x*0   # 或者 nn.Identity()(x).detach()*0，初始化纵向状态为全零
        for i, blk in enumerate(self.blocks):
            h, v = blk(h, v if i > 0 else x)   # 第一层可用 x 作为 v 的起点或用全零
        logits = self.proj(h)                  # [B, 3*256, H, W]
        B, C, H, W = logits.shape
        logits = logits.view(B, 3, self.classes_per_chan, H, W)
        return logits.permute(0, 1, 3, 4, 2)   # [B, 3, H, W, 256]







import torch
from torch import nn
import math


class MaskedConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, mask_type = "B", color_condition = True):
        super().__init__()
        self.mask = torch.ones_like(self.weight)
        center_x = center_y = kernel_size //2 
        self.mask[:, :, center_x+1,:] = 0
        self.mask[:, :, center_x,center_y+1] = 0
        if mask_type == "A":
            self.mask[:, :, center_x, center_y] = 0
        if color_condition:
            assert in_channels % kernel_size ==0 and out_channels % kernel_size ==0
            for c_out in range(out_channels // kernel_size):
                for c_in in range(out_channels // kernel_size):
                    for out_channel in range(3):
                        for in_channel in range(3):
                            if in_channel > out_channel:
                                self.mask[c_in*kernel_size+in_channel, c_out*kernel_size+out_channel, center_x, center_y]
        

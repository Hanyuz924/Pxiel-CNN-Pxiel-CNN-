import torch
import torch.nn as nn
import torch.nn.functional as F


class LSTM_layer(nn.Module):
    def __init__(self, input_size, hidden_size, bias = True):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.W_in = nn.Parameter(torch.empty(4, self.hidden_size, self.input_size))
        self.W_h  = nn.Parameter(torch.empty(4, self.hidden_size, self.hidden_size))
        self.b_in = nn.Parameter(torch.zeros(4, self.hidden_size))
        self.b_h  = nn.Parameter(torch.zeros(4, self.hidden_size))
        self.sigmoid_gate = nn.Sigmoid()
        self.tanh_gate = nn.Tanh()

    def forward(self, x, hx = None, ct =  None):
        H = self.hidden_size
        B ,T , D = x.shape
        device, dtype = x.device, x.dtype
        if hx is None:
            h_t = torch.zeros(B, H, device=device, dtype=dtype)
            c_t = torch.zeros(B, H, device=device, dtype=dtype)
        else:
            h_t, c_t = hx

        y_seq = torch.zeros(B, T, H, device=device, dtype=dtype)
        for t in range(T):
            x_t = x[:,t,:].T.unsqueeze(0) # [1, d, B]
            h_t_s = h_t.T.unsqueeze(0) # [1, H, B]
            gate_out = (self.W_in @ x_t + self.W_h @ h_t_s) # [4, H,B] 
            gate_out = (gate_out+ self.b_in.unsqueeze(-1) + self.b_h.unsqueeze(-1)).permute(0,2,1).contiguous()  # [4, B, H]
            i_t, f_t, g_t, o_t = gate_out.chunk(4, dim=0)
            i_t = self.sigmoid_gate(i_t.squeeze(0))
            f_t = self.sigmoid_gate(f_t.squeeze(0))
            g_t = self.tanh_gate(g_t.squeeze(0))
            o_t = self.sigmoid_gate(o_t.squeeze(0))
            c_t = f_t * c_t + i_t * g_t            # [B, H]
            h_t = o_t * self.tanh_gate(c_t)             # [B, H]
            y_seq[:, t, :] = h_t
        return y_seq, h_t, c_t


class LSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, bias = True):
        super().__init__()
        self.num_layers = num_layers
        blocks = []
        in_size = input_size
        self.hidden_size = hidden_size
        for _ in range(self.num_layers):
            blocks.append(LSTM_layer(in_size, hidden_size, bias))
            in_size = hidden_size
        self.blocks = nn.ModuleList(blocks)
    def forward(self, x, hx=None):
        B, _, _ = x.shape
        H = self.hidden_size
        device, dtype = x.device, x.dtype

        if hx is None:
            h0 = torch.zeros(self.num_layers, B, H, device=device, dtype=dtype)
            c0 = torch.zeros(self.num_layers, B, H, device=device, dtype=dtype)
        else:
            h0, c0 = hx  # expect shapes [num_layers, B, H]

        x_tem = x
        h_list, c_list = [], []

        for l, block in enumerate(self.blocks):
            y_seq, (h_l, c_l) = block(x_tem, (h0[l], c0[l]))
            x_tem = y_seq                 # feed output sequence to next layer
            h_list.append(h_l)
            c_list.append(c_l)

        h_n = torch.stack(h_list, dim=0)  # [num_layers, B, H]
        c_n = torch.stack(c_list, dim=0)  # [num_layers, B, H]
        return x_tem, (h_n, c_n)

    


    







    

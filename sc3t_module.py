

import torch
import torch.nn as nn

class SC3TBlock(nn.Module):
    def __init__(
        self, in_ch, out_ch=None, token_dim=None, n_heads=4,
        mlp_ratio=4.0, dropout=0.0, use_dwconv_fusion=True
    ):
        super().__init__()
        out_ch = out_ch or in_ch
        token_dim = token_dim or in_ch
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.token_dim = token_dim
        self.n_heads = n_heads

        # ---- Local CNN branch
        self.local = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

        # ---- Transformer branch
        self.proj = nn.Conv2d(in_ch, token_dim, 1, 1, bias=False)
        self.norm1 = nn.LayerNorm(token_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=token_dim, num_heads=n_heads, batch_first=True, dropout=dropout
        )
        hidden_dim = int(token_dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(token_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, token_dim),
        )
        self.norm2 = nn.LayerNorm(token_dim)
        self.unproj = nn.Conv2d(token_dim, out_ch, 1, 1, bias=False)

        # Optional DWConv fusion
        if use_dwconv_fusion:
            self.fusion_conv = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False, groups=out_ch)
            self.fusion_bn = nn.BatchNorm2d(out_ch)
            self.fusion_act = nn.SiLU(inplace=True)
        else:
            self.fusion_conv = None

        # ---- Output projection (stabilization)
        self.proj_out = nn.Conv2d(out_ch, out_ch, 1, 1, bias=False)

        # Residual if channels differ
        self.res_conv = nn.Conv2d(in_ch, out_ch, 1, 1, bias=False) if in_ch != out_ch else nn.Identity()

        # ---- Initialization for stability
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x):
        B, C, H, W = x.shape

        # ---- Local CNN path
        local_out = self.local(x)

        # ---- Transformer path
        t = self.proj(x)
        B, D, Ht, Wt = t.shape
        tokens = t.flatten(2).transpose(1, 2)  # (B, N, D)

        tokens = tokens + self.attn(self.norm1(tokens), self.norm1(tokens), self.norm1(tokens))[0]
        tokens = tokens + self.ffn(self.norm2(tokens))

        t_out = self.unproj(tokens.transpose(1, 2).reshape(B, D, Ht, Wt))

        # ---- Fusion
        fused = local_out + t_out
        if self.fusion_conv is not None:
            fused = self.fusion_conv(fused)
            fused = self.fusion_bn(fused)
            fused = self.fusion_act(fused)

        # ---- Final projection and residual
        fused = self.proj_out(fused)
        out = fused + self.res_conv(x)
        return out

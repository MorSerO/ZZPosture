"""Flash v2: ViT-B/16 encoder (MAE-compatible names) + ViTPose-style deconvolution heatmap head."""
from __future__ import annotations
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import POINTS


def sincos_2d(grid_h, grid_w, dim):
    """Same layout as MAE get_2d_sincos_pos_embed: [w-half (sin,cos), h-half (sin,cos)]."""
    def one_d(d, pos):
        omega = 1.0 / 10000 ** (np.arange(d // 2, dtype=np.float64) / (d / 2.0))
        out = np.einsum('m,d->md', pos.reshape(-1), omega)
        return np.concatenate([np.sin(out), np.cos(out)], axis=1)
    gh = np.arange(grid_h, dtype=np.float32); gw = np.arange(grid_w, dtype=np.float32)
    grid = np.meshgrid(gw, gh)  # grid[0] varies along w, as in MAE
    emb = np.concatenate([one_d(dim // 2, grid[0]), one_d(dim // 2, grid[1])], axis=1)
    return torch.from_numpy(emb).float()


class DropPath(nn.Module):
    def __init__(self, p):
        super().__init__(); self.p = p

    def forward(self, x):
        if not self.training or self.p == 0:
            return x
        keep = 1 - self.p
        mask = x.new_empty(x.shape[0], *([1] * (x.ndim - 1))).bernoulli_(keep)
        return x * mask / keep


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__(); self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3); self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(b, n, d))


class Mlp(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__(); self.fc1 = nn.Linear(dim, hidden); self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, dim, heads, drop_path):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6); self.attn = Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6); self.mlp = Mlp(dim, dim * 4)
        self.drop_path = DropPath(drop_path)

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        return x + self.drop_path(self.mlp(self.norm2(x)))


class PatchEmbed(nn.Module):
    def __init__(self, patch, dim):
        super().__init__(); self.proj = nn.Conv2d(3, dim, patch, patch)

    def forward(self, x):
        return self.proj(x)


class Flash(nn.Module):
    def __init__(self, input_hw=(384, 288), patch=16, dim=768, layers=12, heads=12,
                 drop_path=0.2, head_channels=256, points=POINTS):
        super().__init__()
        self.input_hw = tuple(input_hw); self.patch = patch; self.dim = dim
        self.grid = (input_hw[0] // patch, input_hw[1] // patch)
        self.patch_embed = PatchEmbed(patch, dim)
        self.pos_embed = nn.Parameter(sincos_2d(*self.grid, dim)[None])
        rates = [drop_path * i / max(1, layers - 1) for i in range(layers)]
        self.blocks = nn.ModuleList([Block(dim, heads, r) for r in rates])
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        c = head_channels
        self.head = nn.Sequential(
            nn.ConvTranspose2d(dim, c, 4, 2, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(c, c, 4, 2, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
            nn.Conv2d(c, points, 1))
        self.checkpointing = False
        self._init_fresh()

    def _init_fresh(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)
        for m in self.head.modules():
            if isinstance(m, nn.ConvTranspose2d):
                nn.init.normal_(m.weight, std=0.001)
            elif isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.001); nn.init.zeros_(m.bias)
        w = self.patch_embed.proj.weight
        nn.init.xavier_uniform_(w.view(w.shape[0], -1)); nn.init.zeros_(self.patch_embed.proj.bias)

    def heatmap_hw(self):
        return self.grid[0] * 4, self.grid[1] * 4

    def forward(self, x, return_features=False):
        """Heatmaps (B,69,H,W); with return_features also the 256-channel map before the last 1x1 layer."""
        b = x.shape[0]
        x = self.patch_embed(x).flatten(2).transpose(1, 2) + self.pos_embed
        for block in self.blocks:
            if self.checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        x = self.norm(x).transpose(1, 2).reshape(b, self.dim, *self.grid)
        if not return_features:
            return self.head(x)
        features = self.head[:-1](x)
        return self.head[-1](features), features


def build(config):
    m = config['model']
    return Flash(m['input_hw'], m['patch'], m['dim'], m['layers'], m['heads'], m['drop_path'], m['head_channels'])


def load_mae(model, path):
    """Load MAE pretrain weights into the encoder. Every encoder tensor must be found with the exact shape."""
    raw = torch.load(str(path), map_location='cpu', weights_only=True)
    state = raw.get('model', raw)
    own = model.state_dict()
    wanted = [k for k in own if k.startswith(('patch_embed.', 'blocks.', 'norm.'))]
    loaded = {}
    for key in wanted:
        if key not in state:
            raise ValueError('MAE checkpoint lacks ' + key)
        if tuple(state[key].shape) != tuple(own[key].shape):
            raise ValueError(f'Shape mismatch for {key}: {tuple(state[key].shape)} vs {tuple(own[key].shape)}')
        loaded[key] = state[key].float()
    extra = sorted({k.split('.')[1] for k in state if k.startswith('blocks.')} - {str(i) for i in range(len(model.blocks))})
    if extra:
        raise ValueError('MAE checkpoint has more blocks than the model')
    model.load_state_dict(loaded, strict=False)
    # MAE uses fixed 2D sin-cos position embeddings without the class token; ours is the same formula on a 24x18 grid.
    return {'tensors': len(loaded), 'parameters': int(sum(v.numel() for v in loaded.values()))}


def layer_id(name, layers):
    if name.startswith(('patch_embed.', 'pos_embed')):
        return 0
    if name.startswith('blocks.'):
        return int(name.split('.')[1]) + 1
    return layers + 1


def param_groups(model, lr, weight_decay, layer_decay):
    """AdamW groups with layer-wise learning-rate decay; no weight decay on norms, biases and position embedding."""
    layers = len(model.blocks); groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        lid = layer_id(name, layers)
        no_decay = p.ndim == 1 or name == 'pos_embed'
        key = (lid, no_decay)
        if key not in groups:
            scale = layer_decay ** (layers + 1 - lid)
            groups[key] = {'params': [], 'lr_scale': scale, 'weight_decay': 0.0 if no_decay else weight_decay, 'lr': lr * scale}
        groups[key]['params'].append(p)
    return list(groups.values())


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())

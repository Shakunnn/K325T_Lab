"""训练两层字符模型，导出 DDR3 镜像，并与整数参考逐位置核对。"""
import argparse
import json
import math
from pathlib import Path
import zlib

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from reference import IntegerGPT, generate

D, T, H, FF, V = 64, 64, 2, 256, 128
ROOT = Path(__file__).resolve().parent


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(D, eps=2**-16, elementwise_affine=False)
        self.ln2 = nn.LayerNorm(D, eps=2**-16, elementwise_affine=False)
        self.q = nn.Linear(D, D, bias=False)
        self.k = nn.Linear(D, D, bias=False)
        self.v = nn.Linear(D, D, bias=False)
        self.o = nn.Linear(D, D, bias=False)
        self.up = nn.Linear(D, FF, bias=False)
        self.down = nn.Linear(FF, D, bias=False)

    def forward(self, x):
        b, t, d = x.shape
        h = self.ln1(x)
        def split_heads(projection):
            return projection(h).view(b, t, H, d // H).transpose(1, 2)
        q, k, v = [split_heads(p) for p in (self.q, self.k, self.v)]
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(a.transpose(1, 2).reshape(b, t, d))
        return x + self.down(F.relu(self.up(self.ln2(x))))


class TinyGPT(nn.Module):
    def __init__(self, n_chars):
        super().__init__()
        self.n_chars = n_chars
        self.tok = nn.Embedding(V, D)
        self.pos = nn.Embedding(T, D)
        self.blocks = nn.ModuleList([Block(), Block()])
        self.norm = nn.LayerNorm(D, eps=2**-16, elementwise_affine=False)
        self.head = nn.Linear(D, V, bias=False)
        for p in self.parameters():
            nn.init.normal_(p, std=0.025)

    def forward(self, ids):
        x = self.tok(ids) + self.pos(torch.arange(ids.size(1), device=ids.device))
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))[..., :self.n_chars]


def export(model, chars, folder):
    folder.mkdir(exist_ok=True, parents=True)
    buf = bytearray()
    entries = {}
    fp = {}
    for name, p in model.named_parameters():
        key = name.removesuffix('.weight')
        w = p.detach().cpu().numpy()
        fp[key] = w
        frac = math.floor(math.log2(127 / max(float(abs(w).max()), 1e-12)))
        q = np.clip(np.rint(w * (2.0 ** frac)), -127, 127).astype(np.int8)
        # 每个张量独立按 4 KiB 对齐，矩阵按 [输出行, 输入列] 保存。
        buf.extend(bytes((-len(buf)) % 4096))
        entries[key] = dict(offset=len(buf), shape=list(q.shape), nbytes=q.size,
                            frac=frac)
        buf.extend(q.tobytes(order='C'))
    (folder / 'weights.bin').write_bytes(buf)
    np.savez(folder / 'float.npz', **fp)
    # 离线生成 Softmax 指数表，推理时仅通过下标查表。
    lut = np.rint(32768 * np.exp(-np.arange(385) / 32)).astype('<u2')
    (folder / 'exp.bin').write_bytes(lut.tobytes())
    meta = dict(chars=chars, layers=2, dim=D, heads=H, context=T, ff=FF, vocab_slots=V,
                weights_crc32=f'{zlib.crc32(buf):08x}', weights_bytes=len(buf),
                lut_crc32=f'{zlib.crc32(lut.tobytes()):08x}', tensors=entries)
    (folder / 'layout.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                         encoding='utf-8')


@torch.no_grad()
def compare(model, ids, folder, prompt):
    model.eval()
    fixed = IntegerGPT(folder)
    # 两边始终喂入同一个已知前缀，隔离首个不同字符的连锁影响。
    v = ids[:T]
    logits = model(v[None])[0]
    greedy = logits.argmax(-1).tolist()
    q_greedy = [fixed.step(i) for i in v.tolist()]
    agree = sum(i == j for i, j in zip(greedy, q_greedy))
    print(f'Same-input top-1 agreement: {agree}/{len(v)} (training excerpt only)')
    n = min(14, T - len(prompt))
    ids = [fixed.chars.index(c) for c in prompt]
    for _ in range(n):
        ids.append(int(model(torch.tensor([ids]))[0, -1].argmax()))
    print('FP32: ', ''.join(fixed.chars[i] for i in ids))
    print('INT:  ', generate(IntegerGPT(folder), prompt, n))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--corpus', type=Path, default=ROOT / 'corpus.txt')
    parser.add_argument('--out', type=Path, default=ROOT / 'run')
    parser.add_argument('--updates', type=int, default=320)
    parser.add_argument('--prompt', default='西安')
    args = parser.parse_args()
    torch.manual_seed(7)
    torch.set_num_threads(1)
    text = args.corpus.read_text(encoding='utf-8-sig')
    chars = ''.join(sorted(set(text)))
    if len(text) < T+1 or not 2 <= len(chars) <= V:
        parser.error('语料至少 65 个字符，含换行在内共 2～128 个不同字符。')
    if not 1 <= len(args.prompt) <= T or set(args.prompt) - set(chars):
        parser.error('提示词需包含 1～64 个语料内的字符。')
    if args.updates < 1:
        parser.error('训练步数需为正数。')
    ids = torch.tensor([chars.index(c) for c in text], dtype=torch.long)
    model = TinyGPT(len(chars))
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    print(f'Parameters: {sum(p.numel() for p in model.parameters())}, characters: {len(chars)}')
    for i in range(args.updates):
        starts = torch.randint(len(text), (8, 1))
        batch = ids[(starts + torch.arange(T+1)) % len(text)]
        pred = model(batch[:, :-1])
        loss = F.cross_entropy(pred.flatten(0, 1), batch[:, 1:].flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if i == 0 or (i+1) % 80 == 0 or i+1 == args.updates:
            print(f'update {i+1:4d} | train loss {loss.item():.5f}')
    export(model, chars, args.out)
    compare(model, ids, args.out, args.prompt)


if __name__ == '__main__':
    main()

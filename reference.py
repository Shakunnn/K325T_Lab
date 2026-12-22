"""只需 NumPy 的整数推理。按字符更新 KV，可将一个位置的中间值导出。"""
import argparse
import json
from math import isqrt
from pathlib import Path
import zlib

import numpy as np

ROOT = Path(__file__).resolve().parent


def div_near(a, b):
    """正分母，最近整数，恰好半格时往远离 0 的方向取整。"""
    return np.sign(a) * ((np.abs(a) + b // 2) // b)


def rescale(x, f_in, f_out):
    s = f_in - f_out
    return div_near(x, 1 << s) if s > 0 else x << (-s)


def sat8(x):
    return np.clip(x, -127, 127)


def sat16(x):
    return np.clip(x, -32768, 32767)


def ln(x):
    # 输入为 INT16、8 位小数。64 维求均值，epsilon = 1/65536。
    d = x - div_near(x.sum(), 64)
    variance = int(div_near(d @ d, 64)) + 1
    denom = isqrt(variance << 12)  # 额外保留 6 位精度
    return sat8(div_near(d * (32 * 64), denom))  # INT8、5 位小数


class IntegerGPT:
    def __init__(self, folder):
        folder = Path(folder)
        meta = json.loads((folder / 'layout.json').read_text(encoding='utf-8'))
        raw = (folder / 'weights.bin').read_bytes()
        lut = (folder / 'exp.bin').read_bytes()
        if (len(raw) != meta['weights_bytes'] or f'{zlib.crc32(raw):08x}' != meta['weights_crc32']
                or len(lut) != 770 or f'{zlib.crc32(lut):08x}' != meta['lut_crc32']):
            raise ValueError('权重或查找表长度、校验值不匹配。')
        self.exp = np.frombuffer(lut, dtype='<u2').astype(np.int64)
        self.chars, self.w, self.frac = meta['chars'], {}, {}
        for key, item in meta['tensors'].items():
            a = np.frombuffer(raw, dtype=np.int8, count=item['nbytes'], offset=item['offset'])
            # 在 CPU 上用 int64 模拟宽中间结果，各阶段显式截位/饱和。
            self.w[key] = a.reshape(item['shape']).astype(np.int64)
            self.frac[key] = item['frac']
        self.reset()

    def reset(self):
        self.t = 0
        # 用 int64 容器避免 NumPy 窄位乘法回绕。每个有效值可用 1 字节存储。
        self.k = np.zeros((2, 2, 64, 32), dtype=np.int64)
        self.v = np.zeros_like(self.k)

    def embed(self, key, i):
        return rescale(self.w[key][i], self.frac[key], 8)

    def linear(self, key, x, f_in, f_out):
        acc = self.w[key] @ x
        y = rescale(acc, self.frac[key] + f_in, f_out)
        return sat16(y) if f_out == 8 else sat8(y)

    def step(self, token_id, trace=None):
        t = self.t
        if not 0 <= t < 64 or not 0 <= token_id < len(self.chars):
            raise ValueError('位置或字符 ID 越界。')
        def save(name, val):
            if trace is not None:
                trace[name] = np.asarray(val).tolist()

        x = sat16(self.embed('tok', token_id) + self.embed('pos', t))
        save('embedding', x)
        for i in range(2):
            root = f'blocks.{i}.'
            n = ln(x)
            save(root+'ln1', n)
            if trace is not None:
                save(root+'q_acc', self.w[root+'q'] @ n)
            q, k, v = [self.linear(root+s, n, 5, 4).reshape(2, 32) for s in 'qkv']
            for key, val in zip('qkv', (q, k, v)):
                save(root+key, val)
            self.k[i, :, t] = k
            self.v[i, :, t] = v
            scores = (self.k[i, :, :t+1] * q[:, None, :]).sum(axis=-1)
            delta = scores.max(axis=1, keepdims=True) - scores
            # 2^20 * 32 / (2^8 * sqrt(32)) 约等于 23170。
            indices = np.minimum(384, (delta * 23170 + (1 << 19)) >> 20)
            e = self.exp[indices]
            denom = e.sum(axis=1, keepdims=True)
            num = (e[:, :, None] * self.v[i, :, :t+1]).sum(axis=1)
            a = sat8(div_near(num, denom)).reshape(64)
            save(root+'scores_raw', scores)
            save(root+'softmax_num', e)
            save(root+'softmax_den', denom)
            save(root+'attention', a)
            x = sat16(x + self.linear(root+'o', a, 4, 8))
            save(root+'residual1', x)
            b = ln(x)
            save(root+'ln2', b)
            h = np.maximum(0, self.linear(root+'up', b, 5, 4))
            save(root+'relu', h)
            x = sat16(x + self.linear(root+'down', h, 4, 8))
            save(root+'residual2', x)
        # 全输出层使用同一缩放因子，argmax 直接比较累加值，屏蔽空槽。
        logits = (self.w['head'] @ ln(x))[:len(self.chars)]
        save('logits_raw', logits)
        self.t += 1
        return int(np.argmax(logits))


def generate(model, prompt, steps, trace=None):
    if not prompt or steps < 0 or len(prompt) + steps > 64:
        raise ValueError('首版要求提示词非空、生成长度非负，总长度最多 64 个字符。')
    if set(prompt) - set(model.chars):
        raise ValueError(f'词表外字符 {sorted(set(prompt)-set(model.chars))}。请换用语料中的字符。')
    model.reset()
    for i, c in enumerate(prompt):
        nxt = model.step(model.chars.index(c), trace if i == len(prompt)-1 else None)
    text = prompt
    for j in range(steps):
        text += model.chars[nxt]
        if j+1 < steps:
            nxt = model.step(nxt)
    return text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=Path, default=ROOT / 'demo')
    parser.add_argument('--prompt', default='西安')
    parser.add_argument('--steps', type=int, default=14)
    parser.add_argument('--trace', type=Path, help='导出提示词最后一个位置的中间值 JSON')
    args = parser.parse_args()
    m = IntegerGPT(args.model)
    trace = {}
    try:
        print(generate(m, args.prompt, args.steps, trace))
    except ValueError as err:
        parser.error(str(err))
    if args.trace:
        args.trace.write_text(json.dumps(trace, ensure_ascii=False, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()

"""用整段浮点前向独立检查逐字整数前向，不依赖 PyTorch。"""
import argparse
from pathlib import Path
import numpy as np
from reference import ROOT, IntegerGPT, generate


def fp32(model_dir, ids, valid):
    with np.load(model_dir / 'float.npz', allow_pickle=False) as f:
        w = {k: f[k] for k in f.files}
    def norm(x):
        d = x - x.mean(axis=-1, keepdims=True)
        return d / np.sqrt((d*d).mean(axis=-1, keepdims=True) + np.float32(2**-16))
    t = len(ids)
    x = w['tok'][ids] + w['pos'][:t]
    for i in range(2):
        name = f'blocks.{i}.'
        n = norm(x)
        q,k,v = [(n @ w[name+s].T).reshape(t, 2, 32).transpose(1,0,2) for s in 'qkv']
        scores = q @ k.transpose(0, 2, 1) / np.float32(32**0.5)
        scores[:, np.triu(np.ones((t,t), dtype=bool), 1)] = -np.inf
        e = np.exp(scores - scores.max(-1, keepdims=True))
        a = (e / e.sum(-1, keepdims=True)) @ v
        x += a.transpose(1,0,2).reshape(t,64) @ w[name+'o'].T
        x += np.maximum(0, norm(x) @ w[name+'up'].T) @ w[name+'down'].T
    return (norm(x) @ w['head'].T)[:, :valid]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', type=Path, default=ROOT / 'demo')
    p.add_argument('--corpus', type=Path, default=ROOT / 'corpus.txt')
    args = p.parse_args()
    m = IntegerGPT(args.model)
    s = args.corpus.read_text(encoding='utf-8-sig')[:64]
    if not s or set(s)-set(m.chars):
        p.error('请使用对应词表中的非空文本。')
    ids = [m.chars.index(c) for c in s]
    f = fp32(args.model, ids, len(m.chars))
    traces = []
    for c in ids:
        trace = {}
        m.step(c, trace)
        traces.append(trace['logits_raw'])
    q = np.array(traces) / (2.0 ** (m.frac['head'] + 5))
    same = f.argmax(-1) == q.argmax(-1)
    print(f'Same-input top-1 agreement: {same.sum()}/{len(s)}')
    print(f'Mean absolute logit error: {abs(f-q).mean():.6f}')
    print('Mismatch positions (0-based):', np.flatnonzero(~same).tolist())
    if args.model.resolve() == (ROOT / 'demo').resolve():
        trace = {}
        result = generate(m, '西安', 14, trace)
        assert result == '西安的清晨，城墙边传来一阵车铃声'
        assert trace['blocks.0.q_acc'][:4] == [-52038, 17822, -18934, 9002]
        print('Bundled example PASS:', result)


if __name__ == '__main__':
    main()

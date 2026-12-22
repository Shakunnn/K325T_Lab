"""对真实 Q 投影、符号边界和随机矩阵生成六组仿真数据。"""
from pathlib import Path
import argparse
import numpy as np
from reference import IntegerGPT, generate, ROOT


def lines(path, data):
    with path.open('w', encoding='ascii') as f:
        for row in data:
            f.write(row.tobytes()[::-1].hex() + '\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=Path, default=ROOT / 'demo')
    parser.add_argument('--prompt', default='西安')
    args = parser.parse_args()
    model = IntegerGPT(args.model)
    trace = {}
    generate(model, args.prompt, 0, trace)
    rng = np.random.default_rng(325)
    xs = rng.integers(-128, 128, size=(6, 64), dtype=np.int8)
    ws = rng.integers(-128, 128, size=(6, 64, 64), dtype=np.int8)
    xs[0] = trace['blocks.0.ln1']
    ws[0] = model.w['blocks.0.q']
    xs[1].fill(0)
    xs[2].fill(-128)
    ws[2].fill(-128)
    xs[3].fill(-128)
    ws[3].fill(127)
    # 使用 Python 任意精度整数独立求和，避免测试基准自身发生 int8 回绕。
    ys = np.array([[sum(int(a)*int(b) for a,b in zip(x, row)) for row in w]
                   for x,w in zip(xs,ws)], dtype='<i4')
    assert ys[0].tolist() == trace['blocks.0.q_acc']
    lines(ROOT / 'sim/x.mem', xs)
    lines(ROOT / 'sim/w.mem', ws.reshape(-1, 32))
    lines(ROOT / 'sim/y.mem', ys.reshape(-1, 1))
    print('First 4 expected Q accumulators:', ys[0, :4].tolist())


if __name__ == '__main__':
    main()

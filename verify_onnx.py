"""检查 docs/model.onnx 和 PyTorch 的 out/best.pt 输出是否一致。不训练，不改模型。
python verify_onnx.py --cases 某目录/cases.json

1. logits：PyTorch 用原长输入，ONNX 用补齐到 96 的输入，比最后一个字的输出
2. 整首诗：两边用同一串随机数、同一套采样（与 write_poem 相同，只把 multinomial 换成按累积概率反查），
   看写出的诗是否逐字相同。结果存进 cases.json，给网页 JS 的 Node 测试再对一遍。"""
import argparse, json, pathlib, random, numpy as np, onnxruntime as ort, torch
from model import BLOCK, PAD, EOS, UNK, load_vocab
from export_onnx import load

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="out/best.pt")
ap.add_argument("--onnx", default="docs/model.onnx")
ap.add_argument("--cases", default="", help="把整首诗的测试用例存到这里")
a = ap.parse_args()
torch.set_num_threads(2)
vocab, stoi = load_vocab(); m = load(a.model)
so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
sess = ort.InferenceSession(a.onnx, so, providers=["CPUExecutionProvider"])


@torch.no_grad()
def pt_logits(ids):
    return m(torch.tensor([ids]))[0, -1].numpy()


def onnx_logits(ids):
    x = np.full((1, BLOCK), PAD, dtype=np.int64); x[0, :len(ids)] = ids
    return sess.run(["logits"], {"ids": x, "last": np.array([len(ids) - 1], dtype=np.int64)})[0][0]


# 1. logits：验证集里的真诗截到不同长度
rng = random.Random(0)
rows = pathlib.Path("data/val.txt").read_text(encoding="utf-8").splitlines()
diff, top1, top40 = 0.0, 0, 0
N = 60
for r in rng.sample(rows, N):
    ids = [stoi.get(c, UNK) for c in r][:BLOCK - 1]
    ids = ids[:rng.randint(1, len(ids))]
    p, o = pt_logits(ids), onnx_logits(ids)
    diff = max(diff, float(np.abs(p - o).max()))
    top1 += p.argmax() == o.argmax()
    top40 += set(np.argsort(p)[-40:]) == set(np.argsort(o)[-40:])
print(f"logits：{N} 个输入，最大绝对误差 {diff:.2e}，最高分的字一致 {top1}/{N}，前 40 个字集合一致 {top40}/{N}")


# 2. 整首诗
def ref_poem(logits_fn, title, kind, temp, head, rep, us):
    ids = [stoi.get(c, UNK) for c in f"【{kind}】{title}|"]
    start, line, new_line, k = len(ids), 0, True, 0
    while len(ids) < BLOCK:
        if new_line and line < len(head):
            nxt = stoi[head[line]]
        else:
            l = logits_fn(ids).astype(np.float64)
            if rep: l[[i for i in set(ids[start:]) if vocab[i] not in "，。"]] -= rep
            l = l / temp
            l[[PAD, UNK]] = -np.inf
            l[l < np.sort(l)[-40]] = -np.inf
            c = np.cumsum(np.exp(l - l.max()))
            nxt = int(np.searchsorted(c, us[k] * c[-1], side="right")); k += 1
        if nxt == EOS: break
        ids.append(nxt)
        new_line = vocab[nxt] in "，。"
        line += new_line
    return "".join(vocab[i] for i in ids[start:])


specs = [("春夜", "七绝", 0.8, "", 1.0), ("送别", "五绝", 0.8, "", 1.0), ("登楼", "五律", 0.8, "", 1.0),
         ("秋思", "七律", 0.8, "", 1.0), ("雪", "五绝", 0.8, "", 0.0), ("江上", "七绝", 1.2, "", 1.0),
         ("月夜", "七绝", 0.5, "", 1.0), ("新年", "五绝", 0.8, "春夏秋冬", 1.0),
         ("怀古", "七律", 0.8, "山高水长风清月白", 1.0), ("咖啡", "七绝", 0.8, "", 1.0)]
cases, same = [], 0
for n, (title, kind, temp, head, rep) in enumerate(specs):
    us = np.random.default_rng(n).random(BLOCK).tolist()
    p = ref_poem(pt_logits, title, kind, temp, head, rep, us)
    o = ref_poem(onnx_logits, title, kind, temp, head, rep, us)
    same += p == o
    if p != o: print(f"  不一致：{title} {kind}\n    PyTorch {p}\n    ONNX    {o}")
    cases.append(dict(title=title, kind=kind, temp=temp, head=head, rep=rep, us=us, expect=p))
print(f"整首诗：{len(specs)} 首，PyTorch 与 ONNX 逐字相同 {same}/{len(specs)}")
print("例：", cases[0]["expect"])
if a.cases: pathlib.Path(a.cases).write_text(json.dumps(cases, ensure_ascii=False), encoding="utf-8")

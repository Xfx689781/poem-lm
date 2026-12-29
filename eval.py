"""给模型打分：python eval.py --model out/best.pt
固定标题和随机种子，方便不同模型公平比较。需要 pip install pypinyin"""
import argparse, pathlib, re, torch
from pypinyin import pinyin, Style
from model import *

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="out/best.pt")
ap.add_argument("--show", type=int, default=6, help="展示几首")
a = ap.parse_args()
TITLES = "春夜 送别 江上 秋思 登楼 山居 怀古 边塞 月夜 早行 访友 听琴 落花 雪 柳 寒食 渔父 宫词 旅宿 赠僧".split()
SHAPE = {"五绝": (5, 4), "七绝": (7, 4), "五律": (5, 8), "七律": (7, 8)}
dev, (vocab, stoi) = device(), load_vocab()
s = torch.load(a.model, map_location=dev)
m = GPT(**s["cfg"]).to(dev); m.load_state_dict(s["model"]); m.eval()
rows = lambda n: pathlib.Path(f"data/{n}.txt").read_text(encoding="utf-8").splitlines()
split = lambda p: [x for x in re.split("[，。]", p) if x]
grams = {l[i:i + 5] for r in rows("train") for l in split(r.split("|")[1]) for i in range(len(l) - 4)}
final = lambda c: pinyin(c, style=Style.FINALS, strict=False)[0][0].lstrip("iuüv") or "i"


@torch.no_grad()
def val_loss():
    data = sorted(([stoi.get(c, UNK) for c in l] + [EOS] for l in rows("val")), key=len); tot = n = 0
    for i in range(0, len(data), 128):
        g = data[i:i + 128]; t = torch.full((len(g), max(map(len, g))), PAD)
        for r, d in enumerate(g): t[r, :len(d)] = torch.tensor(d)
        t = t.to(dev); y = t[:, 1:]; k = (y != PAD).sum().item(); tot += m(t[:, :-1], y).item() * k; n += k
    return tot / n


def score(items):
    ok = rhyme = copy = 0; rep = 0.0
    for kind, p in items:
        L = split(p); w, n = SHAPE[kind]; good = len(L) == n and all(len(x) == w for x in L); ok += good
        if good: rhyme += len({final(x[-1]) for x in L[1::2]}) == 1
        text = "".join(L); rep += 1 - len(set(text)) / max(len(text), 1)
        copy += any(l[i:i + 5] in grams for l in L for i in range(len(l) - 4))
    N = len(items)
    return [ok / N, rhyme / max(ok, 1), rep / N, copy / N]


torch.manual_seed(0)
poems = [(k, t, write_poem(m, vocab, stoi, t, k)) for t in TITLES for k in SHAPE]
mine = score([(k, p) for k, _, p in poems])
real = score([(r[1:3], r.split("|")[1]) for r in rows("val")])
print(f"验证 loss：{val_loss():.3f}")
print("指标 | 模型 | 真唐诗（参考）")
for name, x, y in zip(["格式正确率", "押韵率（现代拼音，近似，只算格式正确的）", "重复字比例", "含有与训练集相同的连续 5 字"], mine, real):
    print(f"{name} | {x:.0%} | {y:.0%}")
print("\n样例：")
for k, t, p in poems[::max(1, len(poems) // max(a.show, 1) + 1)][:a.show]: print(f"【{k}】{t}｜{p}")

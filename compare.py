"""比 eval.py 写更多诗，减少偶然性。不改 eval.py，也不训练。
python compare.py --model out/best.pt --rep 1.0 --n 100 --seed 0"""
import argparse, pathlib, re, torch
from pypinyin import pinyin, Style
from model import *

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="out/best.pt")
ap.add_argument("--rep", type=float, default=0.0)
ap.add_argument("--n", type=int, default=100, help="每种体裁写几首")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--save", default="", help="把诗存到这个文件")
ap.add_argument("--rhyme-prob", action="store_true", help="另测“同韵概率”，与写诗的随机性无关")
a = ap.parse_args()
# 标题、体裁和算法与 eval.py 相同
TITLES = "春夜 送别 江上 秋思 登楼 山居 怀古 边塞 月夜 早行 访友 听琴 落花 雪 柳 寒食 渔父 宫词 旅宿 赠僧".split()
SHAPE = {"五绝": (5, 4), "七绝": (7, 4), "五律": (5, 8), "七律": (7, 8)}
dev, (vocab, stoi) = device(), load_vocab()
s = torch.load(a.model, map_location=dev, weights_only=True)
m = GPT(**s["cfg"]).to(dev); m.load_state_dict(s["model"]); m.eval()
rows = lambda n: pathlib.Path(f"data/{n}.txt").read_text(encoding="utf-8").splitlines()
split = lambda p: [x for x in re.split("[，。]", p) if x]
grams = {l[i:i + 5] for r in rows("train") for l in split(r.split("|")[1]) for i in range(len(l) - 4)}
final = lambda c: pinyin(c, style=Style.FINALS, strict=False)[0][0].lstrip("iuüv") or "i"

torch.manual_seed(a.seed)
print(f"模型 {a.model}  rep {a.rep}  种子 {a.seed}")
allp, tot = [], dict(good=0, copy=0, rep=0.0)
for kind, (w, n) in SHAPE.items():
    good = rhyme = 0
    for j in range(a.n):
        t = TITLES[j % len(TITLES)]; p = write_poem(m, vocab, stoi, t, kind, rep=a.rep); L = split(p); text = "".join(L)
        allp.append(f"【{kind}】{t}|{p}")
        ok = len(L) == n and all(len(x) == w for x in L); good += ok
        if ok: rhyme += len({final(x[-1]) for x in L[1::2]}) == 1
        tot["rep"] += 1 - len(set(text)) / max(len(text), 1)
        tot["copy"] += any(l[i:i + 5] in grams for l in L for i in range(len(l) - 4))
    tot["good"] += good
    print(f"{kind}：格式正确 {good}/{a.n}，押韵 {rhyme}/{good}")
N = len(allp)
print(f"合计：格式 {tot['good']}/{N}，重复字 {tot['rep'] / N:.1%}，抄袭 {int(tot['copy'])}/{N}")
if a.save:
    f = pathlib.Path(a.save); f.parent.mkdir(parents=True, exist_ok=True); f.write_text("\n".join(allp) + "\n", encoding="utf-8")

if a.rhyme_prob:  # 验证集前 600 首：写到第 4、6、8 句末字时，模型给“与第 2 句末字同韵”的字多少概率
    fin = [final(c) if len(c) == 1 and c not in "，。|【】" else "" for c in vocab]; ps, real = [], []
    with torch.no_grad():
        for r in rows("val")[:600]:
            ids = [stoi.get(c, UNK) for c in r]; st = r.index("|") + 1; w, n = SHAPE[r[1:3]]
            pr = m(torch.tensor([ids], device=dev))[0].float().softmax(-1).cpu(); end = lambda k: st + k * (w + 1) - 2
            same = torch.tensor([f == final(r[end(2)]) for f in fin])
            for k in range(4, n + 1, 2): ps.append(pr[end(k) - 1][same].sum().item()); real.append(final(r[end(k)]) == final(r[end(2)]))
    print(f"同韵概率：模型 {sum(ps) / len(ps):.1%}，真唐诗 {sum(real) / len(real):.1%}")

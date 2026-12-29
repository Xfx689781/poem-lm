"""写诗：
  python poem.py --title 春夜 --kind 七绝
  python poem.py --head 春夏秋冬 --kind 五绝      （藏头诗）"""
import argparse, torch
from model import *

ap = argparse.ArgumentParser()
ap.add_argument("--title", default="春夜")
ap.add_argument("--kind", default="七绝", choices=["五绝", "七绝", "五律", "七律"])
ap.add_argument("--head", default="", help="藏头诗的字，绝句最多 4 个，律诗最多 8 个")
ap.add_argument("--temp", type=float, default=0.8, help="越低越稳，越高越野")
ap.add_argument("--rep", type=float, default=0.0, help="少重复用字：给用过的字减多少分，0 不减，可试 1.0")
ap.add_argument("-n", type=int, default=3, help="写几首")
ap.add_argument("--model", default="out/best.pt")
a = ap.parse_args()
s = torch.load(a.model, map_location="cpu")
vocab, stoi = load_vocab()
m = GPT(**s["cfg"]); m.load_state_dict(s["model"])
for _ in range(a.n):
    p = write_poem(m, vocab, stoi, a.title, a.kind, a.temp, head=a.head, rep=a.rep)
    print(f"\n《{a.title}》\n" + p.replace("。", "。\n").rstrip())

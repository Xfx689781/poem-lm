"""训练：python train.py
中断后再运行同样的命令会接着练；--fresh 从头开始；--check 只做“背 20 首诗”的测试。"""
import argparse, math, pathlib, random, time, torch
from model import *

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=15)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--dim", type=int, default=256, help="模型宽度，要能被头数整除")
ap.add_argument("--layers", type=int, default=4)
ap.add_argument("--heads", type=int, default=4)
ap.add_argument("--drop", type=float, default=0.2)
ap.add_argument("--pos", choices=["abs", "body"], default="abs", help="位置编号：abs 从标题数起，body 从正文数起")
ap.add_argument("--minutes", type=float, default=1e9, help="最多练几分钟，到时间存档退出")
ap.add_argument("--out", default="out")
ap.add_argument("--fresh", action="store_true")
ap.add_argument("--check", action="store_true")
a = ap.parse_args()

torch.manual_seed(42)
dev, (vocab, stoi) = device(), load_vocab()
out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
read = lambda n: [[stoi.get(c, UNK) for c in l] + [EOS]
                  for l in pathlib.Path(f"data/{n}.txt").read_text(encoding="utf-8").splitlines()]
train, val = read("train"), read("val")
bar = stoi["|"] if a.pos == "body" else None


def batches(data, size, rng=None):
    """长度相近的诗放一起，少浪费算力在补齐上。"""
    order = sorted(range(len(data)), key=lambda i: (len(data[i]), rng.random() if rng else 0))
    groups = [order[i:i + size] for i in range(0, len(order), size)]
    if rng: rng.shuffle(groups)
    for g in groups:
        t = torch.full((len(g), max(len(data[i]) for i in g)), PAD)
        for r, i in enumerate(g): t[r, :len(data[i])] = torch.tensor(data[i])
        t = t.to(dev)
        yield t[:, :-1], t[:, 1:]  # 目标就是输入右移一位：看前文，猜下一个字


@torch.no_grad()
def evaluate(model):
    model.eval(); tot = n = 0
    for x, y in batches(val, 128):
        k = (y != PAD).sum().item(); tot += model(x, y).item() * k; n += k
    model.train(); return tot / n


if a.check:
    m = GPT(len(vocab), drop=0.0, bar=bar).to(dev); opt = torch.optim.AdamW(m.parameters(), 1e-3)
    for s in range(201):
        for x, y in batches(train[:20], 20): loss = m(x, y)
        opt.zero_grad(); loss.backward(); opt.step()
        if s % 50 == 0: print(f"第 {s} 步 loss {loss.item():.3f}", flush=True)
    print("通过：能背下 20 首诗" if loss.item() < 0.3 else "没通过：代码可能有问题"); raise SystemExit

model = GPT(len(vocab), a.dim, a.layers, a.heads, a.drop, bar).to(dev)
opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=0.05)
steps_ep = math.ceil(len(train) / a.batch); total = a.epochs * steps_ep
epoch, best = 0, 9e9
ck = out / "last.pt"
if ck.exists() and not a.fresh:
    s = torch.load(ck, map_location=dev)
    if s["epochs"] != a.epochs: raise SystemExit("epochs 和存档不同，请用原来的值，或加 --fresh 重新开始")
    if {"bar": None, **s.get("cfg", model.cfg)} != model.cfg: raise SystemExit("模型结构和存档不同，请换一个 --out 文件夹")
    model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); epoch, best = s["epoch"], s["best"]
    print(f"从第 {epoch} 轮之后继续")
else:
    if (out / "best.pt").exists() and not a.fresh: raise SystemExit(f"{out} 里已有模型，为免覆盖请换一个 --out，或加 --fresh")
    (out / "samples.md").write_text("# 训练过程中的诗\n", encoding="utf-8")
print(f"设备 {dev}，参数量 {sum(p.numel() for p in model.parameters())/1e6:.2f}M，每轮 {steps_ep} 步")
if epoch == 0: print(f"训练前的验证 loss {evaluate(model):.3f}（瞎猜约为 {math.log(len(vocab)):.2f}）", flush=True)


def lr_at(step):  # 先热身，再按余弦曲线慢慢降低
    return a.lr * (step / 200 if step < 200 else 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * step / total)))


t_start, longest = time.time(), 0
while epoch < a.epochs:
    if (time.time() - t_start + longest) / 60 > a.minutes: print("时间到，已存档"); break
    t0, run = time.time(), 0.0
    for i, (x, y) in enumerate(batches(train, a.batch, random.Random(epoch))):
        for g in opt.param_groups: g["lr"] = lr_at(epoch * steps_ep + i + 1)
        loss = model(x, y)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        run += loss.detach()
    epoch += 1; v = evaluate(model); star = ""
    if v < best:
        best, star = v, "  ← 目前最好，已保存"
        torch.save({"cfg": model.cfg, "model": model.state_dict()}, out / "best.pt")
    torch.save(dict(model=model.state_dict(), cfg=model.cfg, opt=opt.state_dict(), epoch=epoch, best=best, epochs=a.epochs), ck)
    longest = max(longest, time.time() - t0)
    print(f"第 {epoch}/{a.epochs} 轮  训练 {float(run)/steps_ep:.3f}  验证 {v:.3f}  用时 {time.time()-t0:.0f} 秒{star}", flush=True)
    with open(out / "samples.md", "a", encoding="utf-8") as f:
        f.write(f"\n## 第 {epoch} 轮，验证 loss {v:.3f}\n")
        for t in ("春夜", "送别", "江上"):
            p = write_poem(model, vocab, stoi, t); f.write(f"- 《{t}》{p}\n")
            if t == "春夜": print("   《春夜》" + p, flush=True)

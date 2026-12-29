"""一个最小的字符级 GPT。"""
import json, pathlib, torch, torch.nn as nn, torch.nn.functional as F

PAD, EOS, UNK = 0, 1, 2
BLOCK = 96  # 上下文长度：最长的一首诗也放得下


class Block(nn.Module):
    def __init__(self, dim, heads, drop):
        super().__init__()
        self.heads, self.p = heads, drop
        self.ln1, self.ln2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        B, T, C = x.shape
        # 每个字产生 q（我在找什么）、k（我有什么）、v（我能提供什么）
        q, k, v = (t.view(B, T, self.heads, -1).transpose(1, 2) for t in self.qkv(self.ln1(x)).chunk(3, -1))
        # is_causal=True：每个字只能看到自己和前面的字，不能偷看后面
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.p if self.training else 0.0)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(B, T, C)))
        return x + self.drop(self.mlp(self.ln2(x)))


class GPT(nn.Module):
    def __init__(self, vocab, dim=256, layers=4, heads=4, drop=0.2, bar=None):
        super().__init__()
        self.cfg = dict(vocab=vocab, dim=dim, layers=layers, heads=heads, drop=drop, bar=bar)
        self.tok, self.pos = nn.Embedding(vocab, dim), nn.Embedding(BLOCK, dim)
        self.drop = nn.Dropout(drop)
        self.blocks = nn.ModuleList(Block(dim, heads, drop) for _ in range(layers))
        self.ln = nn.LayerNorm(dim)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)): nn.init.normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear): nn.init.zeros_(m.bias)

    def forward(self, idx, targets=None):
        i = torch.arange(idx.size(1), device=idx.device)
        if self.cfg["bar"] is not None:  # bar 是“|”的编号：正文从 0 号数起，标题部分用 64 号以后
            hit = (idx == self.cfg["bar"]).long()
            after = (hit.cumsum(1) - hit) > 0
            start = hit.argmax(1, keepdim=True) + 1
            i = torch.where(after, i - start, (i + 64).clamp(max=BLOCK - 1))
        x = self.drop(self.tok(idx) + self.pos(i))
        for b in self.blocks: x = b(x)
        logits = F.linear(self.ln(x), self.tok.weight)  # 输出层与输入 embedding 共享权重
        if targets is None: return logits
        # 补齐用的 <pad> 不计入 loss
        return F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=PAD)


def device():
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def load_vocab(data="data"):
    v = json.loads((pathlib.Path(data) / "vocab.json").read_text(encoding="utf-8"))
    return v, {c: i for i, c in enumerate(v)}


@torch.no_grad()
def write_poem(model, vocab, stoi, title="春夜", kind="七绝", temp=0.8, top_k=40, head="", rep=0.0):
    """生成一首诗。head 是藏头诗的字，会依次放在每句开头。
    rep 是给本诗已用过的字减的分，0 表示不减（eval.py 用的就是 0）。"""
    was, dev = model.training, next(model.parameters()).device
    model.eval()
    ids = [stoi.get(c, UNK) for c in f"【{kind}】{title}|"]
    start, line, new_line = len(ids), 0, True
    while len(ids) < BLOCK:
        if new_line and line < len(head):
            nxt = stoi.get(head[line], UNK)          # 藏头：强制指定这一句的第一个字
            if nxt == UNK: raise ValueError(f"词表里没有“{head[line]}”这个字，换一个试试")
        else:
            logits = model(torch.tensor([ids], device=dev))[0, -1].float()
            if rep: logits[[i for i in set(ids[start:]) if vocab[i] not in "，。"]] -= rep
            logits = logits / temp
            logits[[PAD, UNK]] = -float("inf")
            logits[logits < logits.topk(top_k).values[-1]] = -float("inf")
            nxt = torch.multinomial(logits.softmax(-1), 1).item()
        if nxt == EOS: break
        ids.append(nxt)
        new_line = vocab[nxt] in "，。"
        line += new_line
    model.train(was)
    return "".join(vocab[i] for i in ids[start:])

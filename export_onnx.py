"""把模型导出成 ONNX，给 docs/ 里的网页用。不训练，不改 out/best.pt。
python export_onnx.py --model out/best.pt --out docs

输入固定为长度 BLOCK（96），右侧用 <pad> 补齐；last 是最后一个真实字的位置。
因为注意力是因果的，补在右边的 <pad> 不会影响 last 位置的输出。"""
import argparse, json, pathlib, shutil, torch, torch.nn as nn
from model import GPT, BLOCK, PAD, EOS, UNK, load_vocab


class LastLogits(nn.Module):
    """ids: [1, BLOCK] int64，last: [1] int64 → logits: [1, vocab]（只取 last 位置）"""
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, ids, last):
        return torch.index_select(self.m(ids)[0], 0, last)


def load(path):
    s = torch.load(path, map_location="cpu", weights_only=True)
    m = GPT(**s["cfg"]); m.load_state_dict(s["model"]); m.eval()
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="out/best.pt")
    ap.add_argument("--out", default="docs")
    a = ap.parse_args()
    torch.set_num_threads(2)
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    m = load(a.model); vocab, _ = load_vocab()
    ids = torch.full((1, BLOCK), PAD, dtype=torch.long); last = torch.tensor([5])
    torch.onnx.export(LastLogits(m), (ids, last), str(out / "model.onnx"), input_names=["ids", "last"],
                      output_names=["logits"], opset_version=18, dynamo=True, external_data=False)
    # 导出器会在每个节点里记下调试信息（含本机的源码路径），发布前全部删掉；权重和计算图不变
    import onnx
    g = onnx.load(str(out / "model.onnx"))
    for node in g.graph.node: del node.metadata_props[:]
    del g.metadata_props[:]; g.doc_string = ""
    onnx.save(g, str(out / "model.onnx"))
    assert b"Users" not in (out / "model.onnx").read_bytes(), "model.onnx 里还有本机路径"
    shutil.copyfile("data/vocab.json", out / "vocab.json")
    meta = dict(block=BLOCK, pad=PAD, eos=EOS, unk=UNK, vocab=len(vocab), top_k=40,
                model_bytes=(out / "model.onnx").stat().st_size)
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    print("导出完成", meta)

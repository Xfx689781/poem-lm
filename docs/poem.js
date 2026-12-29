// 写诗的采样逻辑，逐行对应 model.py 里的 write_poem（top_k 40，温度，藏头，rep）。
// 两处不同：rep 默认 1.0（write_poem 默认 0）；用 float64 和累积概率反查抽字（write_poem 用 float32 + multinomial），
// 概率分布相同，只是随机数用法不同。
// 不依赖浏览器，Node 里也能跑，方便和 PyTorch 对照测试。

const PUNCT = new Set(["，", "。"]);

// 把 ONNX 会话包成 run(ids) → logits：输入右侧用 <pad> 补齐到 block，取最后一个真实字的输出
export function makeRunner(ort, session, meta) {
  return async (seq) => {
    const ids = new BigInt64Array(meta.block).fill(BigInt(meta.pad));
    seq.forEach((v, i) => { ids[i] = BigInt(v); });
    const feeds = {
      ids: new ort.Tensor("int64", ids, [1, meta.block]),
      last: new ort.Tensor("int64", BigInt64Array.of(BigInt(seq.length - 1)), [1]),
    };
    return (await session.run(feeds)).logits.data; // Float32Array(vocab)
  };
}

export const makeStoi = (vocab) => new Map(vocab.map((c, i) => [c, i]));

// 返回 text 里词表没有的字（去重，按出现顺序）
export const unknownChars = (text, stoi) => [...new Set([...text].filter((c) => !stoi.has(c)))];

// 按概率抽一个字：u 是 [0,1) 的随机数，用累积概率反查
export function sampleIndex(logits, u) {
  let max = -Infinity;
  for (const x of logits) if (x > max) max = x;
  const p = new Float64Array(logits.length);
  let total = 0;
  for (let i = 0; i < logits.length; i++) { p[i] = Math.exp(logits[i] - max); total += p[i]; }
  const target = u * total;
  let cum = 0;
  for (let i = 0; i < p.length; i++) { cum += p[i]; if (cum > target) return i; }
  for (let i = p.length - 1; i >= 0; i--) if (p[i] > 0) return i; // 浮点误差兜底
  return 0;
}

export async function writePoem({ run, vocab, stoi, meta, title, kind, temp = 0.8, head = "", rep = 1.0,
                                  rng = Math.random, onChar = null }) {
  const { block, pad, eos, unk, top_k: topK } = meta;
  const heads = [...head];
  const ids = [...`【${kind}】${title}|`].map((c) => stoi.get(c) ?? unk);
  const start = ids.length;
  let line = 0, newLine = true;
  while (ids.length < block) {
    let nxt;
    if (newLine && line < heads.length) {
      nxt = stoi.get(heads[line]) ?? unk; // 藏头：强制指定这一句的第一个字
      if (nxt === unk) throw new Error(`词表里没有“${heads[line]}”这个字，换一个试试`);
    } else {
      const l = Float64Array.from(await run(ids));
      if (rep) for (const i of new Set(ids.slice(start))) if (!PUNCT.has(vocab[i])) l[i] -= rep;
      for (let i = 0; i < l.length; i++) l[i] /= temp;
      l[pad] = -Infinity; l[unk] = -Infinity;
      const kth = l.slice().sort()[l.length - topK]; // 第 topK 大的值，比它小的都不要
      for (let i = 0; i < l.length; i++) if (l[i] < kth) l[i] = -Infinity;
      nxt = sampleIndex(l, rng());
    }
    if (nxt === eos) break;
    ids.push(nxt);
    newLine = PUNCT.has(vocab[nxt]);
    line += newLine ? 1 : 0;
    if (onChar) onChar(ids.slice(start).map((i) => vocab[i]).join(""));
  }
  return ids.slice(start).map((i) => vocab[i]).join("");
}

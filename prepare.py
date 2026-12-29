"""把 chinese-poetry 的全唐诗整理成训练数据。
准备：
  git clone --depth 1 https://github.com/chinese-poetry/chinese-poetry.git
  pip install opencc-python-reimplemented
运行：
  python prepare.py chinese-poetry/全唐诗 data
"""
import sys, json, re, random, pathlib
from collections import Counter
from opencc import OpenCC

SEED = 42          # 固定随机种子，保证每次划分一致
MIN_COUNT = 5      # 含有全库出现次数少于 5 次的字的诗会被去掉
MAX_TITLE = 24     # 标题最多保留的字数
KIND = {(5, 4): "五绝", (7, 4): "七绝", (5, 8): "五律", (7, 8): "七律"}

HAN = re.compile(r"[\u3007\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U0003ffff]+")
NOTE = re.compile(r"[（(〔\[【〖{][^）)〕\]】〗}]*[）)〕\]】〗}]")
src, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
cc = OpenCC("t2s")
# OpenCC 没有转换的异体字：每两个字一组，前一个换成后一个
VARIANTS = """疎疏 鴈雁 劒剑 猨猿 遶绕 簷檐 慙惭 荅答 堦阶 櫂棹 徧遍 谿溪 嬾懒 鬬斗 蘂蕊 斾旆 媿愧 褭袅 髪发 幷并 廻回 桮杯 臯皋 煖暖 珮佩 隣邻 暎映 歛敛 覩睹 飜翻 呌叫 妬妒 鏁锁 僊仙 棃梨 詶酬 逈迥 竝并 罇樽 牋笺 趂趁 姪侄 鼇鳌 鵶鸦 隄堤 邨村 缾瓶 巵卮 檝楫 栢柏 毬球 顦憔 顇悴 碁棋 牓榜 粧妆 壻婿 嚬颦 燄焰 醆盏 毘毗 牕窗 懃勤 慇殷 讐仇 鸎莺 筯箸 麤粗 悮误 帬裙 藂丛 椀碗 衞卫 勅敕 緜绵 懽欢 彊强 徴征 蔕蒂 怱匆 汚污 擡抬 濬浚 輙辄 欵款 崄险 撚捻 畧略 飡餐 鷰燕 筭算 穉稚 賸剩 嵒岩 襃褒 虵蛇 蕚萼 磵涧 袴裤 盌碗 効效 攲欹 敧欹 廐厩 輭软 塲场 窓窗 蜨蝶 呪咒 峩峨 胷胸 祐佑 悤匆 澣浣 淛浙 旛幡 倂并 窻窗 鳯凤 嵓岩 諠喧 搆构 覊羁 羇羁 犂犁 碪砧 遯遁 於于 馀余 飖摇"""
TABLE = str.maketrans(dict(VARIANTS.split()))
simplify = lambda s: cc.convert(s).translate(TABLE)
stat = Counter()

files = sorted(src.glob("poet.tang.*.json"), key=lambda p: int(p.name.split(".")[2]))
poems, line_owner = [], {}
for f in files:
    for p in json.loads(f.read_text(encoding="utf-8")):
        stat["原始"] += 1
        raw = "".join(p["paragraphs"])
        lines = [x for x in re.split(r"[，。！？；、：,.!?;:\s]+", raw) if x]
        # 先看是不是纯汉字：缺字符号（□ 等）、注释、私用区乱码都会在这里被挡下
        if not lines or not all(HAN.fullmatch(x) for x in lines):
            stat["去掉：缺字、注释或异常符号"] += 1; continue
        lens = {len(x) for x in lines}
        kind = KIND.get((len(lines[0]), len(lines))) if len(lens) == 1 else None
        if not kind:
            stat["去掉：不是 4/8 句的五、七言"] += 1; continue
        lines = [simplify(x) for x in lines]
        # 去重：与之前某一首有至少一半的句子相同，就算重复（能抓到异文）
        shared = Counter(line_owner[x] for x in set(lines) if x in line_owner)
        if shared and max(shared.values()) * 2 >= len(lines):
            stat["去掉：重复或近似重复"] += 1; continue
        for x in lines: line_owner.setdefault(x, len(poems))
        title = NOTE.sub("", simplify(p["title"]))
        title = "".join(HAN.findall(title))[:MAX_TITLE] or "无题"
        # 标点统一成“，。”交替，让格式更好学
        body = "".join(x + ("，" if i % 2 == 0 else "。") for i, x in enumerate(lines))
        poems.append((kind, title, body, simplify(p["author"])))

freq = Counter(c for k, t, b, a in poems for c in t + b)
kept = [p for p in poems if all(freq[c] >= MIN_COUNT for c in p[1] + p[2])]
stat["去掉：含生僻字"] = len(poems) - len(kept)

random.Random(SEED).shuffle(kept)
n_val = len(kept) // 10
val, train = kept[:n_val], kept[n_val:]
fmt = lambda p: f"【{p[0]}】{p[1]}|{p[2]}"
for name, part in (("train", train), ("val", val)):
    (out / f"{name}.txt").write_text("\n".join(map(fmt, part)) + "\n", encoding="utf-8")

# 词表只由训练集决定；<pad> 补齐，<eos> 诗结束，<unk> 没见过的字
chars = sorted({c for p in train for c in fmt(p)})
vocab = ["<pad>", "<eos>", "<unk>"] + chars
(out / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")

known = set(chars)
stat["保留"] = len(kept)
for k, v in stat.items(): print(f"{k}：{v}")
print("训练 / 验证：", len(train), len(val), " 词表：", len(vocab))
print("体裁：", dict(Counter(p[0] for p in kept)))
print("最长一条（字符）：", max(len(fmt(p)) for p in kept), " 训练总字符：", sum(len(fmt(p)) for p in train))
print("验证集里的未知字：", sum(c not in known for p in val for c in fmt(p)))
print("\n随机 5 首：")
for p in random.Random(7).sample(train, 5): print(fmt(p), "——", p[3])

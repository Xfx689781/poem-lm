# poem-lm：从零训练的写诗小模型

一个只有约 440 万参数的字符级 GPT，从零开始在近三万首唐诗上训练，能写五绝、七绝、五律、七律和藏头诗。

**在线试用：** https://xfx689781.github.io/poem-lm/
模型在浏览器里本地运行（ONNX + onnxruntime-web），首次打开约需下载 32 MB。

> 由小模型生成，仅供娱乐。诗句常常不通、不押韵，也可能和古人的句子相似。

## 例子

```
《春夜》
寒蝉坠叶满天河，梦断莺声叫乱风。
欲向风前归去去，莫教愁杀别离人。

《冬天》
三年一日不相逢，十里无人更有情。
今夜月明山上望，可怜风雨过江南。
```

更多例子见 [poems.md](poems.md)（基线模型，未挑选）。

## 数据

- 来源：[chinese-poetry](https://github.com/chinese-poetry/chinese-poetry) 的全唐诗，MIT 许可，版权归原项目作者所有。
- `prepare.py` 做了以下处理：
  - 只保留四句或八句的五言、七言诗。
  - 繁体转简体，并统一常见异体字。
  - 去掉含缺字、注释或生僻字的诗，去掉重复和近似重复的诗。
  - 标点统一成“，。”交替。
- 每首诗整理成一行，格式是 `【体裁】标题|正文`。训练集 28,638 首，验证集 3,181 首，词表 4,525 个字。

```bash
git clone --depth 1 https://github.com/chinese-poetry/chinese-poetry.git
pip install opencc-python-reimplemented
python prepare.py chinese-poetry/全唐诗 data
```

## 模型与训练

- **结构**（`model.py`）：4 层、宽 256、4 个注意力头的 Transformer。上下文长 96 个字，输出层和字向量共享权重。
- **训练**（`train.py`）：
  - 训练目标是“看前文，猜下一个字”。
  - 优化器 AdamW，学习率 1e-3，weight decay 0.05，batch 64，dropout 0.2，共 15 轮。
  - 学习率先热身 200 步，再按余弦曲线下降。
  - 保存验证 loss 最低的模型。
- **写诗**（`poem.py`）：温度采样，只在概率最高的 40 个字里选。藏头诗会强制每句的第一个字。`--rep` 给本诗已经用过的字减分，可以减少重复。

```bash
pip install torch pypinyin
python train.py --check                                       # 先确认代码能背下 20 首诗
python train.py --out runs/实验名                              # 训练
python eval.py --model runs/实验名/best.pt                     # 打分：格式、押韵、抄袭、验证 loss
python poem.py --title 春夜 --kind 七绝 --rep 1.0 --model runs/实验名/best.pt
python poem.py --head 春夏秋冬 --kind 五绝 --model runs/实验名/best.pt   # 藏头诗
```

基线模型是在 Colab 上用默认参数训练的。仓库里不含模型权重（`*.pt`），需要自己训练。

## 实验结果

完整记录（包括失败的尝试）见 [log.md](log.md)。

| 编号 | 改了什么 | 验证 loss | 格式 | 押韵 | 重复字 | 抄袭 |
|---|---|---|---|---|---|---|
| 0 | 基线 | 3.877 | 100% | 5% | 15% | 2% |
| 1 | 写诗时给已用过的字减 1.0 分（`--rep 1.0`），模型不变 | 同上 | 100% | 6.6% | 5.2% | 3.1% |

- **格式**：句数、字数都对的比例。
- **押韵**：偶数句末字韵母相同的比例。真唐诗的参考值约 50%。
- **重复字**：一首诗里重复用字的比例。真唐诗约 2%。
- **抄袭**：出现与训练集相同的连续 5 个字的比例。
- 实验 1 的数字由 `compare.py` 统计，两种写法各写 800 首，标题、体裁、种子都相同。0 号的数字来自 `eval.py`，两者统计口径不同。

实验 1 盲评：用模型当评委，盲评 20 对诗，满分 10 分。rep 1.0 的通顺分是 4.00，rep 0 是 3.65。意象和切题也略高，但样本少，只能说明“没有变差，可能略好”。押韵从 9.1% 降到 6.6%，还是最大的短板。

## 网页

`docs/` 是纯静态网页，用 GitHub Pages 发布。

- `export_onnx.py` 把模型导出成 `docs/model.onnx`。输入固定长 96，右侧补齐，只输出最后一个真实字位置的结果。导出时会删掉调试信息。
- `verify_onnx.py` 检查导出结果：
  - PyTorch 和 ONNX 的 logits 对照，最大误差约 1e-5。
  - 用同一串随机数写整首诗，两边逐字相同。
- `docs/poem.js` 是采样逻辑，和 `write_poem` 一致，网页默认 rep 1.0。
- onnxruntime-web 1.31.1（MIT）放在 `docs/ort/`，单线程 wasm。

本地预览不能直接双击 index.html，需要开一个本地服务器：

```bash
python export_onnx.py --model out/best.pt --out docs
cd docs && python -m http.server 8000      # 然后打开 http://127.0.0.1:8000
```

## 许可

- 数据：来自 chinese-poetry，MIT 许可
- onnxruntime-web：MIT，Copyright (c) Microsoft Corporation，见 `docs/ort/LICENSE.txt`

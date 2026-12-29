# poem-lm：从零训练的写诗小模型

## 命令
- 训练：`python train.py --out runs/实验名`（可调 --epochs --lr --batch --dim --layers --heads --drop）
- 打分：`python eval.py --model runs/实验名/best.pt`
- 写诗：`python poem.py --title 春夜 --kind 七绝 --model out/best.pt`
- 基线模型是 `out/best.pt`，不要覆盖

## 规则
- 不许修改 data/ 和 eval.py
- 每次实验只改一个变量，用新的 --out 文件夹；训练一次只跑一个
- 每个实验都写进 log.md，失败的也写
- 改 model.py 或 train.py 后，先跑 `python train.py --check`
- 验证 loss 相差不到 0.02 不算进步

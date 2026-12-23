<div align="center">

<picture>
  <source media="(max-width: 680px) and (prefers-color-scheme: dark)" srcset="assets/banner-mobile-dark.svg">
  <source media="(max-width: 680px)" srcset="assets/banner-mobile.svg">
  <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg">
  <img src="assets/banner.svg" width="100%" alt="ProxFill · Invalid Depth Is Not Missing Depth · ICLR 2027">
</picture>

<strong><a href="https://openreview.net/profile?id=~Yucheng_Xiao2">Yucheng Xiao</a><sup>1,3</sup> · <a href="https://openreview.net/profile?id=~Tinghe_Zhang3">Tinghe Zhang</a><sup>1,2</sup> · <a href="https://openreview.net/profile?id=~Haojia_Xiang2">Haojia Xiang</a><sup>3</sup> · <a href="https://openreview.net/profile?id=~Shilei_Chen1">Shilei Chen</a><sup>3</sup> · <a href="https://openreview.net/profile?id=~Jiaxing_Li9">Jiaxing Li</a><sup>1,3</sup> · <a href="https://openreview.net/profile?id=~Jiaheng_Chen2">Jiaheng Chen</a><sup>1,3*</sup></strong>

<sup>1</sup>东北大学　<sup>2</sup>中国科学院自动化研究所　<sup>3</sup>哈尔滨工业大学（深圳）

<sup>*</sup> 通讯作者　Jiaheng Chen

[**arXiv:2612.37311**](https://arxiv.org/abs/2612.37311)　·　[**英文 PDF**](https://arxiv.org/pdf/2612.37311)　·　[OpenReview](https://openreview.net/forum?id=VBuqRJIIHa)　·　[交互演示下载](https://github.com/xiao-zi-chen/ProxFill/raw/refs/heads/main/docs/index.html)　·　[逐帧结果下载](https://github.com/xiao-zi-chen/ProxFill/raw/refs/heads/main/docs/results.html)　·　[English](../README.md)

</div>

# ProxFill 复现指南

论文研究 RGB-D 未见物体实例分割中，缺失深度的表示方式怎样影响模型预测和后续过滤。ProxFill 对每个无效点寻找最近的有效像素，只有距离落在阈值内才复制完整 XYZ。原本有效的点保持不变。论文在 OCID ARID10 的 120 帧上选出 8 像素，未用 OSD 和 OCID 留出集调参。

## 在一个像素上看懂方法

在本地仓库中打开 `docs/index.html`，切换到中文，选择图中的 p 和 r。当半径为 8 像素，p 从左侧五列、下方三行处取得一组坐标。r 的最近有效点在 8.59 像素以外，因此保留为零。这个窗口包含 302 个原生缺失像素，其中 297 个被填补。网页只重放输入处理。

![同一冻结 UCN 下的零值编码和局部复制。深青色突出被接受的供体与复制点。](assets/method-zh.png)

图 3 在同一帧上展示两种输入如何改变特征与预测。固定 RGB、模型权重、聚类种子和 80% 过滤阈值时，零值输入留下一个掩码，局部复制留下三个。附录 D 另列打乱同一批 XYZ 向量的对照。

[复跑图 3](demo.md)　·　[下载中英文 TikZ 源码和绘图数据](Figure3-TikZ.zip)　·　[查看局部复制代码](../src/proxfill/core.py)

## 实验结果

下表每一行都使用同一冻结模型、同一过滤设置（开启）和相同样本。前两行来自表 4 的 OSD 原生输入，后两行来自表 39 的独立来源实验。后两行的形状库和位置先验仅用 120 帧 ARID10，延长放置序列后实际移除 20.02% 的原有效深度。

| 模型与条件 | Object-F 原输入 → ProxFill | Boundary-F 原输入 → ProxFill |
|:--|--:|--:|
| UCN+，OSD 原生 111 帧 | 87.28 → 90.05 | 70.50 → 77.43 |
| MSMFormer，OSD 原生 111 帧 | 82.81 → 88.85 | 60.61 → 75.72 |
| UCN，OSD 111 帧，额外移除 | 82.29 → 88.76 | 60.23 → 73.44 |
| UCN，OCID 留出 200 帧，额外移除 | 88.16 → 90.55 | 73.10 → 80.15 |

表 10 中，同一组填补坐标按局部对应放置，Object-F 为 88.51，随机打乱后为 54.60。这个对照关闭了过滤。表 22 则保留过滤，同一组目标上 RGB 引导填补的平均分略高。多个局部方法都能改善输入。

## 复核已记录的结果

在仓库根目录运行下面的命令。推荐 Python 3.11，第一步只需要 NumPy。

```bash
python -m pip install numpy
python reproduce.py
```

- 打开 `runs/explorer.html` 可以切换数据集、缺失率、过滤器和指标，按增益或退化排序查看 7,346 组逐帧对照。它可离线使用。
- `runs/cells.csv` 列出预印本中 22 张表的 640 个印刷数值与重算值。原版审计另外核查 281 项，两组验证有重叠。
- `runs/figure4.csv` 对应图 4。图中的 OCID 曲线来自 400 帧采样，表 5 来自完整的 1,570 帧留出集。表 5 的宏平均仅计算三个非零缺失等级。

## 运行方法和测试

```bash
python -m pip install -e ".[test]"
python examples/quickstart.py
python -m pytest -q
```

输入为 `(3,H,W)` 的 NumPy 数组，通道依次为 X、Y、Z。先按照数据集读取规则处理 NaN，Z 不大于零表示无效。调用 `proxfill(xyz, tau=8)` 得到独立副本。半径为零时不修复，无穷大时允许所有有可用供体的无效点参与填充。

处理自己的有序点云时，可保留通道在末尾的布局。命令会保留原数组类型，并拒绝覆盖已存在的输出文件。`copied.npy` 仅标记新填入的像素。

```bash
python -m proxfill input.npy filled.npy --layout HWC --tau 8 --mask copied.npy
```

## 真实数据复跑

按[推理说明](inference.md)准备外部 UCN 源码、已发布权重和原始文件。只需 OSD 就能先跑一帧。表 39 的跨数据集设置还需要 OCID ARID10 的 120 帧点云。

```bash
python experiments/run_ucn.py --dataset osd --limit 1 --severity 0 --out runs/one.json
python experiments/run_ucn.py --dataset osd --source arid10 --severity 0.2 --tries 120 --out runs/osd.json
python experiments/compare.py runs/osd.json
```

结果文件已存在时请换输出名。中断后保持设置不变可加 `--resume`。更换硬件时使用新文件，单独记录各设备结果。完整的对照关系、未捆绑的内容和硬件差异见[表格索引](evidence.md)及[其他模型说明](upstream.md)。

## 使用范围

- 邻近供体可能属于另一个物体，复制的 XYZ 也可能偏离目标射线。请保留原始有效性掩码。
- HouseCat6D 的 VGA 边界分数由 24.29 降至 18.94，缩放半径后恢复到 22.25。UOIS-Net-3D 原生 OSD 得分也有下降。
- ClearGrasp 四组样本上的透明物体缺失率实测为 49.98%，模拟为 4.34%。该协议只采样缺失形状和位置。
- A800 阶段耗时之和下降 25.5% 同时涉及去掉过滤器。另一台服务器的总耗时差区间跨零。

引用请使用[英文主页中的 BibTeX](../README.md#citation)。第三方权重、数据、图片及项目代码的使用范围见[出处与授权说明](../NOTICE.md)。

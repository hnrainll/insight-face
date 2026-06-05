# insight-face

`insight-face` 是一个本地命令行工具，用来从照片目录中筛选出“包含某个指定人物”的图片。

它的工作方式是：

1. 从参考照片目录中提取目标人物的人脸特征。
2. 扫描待检索照片目录中的所有图片。
3. 对每张图片里检测到的人脸做相似度比对。
4. 将命中的原图复制到输出目录，并生成一份 CSV 结果表。

项目基于 `insightface`、`onnxruntime`、`numpy` 和 `Pillow`。

## 适用场景

- 从本地相册中筛选某个人的照片
- 按人物整理活动照片
- 在大量历史图片中快速回收指定人物素材

## 环境要求

- Python `3.12`
- `uv`

安装依赖：

```bash
uv sync
```

安装完成后，可以通过脚本入口运行：

```bash
uv run insight-face --help
```

## 目录准备

运行前至少需要两个目录：

- `photos-dir`：待扫描的照片目录
- `refs-dir`：目标人物的参考照片目录

建议参考照片满足下面几点：

- 尽量只包含目标人物
- 人脸清晰、正面或接近正面
- 准备 3 到 10 张不同角度的照片，通常比只放 1 张更稳定

示例：

```text
data/
  photos/
    trip/
    party/
    family/
  refs/
    alice/
      ref1.jpg
      ref2.jpg
      ref3.jpg
```

## 基本用法

```bash
uv run insight-face \
  --photos-dir ./data/photos \
  --refs-dir ./data/refs/alice
```

程序会递归扫描 `photos-dir` 下的 `.jpg`、`.jpeg`、`.png` 文件，并自动跳过 `refs-dir` 本身，避免把参考图再次当作候选图片处理。

## 常用参数

```bash
uv run insight-face \
  --photos-dir ./data/photos \
  --refs-dir ./data/refs/alice \
  --threshold 0.45 \
  --det-size 480 480 \
  --max-image-size 1600 \
  --providers CPUExecutionProvider
```

参数说明：

- `--photos-dir`：待扫描照片目录，必填
- `--refs-dir`：参考照片目录，必填
- `--threshold`：匹配阈值，默认 `0.45`
- `--det-size`：人脸检测输入尺寸，默认 `480 480`
- `--max-image-size`：检测前将图片最长边缩放到该值以内，默认 `1600`，设为 `0` 表示不缩放
- `--providers`：ONNX Runtime provider，默认 `CPUExecutionProvider`

## 输出结果

每次运行都会在 `refs-dir/matches/` 下生成一个带时间戳的目录，例如：

```text
refs/alice/
  matches/
    20260605-153000/
      matched_photos/
      results.csv
```

其中：

- `matched_photos/`：复制出的命中图片，目录结构会尽量保持与 `photos-dir` 内一致
- `results.csv`：本次命中结果明细

`results.csv` 包含这些字段：

- `source_path`：原始图片路径
- `copied_path`：复制后的输出路径
- `best_score`：该图片内与目标人物最相似的人脸分数
- `matched_faces`：该图片中命中的人脸数量
- `face_boxes`：命中人脸框坐标
- `copy_status`：复制状态，例如 `copied` 或 `skipped_existing`

程序不会修改原始照片，只会复制命中的文件。

## 日志

运行日志会写到当前执行目录下的 `logs/` 目录，例如：

```text
logs/
  insight-face-20260605-153000.log
```

日志中会记录：

- 本次运行参数
- 使用的 ONNX provider
- 参考图数量
- 扫描进度
- 命中图片信息
- 无法读取的图片数量

## 使用建议

- 如果误报偏多，可以适当提高 `--threshold`，例如从 `0.45` 调到 `0.5` 或 `0.55`
- 如果漏检偏多，可以先补充更清晰的参考图，再考虑略微降低 `--threshold`
- 大图很多时，保留默认的 `--max-image-size 1600` 通常更稳妥，速度也更好
- CPU 模式兼容性最好；如果你已经正确安装支持 GPU 的 ONNX Runtime，可以自行指定其他 provider

## 注意事项

- 当前只支持 `jpg`、`jpeg`、`png`
- 参考图中如果检测不到人脸，这张图会被跳过
- 如果所有参考图都无法提取到可用人脸，程序会直接退出
- 无法读取或损坏的候选图片会被跳过，并计入日志

## 开发

安装依赖：

```bash
uv sync
```

直接从源码运行：

```bash
uv run python -m insight_face.cli \
  --photos-dir ./data/photos \
  --refs-dir ./data/refs/alice
```

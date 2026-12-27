# QALT 2.4.0 快速上手

2.4 版的 SM120 NVFP4 接口支持按需为全局 KV 缓存分配内存页。系统根据可用显存和排队情况动态调整批大小，同时处理 1 至 4 个请求，包括符合条件的[工具调用和采样请求](paired-sampling.md)。

在单张 RTX 5090 Laptop GPU 上将并发上限设为 4，处理 14 个请求时，QALT 的整体输出吞吐量中位数为 124.01 词元/秒，Basalt 0.11.0 为 114.06 词元/秒。计时包含预填充和排队时间。[测试条件和复现步骤](Glimmer-2.4.md)

[English](../README.md) · [한국어](../README_KO.md) · [日本語](START_JA.md)

在一张 24 GB 显卡上运行 Muse Glimmer 1.5 30B。控制面板目前支持英语和韩语。

## Windows · RTX 5090 Laptop

请安装 64 位 Python 3.13、py 启动器和兼容 CUDA 13 的显卡驱动，并预留 25 GB 磁盘空间。将 [v2.4.0](https://github.com/kea9997/QALT/releases/download/v2.4.0/QALT-v2.4.0.zip) 压缩包解压到可写目录，双击 `qalt-start.cmd`。首次启动会创建独立的虚拟环境。请先阅读[社区版 NVFP4 模型](https://huggingface.co/Bzzimmy/Muse-Glimmer-1.5-30B-NVFP4-Uncensored)和[草稿模型](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)的使用条款，再确认下载约 19.3 GB 的文件。

使用 `python -m glimmer.local_api` [直接启动接口](../glimmer/README.md#single-gpu-api)时，可通过 `--max-batch-size` 将并发上限设为 1 至 4。默认值为 4，设为 1 则按顺序处理。当上下文长度至少为 32,768 个词元且设备支持 CUDA 虚拟内存时，系统会自动启用分页。使用 `--no-paged-kv` 可切换到连续存储模式，最多同时处理 2 个请求。

## Linux · RTX 3090

先准备[编译环境](../glimmer/README.md#build-and-run)，再将以下路径替换为 INT4 QAT 主模型和配套草稿模型的实际目录。

```bash
export MODEL=/path/to/INT4
export ASSISTANT=/path/to/INT4-assistant
bash glimmer/build.sh
python -m glimmer.launch
```

有两张可用显卡时，API 会自动分配请求。每张卡需至少 21 GiB 空闲显存。如需只用一张卡，请添加 `--device 0`。

[本地对话](http://127.0.0.1:8089/) · [测速](http://127.0.0.1:8089/benchmark) · [设置 API 密钥](GLOBAL.md#clients)

首次请求会加载模型。请保持终端窗口开启，按 Ctrl+C 停止服务。

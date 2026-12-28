# QALT 2.7.0 クイックスタート

2.5 では、SM120 向け NVFP4 API が最大 4 件のリクエストをまとめて処理します。会話ごとに固有の `X-QALT-Session` ヘッダーを指定すると、[ツール呼び出し](paired-sampling.md)の後も同じ会話のキャッシュを再利用できます。

RTX 5090 Laptop GPU 1 枚で 14 件のリクエストを同時実行上限 4 件で処理しました。待ち時間と入力処理を含む全体の処理速度の中央値は QALT が 121.80 トークン/秒、Basalt 0.11.0 が 115.32 トークン/秒でした。3 回の中央値では 14 件すべてで QALT の完了時間が短く、個別では 42 回中 38 回でした。[測定条件と再現手順](Glimmer-2.5.md)

[English](../README.md) · [한국어](../README_KO.md) · [简体中文](START_ZH.md)

Muse Glimmer 1.5 30B を 24 GB の GPU で実行します。ブラウザーの表示言語は英語と韓国語です。

## Windows · RTX 5090 Laptop

64 ビット版 Python 3.13、py ランチャー、CUDA 13 対応ドライバー、25 GB の空き容量を用意します。[v2.7.0](https://github.com/kea9997/QALT/releases/download/v2.7.0/QALT-v2.7.0.zip) の ZIP を書き込み可能な場所に展開し、`qalt-install.cmd` をダブルクリックしてください。初回は専用の仮想環境を作成します。[コミュニティ版 NVFP4 モデル](https://huggingface.co/Bzzimmy/Muse-Glimmer-1.5-30B-NVFP4-Uncensored) と [補助モデル](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) の利用条件を確認してから、約 19.3 GB のダウンロードを承認してください。

[API を直接起動](../glimmer/README.md#single-gpu-api)する場合は、`python -m glimmer.local_api` に `--max-batch-size` を追加して上限を 1〜4 件に設定できます。既定値は 4 で、1 にすると逐次処理になります。ページングはコンテキスト長が 32,768 トークン以上で CUDA 仮想メモリを利用できる場合に自動で有効になります。`--no-paged-kv` で連続領域を使う場合は最大 2 件です。

## Linux · RTX 3090

[ビルド環境](../glimmer/README.md#build-and-run)を準備し、次のパスを実際の INT4 QAT モデルと補助モデルの保存先に変更します。

```bash
export MODEL=/path/to/INT4
export ASSISTANT=/path/to/INT4-assistant
bash glimmer/build.sh
python -m glimmer.launch
```

利用可能な GPU が 2 枚あれば、API がリクエストを振り分けます。GPU を指定するには `--device 0` を追加します。各 GPU に 21 GiB 以上の空き VRAM が必要です。

[チャット](http://127.0.0.1:8089/) · [速度測定](http://127.0.0.1:8089/benchmark) · [API キーの設定](GLOBAL.md#clients)

起動中は端末を開いたままにしてください。最初のリクエストでモデルを読み込みます。終了するには Ctrl+C を押します。

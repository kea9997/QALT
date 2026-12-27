# QALT 2.3.0 クイックスタート

2.3 では連続バッチ処理と分割プリフィルに対応しました。片方の応答が完了すると、空いたスロットで次のリクエストを処理します。[測定結果と適用条件](Glimmer-2.3.md)

SM120 NVFP4 API は、条件を満たすツール呼び出しやサンプリングを含む 2 件のリクエストを同時に処理できます。[適用条件と測定結果](paired-sampling.md)

[English](../README.md) · [한국어](../README_KO.md) · [简体中文](START_ZH.md)

Muse Glimmer 1.5 30B を 24 GB の GPU で実行します。ブラウザーの表示言語は英語と韓国語です。

## Windows · RTX 5090 Laptop

64 ビット版 Python 3.13、py ランチャー、CUDA 13 対応ドライバー、25 GB の空き容量を用意します。[v2.3.0](https://github.com/kea9997/QALT/releases/download/v2.3.0/QALT-v2.3.0.zip) の ZIP を書き込み可能な場所に展開し、`qalt-start.cmd` をダブルクリックしてください。初回は専用の仮想環境を作成します。[コミュニティ版 NVFP4 モデル](https://huggingface.co/Bzzimmy/Muse-Glimmer-1.5-30B-NVFP4-Uncensored) と [補助モデル](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) の利用条件を確認してから、約 19.3 GB のダウンロードを承認してください。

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

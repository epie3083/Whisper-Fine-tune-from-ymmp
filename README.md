# Whisper Fine-tune from ymmp
YMM4（ゆっくりムービーメーカー4）のプロジェクトファイルをデータソースとしてOpenAI Whisperをファインチューニング、将来の動画編集で精度の高い文字起こしを使用できるようにします。

---

## 必要な環境
- Python 3.10-3.11
- CUDA対応GPU (VRAM 12GB以上推奨)
- ffmpeg (システムのPATHに追加されていること)

## 実行方法
### 事前設定
1. setup.bat (Windows) またはsetup.sh(Mac, Linux)を実行
2. PowerShell で`cd ファイルパス`を実行(例: `cd C:\Users\epie\Downloads\whisper_finetune`)
3. `.\.venv\Scripts\activate`を実行
4. このPowerShellを用いてこれ以降の作業を行います。

### データの準備
- ymmpファイルと動画(音声)ファイルを同一のフォルダ内に置く(推奨: `data/ファイル名/`の中)

- **注意**: ymmpファイルの字幕はボイスアイテムを用いていて、文字起こし以外のボイスアイテムを含んでいないことを確認してください

### ymmpファイル、動画(音声)ファイルからのデータ抽出
1. config.yamlをメモ帳などのテキストエディタで開き、ymmpファイルと動画(音声)ファイルの位置を`ymmp_file`, `source_media_path`に書き保存する
2. 事前設定で準備したPowerShell上で`python parse_ymmp.py`を実行する
3. 同様に`python create_dataset.py`を実行する
4. ymmpファイルと同じ位置にjsonl, csv, audios/clip_xxxx.wavの各ファイルが生成されていることを確認してください

### 抽出データの統合(任意)
1. データ抽出で生成された各jsonlファイルのパスをinput_filesに書き保存する
2. `python merge_metadata.py`を実行する
3. output_fileに記載されているjsonlファイルが生成されていることを確認してください

### 学習
1. configのモデル、パラメーターなどの情報を必要に応じて変更する
2. data.dataset_pathに学習に使用するデータのjsonlファイルのパスを書く(データの統合もしくはデータ抽出で生成されたもの)
3. `python train_whisper.py`を実行する(時間がかかります)
4. training.output_dirの位置にモデルが保存されていることを確認する

### 文字起こしの実行
1. audio_file_pathに文字起こししたい動画(音声)ファイルのパスを書き保存する
2. `python inference.py`を実行する(時間がかかります)
3. output_subtitle_fileのファイルが生成されていることを確認する

## ディレクトリ構成（実行後イメージ）

```
.
├── data/
│   └── EX1/
│       ├── EX1.ymmp
│       ├── EX1.mp4
│       ├── EX1.csv
│       ├── EX1.jsonl
│       └── audios/
│           ├── clip_0001.wav
│           └── ...
│   └── EX2/
│        ...
├── whisper-large-v3-ja-qlora-finetuned/
│   └── checkpoint-1000/
├── 字幕.txt
├── config.yaml
├── parse_ymmp.py
├── create_dataset.py
├── merge_metadata.py
├── train_whisper.py
└── inference.py
```

## 備考
- これらは学習が成功し精度が上がることを保証するものではありません。必要に応じてパラメーター調整を行ってください。
- これらを実行したことで起きた問題について一切の責任を負いません。自己責任で行ってください。
- 使用時に報告等は不要ですが、Twitter(現X)等でお知らせいただけると喜びます

---
## 作成者
- エピーエ
- Twitter(現X): [@epi_e3083](https://x.com/epi_e3083)
- Youtube: [@epi_e3083](https://youtube.com/@epi_e3083)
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

### 学習前の準備(まとめて実行)
`python prepare.py`を実行すると、データ抽出、統合、掃除、雑音収集をまとめて行います。以降の各手順を個別に実行する必要はありません。

- 作成済みのものはスキップするので、データを追加したときや途中で止まったときは、もう一度実行してください
- ymmpや動画を更新した場合は、そのフォルダを自動で作り直します
- コードや抽出・雑音収集の設定を変えた場合は、作り直したいファイルを手で削除してください(csv、jsonl、`data/noise_*`内の`.done`)

### ymmpファイル、動画(音声)ファイルからのデータ抽出
`data/`の中の、動画(音声)とymmpが1つずつあるフォルダが自動で対象になります(パスの指定は不要です)。

1. 事前設定で準備したPowerShell上で`python parse_ymmp.py`を実行する
2. 同様に`python create_dataset.py`を実行する
3. 各フォルダにjsonl, csv, audios/clip_xxxx.wavが生成されていることを確認してください

### 評価用データの指定
- 指定は不要です。モデル選択用(validation)と最終確認用(test)のフォルダが1つずつ自動で選ばれ、`data/eval_split.json`に記録されます(データを追加しても変わりません)
- **選ばれるのは、最初にスクリプトを実行した時点の`data`内のフォルダからです。全データを置いてから最初に実行してください**
- 自分で決める場合は、`config.yaml`の`projects.validation`と`projects.test`にフォルダ名を書く
- 評価用でないフォルダはすべて学習用になります
- フォルダが3つ未満のときは自動選択しません。学習はクリップ単位のランダム分割で動きますが、`evaluate_model.py`は評価用データがなく動かないので、`projects.validation`などに指定してください
- 選ばれたフォルダの字幕は、音声と合っているか手で確認してください
- 学習を始めた後に`eval_split.json`を削除すると、学習に使った動画が評価用になることがあります

### 抽出データの統合
1. `python merge_metadata.py`を実行する
2. `data/`に`metadata_combined.jsonl`(学習用)と、評価用の`metadata_validation.jsonl`、`metadata_test.jsonl`が生成されます

### データの掃除
1. `python filter_dataset.py`を実行する(入力は`filter_dataset.input_file`。時間がかかります)
2. `data/cer_report.csv`をCERの高い順に確認し、字幕が音声と合っていないものの音声パスを`data/exclude.txt`に書く
3. もう一度実行する(文字起こし結果は再利用されます)

雑音が大きいだけのクリップもCERは高くなるため、字幕が正しければ残してください。

### 雑音素材の収集
1. `python collect_noise.py`を実行する(学習用の動画は`data/noise_train`、評価用の動画は`data/noise_eval`に出力)
2. 出力された音声をいくつか聴き、人の声が入っていないことを確認する
- ゲームのBGMや効果音のファイル(wav, flac, ogg, mp3)を`data/noise_train`に追加することもできます

### 学習と評価
1. `python evaluate_model.py`を実行し、学習前(元モデル)のCERを控える
2. `python train_whisper.py`を実行する(時間がかかります)
3. もう一度`python evaluate_model.py`を実行し、元モデルと比較する

学習の結果は`outputs/`の下に保存されます(Git対象外)。設定を比べるときは、1回に1つだけ変え、`training.output_dir`の名前も変えてください(例: `./outputs/lr1e4`)。評価と文字起こしは、指定がなければ`output_dir`の`best_adapter`を自動で使います(評価結果にアダプタの場所と保存時刻が表示されます)。`output_dir`に学習済みのファイルがあると、上書きを防ぐため学習は始まりません。過去のモデルを評価するときは、`evaluate.adapter_path`にそのパスを書きます。
1. `augmentation.enabled`: false / true
2. `training.learning_rate`: 1.0e-5 / 1.0e-4
3. `model.load_in_4bit`: true / false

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
├── outputs/
│   └── whisper-large-v3-ja-qlora-finetuned/
│       ├── checkpoint-1000/
│       └── best_adapter/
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
import os
import sys
import torch
from dataclasses import dataclass
from typing import Any, Dict, List, Union

import evaluate
from datasets import load_dataset, DatasetDict
import librosa

import warnings
warnings.filterwarnings("ignore", message=".*WhisperTokenizerFast.*")

try:
    import bitsandbytes
except ImportError:
    print("エラー: bitsandbytes がインストールされていません。")
    print("pip install bitsandbytes>=0.41.0 を実行してください。")
    sys.exit(1)

from transformers import (
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    WhisperFeatureExtractor,
    WhisperTokenizer,
    WhisperProcessor,
    WhisperForConditionalGeneration,
    BitsAndBytesConfig
)
from peft import (
    prepare_model_for_kbit_training,
    LoraConfig,
    get_peft_model,
)

from config_loader import load_config

class DataCollatorSpeechSeq2SeqWithPadding:
    def __init__(self, processor: Any):
        self.processor = processor

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        input_features = [{"input_features": feature["input_features"]} for feature in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")
        label_features = [{"input_ids": feature["labels"]} for feature in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().item():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch

def main():
    config = load_config()
    cfg = config['train_whisper']

    model_cfg = cfg['model']
    data_cfg = cfg['data']
    training_cfg = cfg['training']
    lora_cfg = cfg['lora']

    MODEL_NAME_OR_PATH = model_cfg['model_name_or_path']
    LANGUAGE = model_cfg['language']
    TASK = model_cfg['task']

    DATASET_PATH = data_cfg['dataset_path']
    TEST_SPLIT_PERCENTAGE = data_cfg['test_split_percentage']

    training_args = Seq2SeqTrainingArguments(
        output_dir=training_cfg['output_dir'],

        optim="paged_adamw_8bit",

        per_device_train_batch_size=training_cfg['per_device_train_batch_size'],
        per_device_eval_batch_size=training_cfg['per_device_eval_batch_size'],
        gradient_accumulation_steps=training_cfg['gradient_accumulation_steps'],

        dataloader_num_workers=4,
        dataloader_pin_memory=True,
        gradient_checkpointing=True,

        learning_rate=training_cfg['learning_rate'],
        lr_scheduler_type=training_cfg['lr_scheduler_type'],
        warmup_steps=training_cfg['warmup_steps'],
        max_steps=training_cfg['max_steps'],
        save_steps=training_cfg['save_steps'],
        save_total_limit=training_cfg['save_total_limit'],
        eval_strategy="steps",
        eval_steps=training_cfg['eval_steps'],

        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,

        fp16=True,
        predict_with_generate=True,
        generation_max_length=225,
        logging_steps=training_cfg['logging_steps'],
        report_to=[],
    )

    print("--- 学習設定 (TrainingArguments) ---")
    print(training_args)
    print("---------------------------------")

    # QLoRA (4bit量子化) の設定
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    print(f"モデル '{MODEL_NAME_OR_PATH}' をロード中...")
    feature_extractor = WhisperFeatureExtractor.from_pretrained(MODEL_NAME_OR_PATH)
    tokenizer = WhisperTokenizer.from_pretrained(MODEL_NAME_OR_PATH, language=LANGUAGE, task=TASK)
    processor = WhisperProcessor.from_pretrained(MODEL_NAME_OR_PATH, language=LANGUAGE, task=TASK)

    model = WhisperForConditionalGeneration.from_pretrained(
        MODEL_NAME_OR_PATH,
        quantization_config=bnb_config,
        device_map="auto",
    )

    model.generation_config.language = LANGUAGE
    model.generation_config.task = TASK

    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    model.config.use_cache = False

    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.enable_input_require_grads()

    lora_config = LoraConfig(
        r=lora_cfg['r'],
        lora_alpha=lora_cfg['lora_alpha'],
        target_modules=lora_cfg['target_modules'],
        lora_dropout=lora_cfg['lora_dropout'],
        bias="none",
    )

    model = get_peft_model(model, lora_config)

    print("\n--- QLoRA (PEFT) 設定 ---")
    model.print_trainable_parameters()
    print("-----------------------\n")

    print(f"データセット '{DATASET_PATH}' をロード中...")
    raw_dataset = load_dataset("json", data_files=DATASET_PATH, split="train")
    dataset_splits = raw_dataset.train_test_split(test_size=TEST_SPLIT_PERCENTAGE, seed=42)
    dataset = DatasetDict({
        "train": dataset_splits["train"],
        "validation": dataset_splits["test"]
    })
    print(f"データセット情報: {dataset}")

    # 前処理の前に、音声ファイルの存在・読み込み可否を軽量にチェックして不正サンプルを除外
    # （重い特徴量抽出の前にフィルタすることでメモリ効率を改善）
    def is_valid_audio(batch):
        audio_path = batch["audio"]
        if not os.path.isfile(audio_path):
            print(f"警告: 音声ファイルが見つかりません: {audio_path}", file=sys.stderr)
            return False
        if os.path.getsize(audio_path) == 0:
            print(f"警告: 音声ファイルが空です: {audio_path}", file=sys.stderr)
            return False
        return True

    before_filter = {k: len(v) for k, v in dataset.items()}
    dataset = dataset.filter(is_valid_audio)
    after_filter = {k: len(v) for k, v in dataset.items()}
    for split in before_filter:
        removed = before_filter[split] - after_filter[split]
        if removed > 0:
            print(f"警告: {split} から {removed} 件の不正なサンプルを除外しました。")

    def prepare_dataset(batch):
        audio_path = batch["audio"]
        audio_array, sampling_rate = librosa.load(audio_path, sr=16000)
        batch["input_features"] = processor.feature_extractor(audio_array, sampling_rate=sampling_rate).input_features[0]
        batch["labels"] = processor.tokenizer(text_target=batch["text"]).input_ids
        return batch

    print("データセットの前処理を開始します...")
    # num_proc=1: librosaのファイルI/Oとの競合を避けるためシングルプロセスで実行
    dataset = dataset.map(prepare_dataset, remove_columns=raw_dataset.column_names, num_proc=1)

    data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)

    metric = evaluate.load("wer")

    def compute_metrics(pred):
        pred_ids = pred.predictions
        label_ids = pred.label_ids
        label_ids[label_ids == -100] = tokenizer.pad_token_id
        pred_str = tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = tokenizer.batch_decode(label_ids, skip_special_tokens=True)
        print("\n--- 評価デコード (一部) ---")
        print(f"Pred:  {pred_str[0] if pred_str else 'N/A'}")
        print(f"Label: {label_str[0] if label_str else 'N/A'}")
        print("--------------------------\n")
        wer = 100 * metric.compute(predictions=pred_str, references=label_str)
        return {"wer": wer}

    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        tokenizer=processor,
    )

    print("--- 学習を開始します ---")
    trainer.train()

    # PEFTアダプタを明示的に保存
    best_model_dir = os.path.join(training_args.output_dir, "best_adapter")
    model.save_pretrained(best_model_dir)
    processor.save_pretrained(best_model_dir)
    print(f"学習完了。最適なアダプタを '{best_model_dir}' に保存しました。")


if __name__ == "__main__":
    main()
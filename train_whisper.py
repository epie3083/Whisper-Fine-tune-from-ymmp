import glob
import os
import sys
import torch
from typing import Any, Dict, List, Union

from datasets import load_dataset, DatasetDict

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
    EarlyStoppingCallback,
    WhisperProcessor,
    WhisperForConditionalGeneration,
    BitsAndBytesConfig
)
from peft import (
    prepare_model_for_kbit_training,
    LoraConfig,
    get_peft_model,
)

from config_loader import load_config, require_cuda, resolve_noise_dir
from augment import WhisperTransform, list_noise_files
from filter_dataset import read_jsonl
from projects import held_out_jsonls
from text_utils import corpus_cer

# Whisperのデコーダが扱える最大トークン数
MAX_LABEL_TOKENS = 448


class DataCollatorSpeechSeq2SeqWithPadding:
    def __init__(self, processor: Any):
        self.processor = processor

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        input_features = [{"input_features": feature["input_features"]} for feature in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")
        label_features = [{"input_ids": feature["labels"]} for feature in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        # モデルが先頭に <|startoftranscript|> を付けるので、ラベル側の分は除く（bos_token_id とは別の記号）
        start_token_id = self.processor.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
        if (labels[:, 0] == start_token_id).all().item():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch


def load_splits(data_cfg, eval_paths):
    raw = load_dataset("json", data_files=data_cfg['dataset_path'], split="train")
    validation_path = eval_paths[0]

    if validation_path:
        validation = load_dataset("json", data_files=validation_path, split="train")
        splits = DatasetDict({"train": raw, "validation": validation})
    else:
        print("警告: 評価用のフォルダがないため、ランダム分割します。"
              "同じ動画が学習と評価の両方に入るため、CERは実際より良く出ます。", file=sys.stderr)
        split = raw.train_test_split(test_size=data_cfg['test_split_percentage'], seed=42)
        splits = DatasetDict({"train": split["train"], "validation": split["test"]})

    held_out = set()
    for path in eval_paths:
        if path and os.path.isfile(path):
            held_out.update(item["audio"] for item in read_jsonl(path))
    leaked = held_out.intersection(splits["train"]["audio"])
    if leaked:
        print(f"エラー: 評価用の音声 {len(leaked)} 件が学習データに含まれています。"
              "merge_metadata.py と filter_dataset.py を実行し直してください。", file=sys.stderr)
        sys.exit(1)
    return splits


def main():
    require_cuda()
    config = load_config()
    cfg = config['train_whisper']

    model_cfg = cfg['model']
    data_cfg = cfg['data']
    training_cfg = cfg['training']
    lora_cfg = cfg['lora']
    augment_cfg = cfg['augmentation']

    MODEL_NAME_OR_PATH = model_cfg['model_name_or_path']
    LANGUAGE = model_cfg['language']
    TASK = model_cfg['task']
    LOAD_IN_4BIT = model_cfg['load_in_4bit']

    output_dir = training_cfg['output_dir']
    existing = glob.glob(os.path.join(glob.escape(output_dir), "checkpoint-*")) + \
        glob.glob(os.path.join(glob.escape(output_dir), "best_adapter"))
    if existing:
        print(f"エラー: 出力先 '{output_dir}' に学習済みのファイルがあります。上書きや、古い"
              "チェックポイントとの混在を防ぐため、学習を始めません。\n"
              "  ・別の実験なら training.output_dir の名前を変えてください（評価と推論は自動で追従します）\n"
              "  ・同じ設定でやり直すなら、そのフォルダを削除または名前変更してください", file=sys.stderr)
        sys.exit(1)

    noise_dir = resolve_noise_dir(config, 'train')
    noise_files = list_noise_files(noise_dir)
    if augment_cfg['enabled'] and augment_cfg['noise_prob'] > 0 and not noise_files:
        print(f"エラー: 雑音素材が '{noise_dir}' にありません。"
              "collect_noise.py を実行するか、augmentation.noise_prob を 0 にしてください。", file=sys.stderr)
        sys.exit(1)

    training_args = Seq2SeqTrainingArguments(
        output_dir=training_cfg['output_dir'],

        optim="paged_adamw_8bit",

        per_device_train_batch_size=training_cfg['per_device_train_batch_size'],
        per_device_eval_batch_size=training_cfg['per_device_eval_batch_size'],
        gradient_accumulation_steps=training_cfg['gradient_accumulation_steps'],

        dataloader_num_workers=4,
        dataloader_pin_memory=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        # with_transform が元の列 (audio, text) を使うため、列を自動削除させない
        remove_unused_columns=False,
        label_names=["labels"],

        learning_rate=training_cfg['learning_rate'],
        lr_scheduler_type=training_cfg['lr_scheduler_type'],
        warmup_steps=training_cfg['warmup_steps'],
        max_steps=training_cfg['max_steps'],
        save_steps=training_cfg['save_steps'],
        save_total_limit=training_cfg['save_total_limit'],
        eval_strategy="steps",
        eval_steps=training_cfg['eval_steps'],

        load_best_model_at_end=True,
        metric_for_best_model="cer",
        greater_is_better=False,

        fp16=True,
        predict_with_generate=True,
        generation_max_length=225,
        generation_num_beams=training_cfg['generation_num_beams'],
        logging_steps=training_cfg['logging_steps'],
        report_to=[],
    )

    print("--- 学習設定 (TrainingArguments) ---")
    print(training_args)
    print("---------------------------------")

    print(f"モデル '{MODEL_NAME_OR_PATH}' をロード中...")
    processor = WhisperProcessor.from_pretrained(MODEL_NAME_OR_PATH, language=LANGUAGE, task=TASK)
    tokenizer = processor.tokenizer
    # from_pretrained の language/task だけではラベルに言語と task の記号が入らない
    tokenizer.set_prefix_tokens(language=LANGUAGE, task=TASK)

    load_kwargs = {"device_map": "auto"}
    if LOAD_IN_4BIT:
        # QLoRA (4bit量子化) の設定
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
    else:
        load_kwargs["torch_dtype"] = torch.float32

    model = WhisperForConditionalGeneration.from_pretrained(MODEL_NAME_OR_PATH, **load_kwargs)

    model.generation_config.language = LANGUAGE
    model.generation_config.task = TASK
    # 学習中の評価で繰り返しの暴走がCERを支配しないようにする
    model.generation_config.no_repeat_ngram_size = training_cfg['generation_no_repeat_ngram_size']

    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    model.config.use_cache = False

    if augment_cfg['enabled'] and augment_cfg['spec_augment']:
        model.config.apply_spec_augment = True
        model.config.mask_time_prob = 0.05
        model.config.mask_feature_prob = 0.05

    if LOAD_IN_4BIT:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    model.enable_input_require_grads()

    lora_config = LoraConfig(
        r=lora_cfg['r'],
        lora_alpha=lora_cfg['lora_alpha'],
        target_modules=lora_cfg['target_modules'],
        lora_dropout=lora_cfg['lora_dropout'],
        bias="none",
    )

    model = get_peft_model(model, lora_config)

    print("\n--- LoRA (PEFT) 設定 ---")
    model.print_trainable_parameters()
    print("-----------------------\n")

    print(f"データセット '{data_cfg['dataset_path']}' をロード中...")
    dataset = load_splits(data_cfg, held_out_jsonls(config))

    def is_valid_sample(sample):
        audio_path = sample["audio"]
        if not os.path.isfile(audio_path) or os.path.getsize(audio_path) == 0:
            print(f"警告: 音声ファイルがないか空です: {audio_path}", file=sys.stderr)
            return False
        if len(tokenizer(text_target=sample["text"]).input_ids) > MAX_LABEL_TOKENS:
            print(f"警告: テキストが長すぎます: {audio_path}", file=sys.stderr)
            return False
        return True

    before_filter = {k: len(v) for k, v in dataset.items()}
    dataset = dataset.filter(is_valid_sample)
    for split, count in before_filter.items():
        removed = count - len(dataset[split])
        if removed > 0:
            print(f"警告: {split} から {removed} 件の不正なサンプルを除外しました。")
    print(f"データセット情報: {dataset}")
    print(f"雑音素材: {len(noise_files)} 件")

    train_dataset = dataset["train"].with_transform(
        WhisperTransform(processor.feature_extractor, tokenizer, augment_cfg, noise_files))
    eval_dataset = dataset["validation"].with_transform(
        WhisperTransform(processor.feature_extractor, tokenizer))

    data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)

    def compute_metrics(pred):
        pred_ids = pred.predictions
        label_ids = pred.label_ids
        pred_ids[pred_ids == -100] = tokenizer.pad_token_id
        label_ids[label_ids == -100] = tokenizer.pad_token_id
        pred_str = tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = tokenizer.batch_decode(label_ids, skip_special_tokens=True)
        print("\n--- 評価デコード (一部) ---")
        print(f"Pred:  {pred_str[0] if pred_str else 'N/A'}")
        print(f"Label: {label_str[0] if label_str else 'N/A'}")
        print("--------------------------\n")
        return {"cer": corpus_cer(label_str, pred_str)}

    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        processing_class=processor,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=training_cfg['early_stopping_patience'])],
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

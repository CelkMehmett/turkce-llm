#!/usr/bin/env python3
import os
import argparse
import logging
import warnings
import random

import torch
import numpy as np
import pandas as pd
from datasets import load_dataset, Dataset, concatenate_datasets
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
)
import evaluate

# Uyarıları sınırlama
warnings.filterwarnings("ignore", message=".*_register_pytree_node.*")
warnings.filterwarnings("ignore", category=FutureWarning)

# Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

HF_SOURCES = [
    ("TFLai/Turkish-Alpaca", "train"),
    ("cenfis/alpaca-turkish-combined", "train"),
    ("matrixportal/turkish-instructions", "train"),
    ("tolgadev/turkish_73k_instruct_extended", "train"),
    ("beratcmn/instruction-turkish-poems", "train"),
    ("umarigan/openhermes_tr", "train"),
]

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def is_valid_string(x, min_length=10):
    try:
        if x is None:
            return False
        if hasattr(x, "__iter__") and not isinstance(x, str):
            return False
        s = str(x).strip()
        if len(s) < min_length:
            return False
        if s.lower() in {"null", "none", "nan", "", "n/a", "undefined"}:
            return False
        return True
    except:
        return False

def unify_example(example, source_name):
    if "conversations" in example and "openhermes" in source_name.lower():
        human, assistant = None, None
        conv = example.get("conversations", [])
        if isinstance(conv, list):
            for msg in conv:
                if isinstance(msg, dict):
                    if msg.get("from") == "human":
                        human = msg.get("value", "")
                    elif msg.get("from") in {"assistant", "gpt"}:
                        assistant = msg.get("value", "")
        if human and assistant:
            return {"instruction": str(human).strip(), "response": str(assistant).strip()}
        return {"instruction": None, "response": None}
    instruction = None
    response = None
    for key in ["instruction", "prompt", "input", "question"]:
        if key in example:
            instruction = example.get(key)
            break
    for key in ["response", "output", "answer"]:
        if key in example:
            response = example.get(key)
            break
    if instruction is not None and response is not None:
        return {"instruction": str(instruction).strip(), "response": str(response).strip()}
    keys = list(example.keys())
    if len(keys) >= 2:
        return {
            "instruction": str(example.get(keys[0], "")).strip(),
            "response": str(example.get(keys[1], "")).strip(),
        }
    return {"instruction": None, "response": None}

def load_and_prepare_datasets(local_csv=None, max_samples=5000):
    processed = []
    for name, split in HF_SOURCES:
        try:
            logger.info(f"Yükleniyor: {name}")
            ds = load_dataset(name, split=split)  # trust_remote_code kaldırıldı
            mapped = ds.map(lambda ex: unify_example(ex, name), remove_columns=ds.column_names)
            df = mapped.to_pandas()
            df = df.dropna(subset=["instruction", "response"]).reset_index(drop=True)
            df = df[df["instruction"].apply(is_valid_string) & df["response"].apply(is_valid_string)]
            if df.empty:
                logger.warning(f"{name}: geçerli örnek yok, atlanıyor.")
                continue
            processed.append(df[["instruction", "response"]])
            logger.info(f"{name}: {len(df)} örnek eklendi.")
        except Exception as e:
            logger.warning(f"{name} yüklenirken hata: {e}")
    if local_csv and os.path.exists(local_csv):
        try:
            logger.info(f"Yerel CSV yükleniyor: {local_csv}")
            df_local = pd.read_csv(local_csv)
            if not {"instruction", "response"}.issubset(df_local.columns):
                if len(df_local.columns) >= 2:
                    cols = list(df_local.columns[:2])
                    df_local = df_local[cols]
                    df_local.columns = ["instruction", "response"]
                else:
                    logger.warning(f"{local_csv}: uygun sütun yok, atlanıyor.")
                    df_local = pd.DataFrame(columns=["instruction", "response"])
            df_local = df_local.dropna(subset=["instruction", "response"]).reset_index(drop=True)
            df_local = df_local[df_local["instruction"].apply(is_valid_string) & df_local["response"].apply(is_valid_string)]
            if not df_local.empty:
                processed.append(df_local[["instruction", "response"]])
                logger.info(f"{local_csv}: {len(df_local)} örnek eklendi.")
        except Exception as e:
            logger.warning(f"{local_csv} yüklenirken hata: {e}")
    if not processed:
        logger.warning("Hiç veri gelmedi, demo veri oluşturuluyor.")
        demo = pd.DataFrame({
            "instruction": ["Merhaba", "Hava durumu nedir?"] * 50,
            "response": ["Selam! Nasıl yardımcı olabilirim?", "Bugün hava güneşli."] * 50
        })
        return Dataset.from_pandas(demo)
    df_all = pd.concat(processed, ignore_index=True)
    df_all = df_all.drop_duplicates(subset=["instruction", "response"]).sample(frac=1.0, random_state=42).reset_index(drop=True)
    if len(df_all) > max_samples:
        df_all = df_all.head(max_samples)
        logger.info(f"Veri seti {max_samples} örnekle sınırlandırıldı.")
    logger.info(f"Final veri boyutu: {len(df_all)}")
    return Dataset.from_pandas(df_all)

# Metrics
bleu_metric = evaluate.load("sacrebleu")
chrf_metric = evaluate.load("chrf")

def compute_metrics(eval_pred, tokenizer):
    preds, labels = eval_pred
    decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
    labels_fixed = [
        [(l if l != -100 else tokenizer.pad_token_id) for l in label]
        for label in labels
    ]
    decoded_labels = tokenizer.batch_decode(labels_fixed, skip_special_tokens=True)
    bleu = bleu_metric.compute(predictions=decoded_preds, references=[[l] for l in decoded_labels])
    chrf = chrf_metric.compute(predictions=decoded_preds, references=decoded_labels)
    return {"bleu": bleu["score"], "chrf": chrf["score"]}

def main():
    parser = argparse.ArgumentParser(description="Türkçe instruction-tuned LLM fine-tune/eval")
    parser.add_argument("--mode", choices=["train", "eval"], default="train",
                        help="Çalıştırma modu (opsiyonel, varsayılan train).")
    parser.add_argument("--model_name_or_path", type=str, default="google/flan-t5-small")
    parser.add_argument("--output_dir", type=str, default="./fine_tuned_model")
    parser.add_argument("--local_csv", type=str, default="minitr.csv")
    parser.add_argument("--per_device_train_batch_size", type=int, default=8)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=8)
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--max_source_length", type=int, default=128)
    parser.add_argument("--max_target_length", type=int, default=128)
    parser.add_argument("--save_total_limit", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation_split", type=float, default=0.07)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Kullanılan cihaz: {device}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_name_or_path)
    model = model.to(device)

    dataset = load_and_prepare_datasets(local_csv=args.local_csv)

    def preprocess_fn(examples):
        inputs = tokenizer(
            examples["instruction"],
            truncation=True,
            padding="max_length",
            max_length=args.max_source_length,
        )
        with tokenizer.as_target_tokenizer():
            labels = tokenizer(
                examples["response"],
                truncation=True,
                padding="max_length",
                max_length=args.max_target_length,
            )
        inputs["labels"] = [
            [(l if l != tokenizer.pad_token_id else -100) for l in label]
            for label in labels["input_ids"]
        ]
        return inputs

    tokenized = dataset.map(
        preprocess_fn,
        batched=True,
        remove_columns=["instruction", "response"],
        desc="Tokenize ediliyor"
    )

    if args.mode == "train":
        split = tokenized.train_test_split(test_size=args.validation_split, seed=args.seed)
        train_dataset = split["train"]
        eval_dataset = split["test"]
    else:
        split = tokenized.train_test_split(test_size=0.1, seed=args.seed)
        train_dataset = None
        eval_dataset = split["test"]

    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,
        evaluation_strategy="epoch",
        save_strategy="epoch" if args.mode == "train" else "no",
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_train_epochs,
        weight_decay=0.01,
        predict_with_generate=True,
        save_total_limit=args.save_total_limit,
        fp16=torch.cuda.is_available(),
        seed=args.seed,
        load_best_model_at_end=True if args.mode == "train" else False,
        metric_for_best_model="bleu",
        greater_is_better=True,
    )

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        label_pad_token_id=-100,
        padding="longest",
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=lambda p: compute_metrics(p, tokenizer),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)] if args.mode == "train" else None,
    )

    if args.mode == "train":
        logger.info("Eğitim başlıyor...")
        trainer.train()
        trainer.save_model()
        tokenizer.save_pretrained(args.output_dir)
        logger.info(f"Model kaydedildi: {args.output_dir}")
    else:
        logger.info("Değerlendirme yapılıyor...")
        metrics = trainer.evaluate()
        logger.info(f"Eval metrikleri: {metrics}")

    # Örnek inference testi
    logger.info("Örnek inference testi:")
    model.eval()
    for prompt in ["Bugünkü hava durumu nedir?", "Yeni bir görev oluştur", "Bir özet oluştur"]:
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, padding=True, max_length=128).to(device)
        with torch.no_grad():
            out = model.generate(**inputs, max_length=128, num_beams=2)
        decoded = tokenizer.decode(out[0], skip_special_tokens=True)
        logger.info(f"Instruction: {prompt} -> Cevap: {decoded}")

if __name__ == "__main__":
    main()

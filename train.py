# -*- coding: utf-8 -*-
"""
Fine-tuning AraT5v2 for Arabic Extractive QA using LoRA (PEFT)
================================================================
Model  : UBC-NLP/AraT5v2-base-1024
Dataset: SQuAD-style Arabic QA JSON (train / val / test splits)
"""

import argparse
import json
import re
import numpy as np
import pandas as pd
import torch
import evaluate

from collections import Counter
from torch.utils.data import Dataset
from transformers import (
    T5Tokenizer,
    T5ForConditionalGeneration,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    GenerationConfig,
)
from peft import LoraConfig, get_peft_model, TaskType


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Fine-tune AraT5v2 for Arabic QA with LoRA")

    # Data
    p.add_argument("--data_dir",        type=str,   default="data",
                   help="Directory containing train.json, val.json, test.json")
    p.add_argument("--merge_val",       action="store_true",
                   help="Merge val split into training data (recommended for final run)")

    # Model
    p.add_argument("--model_name",      type=str,   default="UBC-NLP/AraT5v2-base-1024")
    p.add_argument("--output_dir",      type=str,   default="outputs/run")
    p.add_argument("--resume_checkpoint", type=str, default=None,
                   help="Path to a checkpoint to resume training from")

    # LoRA
    p.add_argument("--lora_r",          type=int,   default=4)
    p.add_argument("--lora_alpha",      type=int,   default=8)
    p.add_argument("--lora_dropout",    type=float, default=0.1)

    # Tokenisation
    p.add_argument("--max_source_len",  type=int,   default=512)
    p.add_argument("--max_target_len",  type=int,   default=64)

    # Training
    p.add_argument("--epochs",          type=int,   default=3)
    p.add_argument("--batch_size",      type=int,   default=8)
    p.add_argument("--grad_accum",      type=int,   default=4)
    p.add_argument("--learning_rate",   type=float, default=2e-4)
    p.add_argument("--warmup_ratio",    type=float, default=0.1)
    p.add_argument("--weight_decay",    type=float, default=0.01)
    p.add_argument("--eval_steps",      type=int,   default=200)
    p.add_argument("--save_steps",      type=int,   default=200)
    p.add_argument("--val_samples",     type=int,   default=100,
                   help="Number of test samples used as validation during training")

    return p.parse_args()


# ── DATA ──────────────────────────────────────────────────────────────────────

def load_squad_json(path: str) -> pd.DataFrame:
    """Load a SQuAD-style JSON file into a flat DataFrame."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    rows = []
    for item in data["data"]:
        for paragraph in item["paragraphs"]:
            context = paragraph["context"]
            document_id = paragraph.get("document_id")
            for qa in paragraph["qas"]:
                if not qa.get("is_impossible", False) and qa["answers"]:
                    rows.append({
                        "question":    qa["question"],
                        "context":     context,
                        "answer":      qa["answers"][0]["text"],
                        "question_id": qa["id"],
                        "document_id": document_id,
                    })
    return pd.DataFrame(rows)


def filter_dot_answers(df: pd.DataFrame) -> pd.DataFrame:
    """Remove samples whose answer is only dots (noise in the dataset)."""
    mask = df["answer"].astype(str).str.strip().str.match(r"^\.+$", na=False)
    print(f"  Removed {mask.sum()} dot-only answers  ({len(df)} → {len(df) - mask.sum()})")
    return df.loc[~mask].copy()


# ── DATASET ───────────────────────────────────────────────────────────────────

class ArabicQADataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer, max_source: int, max_target: int):
        self.data      = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_src   = max_source
        self.max_tgt   = max_target

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        src = f"question: {row['question']} context: {row['context']}"
        tgt = row["answer"]

        enc = self.tokenizer(src, max_length=self.max_src,
                             padding="max_length", truncation=True, return_tensors="pt")
        dec = self.tokenizer(tgt, max_length=self.max_tgt,
                             padding="max_length", truncation=True, return_tensors="pt")

        labels = dec["input_ids"].clone()
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            "input_ids":      enc["input_ids"].squeeze(),
            "attention_mask": enc["attention_mask"].squeeze(),
            "labels":         labels.squeeze(),
        }


# ── METRICS ───────────────────────────────────────────────────────────────────

def normalize_arabic(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r"[\u0617-\u061A\u064B-\u0652]", "", text)   # diacritics
    text = re.sub(r"[إأآا]", "ا", text)                         # alef variants
    text = re.sub(r"ة", "ه", text)                              # teh marbuta
    text = re.sub(r"ى", "ي", text)                              # alef maqsura
    text = re.sub(r"[^\w\s]", "", text)                         # punctuation
    return " ".join(text.split()).lower().strip()


def token_f1(pred: str, ref: str) -> float:
    p_toks = normalize_arabic(pred).split()
    r_toks = normalize_arabic(ref).split()
    if not p_toks or not r_toks:
        return 0.0
    common = sum((Counter(p_toks) & Counter(r_toks)).values())
    if common == 0:
        return 0.0
    prec = common / len(p_toks)
    rec  = common / len(r_toks)
    return 2 * prec * rec / (prec + rec)


def exact_match(pred: str, ref: str) -> float:
    return float(normalize_arabic(pred) == normalize_arabic(ref))


def make_compute_metrics(tokenizer):
    bleu = evaluate.load("bleu")

    def compute_metrics(eval_preds):
        predictions, labels = eval_preds
        if isinstance(predictions, tuple):
            predictions = predictions[0]

        predictions = np.clip(predictions, 0, tokenizer.vocab_size - 1)
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)

        preds  = [p.strip() for p in tokenizer.batch_decode(predictions, skip_special_tokens=True)]
        refs   = [l.strip() for l in tokenizer.batch_decode(labels,      skip_special_tokens=True)]

        # Print a few samples each eval
        print("\n" + "=" * 70)
        for i in range(min(3, len(refs))):
            print(f"[{i+1}] pred : {preds[i][:120]}")
            print(f"     gold : {refs[i][:120]}")
            print(f"     F1={token_f1(preds[i], refs[i]):.3f}  EM={exact_match(preds[i], refs[i]):.0f}")
        print("=" * 70 + "\n")

        valid = [(p, r) for p, r in zip(preds, refs) if p and r]
        if not valid:
            return {"f1": 0.0, "exact_match": 0.0, "bleu": 0.0}

        vp, vr = zip(*valid)
        return {
            "f1":          round(np.mean([token_f1(p, r)    for p, r in zip(vp, vr)]), 4),
            "exact_match": round(np.mean([exact_match(p, r) for p, r in zip(vp, vr)]), 4),
            "bleu":        round(bleu.compute(predictions=list(vp),
                                              references=[[r] for r in vr])["bleu"], 4),
        }

    return compute_metrics


# ── MAIN ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    # ── Load data
    print("\nLoading data ...")
    train_df = filter_dot_answers(load_squad_json(f"{args.data_dir}/train.json"))
    val_df   = filter_dot_answers(load_squad_json(f"{args.data_dir}/val.json"))
    test_df  = filter_dot_answers(load_squad_json(f"{args.data_dir}/test.json"))

    if args.merge_val:
        train_df = pd.concat([train_df, val_df], ignore_index=True)
        print(f"  Merged val into train → {len(train_df)} training samples")

    # Small validation set taken from the start of test split
    val_monitor = test_df.iloc[: args.val_samples].copy()
    print(f"  Train={len(train_df)}  Val(monitor)={len(val_monitor)}  Test={len(test_df)}")

    # ── Tokenizer & base model
    print(f"\nLoading model: {args.model_name}")
    tokenizer  = T5Tokenizer.from_pretrained(args.model_name)
    base_model = T5ForConditionalGeneration.from_pretrained(args.model_name)

    # ── LoRA
    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=["q", "k", "v", "o", "wi_0", "wi_1", "wo"],
        bias="none",
        inference_mode=False,
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()

    # ── Generation config (extractive QA optimised)
    gen_cfg = GenerationConfig(
        max_length=args.max_target_len,
        min_length=1,
        num_beams=4,
        early_stopping=True,
        no_repeat_ngram_size=0,
        repetition_penalty=1.0,
        length_penalty=0.6,
        do_sample=False,
    )
    model.generation_config = gen_cfg

    # ── Datasets
    train_ds = ArabicQADataset(train_df,   tokenizer, args.max_source_len, args.max_target_len)
    val_ds   = ArabicQADataset(val_monitor, tokenizer, args.max_source_len, args.max_target_len)

    # ── Training arguments
    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        max_grad_norm=1.0,
        fp16=torch.cuda.is_available(),
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        predict_with_generate=True,
        generation_config=gen_cfg,
        logging_steps=50,
        report_to="none",
        dataloader_num_workers=2,
        remove_unused_columns=False,
        label_names=["labels"],
    )

    # ── Trainer
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=make_compute_metrics(tokenizer),
    )

    print(f"\nEffective batch size: {args.batch_size * args.grad_accum}")
    print("Starting training ...\n")
    trainer.train(resume_from_checkpoint=args.resume_checkpoint)

    trainer.save_model(f"{args.output_dir}/final_model")
    print(f"\n✓ Final model saved to {args.output_dir}/final_model")


if __name__ == "__main__":
    main()

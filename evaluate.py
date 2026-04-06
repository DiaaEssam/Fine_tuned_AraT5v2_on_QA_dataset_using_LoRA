# -*- coding: utf-8 -*-
"""
Standalone Evaluation Script for Arabic QA (AraT5v2 + LoRA)
=============================================================
Loads a fine-tuned checkpoint and evaluates it on a test split,
reporting F1, Exact Match, and BLEU and saving predictions to CSV/JSON.

Usage:
    python evaluate.py \
        --checkpoint path/to/checkpoint \
        --data_dir   data \
        --split      test \
        --num_samples 500           # omit to run on all samples
"""

import argparse
import json
import re
import numpy as np
import pandas as pd
import torch
import evaluate

from collections import Counter
from tqdm import tqdm
from transformers import T5Tokenizer, T5ForConditionalGeneration, GenerationConfig
from peft import PeftModel


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Evaluate a fine-tuned AraT5v2 checkpoint")

    p.add_argument("--checkpoint",   type=str, required=True,
                   help="Path to the LoRA checkpoint directory")
    p.add_argument("--data_dir",     type=str, default="data",
                   help="Directory containing the split JSON files")
    p.add_argument("--split",        type=str, default="test",
                   choices=["train", "val", "test"],
                   help="Which data split to evaluate on")
    p.add_argument("--num_samples",  type=int, default=None,
                   help="Evaluate on first N samples (None = all)")
    p.add_argument("--output_dir",   type=str, default="outputs",
                   help="Directory to save prediction CSV and JSON")

    # Model / generation
    p.add_argument("--model_name",   type=str, default="UBC-NLP/AraT5v2-base-1024")
    p.add_argument("--max_src_len",  type=int, default=1024)
    p.add_argument("--max_tgt_len",  type=int, default=128)
    p.add_argument("--num_beams",    type=int, default=5)

    return p.parse_args()


# ── DATA ──────────────────────────────────────────────────────────────────────

def load_squad_json(path: str) -> pd.DataFrame:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    rows = []
    for item in data["data"]:
        for paragraph in item["paragraphs"]:
            context = paragraph["context"]
            for qa in paragraph["qas"]:
                if not qa.get("is_impossible", False) and qa["answers"]:
                    rows.append({
                        "question":    qa["question"],
                        "context":     context,
                        "answer":      qa["answers"][0]["text"],
                        "question_id": qa["id"],
                    })
    return pd.DataFrame(rows)


def filter_dot_answers(df: pd.DataFrame) -> pd.DataFrame:
    mask = df["answer"].astype(str).str.strip().str.match(r"^\.+$", na=False)
    removed = mask.sum()
    df = df.loc[~mask].copy()
    print(f"  Removed {removed} dot-only answers → {len(df)} samples remaining")
    return df


# ── METRICS ───────────────────────────────────────────────────────────────────

def normalize_arabic(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r"[\u0617-\u061A\u064B-\u0652]", "", text)
    text = re.sub(r"[إأآا]", "ا", text)
    text = re.sub(r"ة", "ه", text)
    text = re.sub(r"ى", "ي", text)
    text = re.sub(r"[^\w\s]", "", text)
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


# ── INFERENCE ─────────────────────────────────────────────────────────────────

def predict(question: str, context: str, model, tokenizer, gen_cfg, device) -> str:
    src = f"question: {question} context: {context}"
    inputs = tokenizer(src, return_tensors="pt",
                       max_length=1024, truncation=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        out = model.generate(**inputs, generation_config=gen_cfg)
    return tokenizer.decode(out[0], skip_special_tokens=True)


# ── MAIN ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    # ── Load & filter data
    print(f"\nLoading {args.split} split from {args.data_dir} ...")
    df = filter_dot_answers(load_squad_json(f"{args.data_dir}/{args.split}.json"))
    if args.num_samples:
        df = df.iloc[: args.num_samples].copy()
        print(f"  Using first {args.num_samples} samples")

    # ── Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")

    # ── Model
    print(f"\nLoading base model: {args.model_name}")
    tokenizer  = T5Tokenizer.from_pretrained(args.model_name)
    base_model = T5ForConditionalGeneration.from_pretrained(args.model_name)

    print(f"Loading LoRA checkpoint: {args.checkpoint}")
    model = PeftModel.from_pretrained(base_model, args.checkpoint)
    model.to(device)
    model.eval()

    gen_cfg = GenerationConfig(
        max_length=args.max_tgt_len,
        min_length=5,
        num_beams=args.num_beams,
        early_stopping=True,
        no_repeat_ngram_size=3,
        repetition_penalty=1.5,
        length_penalty=0.8,
        do_sample=False,
    )

    # ── Evaluation loop
    bleu_metric = evaluate.load("bleu")
    preds, refs, f1s, ems = [], [], [], []

    bar = tqdm(df.iterrows(), total=len(df), desc="Evaluating", unit="sample")
    for _, row in bar:
        pred = predict(row["question"], row["context"], model, tokenizer, gen_cfg, device)
        ref  = row["answer"]

        f1  = token_f1(pred, ref)
        em  = exact_match(pred, ref)

        preds.append(pred)
        refs.append(ref)
        f1s.append(f1)
        ems.append(em)

        bar.set_postfix(F1=f"{np.mean(f1s):.4f}", EM=f"{np.mean(ems):.4f}")

    # ── Aggregate metrics
    bleu = bleu_metric.compute(predictions=preds,
                               references=[[r] for r in refs])["bleu"]
    results = {
        "f1":          round(float(np.mean(f1s)), 4),
        "exact_match": round(float(np.mean(ems)), 4),
        "bleu":        round(float(bleu), 4),
        "num_samples": len(preds),
    }

    print("\n" + "=" * 50)
    print("RESULTS")
    print("=" * 50)
    for k, v in results.items():
        print(f"  {k:<15}: {v}")

    # ── Save outputs
    import os
    os.makedirs(args.output_dir, exist_ok=True)

    ckpt_tag = args.checkpoint.rstrip("/").split("/")[-1]
    base_name = f"{args.output_dir}/predictions_{args.split}_{ckpt_tag}"

    out_df = pd.DataFrame({
        "question":    df["question"].values,
        "context":     df["context"].values,
        "reference":   refs,
        "prediction":  preds,
        "f1":          f1s,
        "exact_match": ems,
    })

    out_df.to_csv(f"{base_name}.csv",  index=False, encoding="utf-8-sig")
    out_df.to_json(f"{base_name}.json", orient="records", indent=2, force_ascii=False)

    # Save metrics summary
    with open(f"{base_name}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\n✓ Saved predictions and metrics to {args.output_dir}/")


if __name__ == "__main__":
    main()

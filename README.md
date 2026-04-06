# Arabic Extractive QA — AraT5v2 + LoRA

Fine-tuning [AraT5v2](https://huggingface.co/UBC-NLP/AraT5v2-base-1024) for Arabic extractive question answering using parameter-efficient fine-tuning (LoRA / PEFT).

Trained and evaluated on a SQuAD-style Arabic QA dataset. The model learns to extract short answer spans from a given Arabic context passage.

---

## Model on Hugging Face

The fine-tuned model is available on the Hugging Face Hub:
**[Diaa-Essam/AraT5v2_on_QA_dataset_using_LoRA](https://huggingface.co/Diaa-Essam/AraT5v2_on_QA_dataset_using_LoRA)**

```python
from transformers import T5Tokenizer, T5ForConditionalGeneration
from peft import PeftModel

tokenizer  = T5Tokenizer.from_pretrained("UBC-NLP/AraT5v2-base-1024")
base_model = T5ForConditionalGeneration.from_pretrained("UBC-NLP/AraT5v2-base-1024")
model      = PeftModel.from_pretrained(base_model, "Diaa-Essam/AraT5v2_on_QA_dataset_using_LoRA")

input_text = "question: ما عاصمة مصر؟ context: القاهرة هي عاصمة جمهورية مصر العربية."
inputs = tokenizer(input_text, return_tensors="pt")
output = model.generate(**inputs, max_length=64, num_beams=4)
print(tokenizer.decode(output[0], skip_special_tokens=True))
```

---

## Results

| Metric | Score |
|--------|-------|
| Token F1 | 0.614 |
| Exact Match | 0.23 |
| BLEU | 0.475 |
---

## Project Structure

```
arabic-qa-arat5v2/
├── train.py            # Fine-tuning script (LoRA + AraT5v2)
├── evaluate.py         # Standalone evaluation & prediction export
├── requirements.txt    # Python dependencies
├── configs/
│   └── default.json    # Default hyperparameter config (reference)
├── data/               # Place your dataset here (not tracked by git)
│   ├── train.json
│   ├── val.json
│   └── test.json
└── outputs/            # Checkpoints & predictions saved here
```

---

## Setup

### 1. Clone the repo

```bash
git clone https://github.com/your-username/arabic-qa-arat5v2.git
cd arabic-qa-arat5v2
```

### 2. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add your dataset

Place your SQuAD-format JSON files in a `data/` directory:

```
data/
├── train.json
├── val.json
└── test.json
```

The expected JSON structure mirrors the SQuAD v1.1 format:

```json
{
  "data": [
    {
      "paragraphs": [
        {
          "context": "...",
          "qas": [
            {
              "id": "...",
              "question": "...",
              "answers": [{"text": "...", "answer_start": 0}],
              "is_impossible": false
            }
          ]
        }
      ]
    }
  ]
}
```

---

## Training

### Basic run (defaults)

```bash
python train.py
```

### Custom hyperparameters

```bash
python train.py \
    --data_dir    data \
    --output_dir  outputs/run1 \
    --epochs      5 \
    --batch_size  8 \
    --grad_accum  4 \
    --lora_r      8 \
    --lora_alpha  16 \
    --learning_rate 2e-4 \
    --merge_val          # merge val.json into training data
```

### Resume from checkpoint

```bash
python train.py --resume_checkpoint outputs/run1/checkpoint-1200
```

### Key arguments

| Argument | Default | Description |
|---|---|---|
| `--data_dir` | `data` | Directory with train/val/test JSON files |
| `--model_name` | `UBC-NLP/AraT5v2-base-1024` | HuggingFace model ID |
| `--output_dir` | `outputs/run` | Where to save checkpoints |
| `--epochs` | `3` | Number of training epochs |
| `--batch_size` | `8` | Per-device batch size |
| `--grad_accum` | `4` | Gradient accumulation steps |
| `--learning_rate` | `2e-4` | Peak learning rate |
| `--lora_r` | `4` | LoRA rank |
| `--lora_alpha` | `8` | LoRA alpha (typically `2 × r`) |
| `--merge_val` | off | Merge val split into training data |
| `--val_samples` | `100` | # test samples used as training-time validation |

---

## Evaluation

Evaluate any checkpoint and export predictions to CSV and JSON:

```bash
python evaluate.py \
    --checkpoint outputs/run1/checkpoint-1800 \
    --data_dir   data \
    --split      test \
    --output_dir outputs/predictions
```

Outputs written to `outputs/predictions/`:
- `predictions_test_checkpoint-1800.csv`
- `predictions_test_checkpoint-1800.json`
- `predictions_test_checkpoint-1800_metrics.json`

### Evaluate on a subset

```bash
python evaluate.py \
    --checkpoint outputs/run1/final_model \
    --split      test \
    --num_samples 500
```

---

## Metrics

Three metrics are reported, all computed after Arabic text normalisation (diacritics removed, alef variants unified, teh marbuta normalised):

| Metric | Description |
|---|---|
| **Token F1** | Token-level overlap between prediction and reference (standard SQuAD metric) |
| **Exact Match (EM)** | Binary — 1 if normalised prediction equals normalised reference |
| **BLEU** | n-gram precision-based similarity |

---

## Model Details

| Component | Choice |
|---|---|
| Base model | [UBC-NLP/AraT5v2-base-1024](https://huggingface.co/UBC-NLP/AraT5v2-base-1024) |
| Fine-tuning method | LoRA (PEFT) via [HuggingFace PEFT](https://github.com/huggingface/peft) |
| LoRA target modules | `q, k, v, o, wi_0, wi_1, wo` (attention + FFN) |
| LR scheduler | Cosine with warmup |
| Decoding | Beam search (`num_beams=4`), no repetition penalty |
| Input format | `question: {q} context: {ctx}` → `{answer}` |

---

## Kaggle

This project was originally developed on Kaggle. The notebook used for training is included as `notebook.ipynb` for reference.

To replicate on Kaggle:
1. Upload your dataset as a Kaggle Dataset
2. Set `DATA_DIR = '/kaggle/input/your-dataset-name'`
3. Outputs will be saved to `/kaggle/working/`

---

## Citation

If you use AraT5v2, please cite the original paper:

```bibtex
@inproceedings{elmadany-etal-2023-arat5,
    title = "{A}ra{T}5v2: Optimizing {A}rabic Text Generation with Efficient Sentence-Level Representations",
    author = "Elmadany, AbdelRahim and Nagoudi, El Moatez Billah and Abdul-Mageed, Muhammad",
    booktitle = "ArabicNLP 2023",
    year = "2023",
}
```

---

## License

[MIT](LICENSE)

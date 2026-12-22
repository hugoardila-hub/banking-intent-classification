# Banking Intent Classification

Classifying customer support messages into 77 banking intents, so each request can be routed to the right team automatically. The project compares a classic TF-IDF baseline with a fine-tuned transformer (DistilBERT) and analyzes where and why the model still makes mistakes.

## Key Results

| Model (test set) | Accuracy | Macro F1 |
|---|---|---|
| TF-IDF + Logistic Regression (baseline) | 0.897 | 0.897 |
| **DistilBERT (fine-tuned)** | **0.925** | **0.925** |

- DistilBERT misclassifies 7.5% of test messages versus 10.3% for the baseline: **27% fewer errors**, consistent with the gain on the validation set.
- The hardest intents aren't the rarest ones, but the ones that **describe the same situation without a distinguishing keyword**, such as pending vs. delayed transfers, or *why* vs. *how* to verify an identity.
- Most remaining errors stay **within the same topic**, and part of them come from genuinely ambiguous messages or questionable labels.

## Business Problem

A bank's support team receives thousands of messages a day. Classifying each one by intent (a card that hasn't arrived, a declined transfer, an unrecognized charge...) lets the message reach the right team without manual triage. BANKING77 is a demanding version of this task: its 77 intents are fine-grained and often very similar to each other.

## Data

[BANKING77](https://huggingface.co/datasets/PolyAI/banking77) (PolyAI, CC BY 4.0): 13,083 online banking customer queries labeled with 77 intents.

- **Train:** 10,003 messages, imbalanced (35 to 187 examples per intent). I held out 15% as a stratified validation set.
- **Test:** 3,080 messages, balanced (40 per intent).

The dataset is downloaded automatically from the Hugging Face Hub when running the notebooks.

## Approach

1. **Exploratory analysis** (`01_eda_and_baseline.ipynb`): class balance, message length, similar intents, duplicates and train/test overlap.
2. **Baseline:** TF-IDF + Logistic Regression in a scikit-learn `Pipeline`, tuned with 5-fold stratified cross-validation on macro F1.
3. **Transformer** (`02_transformer.ipynb`): fine-tuned `distilbert-base-uncased` with Hugging Face Transformers on a local GPU, keeping the best epoch by validation macro F1.
4. **Evaluation:** both models compared on the same validation set, then evaluated once on the test set.
5. **Error analysis:** per-intent F1, most confused intent pairs, and a manual review of misclassified messages.

| Model (validation set) | Accuracy | Macro F1 |
|---|---|---|
| TF-IDF + Logistic Regression | 0.876 | 0.872 |
| DistilBERT | 0.917 | 0.916 |

## Key Findings

- **Keywords separate many intents.** Related intents like `card_not_working`, `virtual_card_not_working` and `contactless_not_working` are mostly told apart by single words, which is why a keyword-based baseline already reaches ~0.90 accuracy. Bigrams didn't improve it.
- **A hypothesis that didn't hold.** I expected the rarest intents to be the hardest. They weren't: their distinctive keywords make them easy even with few examples.
- **The real difficulty is semantic overlap.** The worst intents form clusters around transfers, top-ups, identity verification and card delivery, where messages like "my transfer hasn't arrived" fit several labels.
- **There's a ceiling.** Reviewing errors by hand, some were clear model mistakes, but others were ambiguous messages or labels I'd question, so measured accuracy slightly understates real performance.

## Training Details

| Setting | Value |
|---|---|
| Base model | `distilbert-base-uncased` |
| Max sequence length | 64 tokens (covers 99%+ of messages) |
| Epochs | 8, keeping the best by validation macro F1 |
| Learning rate | 5e-5 |
| Batch size | 32 |
| Weight decay | 0.01 |
| Mixed precision | fp16 |
| Hardware | NVIDIA RTX 4050 Laptop GPU |
| Random seed | 42 |

Validation loss reached its minimum at epoch 5. After that, training loss kept falling while validation loss rose slightly, a sign of mild overfitting, but validation F1 kept edging up to 0.916 at epoch 8.

Results come from a single run with a fixed seed. Transformer training on GPU isn't fully deterministic, so re-running may shift the metrics slightly, typically in the third decimal.

## Repository Structure

```
├── notebooks/
│   ├── 01_eda_and_baseline.ipynb   # EDA and TF-IDF baseline
│   └── 02_transformer.ipynb        # DistilBERT fine-tuning and error analysis
├── requirements.txt
└── README.md
```

## How to Run

1. Clone the repository and create a virtual environment (Python 3.13):
   ```bash
   git clone https://github.com/hugoardila-hub/banking-intent-classification.git
   cd banking-intent-classification
   python -m venv .venv
   ```
2. Activate it and install the dependencies:
   ```bash
   .venv\Scripts\activate        # Windows
   source .venv/bin/activate     # macOS / Linux
   pip install -r requirements.txt
   ```
3. For GPU training, install PyTorch with CUDA support using the command from [pytorch.org](https://pytorch.org/get-started/locally/).
4. Run the notebooks in order. The second one can run on CPU, but training will be much slower.

## Next Steps

- Deploy the model as a web demo (for example, Gradio on Hugging Face Spaces) that shows the top 3 most likely intents.
- Compare with a larger encoder such as DeBERTa, and with a zero-shot LLM classifier.

## Citation

Casanueva, I., Temčinas, T., Gerz, D., Henderson, M., & Vulić, I. (2020). *Efficient Intent Detection with Dual Sentence Encoders.* [arXiv:2003.04807](https://arxiv.org/abs/2003.04807).

## Author

**Hugo Ardila** · [LinkedIn](https://www.linkedin.com/in/hugo-ardila)

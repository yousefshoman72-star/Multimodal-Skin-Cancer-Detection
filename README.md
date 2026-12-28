# Multimodal Skin Cancer Detection (PAD-UFES-20)

A leak-free, research-grade **Multimodal Deep Learning** system for 6-class skin cancer classification combining **smartphone clinical images** and **patient clinical metadata** from the **PAD-UFES-20** dataset (`ACK`, `BCC`, `MEL`, `NEV`, `SCC`, `SEK`).

> **Academic Disclaimer:** This project is an academic research prototype for screening decision-support and educational purposes. It is **not** clinically validated and must **not** be used as a substitute for professional dermatological diagnosis or biopsy.

---

## Key Highlights & Results (Patient-Disjoint Hold-Out Test Set)

- **Zero Data Leakage:** Strict `StratifiedGroupKFold` grouped by `patient_id`, MD5 exact duplicate removal, exclusion of target-leakage column `biopsed`, and fold-safe tabular preprocessing (`SimpleImputer`, `StandardScaler`, `OneHotEncoder` fit on Train only).
- **Architecture:** `EfficientNetV2B2` (`260×260`) visual backbone fused with an engineered clinical metadata Residual MLP via **Gated Attention (`meta_gate`)**, trained with `AdamW`, Label Smoothing (`0.05`), `sqrt`-smoothed class weights, **5-Fold Cross-Validation**, and **4-View Test-Time Augmentation (TTA)**.
- **Hybrid Comparison:** Compared against `ImageOnly_MobileNetV2`, `Hybrid Visual Embeddings + LightGBM (5-Fold)`, and a `LogisticRegression` Stacker.

| Stage / Model | 6-Class Acc | Balanced Acc | Macro-F1 | Macro ROC-AUC | Cancer vs Non-Cancer Acc | Cancer Sensitivity |
|---|---:|---:|---:|---:|---:|---:|
| Baseline: Image-Only (`MobileNetV2`) | 54.05% | 42.66% | 44.24% | 83.00% | — | — |
| v1: Multimodal (`MobileNetV2 + EffNetB0`) | 71.12% | 60.13% | 62.15% | 92.62% | — | — |
| v2: Multimodal (`EffV2B2 240 + LightGBM + FE`) | 80.79% | 71.89% | 73.36% | 92.95% | 92.05% | 93.36% |
| **v3: `EffV2B2 5-Fold + TTA (260×260)` *(Selected)*** | **82.34%** | **72.76%** | **73.87%** | **94.64%** | **93.38%** | **96.68%** |
| v3: `Hybrid LightGBM 5-Fold` | 80.13% | 65.88% | 67.79% | 92.79% | 90.95% | 92.42% |
| v3: `Stacker Ensemble` | 80.57% | 69.38% | 67.89% | 94.08% | 92.72% | 93.36% |

### Hold-Out Confusion Matrix (Selected Model)
![Confusion Matrix - Model 1 EffV2B2 5-Fold TTA](results/cm_Model1_EffV2B2_5Fold_TTA.png)

---

## Repository Structure

```text
Multimodal-Skin-Cancer-Detection/
├── app.py                                  # Simplified local Gradio web UI
├── run_app.bat                             # One-click Windows launcher
├── sync_from_drive.py                      # Extracts trained Colab ZIP outputs locally
├── model_config.json                       # Inference configuration (5-fold, 260x260)
├── label_map.json                          # 6-class diagnostic label mapping
├── ui_options.json                         # Anatomical region & gender dropdown options
├── requirements.txt                        # Python dependencies
├── notebooks/
│   ├── pad_ufes_20_v3_kfold_train.ipynb    # Final 5-fold training notebook (Colab T4 GPU)
│   └── pad_ufes_20_colab_train.ipynb       # v2 single-split training notebook
├── results/
│   ├── evaluation_report.json              # Full hold-out metrics & per-class reports
│   ├── 2_1_eda_overview.png                # Class & age distribution EDA
│   ├── cm_Model1_EffV2B2_5Fold_TTA.png     # Confusion matrix (selected model)
│   ├── cm_Model2_Hybrid_LightGBM_5Fold.png # Confusion matrix (LightGBM hybrid)
│   └── cm_Final_Stacker_Ensemble.png       # Confusion matrix (stacker)
└── docs/
    ├── Project_Presentation_Summary.pdf    # Presentation & defense summary (Arabic PDF)
    └── presentation_summary.md             # Presentation & defense summary (Markdown)
```

---

## Quick Start

1. **Train on Google Colab (T4 GPU):**
   - Open `notebooks/pad_ufes_20_v3_kfold_train.ipynb` in Google Colab, select **T4 GPU**, and run all cells.
   - Download the exported `pad_ufes_20_v3_outputs.zip` archive.
2. **Sync Trained Models Locally:**
   ```bash
   pip install -r requirements.txt
   python sync_from_drive.py --zip path/to/pad_ufes_20_v3_outputs.zip
   ```
   *(Note: Large `.keras` model weights ~340 MB are excluded from Git via `.gitignore`.)*
3. **Launch the Interactive UI:**
   ```bash
   python app.py
   ```
   Or double-click `run_app.bat` on Windows.

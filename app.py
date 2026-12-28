"""Simple local UI for the PAD-UFES-20 multimodal skin cancer models.

Works with both:
- v3 outputs (5-fold models in models/fold_k/ + optional models/stacker.joblib)
- v2 outputs (single model set directly in models/)
"""

import json
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("KERAS_HOME", os.path.join(BASE_DIR, ".keras_cache"))

import gradio as gr
import joblib
import numpy as np
import pandas as pd
import sklearn.compose._column_transformer as _ct
import tensorflow as tf
from PIL import Image

# Compatibility shim for ColumnTransformer pickled in scikit-learn <= 1.6 loaded in >= 1.7
if not hasattr(_ct, "_RemainderColsList"):
    class _RemainderColsList(list):
        pass
    _ct._RemainderColsList = _RemainderColsList

MODELS_DIR = os.path.join(BASE_DIR, "models")
CONFIG_PATH = os.path.join(BASE_DIR, "model_config.json")
UI_OPTIONS_PATH = os.path.join(BASE_DIR, "ui_options.json")

PLAIN_NAMES = {
    "ACK": "Actinic Keratosis (pre-cancerous spot)",
    "BCC": "Basal Cell Carcinoma (skin cancer)",
    "MEL": "Melanoma (serious skin cancer)",
    "NEV": "Mole / Nevus (harmless)",
    "SCC": "Squamous Cell Carcinoma (skin cancer)",
    "SEK": "Seborrheic Keratosis (harmless growth)",
}
CANCER_CLASSES = {"BCC", "MEL", "SCC"}
DEFAULT_REGIONS = [
    "FACE", "NOSE", "EAR", "LIP", "SCALP", "NECK", "CHEST", "BACK",
    "ABDOMEN", "ARM", "FOREARM", "HAND", "THIGH", "FOOT",
]
SYMPTOMS = {
    "Itches": "itch",
    "Grew recently": "grew",
    "Hurts": "hurt",
    "Changed shape or color": "changed",
    "Bleeds": "bleed",
    "Raised above the skin": "elevation",
}
AGE_FILL = 50.0


def _is_true_series(s):
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "yes"]).astype(float)


def engineer_clinical_features(frame, base_num_cols, base_cat_cols):
    sub = frame[base_num_cols + base_cat_cols].copy()
    for c in base_num_cols:
        sub[c] = pd.to_numeric(sub[c], errors="coerce")
    for c in base_cat_cols:
        sub[c] = sub[c].astype(str).replace({"nan": "MISSING", "None": "MISSING", "UNK": "MISSING"})
    d1 = sub["diameter_1"] if "diameter_1" in sub.columns else pd.Series(np.nan, index=sub.index)
    d2 = sub["diameter_2"] if "diameter_2" in sub.columns else pd.Series(np.nan, index=sub.index)
    sub["diameter_missing"] = (d1.isna() | d2.isna()).astype(float)
    sub["lesion_area"] = d1 * d2
    sub["diameter_max"] = np.fmax(d1, d2)
    sub["diameter_ratio"] = d1 / (d2 + 1e-3)
    sub["fitz_missing"] = sub["fitspatrick"].isna().astype(float) if "fitspatrick" in sub.columns else 1.0
    symptom_cols = [c for c in ["itch", "grew", "hurt", "changed", "bleed", "elevation"] if c in base_cat_cols]
    risk_cols = [c for c in ["skin_cancer_history", "cancer_history", "smoke", "pesticide"] if c in base_cat_cols]
    sub["symptom_count"] = sum((_is_true_series(sub[c]) for c in symptom_cols), pd.Series(0.0, index=sub.index))
    sub["risk_history_count"] = sum((_is_true_series(sub[c]) for c in risk_cols), pd.Series(0.0, index=sub.index))
    age_vals = sub["age"].fillna(AGE_FILL) if "age" in sub.columns else pd.Series(AGE_FILL, index=sub.index)
    sub["age_x_symptom"] = age_vals * (sub["symptom_count"] + 1.0)
    return sub


class EnsemblePredictor:
    """Loads every trained model set and returns averaged 6-class probabilities."""

    def __init__(self):
        if not os.path.isfile(CONFIG_PATH):
            raise FileNotFoundError("model_config.json not found. Train on Colab and sync the outputs first.")
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        self.img_size = tuple(cfg["img_size"])
        self.classes = cfg["classes"]
        self.cancer_idx = [i for i, c in enumerate(self.classes) if c in CANCER_CLASSES]
        self.alpha = float(cfg.get("alpha_model1", 0.5))
        self.stacker = None

        n_folds = int(cfg.get("n_folds", 0))
        if n_folds > 0:
            self.members = [self._load_member(os.path.join(MODELS_DIR, f"fold_{k}")) for k in range(n_folds)]
            if cfg.get("ensemble_method") == "stacker":
                self.stacker = joblib.load(os.path.join(MODELS_DIR, "stacker.joblib"))
        else:
            self.members = [self._load_member(MODELS_DIR)]
        print(f"Loaded {len(self.members)} model set(s) | ensemble: {'stacker' if self.stacker else 'weighted blend'}")

    @staticmethod
    def _load_member(folder):
        m1_path = os.path.join(folder, "model1_multimodal_effv2b2.keras")
        m2_path = os.path.join(folder, "model2_hybrid_lgbm.joblib")
        prep_path = os.path.join(folder, "tabular_preprocessor.joblib")
        for p in (m1_path, m2_path, prep_path):
            if not os.path.isfile(p):
                raise FileNotFoundError(f"Missing model file: {p}")
        m1 = tf.keras.models.load_model(m1_path)
        embed = tf.keras.models.Model(inputs=m1.inputs, outputs=m1.get_layer("img_embed").output)
        prep = joblib.load(prep_path)
        # Compatibility shim for SimpleImputer pickled in sklearn <= 1.6 loaded in >= 1.9
        for _, trans, _ in getattr(prep["preprocessor"], "transformers_", []):
            if hasattr(trans, "steps"):
                for _, step in trans.steps:
                    if hasattr(step, "_fit_dtype") and not hasattr(step, "_fill_dtype"):
                        step._fill_dtype = step._fit_dtype
        return m1, embed, joblib.load(m2_path), prep

    def predict(self, image_np, user_values):
        img = np.asarray(Image.fromarray(image_np).convert("RGB").resize(self.img_size), dtype="float32")
        tta = np.stack([img, np.fliplr(img), np.flipud(img), np.fliplr(np.flipud(img))], axis=0)

        p1_list, p2_list = [], []
        for m1, embed, lgbm, prep in self.members:
            num_cols, cat_cols = prep["base_num_cols"], prep["base_cat_cols"]
            row = {c: np.nan for c in num_cols}
            row.update({c: "MISSING" for c in cat_cols})
            row.update({k: v for k, v in user_values.items() if k in row})
            tab = engineer_clinical_features(pd.DataFrame([row]), num_cols, cat_cols)
            meta = prep["preprocessor"].transform(tab).astype("float32")
            inputs = {"image_input": tta, "meta_input": np.repeat(meta, len(tta), axis=0)}

            p1_list.append(m1.predict(inputs, verbose=0).mean(axis=0))
            if self.stacker is not None or self.alpha < 1.0:
                emb = embed.predict(inputs, verbose=0).mean(axis=0, keepdims=True)
                emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)
                p2_list.append(lgbm.predict_proba(np.hstack([emb, meta]))[0])

        p1 = np.mean(p1_list, axis=0)
        if self.stacker is None and self.alpha >= 1.0:
            return p1
        p2 = np.mean(p2_list, axis=0)
        if self.stacker is not None:
            feats = np.hstack([np.log(p1 + 1e-6), np.log(p2 + 1e-6)])[None, :]
            return self.stacker.predict_proba(feats)[0]
        return self.alpha * p1 + (1.0 - self.alpha) * p2


def load_regions():
    regions = DEFAULT_REGIONS
    if os.path.isfile(UI_OPTIONS_PATH):
        with open(UI_OPTIONS_PATH, "r", encoding="utf-8") as f:
            regions = json.load(f).get("regions") or DEFAULT_REGIONS
    return {r.replace("_", " ").title(): r for r in regions}


def build_ui(predictor):
    region_map = load_regions()

    def analyze(image, age, gender, region_label, size_mm, symptoms):
        if image is None:
            return "### Please upload a photo of the skin spot first.", None

        user_values = {
            "age": age,
            "gender": "FEMALE" if gender == "Female" else "MALE",
            "region": region_map.get(region_label, "MISSING"),
            "diameter_1": size_mm,
            "diameter_2": size_mm,
        }
        for label, col in SYMPTOMS.items():
            user_values[col] = "True" if label in (symptoms or []) else "False"

        probs = predictor.predict(image, user_values)
        classes = predictor.classes
        cancer_risk = float(np.sum(probs[predictor.cancer_idx])) * 100.0
        top = int(np.argmax(probs))

        if cancer_risk >= 50.0:
            verdict = (
                f"## ⚠️ Suspicious spot\n"
                f"Estimated skin cancer risk: **{cancer_risk:.0f}%**\n\n"
                f"Please see a dermatologist soon."
            )
        else:
            verdict = (
                f"## ✅ Looks low risk\n"
                f"Estimated skin cancer risk: **{cancer_risk:.0f}%**\n\n"
                f"Keep an eye on it and see a doctor if it changes."
            )
        verdict += (
            f"\n\nMost likely: **{PLAIN_NAMES.get(classes[top], classes[top])}** ({probs[top] * 100:.0f}%)"
            f"\n\n<sub>Research prototype only — not a medical diagnosis.</sub>"
        )
        top3 = {PLAIN_NAMES.get(c, c): float(probs[i]) for i, c in enumerate(classes)}
        return verdict, top3

    with gr.Blocks(title="Skin Spot Checker") as demo:
        gr.Markdown("# 🩺 Skin Spot Checker\nUpload a photo of the skin spot, fill in a few details, then press **Check**.")
        with gr.Row():
            with gr.Column():
                image = gr.Image(type="numpy", label="Photo of the skin spot", height=280)
                with gr.Row():
                    age = gr.Number(value=50, label="Age", precision=0)
                    gender = gr.Radio(["Male", "Female"], value="Male", label="Gender")
                with gr.Row():
                    region = gr.Dropdown(list(region_map.keys()), value=list(region_map.keys())[0], label="Where is it?")
                    size_mm = gr.Number(value=6, label="Size (mm, approx.)")
                symptoms = gr.CheckboxGroup(list(SYMPTOMS.keys()), label="Tick any that apply")
                btn = gr.Button("Check", variant="primary", size="lg")
            with gr.Column():
                verdict = gr.Markdown("### Your result will appear here.")
                top3 = gr.Label(num_top_classes=3, label="Most likely conditions")

        btn.click(analyze, inputs=[image, age, gender, region, size_mm, symptoms], outputs=[verdict, top3])
    return demo


def main():
    predictor = EnsemblePredictor()
    build_ui(predictor).launch(inbrowser=True, theme=gr.themes.Soft())


if __name__ == "__main__":
    main()

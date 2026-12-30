"""Application interactive (partie F) — détection des lésions sur IRM mammaire.

Lancement depuis la racine du projet :
    streamlit run app/app.py

Charge un modèle DÉJÀ entraîné (models/final_model.* par défaut), sans réentraînement.
"""
import io
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common import decode_image, draw_boxes, parse_yolo_file, yolo_to_xyxy  # noqa: E402
from src.metrics import match_image  # noqa: E402
from src.predictors import Detector  # noqa: E402

MODELS = ROOT / "models"
DISCLAIMER_TITRE = "Prototype académique : ne remplace pas un diagnostic médical."
DISCLAIMER_TEXTE = "Les annotations d'entraînement sont des références pédagogiques non validées par un expert."

# Palette « rose framboise »
DEEP, TEAL, SEAFOAM, SAND, SKY = "#a10d54", "#bd467f", "#e87db0", "#f1b4d1", "#FBE3EE"
FOND, LIGNE = "#FDF5F9", "#F7DCE9"

st.set_page_config(page_title="Détection de lésions — IRM mammaire", page_icon="🩻", layout="wide")

st.markdown(f"""
<style>
  .stApp {{ background: {FOND}; color: {DEEP}; }}
  h1, h2, h3, h4 {{ color: {DEEP} !important; }}
  [data-testid="stSidebar"] {{ background: {SKY}; }}
  [data-testid="stSidebar"] * {{ color: {DEEP}; }}
  .stButton > button, .stDownloadButton > button {{
      background: {TEAL}; color: white !important; border: none; border-radius: 8px; }}
  .stButton > button:hover, .stDownloadButton > button:hover {{ background: {DEEP}; color: white !important; }}
  [data-testid="stFileUploader"] section {{ background: white; border: 1.5px dashed {SEAFOAM}; border-radius: 10px; }}
  .bandeau {{ background: linear-gradient(120deg, {DEEP} 0%, {SEAFOAM} 100%);
      border-radius: 14px; padding: 26px 30px; margin-bottom: 18px; }}
  .bandeau h1 {{ color: white !important; margin: 0; font-size: 2rem; }}
  .bandeau p {{ color: {SKY}; margin: 6px 0 0 0; }}
  .avertissement {{ background: {SAND}; border-left: 6px solid {TEAL}; border-radius: 10px;
      padding: 14px 18px; margin-bottom: 18px; color: {DEEP}; }}
  .avertissement b {{ display: block; margin-bottom: 4px; }}
  .carte-modele {{ background: white; border-radius: 12px; overflow: hidden; margin-top: 10px;
      box-shadow: 0 2px 8px rgba(161,13,84,0.15); }}
  .carte-modele .entete {{ background: {DEEP}; padding: 12px 14px; }}
  .carte-modele .entete span {{ color: {SKY} !important; font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.05em; }}
  .carte-modele .entete code {{ display: block; margin-top: 4px; background: {TEAL}; color: white !important;
      padding: 4px 8px; border-radius: 6px; font-size: 0.8rem; word-break: break-all; }}
  .carte-modele table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
  .carte-modele th {{ background: {SEAFOAM}; color: white !important; padding: 7px 10px; text-align: right; }}
  .carte-modele th:first-child, .carte-modele td:first-child {{ text-align: left; }}
  .carte-modele td {{ padding: 7px 10px; text-align: right; border-bottom: 1px solid {LIGNE}; color: {DEEP} !important; }}
  .carte-modele tr:nth-child(even) td {{ background: {FOND}; }}
  .carte-modele .seuil {{ padding: 8px 14px; font-size: 0.8rem; color: {TEAL} !important; }}
  [data-testid="stAlert"], [data-testid="stAlertContainer"] {{
      background: {SKY} !important; border-left: 6px solid {TEAL} !important; border-radius: 10px; }}
  [data-testid="stAlert"] *, [data-testid="stAlertContainer"] * {{ color: {DEEP} !important; }}
  [data-testid="stSidebar"] a {{ color: {TEAL} !important; font-weight: 600; }}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Chargement du modèle…")
def load_detector(path: str) -> Detector:
    return Detector(path)


def model_card() -> dict:
    f = MODELS / "final_model.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


# ------------------------------------------------------------------ barre latérale
st.sidebar.title("Paramètres")
weights = sorted([p for p in MODELS.glob("*") if p.suffix in (".pt", ".pth")],
                 key=lambda p: (not p.stem.startswith("final_model"), p.name))
if not weights:
    st.error("Aucun modèle dans `models/`. Exécuter d'abord les notebooks 04 à 07.")
    st.stop()
card = model_card()
choice = st.sidebar.selectbox("Modèle", weights, format_func=lambda p: p.name)
conf = st.sidebar.slider("Seuil de confiance", 0.01, 0.95, float(card.get("conf_threshold", 0.25)), 0.01,
                         help="Seuil retenu sur la validation (max F1) par défaut")
nms = st.sidebar.slider("IoU de suppression des doublons (NMS)", 0.1, 0.9, float(card.get("nms_iou", 0.5)), 0.05)
compare = st.sidebar.checkbox("Comparer tous les modèles sur l'image")

st.sidebar.markdown("---")
st.sidebar.markdown("**Liens du projet**")
st.sidebar.markdown(
    "- [Code source (GitHub)](https://github.com/TON_NOM/projet4-detection-irm)\n"
    "- [Rapport technique](https://claude.ai/artifact/UEntbNFPuLCQWsWP7qfoix)\n"
    "- [Documentation Ultralytics YOLO](https://docs.ultralytics.com/)\n"
    "- [Faster R-CNN (Ren et al., 2015)](https://arxiv.org/abs/1506.01497)"
)


# ------------------------------------------------------------------ page principale
st.markdown("""
<div class="bandeau">
  <h1>Détection des lésions mammaires sur IRM</h1>
  <p>Localisation automatique des lésions par boîtes englobantes — Projet 4, Sujet 3</p>
</div>""", unsafe_allow_html=True)


c1, c2 = st.columns(2)
up = c1.file_uploader("Image IRM", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"])
gt_up = c2.file_uploader("Annotation YOLO (.txt) — optionnelle, pour comparer à la vérité terrain", type=["txt"])

if up is None:
    st.info("Charger une image IRM pour lancer la détection.")
    st.stop()

img = decode_image(up.getvalue())
H, W = img.shape[:2]
gt = None
if gt_up is not None:
    tmp = ROOT / ".streamlit_gt.txt"
    tmp.write_bytes(gt_up.getvalue())
    boxes, errs = parse_yolo_file(tmp)
    tmp.unlink()
    if errs:
        st.error("Fichier d'annotation invalide : " + " ; ".join(errs))
    gt = np.array([yolo_to_xyxy(b[1], b[2], b[3], b[4], W, H) for b in boxes]).reshape(-1, 4)


def run(weights_path: Path):
    det = load_detector(str(weights_path))
    b, s = det.predict(img, conf=conf, nms_iou=nms)
    return det, b, s


def show_result(weights_path: Path, col=None):
    col = col or st
    det, b, s = run(weights_path)
    col.subheader(det.name if not weights_path.stem.startswith("final_model") else f"Modèle final — {det.name}")
    overlay = draw_boxes(img, gt=gt, pred=b, scores=s)
    col.image(overlay, caption="rouge : prédiction (score) — vert : vérité terrain si fournie",
              width="stretch")
    if len(b):
        df = pd.DataFrame(np.round(b, 1), columns=["x1", "y1", "x2", "y2"])
        df["largeur"], df["hauteur"] = df.x2 - df.x1, df.y2 - df.y1
        df.insert(0, "score", np.round(s, 3))
        col.dataframe(df.sort_values("score", ascending=False), hide_index=True, width="stretch")
    else:
        col.info("Aucune lésion détectée au-dessus du seuil.")
    if gt is not None:
        tp, iou_tp, gt_m, _ = match_image(b, s, gt, 0.5)
        col.markdown(f"**Comparaison à la vérité terrain (IoU ≥ 0.5)** — vrais positifs : {int(tp.sum())} · "
                     f"faux positifs : {int((~tp).sum())} · lésions manquées : {int((~gt_m).sum())}"
                     + (f" · IoU moyen : {np.nanmean(iou_tp):.2f}" if tp.any() else ""))
    buf = cv2.imencode(".png", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))[1].tobytes()
    col.download_button("Télécharger l'image annotée", io.BytesIO(buf), file_name=f"{Path(up.name).stem}_detection.png",
                        mime="image/png", key=f"dl_{weights_path.name}")


if compare:
    cols = st.columns(min(len(weights), 3))
    for k, w in enumerate(weights):
        show_result(w, cols[k % len(cols)])
else:
    left, right = st.columns(2)
    left.subheader("Image originale")
    left.image(img, caption=f"{up.name} — {W}×{H} px", width="stretch")
    with right:
        show_result(choice)

st.caption(f"{DISCLAIMER_TITRE} {DISCLAIMER_TEXTE}")
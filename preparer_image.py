"""Prépare une image externe au format des images ACR5 (gris, 227 x 311 px, vertical)."""
import sys
from pathlib import Path
from PIL import Image, ImageOps

entree = Path(sys.argv[1])
recadrage = [int(v) for v in sys.argv[2:6]] if len(sys.argv) >= 6 else None   # gauche haut droite bas

img = Image.open(entree).convert("L")          # niveaux de gris
if recadrage:
    img = img.crop(recadrage)                  # enlève texte, flèche, autre sein…

W, H = 227, 311                                # format des images ACR5
img = ImageOps.pad(img, (W, H), color=0)       # garde les proportions, complète en noir
img = ImageOps.autocontrast(img, cutoff=1)     # étale le contraste

sortie = entree.with_name(entree.stem + "_prep.jpg")
img.save(sortie, quality=95)
print("Image prête :", sortie)
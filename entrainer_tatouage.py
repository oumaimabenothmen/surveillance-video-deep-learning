# ============================================================
# FICHIER : entrainer_tatouage.py
# RÔLE    : Entraîner l'encodeur + décodeur de tatouage
#
# Utilisation :
#   python entrainer_tatouage.py --images DOSSIER_IMAGES --etapes 6000
#   (marche sur CPU ; sur GPU / Google Colab c'est ~20x plus rapide)
#
# Dataset utilisé pour le modèle fourni : BSDS500 (Berkeley, 500 images
# naturelles) — https://github.com/BIDS/BSDS500
# ============================================================

import argparse, glob, os, random, time, json
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
from reseau_tatouage import Encodeur, Decodeur, attaque_aleatoire, NB_BITS

p = argparse.ArgumentParser()
p.add_argument("--images", required=True, help="dossier contenant des images .jpg/.png")
p.add_argument("--etapes", type=int, default=6000)
p.add_argument("--batch", type=int, default=16)
p.add_argument("--taille", type=int, default=96)
p.add_argument("--sortie", default="modeles/tatouage_dl.pth")
p.add_argument("--reprendre", action="store_true")
a = p.parse_args()

torch.manual_seed(0); random.seed(0); np.random.seed(0)
torch.set_num_threads(os.cpu_count())
dev = "cuda" if torch.cuda.is_available() else "cpu"

fichiers = [f for f in glob.glob(os.path.join(a.images, "**", "*"), recursive=True)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))]
print(f"{len(fichiers)} images d'entraînement | device = {dev}")
images = [torch.from_numpy(np.array(Image.open(f).convert("RGB"))).permute(2, 0, 1) for f in fichiers]


def lot():
    out = []
    for _ in range(a.batch):
        im = random.choice(images)
        _, H, W = im.shape
        # découpe alignée sur la grille de 32 px (comme une image entière, coin en haut à gauche)
        y = 32 * random.randint(0, (H - a.taille) // 32); x = 32 * random.randint(0, (W - a.taille) // 32)
        c = im[:, y:y + a.taille, x:x + a.taille]
        if random.random() < 0.5:
            c = c.flip(-1)
        out.append(c)
    return torch.stack(out).float().div(255).to(dev)


enc, dec = Encodeur().to(dev), Decodeur().to(dev)
if a.reprendre and os.path.exists(a.sortie):
    ck = torch.load(a.sortie, map_location=dev)
    enc.load_state_dict(ck["encodeur"]); dec.load_state_dict(ck["decodeur"])
opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=1e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.etapes, eta_min=1e-5)

historique, t0 = [], time.time()
for etape in range(1, a.etapes + 1):
    img = lot()
    msg = torch.randint(0, 2, (a.batch, NB_BITS), device=dev).float()
    tat = enc(img, msg)
    # curriculum : sans attaque au début, puis attaques de plus en plus fréquentes
    p_att = min(1.0, max(0.0, (etape - 0.1 * a.etapes) / (0.2 * a.etapes)))
    logits = dec(attaque_aleatoire(tat, p_att))
    perte_msg = F.binary_cross_entropy_with_logits(logits, msg)
    perte_img = F.mse_loss(tat, img)
    # d'abord apprendre à cacher le message, puis de plus en plus d'invisibilité
    poids_img = 0 if etape < 0.25 * a.etapes else 20 * min(1, (etape - 0.25 * a.etapes) / (0.25 * a.etapes))
    perte = perte_msg + poids_img * perte_img
    opt.zero_grad(); perte.backward(); opt.step(); sched.step()

    if etape % 100 == 0:
        with torch.no_grad():
            ber = ((logits > 0).float() != msg).float().mean().item()
            psnr = 10 * np.log10(1 / max(perte_img.item(), 1e-10))
        historique.append(dict(etape=etape, perte=perte.item(), ber=ber, psnr=psnr))
        print(f"étape {etape:5d} | perte {perte.item():.4f} | BER {100*ber:5.2f} % | PSNR {psnr:5.2f} dB | {time.time()-t0:.0f}s", flush=True)
        os.makedirs(os.path.dirname(a.sortie), exist_ok=True)
        torch.save({"encodeur": enc.state_dict(), "decodeur": dec.state_dict(), "nb_bits": NB_BITS}, a.sortie)

json.dump(historique, open(os.path.splitext(a.sortie)[0] + "_historique.json", "w"), indent=1)
print("✅ Modèle sauvegardé :", a.sortie)

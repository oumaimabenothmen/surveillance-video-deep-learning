# ============================================================
# FICHIER : demo_jpeg.py
# RÔLE    : Démo en direct pour la soutenance
#           LSB (ancien) vs réseau de neurones (nouveau) face au JPEG
#
# Utilisation :
#   python demo_jpeg.py                 (image par défaut)
#   python demo_jpeg.py mon_image.png   (votre image)
#   python demo_jpeg.py mon_image.png 50   (qualité JPEG au choix)
# ============================================================

import glob, os, sys
import cv2
import numpy as np
from watermark_dl import WatermarkDL, id_vers_bits, bits_vers_id


def lsb_cacher(image, bits):
    out = image.copy(); r = out[:, :, 2].reshape(-1)
    r[:len(bits)] = (r[:len(bits)] & 0xFE) | np.array(bits, np.uint8)
    out[:, :, 2] = r.reshape(out.shape[:2]); return out


def lsb_lire(image, n=32):
    return (image[:, :, 2].reshape(-1)[:n] & 1).tolist()


def jpeg(image, q):
    return cv2.imdecode(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)


def psnr(a, b):
    mse = np.mean((a.astype(float) - b.astype(float)) ** 2)
    return 99.0 if mse == 0 else 10 * np.log10(255 ** 2 / mse)


chemin = sys.argv[1] if len(sys.argv) > 1 else (sorted(glob.glob("images_test/*"))[:1] or sorted(glob.glob("captures/*")))[0]
qualite = int(sys.argv[2]) if len(sys.argv) > 2 else 75
image = cv2.imread(chemin)
NUMERO = 2026
bits = id_vers_bits(NUMERO)

print("\n" + "=" * 64)
print(f"  DÉMO : le tatouage survit-il à une compression JPEG {qualite} ?")
print("=" * 64)
print(f"Image : {chemin}   |   message caché : capture n° {NUMERO}\n")

wm = WatermarkDL(chemin_bdd=":memory:")
img_lsb = lsb_cacher(image, bits)
img_dl = wm.cacher_bits(image, bits)

os.makedirs("demo", exist_ok=True)
cv2.imwrite("demo/1_originale.png", image)
cv2.imwrite("demo/2_tatouee_reseau.png", img_dl)
cv2.imwrite(f"demo/3_tatouee_reseau_JPEG{qualite}.jpg", img_dl, [cv2.IMWRITE_JPEG_QUALITY, qualite])
cv2.imwrite("demo/4_difference_x10.png", np.clip(np.abs(img_dl.astype(int) - image.astype(int)) * 10, 0, 255).astype(np.uint8))

for nom, img, lire in [("LSB (ancien)", img_lsb, lsb_lire),
                       ("Réseau de neurones (nouveau)", img_dl, lambda im: wm.lire_bits(im)[0])]:
    avant = lire(img)
    apres = lire(jpeg(img, qualite))
    faux = int(np.sum(np.array(apres) != np.array(bits)))
    n = bits_vers_id(apres)
    print(f"▶ {nom}")
    print(f"   invisibilité (PSNR)      : {psnr(image, img):.1f} dB")
    print(f"   lecture SANS JPEG        : {'✅ capture n° ' + str(bits_vers_id(avant)) if bits_vers_id(avant) is not None else '❌ illisible'}")
    print(f"   lecture APRÈS JPEG {qualite:<3}   : {faux}/32 bits faux → " +
          (f"✅ capture n° {n} retrouvée" if n == NUMERO else "❌ MESSAGE PERDU"))
    print()

print("Images enregistrées dans le dossier demo/ (originale, tatouée, JPEG, différence x10)")

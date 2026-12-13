# ============================================================
# FICHIER : test_comparaison_dl.py
# RÔLE    : Comparer l'ANCIEN système (Haar + LBPH + LSB) et le NOUVEAU
#           système DEEP LEARNING (YuNet + SFace + tatouage neuronal)
#
# Utilisation :
#   python test_comparaison_dl.py                    (images de captures/)
#   python test_comparaison_dl.py --images DOSSIER   (autres images de test)
#
# Résultats : dossier resultats_dl/ (JSON + graphiques PNG)
# ============================================================

import argparse, glob, json, os
from datetime import datetime

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SORTIE = "resultats_dl"
os.makedirs(SORTIE, exist_ok=True)


# ============================================================
# Outils
# ============================================================
def eer(scores_vrais, scores_faux, plus_grand_est_mieux=True):
    """Taux d'égale erreur (FAR = FRR) + seuil correspondant."""
    v, f = np.asarray(scores_vrais, float), np.asarray(scores_faux, float)
    if not plus_grand_est_mieux:
        v, f = -v, -f
    seuils = np.unique(np.r_[v, f])
    meilleur = (1.0, None, 1.0, 1.0)
    for s in seuils:
        far, frr = np.mean(f >= s), np.mean(v < s)
        if abs(far - frr) < abs(meilleur[2] - meilleur[3]) or meilleur[1] is None:
            meilleur = ((far + frr) / 2, s, far, frr)
    e, s = meilleur[0], meilleur[1]
    return float(e), float(s if plus_grand_est_mieux else -s)


def psnr(a, b):
    mse = np.mean((a.astype(float) - b.astype(float)) ** 2)
    return 99.0 if mse == 0 else float(10 * np.log10(255 ** 2 / mse))


# ============================================================
# PARTIE 1 : RECONNAISSANCE FACIALE — LBPH vs CNN (SFace)
# ============================================================
def comparer_reconnaissance(nb_galerie=20):
    from recognizer import Recognizer
    print("\n" + "=" * 62 + "\n  PARTIE 1 : RECONNAISSANCE FACIALE  —  LBPH vs CNN SFace\n" + "=" * 62)

    photos = {}
    for f in sorted(glob.glob("photos_visages/id*_*.jpg"),
                    key=lambda p: (p.split("id")[-1].split("_")[0], int(p.split("_")[-1].split(".")[0]))):
        pid = int(os.path.basename(f).split("_")[0][2:])
        photos.setdefault(pid, []).append(f)
    ids = sorted(photos)
    if len(ids) < 2:
        print("❌ Il faut au moins 2 personnes dans photos_visages/"); return None
    print(f"Personnes : {ids} | photos par personne : {[len(photos[i]) for i in ids]}")
    print(f"Protocole : {nb_galerie} photos de référence par personne, le reste en test.")
    print("Imposteurs : chaque personne est retirée de la base à tour de rôle et joue l'inconnu.\n")

    reco = Recognizer()
    brut = {f: cv2.imread(f) for i in ids for f in photos[i]}

    # Conditions appliquées aux photos de TEST uniquement (la base de référence reste propre) :
    # on enregistre les personnes en bonnes conditions, puis la caméra les voit dans de mauvaises conditions.
    def jpeg(im, q):
        return cv2.imdecode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)
    conditions = {
        "normale": lambda im: im,
        "sombre (x0.4)": lambda im: (im * 0.4).astype(np.uint8),
        "surexposée (+70)": lambda im: np.clip(im.astype(int) + 70, 0, 255).astype(np.uint8),
        "floue (7x7)": lambda im: cv2.GaussianBlur(im, (7, 7), 0),
        "bruitée (σ=15)": lambda im: np.clip(im + np.random.RandomState(0).normal(0, 15, im.shape), 0, 255).astype(np.uint8),
        "JPEG q15": lambda im: jpeg(im, 15),
    }

    def gris(im):
        g = im if im.ndim == 2 else cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        return cv2.resize(g, (200, 200))

    emb_ref = {f: reco.empreinte_photo(brut[f]) for f in brut}

    def evaluer(methode, transfo):
        vrais, faux, corrects, total = [], [], 0, 0
        for inconnu in [None] + ids:
            connus = [i for i in ids if i != inconnu]
            galerie = [(f, i) for i in connus for f in photos[i][:nb_galerie]]
            tests = [(f, i) for i in connus for f in photos[i][nb_galerie:]] if inconnu is None \
                else [(f, None) for f in photos[inconnu][nb_galerie:]]
            if methode.startswith("LBPH"):
                m = cv2.face.LBPHFaceRecognizer_create()
                m.train([gris(brut[f]) for f, _ in galerie], np.array([i for _, i in galerie]))
            else:
                G = np.stack([emb_ref[f] for f, _ in galerie]); L = np.array([i for _, i in galerie])
            for f, vrai in tests:
                im = transfo(brut[f])
                if methode.startswith("LBPH"):
                    pred, dist = m.predict(gris(im)); score = -dist      # distance → score (plus grand = mieux)
                else:
                    sims = G @ reco.empreinte_photo(im)
                    par_id = {i: np.sort(sims[L == i])[-3:].mean() for i in connus}
                    pred = max(par_id, key=par_id.get); score = par_id[pred]
                if vrai is None:
                    faux.append(score)
                else:
                    vrais.append(score); total += 1; corrects += int(pred == vrai)
        e, s = eer(vrais, faux)
        return dict(EER_pct=round(100 * e, 2), seuil=round(s, 3),
                    identification_pct=round(100 * corrects / max(total, 1), 2),
                    nb_tests_autorises=len(vrais), nb_tests_inconnus=len(faux),
                    scores_autorises=[round(float(x), 4) for x in vrais],
                    scores_inconnus=[round(float(x), 4) for x in faux])

    METHODES = ["LBPH (ancien)", "CNN SFace (nouveau)"]
    par_condition = {c: {m: evaluer(m, t) for m in METHODES} for c, t in conditions.items()}
    res = par_condition["normale"]

    print(f"{'Condition':<20}{'Ident. LBPH':>13}{'Ident. CNN':>12}{'EER LBPH':>11}{'EER CNN':>10}")
    for c, r in par_condition.items():
        l, d = r[METHODES[0]], r[METHODES[1]]
        print(f"{c:<20}{l['identification_pct']:>12.1f}%{d['identification_pct']:>11.1f}%{l['EER_pct']:>10.1f}%{d['EER_pct']:>9.1f}%")
    print("Ident. = % de personnes autorisées bien reconnues | EER = taux d'erreur (plus bas = mieux)\n")

    x = np.arange(len(conditions))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for k, (cle, titre) in enumerate([("identification_pct", "Identification (%) — plus haut = mieux"),
                                      ("EER_pct", "EER (%) — plus bas = mieux")]):
        ax[k].bar(x - 0.2, [par_condition[c][METHODES[0]][cle] for c in conditions], 0.4, label="LBPH (ancien)", color="#d9534f")
        ax[k].bar(x + 0.2, [par_condition[c][METHODES[1]][cle] for c in conditions], 0.4, label="CNN SFace (nouveau)", color="#2b8a3e")
        ax[k].set_xticks(x); ax[k].set_xticklabels(list(conditions), rotation=30, ha="right"); ax[k].set_title(titre)
    ax[0].legend()
    plt.tight_layout(); plt.savefig(f"{SORTIE}/reconnaissance_conditions_difficiles.png", dpi=140); plt.close()
    res = dict(res); res["conditions"] = {c: {m: {k: v for k, v in r[m].items() if not k.startswith("scores")}
                                              for m in METHODES} for c, r in par_condition.items()}


    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for a, k in zip(ax, METHODES):
        r = res[k]
        a.hist(r["scores_autorises"], bins=20, alpha=.65, label="personnes autorisées")
        a.hist(r["scores_inconnus"], bins=20, alpha=.65, label="inconnus (imposteurs)")
        a.set_title(f"{k} — EER {r['EER_pct']} %"); a.set_xlabel("score"); a.legend()
    ax[0].set_xlabel("score = - distance LBPH")
    ax[1].set_xlabel("score = similarité cosinus")
    plt.tight_layout(); plt.savefig(f"{SORTIE}/reconnaissance_lbph_vs_cnn.png", dpi=140); plt.close()
    return res


# ============================================================
# PARTIE 2 : TATOUAGE — LSB vs RÉSEAU DE NEURONES
# ============================================================
def lsb_cacher(image, bits):
    """Même principe que watermark.py : dernier bit du canal rouge des premiers pixels."""
    out = image.copy(); r = out[:, :, 2].reshape(-1)
    r[:len(bits)] = (r[:len(bits)] & 0xFE) | np.array(bits, np.uint8)
    out[:, :, 2] = r.reshape(out.shape[:2]); return out


def lsb_lire(image, n=32):
    return (image[:, :, 2].reshape(-1)[:n] & 1).tolist()


def attaques():
    def jpeg(q):
        def f(im):
            return cv2.imdecode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)
        return f
    def bruit(s):
        def f(im):
            rng = np.random.RandomState(0)
            return np.clip(im + rng.normal(0, s, im.shape), 0, 255).astype(np.uint8)
        return f
    def redim(k):
        def f(im):
            h, w = im.shape[:2]
            return cv2.resize(cv2.resize(im, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA), (w, h))
        return f
    A = {"aucune": lambda im: im}
    for q in [95, 90, 75, 50, 25, 10]: A[f"JPEG q{q}"] = jpeg(q)
    for s in [2, 5, 10, 20, 30, 50]: A[f"bruit σ={s}"] = bruit(s)
    A["flou 3x3"] = lambda im: cv2.GaussianBlur(im, (3, 3), 0)
    A["flou 5x5"] = lambda im: cv2.GaussianBlur(im, (5, 5), 0)
    A["redim. 75 %"] = redim(0.75)
    A["redim. 50 %"] = redim(0.5)
    A["luminosité +20"] = lambda im: np.clip(im.astype(int) + 20, 0, 255).astype(np.uint8)
    A["WhatsApp (½ taille + JPEG 70)"] = lambda im: jpeg(70)(redim(0.5)(im))
    return A


def comparer_tatouage(dossier_images=None, max_images=30):
    from watermark_dl import WatermarkDL, id_vers_bits, bits_vers_id, decoder_chase
    print("\n" + "=" * 62 + "\n  PARTIE 2 : TATOUAGE  —  LSB vs RÉSEAU DE NEURONES\n" + "=" * 62)
    if dossier_images is None:
        dossier_images = "images_test" if os.path.isdir("images_test") else "captures"
    fichiers = sorted(glob.glob(os.path.join(dossier_images, "*")))
    fichiers = [f for f in fichiers if f.lower().endswith((".png", ".jpg", ".jpeg"))]
    wm = WatermarkDL(chemin_bdd=":memory:")
    images, ignorees = [], 0
    for f in fichiers:
        im = cv2.imread(f)
        if im is None:
            continue
        if decoder_chase(wm.lire_logits(im))[0] is not None:   # déjà tatouée → on ne la tatoue pas 2 fois
            ignorees += 1; continue
        h, w = im.shape[:2]
        images.append(im[:h - h % 32, :w - w % 32])
        if len(images) >= max_images:
            break
    print(f"Dossier : {dossier_images} | {len(images)} images de test ({ignorees} déjà tatouées ignorées)")
    if len(images) < 10:
        print("⚠️  Moins de 10 images : résultats peu fiables. Ajoutez des photos normales dans images_test/")
    rng = np.random.RandomState(1)
    messages = [id_vers_bits(int(rng.randint(1, 2 ** 16))) for _ in images]
    tat_lsb = [lsb_cacher(im, m) for im, m in zip(images, messages)]
    tat_dl = [wm.cacher_bits(im, m) for im, m in zip(images, messages)]
    psnr_lsb = np.mean([psnr(a, b) for a, b in zip(images, tat_lsb)])
    psnr_dl = np.mean([psnr(a, b) for a, b in zip(images, tat_dl)])
    print(f"Invisibilité (PSNR, > 30 dB = invisible) : LSB {psnr_lsb:.1f} dB | réseau {psnr_dl:.1f} dB\n")

    lignes = []
    print(f"{'Attaque':<30}{'BER LSB':>10}{'BER réseau':>12}{'Lu LSB':>9}{'Lu réseau':>11}")
    for nom, f in attaques().items():
        b_l, b_d, ok_l, ok_d = [], [], 0, 0
        for m, a, b in zip(messages, tat_lsb, tat_dl):
            ll, (ld, _) = lsb_lire(f(a)), wm.lire_bits(f(b))
            b_l.append(np.mean(np.array(ll) != m)); b_d.append(np.mean(np.array(ld) != m))
            ok_l += int(ll == m); ok_d += int(ld == m)
        n = len(messages)
        l = dict(attaque=nom, BER_LSB_pct=round(100 * np.mean(b_l), 2), BER_DL_pct=round(100 * np.mean(b_d), 2),
                 lecture_ok_LSB_pct=round(100 * ok_l / n, 1), lecture_ok_DL_pct=round(100 * ok_d / n, 1))
        lignes.append(l)
        print(f"{nom:<30}{l['BER_LSB_pct']:>9.1f}%{l['BER_DL_pct']:>11.1f}%{l['lecture_ok_LSB_pct']:>8.0f}%{l['lecture_ok_DL_pct']:>10.0f}%")
    print("\nBER = % de bits faux (50 % = message détruit) | Lu = message complet récupéré")

    noms = [l["attaque"] for l in lignes]; x = np.arange(len(noms))
    plt.figure(figsize=(12, 4.5))
    plt.bar(x - 0.2, [l["lecture_ok_LSB_pct"] for l in lignes], 0.4, label="LSB (ancien)", color="#d9534f")
    plt.bar(x + 0.2, [l["lecture_ok_DL_pct"] for l in lignes], 0.4, label="Réseau de neurones (nouveau)", color="#2b8a3e")
    plt.xticks(x, noms, rotation=45, ha="right"); plt.ylabel("% de messages récupérés")
    plt.title("Survie du tatouage aux attaques"); plt.legend(loc="upper left", bbox_to_anchor=(1.01, 1)); plt.tight_layout()
    plt.savefig(f"{SORTIE}/tatouage_lsb_vs_dl.png", dpi=140); plt.close()

    # image d'exemple : original / tatouée / différence amplifiée
    i0 = images[0]; t0 = tat_dl[0]
    diff = np.clip(np.abs(t0.astype(int) - i0.astype(int)) * 10, 0, 255).astype(np.uint8)   # différence x10
    cv2.imwrite(f"{SORTIE}/exemple_original.png", i0)
    cv2.imwrite(f"{SORTIE}/exemple_tatouee_dl.png", t0)
    cv2.imwrite(f"{SORTIE}/exemple_difference_amplifiee.png", diff)
    return dict(nb_images=len(images), PSNR_LSB=round(psnr_lsb, 2), PSNR_DL=round(psnr_dl, 2), attaques=lignes)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--images", default=None, help="dossier d'images pour le test du tatouage")
    a = p.parse_args()
    rapport = {"date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
               "reconnaissance": comparer_reconnaissance(),
               "tatouage": comparer_tatouage(a.images)}
    json.dump(rapport, open(f"{SORTIE}/rapport_comparaison.json", "w"), indent=2, ensure_ascii=False)
    print(f"\n✅ Rapport : {SORTIE}/rapport_comparaison.json + graphiques PNG")

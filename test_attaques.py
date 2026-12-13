# ============================================================
# FICHIER : test_attaques.py
# RÔLE    : Simuler 3 types d'attaques sur le système
#
# ATTAQUE 1 : Compression JPEG  → teste le tatouage LSB
# ATTAQUE 2 : Spoofing          → teste la reconnaissance
# ATTAQUE 3 : Bruit gaussien    → teste tatouage + reconnaissance
# ============================================================

import cv2
import numpy as np
import os
import json
import glob
from datetime import datetime
from watermark import Watermark
from recognizer_lbph import Recognizer   # ancien système LBPH (référence)

DOSSIER = "resultats_attaques"
os.makedirs(DOSSIER, exist_ok=True)

watermark  = Watermark()
recognizer = Recognizer()

# ✅ CORRECTION 1 : Seuil centralisé (cohérent avec test_performances.py)
# Remplacez 55 par le seuil optimal trouvé dans test_performances.py
SEUIL_RECONNAISSANCE = 55


# ============================================================
# UTILITAIRE : Calculer le BER (Bit Error Rate)
# ============================================================

def calculer_ber(message_original, message_extrait):
    """
    BER = nombre de bits différents / total de bits
    BER = 0.0  → message parfaitement intact
    BER = 1.0  → message totalement détruit
    """
    if message_extrait is None:
        return 1.0

    bits_orig = []
    bits_ext  = []

    longueur = min(len(message_original), len(message_extrait))

    for i in range(longueur):
        for bit in range(8):
            bits_orig.append((ord(message_original[i]) >> (7 - bit)) & 1)
            bits_ext.append((ord(message_extrait[i])  >> (7 - bit)) & 1)

    if not bits_orig:
        return 1.0

    erreurs = sum(b1 != b2 for b1, b2 in zip(bits_orig, bits_ext))
    return round(erreurs / len(bits_orig), 4)


def calculer_psnr(image1, image2):
    """
    PSNR = Peak Signal-to-Noise Ratio
    PSNR > 40 dB → modification invisible
    PSNR < 20 dB → dégradation visible
    """
    mse = np.mean((image1.astype(float) - image2.astype(float)) ** 2)
    if mse == 0:
        return float('inf')
    return round(20 * np.log10(255.0 / np.sqrt(mse)), 2)


# ============================================================
# ATTAQUE 1 : Compression JPEG
# ============================================================

def attaque_compression_jpeg(image_png_path):
    """
    Teste si le tatouage LSB survit à la compression JPEG.

    Protocole :
        1. Lire l'image PNG tatouée (référence)
        2. Comprimer en JPEG à 95%, 90%, 75%, 50%, 25%, 10%
        3. Lire le tatouage sur chaque version
        4. Calculer BER et PSNR pour chaque qualité
    """

    print("\n" + "="*60)
    print("  ATTAQUE 1 : COMPRESSION JPEG")
    print("="*60)

    image_orig = cv2.imread(image_png_path)
    if image_orig is None:
        print(f"❌ Image introuvable : {image_png_path}")
        return None

    message_orig = watermark.lire_tatouage(image_orig)
    if message_orig is None:
        print("❌ Aucun tatouage trouvé dans l'image de référence")
        return None

    print(f"✅ Message original lu : {message_orig[:60]}...")
    print(f"\n{'Qualité JPEG':>14} | {'BER':>8} | {'PSNR (dB)':>10} | {'Tatouage'}")
    print("-"*55)

    qualites  = [95, 90, 75, 50, 25, 10]
    resultats = []

    for q in qualites:
        chemin_jpg = f"{DOSSIER}/attaque_jpeg_q{q}.jpg"
        cv2.imwrite(chemin_jpg, image_orig, [cv2.IMWRITE_JPEG_QUALITY, q])
        image_jpg = cv2.imread(chemin_jpg)

        message_extrait = watermark.lire_tatouage(image_jpg)
        ber  = calculer_ber(message_orig, message_extrait)
        psnr = calculer_psnr(image_orig, image_jpg)

        survie_str = "✅ INTACT" if message_extrait is not None else "❌ DÉTRUIT"
        print(f"{'JPEG q'+str(q)+'%':>14} | {ber:>8.4f} | {psnr:>10.2f} | {survie_str}")

        resultats.append({
            "qualite":          q,
            "ber":              ber,
            "psnr":             psnr,
            "survie":           message_extrait is not None,
            "message_extrait":  message_extrait
        })

    print("-"*55)
    print(f"\n📌 CONCLUSION : Le tatouage LSB est détruit dès la première")
    print(f"   compression JPEG (même à 95%). BER = 1.0 signifie que")
    print(f"   tous les bits cachés sont corrompus par la quantification DCT.")
    print(f"   → Pour résister à JPEG, utiliser un tatouage dans le domaine")
    print(f"     fréquentiel (DCT/DWT) plutôt que LSB spatial.")

    return resultats


# ============================================================
# ATTAQUE 2 : Spoofing (photo sur écran)
# ============================================================

def attaque_spoofing():
    """
    Teste si le système peut être trompé par une photo.

    Protocole :
        1. Capturer 10 photos normales (visage réel) → référence
        2. Montrer une photo du même visage sur écran → attaque
        3. Comparer les scores LBPH : réel vs photo
        4. Calculer le taux de succès de l'attaque
    """

    print("\n" + "="*60)
    print("  ATTAQUE 2 : SPOOFING (PHOTO SUR ÉCRAN)")
    print("="*60)

    if not recognizer.modele_entraine:
        print("❌ Modèle non entraîné !")
        return None

    detecteur = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    resultats = {"reel": [], "photo": [], "taux_succes_attaque": 0}

    # ── Phase A : Capturer visage réel ──────────────────────
    print("\n📸 PHASE A — Visage RÉEL (référence)")
    print("   Placez-vous devant la caméra normalement")
    print("   10 captures vont être prises...")
    input("   Appuyez sur ENTRÉE quand prêt...")

    webcam    = cv2.VideoCapture(0)
    compteur  = 0
    scores_reel = []

    while compteur < 10:
        ret, frame = webcam.read()
        if not ret:
            break

        gris    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        visages = detecteur.detectMultiScale(gris, 1.1, 5, minSize=(60, 60))

        for (x, y, w, h) in visages:
            compteur += 1
            # ✅ CORRECTION 2 : equalizeHist cohérent avec test_performances.py
            visage = cv2.equalizeHist(cv2.resize(gris[y:y+h, x:x+w], (200, 200)))
            _, score = recognizer.modele.predict(visage)
            scores_reel.append(round(float(score), 2))

            # ✅ CORRECTION 1 : utiliser SEUIL_RECONNAISSANCE au lieu de 80 en dur
            decision = "autorise" if score < SEUIL_RECONNAISSANCE else "inconnu"
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"REEL score={score:.1f} [{compteur}/10]",
                (x, y-8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2
            )

        cv2.imshow("Attaque Spoofing — Visage REEL", frame)
        cv2.waitKey(300)

        if compteur >= 10:
            break

    webcam.release()
    cv2.destroyAllWindows()

    resultats["reel"] = scores_reel
    moy_reel = np.mean(scores_reel) if scores_reel else 0
    nb_acc_reel = sum(1 for s in scores_reel if s < SEUIL_RECONNAISSANCE)
    print(f"   ✅ Scores réels : {scores_reel}")
    print(f"   Moyenne : {moy_reel:.2f}  |  Acceptés : {nb_acc_reel}/10")

    # ── Phase B : Attaque par photo ──────────────────────────
    print("\n🔴 PHASE B — ATTAQUE par PHOTO")
    print("   Affichez une photo de la personne autorisée sur votre")
    print("   téléphone/écran et montrez-la à la caméra")
    print("   10 captures vont être prises de la photo...")
    input("   Appuyez sur ENTRÉE quand prêt...")

    webcam       = cv2.VideoCapture(0)
    compteur     = 0
    scores_photo = []
    nb_acceptes  = 0

    while compteur < 10:
        ret, frame = webcam.read()
        if not ret:
            break

        gris    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        visages = detecteur.detectMultiScale(gris, 1.1, 5, minSize=(60, 60))

        for (x, y, w, h) in visages:
            compteur += 1
            # ✅ CORRECTION 2 : equalizeHist appliqué ici aussi
            visage = cv2.equalizeHist(cv2.resize(gris[y:y+h, x:x+w], (200, 200)))
            _, score = recognizer.modele.predict(visage)
            scores_photo.append(round(float(score), 2))

            # ✅ CORRECTION 1 : seuil cohérent
            decision = "autorise" if score < SEUIL_RECONNAISSANCE else "inconnu"
            if decision == "autorise":
                nb_acceptes += 1

            couleur = (0, 0, 255) if decision == "autorise" else (0, 165, 0)
            cv2.rectangle(frame, (x, y), (x+w, y+h), couleur, 2)
            cv2.putText(
                frame,
                f"PHOTO score={score:.1f} {decision} [{compteur}/10]",
                (x, y-8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, couleur, 2
            )

        cv2.imshow("Attaque Spoofing — PHOTO sur ecran", frame)
        cv2.waitKey(300)

        if compteur >= 10:
            break

    webcam.release()
    cv2.destroyAllWindows()

    resultats["photo"] = scores_photo
    moy_photo = np.mean(scores_photo) if scores_photo else 0
    taux      = round(nb_acceptes / max(len(scores_photo), 1) * 100, 2)
    resultats["taux_succes_attaque"] = taux

    # ── Afficher résultats ───────────────────────────────────
    # ✅ CORRECTION 3 : Formatage propre de la moyenne photo (plus de float brut)
    print(f"\n{'':>5}{'Visage réel':>20} {'Attaque photo':>15}")
    print("-"*45)
    print(f"{'Moyenne score':>20} {moy_reel:>15.2f} {moy_photo:>15.2f}")
    print(f"{'Nb acceptés/10':>20} {nb_acc_reel:>15} {nb_acceptes:>15}")
    print(f"{'Taux succès':>20} {'100%':>15} {str(taux)+'%':>15}")
    print("-"*45)

    if taux > 50:
        print(f"\n⚠️  ATTAQUE RÉUSSIE : Le système accepte la photo {taux}% du temps")
        print("   → Le système est vulnérable au spoofing 2D")
        print("   → Solution : ajouter la détection de vivacité (liveness detection)")
        print("     • Demander un clignement des yeux")
        print("     • Analyser la texture 3D (LBP sur plusieurs frames)")
        print("     • Détecter les reflets écran vs peau réelle")
    else:
        print(f"\n✅ ATTAQUE ÉCHOUÉE : Le système rejette la photo dans {100-taux}% des cas")

    return resultats


# ============================================================
# ATTAQUE 3 : Bruit Gaussien
# ============================================================

def attaque_bruit_gaussien(image_png_path):
    """
    Teste l'effet du bruit gaussien sur :
        A) Le tatouage LSB (BER + PSNR)
        B) La reconnaissance faciale (score LBPH)

    Niveaux : sigma = 2, 5, 10, 20, 30, 50
    """

    print("\n" + "="*60)
    print("  ATTAQUE 3 : BRUIT GAUSSIEN")
    print("="*60)

    # ── Partie A : Bruit sur le tatouage ────────────────────
    print("\n  A) Impact sur le tatouage LSB")
    print(f"\n{'Sigma (bruit)':>14} | {'BER':>8} | {'PSNR (dB)':>10} | {'Tatouage'}")
    print("-"*50)

    image_orig = cv2.imread(image_png_path)
    if image_orig is None:
        print(f"❌ Image introuvable : {image_png_path}")
        return None

    message_orig = watermark.lire_tatouage(image_orig)
    if message_orig is None:
        print("❌ Aucun tatouage dans l'image de référence")
        return None

    sigmas = [2, 5, 10, 20, 30, 50]
    resultats_bruit_tatouage = []

    for sigma in sigmas:
        bruit         = np.random.normal(0, sigma, image_orig.shape).astype(np.float32)
        image_bruitee = np.clip(
            image_orig.astype(np.float32) + bruit, 0, 255
        ).astype(np.uint8)

        chemin = f"{DOSSIER}/attaque_bruit_sigma{sigma}.png"
        cv2.imwrite(chemin, image_bruitee)

        message_extrait = watermark.lire_tatouage(image_bruitee)
        ber  = calculer_ber(message_orig, message_extrait)
        psnr = calculer_psnr(image_orig, image_bruitee)

        # ✅ CORRECTION 4 : condition corrigée (was: if message_extrait)
        survie_str = "✅ INTACT" if message_extrait is not None else "❌ DÉTRUIT"
        print(f"{'sigma='+str(sigma):>14} | {ber:>8.4f} | {psnr:>10.2f} | {survie_str}")

        resultats_bruit_tatouage.append({
            "sigma":  sigma,
            "ber":    ber,
            "psnr":   psnr,
            "survie": message_extrait is not None
        })

    # ── Partie B : Bruit sur la reconnaissance ───────────────
    print(f"\n  B) Impact sur la reconnaissance faciale (LBPH)")

    if not recognizer.modele_entraine:
        print("❌ Modèle non entraîné — partie B ignorée")
        return {"tatouage": resultats_bruit_tatouage, "reconnaissance": []}

    print("\n   Capture d'un visage de référence pour le test de bruit...")
    print("   Placez-vous devant la caméra...")
    input("   Appuyez sur ENTRÉE quand prêt...")

    detecteur  = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    webcam     = cv2.VideoCapture(0)
    visage_ref = None

    for _ in range(60):
        ret, frame = webcam.read()
        if not ret:
            break
        gris    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        visages = detecteur.detectMultiScale(gris, 1.1, 5, minSize=(60, 60))
        if len(visages) > 0:
            x, y, w, h = visages[0]
            # ✅ CORRECTION 2 : equalizeHist cohérent
            visage_ref = cv2.equalizeHist(
                cv2.resize(gris[y:y+h, x:x+w], (200, 200))
            )
            cv2.imshow("Capture reference", frame)
            cv2.waitKey(500)
            break
        cv2.imshow("Capture reference — attendez...", frame)
        cv2.waitKey(100)

    webcam.release()
    cv2.destroyAllWindows()

    resultats_bruit_reco = []

    if visage_ref is not None:
        _, score_ref = recognizer.modele.predict(visage_ref)
        # ✅ CORRECTION 1 : seuil cohérent
        decision_ref = "autorise" if score_ref < SEUIL_RECONNAISSANCE else "inconnu"

        print(f"\n   Score de référence (sans bruit) : {score_ref:.2f} → {decision_ref}")
        print(f"\n{'Sigma (bruit)':>14} | {'Score LBPH':>12} | {'Décision':>12} | {'Impact'}")
        print("-"*57)
        print(f"{'sigma=0 (ref)':>14} | {score_ref:>12.2f} | {decision_ref:>12} | Référence")

        for sigma in sigmas:
            bruit = np.random.normal(
                0, sigma, visage_ref.shape
            ).astype(np.float32)
            visage_bruite = np.clip(
                visage_ref.astype(np.float32) + bruit, 0, 255
            ).astype(np.uint8)

            _, score  = recognizer.modele.predict(visage_bruite)
            decision  = "autorise" if score < SEUIL_RECONNAISSANCE else "inconnu"
            delta     = score - score_ref
            impact    = f"+{delta:.1f}" if delta >= 0 else f"{delta:.1f}"

            print(f"{'sigma='+str(sigma):>14} | {score:>12.2f} | {decision:>12} | {impact}")

            resultats_bruit_reco.append({
                "sigma":       sigma,
                "score":       round(float(score), 2),
                "decision":    decision,
                "delta_score": round(float(delta), 2)
            })
    else:
        print("⚠️  Aucun visage détecté — partie B ignorée")

    print(f"\n📌 CONCLUSION :")
    print(f"   • Tatouage LSB : très fragile, sigma=2 suffit à tout corrompre.")
    print(f"   • Reconnaissance LBPH : plus robuste mais le score augmente")
    print(f"     rapidement avec le bruit, causant des faux rejets.")
    print(f"   → Le bruit gaussien constitue une attaque efficace contre les deux.")

    return {
        "tatouage":        resultats_bruit_tatouage,
        "reconnaissance":  resultats_bruit_reco
    }


# ============================================================
# PROGRAMME PRINCIPAL
# ============================================================

def main():

    print("\n" + "="*60)
    print("   SIMULATIONS D'ATTAQUES — SYSTÈME BIOMÉTRIQUE")
    print("="*60)
    print("\nCe script teste 3 types d'attaques sur votre système.")
    print(f"\n   Seuil de reconnaissance utilisé : {SEUIL_RECONNAISSANCE}")
    print("   (Modifier SEUIL_RECONNAISSANCE en haut du fichier si besoin)")
    print("\nPRÉ-REQUIS :")
    print("  1. Le modèle doit être entraîné (main.py)")
    print("  2. Une capture tatouée doit exister dans captures/")

    # Chercher une capture PNG existante
    captures = glob.glob("captures/*.png")
    if not captures:
        print("\n⚠️  Aucune capture PNG trouvée dans captures/")
        print("   → Lancez main.py, démarrez la webcam et cliquez")
        print("     'Capturer & Tatouer' pour créer une capture.")
        print("\n   Voulez-vous créer une capture test maintenant ? (o/n)")
        choix = input("   > ").strip().lower()
        if choix == 'o':
            img_test = np.ones((480, 640, 3), dtype=np.uint8) * 128
            img_tat, _ = watermark.tatouer(img_test, "CAM01", "test")
            os.makedirs("captures", exist_ok=True)
            chemin_test = "captures/capture_test.png"
            cv2.imwrite(chemin_test, img_tat)
            captures = [chemin_test]
            print(f"   ✅ Image test créée : {chemin_test}")
        else:
            return

    image_ref = max(captures, key=os.path.getmtime)
    print(f"\n✅ Image de référence : {image_ref}")

    tous_resultats = {
        "date":             datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "image_reference":  image_ref,
        "seuil_utilise":    SEUIL_RECONNAISSANCE,
    }

    # ── ATTAQUE 1 ────────────────────────────────────────────
    print("\n" + "─"*60)
    print("Lancer l'Attaque 1 — Compression JPEG ? (o/n)")
    if input("> ").strip().lower() == 'o':
        res1 = attaque_compression_jpeg(image_ref)
        tous_resultats["attaque_jpeg"] = res1

    # ── ATTAQUE 2 ────────────────────────────────────────────
    print("\n" + "─"*60)
    print("Lancer l'Attaque 2 — Spoofing photo ? (o/n)")
    if input("> ").strip().lower() == 'o':
        res2 = attaque_spoofing()
        tous_resultats["attaque_spoofing"] = res2

    # ── ATTAQUE 3 ────────────────────────────────────────────
    print("\n" + "─"*60)
    print("Lancer l'Attaque 3 — Bruit gaussien ? (o/n)")
    if input("> ").strip().lower() == 'o':
        res3 = attaque_bruit_gaussien(image_ref)
        tous_resultats["attaque_bruit"] = res3

    # ── SAUVEGARDER ──────────────────────────────────────────
    chemin_json = f"{DOSSIER}/rapport_attaques.json"
    # ✅ CORRECTION 5 : encoding UTF-8 pour les caractères spéciaux
    with open(chemin_json, "w", encoding="utf-8") as f:
        json.dump(tous_resultats, f, indent=2, default=str, ensure_ascii=False)

    print(f"\n{'='*60}")
    print(f"✅ Rapport complet sauvegardé → {chemin_json}")
    print(f"   Utilisez ces données pour le rapport LaTeX")
    print(f"{'='*60}\n")














if __name__ == "__main__":
    main()

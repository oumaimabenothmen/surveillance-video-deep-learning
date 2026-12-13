# ============================================================
# FICHIER : test_performances.py
# RÔLE    : Mesurer FAR, FRR, EER et autres métriques
# USAGE   : python test_performances.py
# ============================================================

import cv2
import numpy as np
import os
import json
import time
from datetime import datetime
from recognizer_lbph import Recognizer   # ancien système LBPH (référence)


# ============================================================
# CONFIGURATION
# ============================================================

SEUILS_A_TESTER = [40, 50, 60, 70, 80, 90, 100, 120]
NB_TESTS_PAR_PERSONNE = 20
DOSSIER_RESULTATS = "resultats_tests"


# ============================================================
# CLASSE PRINCIPALE DE TEST
# ============================================================

class TesteurPerformances:

    def __init__(self):
        self.recognizer = Recognizer()
        os.makedirs(DOSSIER_RESULTATS, exist_ok=True)
        os.makedirs(f"{DOSSIER_RESULTATS}/photos_test", exist_ok=True)
        self.resultats = {
            "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "tests_autorises": [],
            "tests_inconnus": [],
            "metriques_par_seuil": {}
        }


    # ──────────────────────────────────────────────────────
    # ÉTAPE 1 : Capturer les photos de test
    # ──────────────────────────────────────────────────────

    def capturer_photos_test(self, nom_personne, type_test="autorise", nb_photos=20):
        """
        Ouvre la webcam et capture des photos pour les tests.
        Une photo toutes les 0.3 secondes — UN seul visage à la fois.
        """

        dossier = f"{DOSSIER_RESULTATS}/photos_test/{nom_personne}"
        os.makedirs(dossier, exist_ok=True)

        detecteur = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

        webcam = cv2.VideoCapture(0)
        if not webcam.isOpened():
            print("❌ Webcam introuvable")
            return []

        print(f"\n{'='*55}")
        print(f"📸 CAPTURE TEST — {nom_personne} ({type_test})")
        print(f"{'='*55}")
        print(f"→ Placez le visage de '{nom_personne}' devant la caméra")
        print(f"→ {nb_photos} photos seront prises automatiquement")
        print(f"→ Appuyez sur Q pour annuler")

        photos_capturees  = []
        compteur          = 0
        derniere_capture  = 0

        couleur = (0, 255, 0) if type_test == "autorise" else (0, 0, 255)

        while compteur < nb_photos:
            ret, frame = webcam.read()
            if not ret:
                break

            gris    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            visages = detecteur.detectMultiScale(
                gris, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
            )

            maintenant = time.time()

            if len(visages) > 0 and (maintenant - derniere_capture) >= 0.3:

                # Prendre uniquement le plus grand visage
                visages_tries = sorted(
                    visages, key=lambda v: v[2] * v[3], reverse=True
                )
                x, y, w, h = visages_tries[0]

                compteur         += 1
                derniere_capture  = maintenant

                # ✅ CORRECTION 1 : Égalisation d'histogramme pour normaliser l'éclairage
                visage_brut = cv2.resize(gris[y:y+h, x:x+w], (200, 200))
                visage      = cv2.equalizeHist(visage_brut)

                chemin = f"{dossier}/test_{compteur:03d}.jpg"
                cv2.imwrite(chemin, visage)
                photos_capturees.append(chemin)

                cv2.rectangle(frame, (x, y), (x+w, y+h), couleur, 2)
                cv2.putText(
                    frame,
                    f"{type_test.upper()} — Photo {compteur}/{nb_photos}",
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, couleur, 2
                )

            elif len(visages) == 0:
                cv2.putText(
                    frame,
                    "Aucun visage — placez-vous face a la camera",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2
                )
            else:
                cv2.putText(
                    frame,
                    f"Photo {compteur}/{nb_photos} — Patientez...",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 165, 0), 2
                )

            # Barre de progression
            if nb_photos > 0:
                progression = int((compteur / nb_photos) * frame.shape[1])
                cv2.rectangle(
                    frame,
                    (0, frame.shape[0] - 12),
                    (progression, frame.shape[0]),
                    couleur, -1
                )

            cv2.imshow(
                f"Test {type_test} — {nom_personne}  [{compteur}/{nb_photos}]",
                frame
            )

            if cv2.waitKey(30) & 0xFF == ord('q'):
                break

        webcam.release()
        cv2.destroyAllWindows()
        print(f"✅ {compteur} photos capturées → {dossier}")
        return photos_capturees


    # ──────────────────────────────────────────────────────
    # ÉTAPE 2 : Tester les photos avec différents seuils
    # ──────────────────────────────────────────────────────

    def tester_photos(self, liste_photos, type_attendu, seuil):
        """
        Teste chaque photo et retourne les scores de confiance.

        type_attendu :
            "autorise" → on s'attend à ce que le modèle accepte
            "inconnu"  → on s'attend à ce que le modèle rejette

        ✅ CORRECTION 2 : Égalisation d'histogramme appliquée avant predict()
        """

        if not self.recognizer.modele_entraine:
            print("❌ Modèle non entraîné !")
            return []

        resultats = []

        for chemin_photo in liste_photos:
            image = cv2.imread(chemin_photo, cv2.IMREAD_GRAYSCALE)
            if image is None:
                continue

            if image.shape != (200, 200):
                image = cv2.resize(image, (200, 200))

            # ✅ CORRECTION 2 : Normalisation éclairage avant prédiction
            image = cv2.equalizeHist(image)

            id_predit, score = self.recognizer.modele.predict(image)

            decision = "autorise" if score < seuil else "inconnu"
            correct  = (decision == type_attendu)

            resultats.append({
                "photo":        os.path.basename(chemin_photo),
                "score":        round(float(score), 2),
                "id_predit":    int(id_predit),
                "decision":     decision,
                "type_attendu": type_attendu,
                "correct":      correct
            })

        return resultats


    # ──────────────────────────────────────────────────────
    # ÉTAPE 3 : Calculer FAR, FRR, EER pour chaque seuil
    # ──────────────────────────────────────────────────────

    def calculer_metriques(self, resultats_autorises, resultats_inconnus):
        """
        FAR (False Acceptance Rate) = inconnus acceptés / total inconnus
        FRR (False Rejection Rate)  = autorisés rejetés / total autorisés
        EER (Equal Error Rate)      = seuil où FAR ≈ FRR

        ✅ CORRECTION 3 : Calcul du seuil optimal basé sur les données réelles
        """

        metriques = {}

        for seuil in SEUILS_A_TESTER:

            res_auth = []
            for r in resultats_autorises:
                decision = "autorise" if r["score"] < seuil else "inconnu"
                res_auth.append({
                    **r,
                    "decision": decision,
                    "correct":  decision == "autorise"
                })

            res_inc = []
            for r in resultats_inconnus:
                decision = "autorise" if r["score"] < seuil else "inconnu"
                res_inc.append({
                    **r,
                    "decision": decision,
                    "correct":  decision == "inconnu"
                })

            nb_autorises = len(res_auth)
            nb_inconnus  = len(res_inc)

            faux_rejets   = sum(1 for r in res_auth if not r["correct"])
            faux_acceptes = sum(1 for r in res_inc  if not r["correct"])

            FRR = (faux_rejets   / nb_autorises * 100) if nb_autorises > 0 else 0
            FAR = (faux_acceptes / nb_inconnus  * 100) if nb_inconnus  > 0 else 0

            total_correct = (
                sum(1 for r in res_auth if r["correct"]) +
                sum(1 for r in res_inc  if r["correct"])
            )
            total     = nb_autorises + nb_inconnus
            precision = (total_correct / total * 100) if total > 0 else 0

            metriques[seuil] = {
                "seuil":          seuil,
                "FAR":            round(FAR, 2),
                "FRR":            round(FRR, 2),
                "precision":      round(precision, 2),
                "faux_acceptes":  faux_acceptes,
                "faux_rejets":    faux_rejets,
                "nb_inconnus":    nb_inconnus,
                "nb_autorises":   nb_autorises,
            }

        # EER : seuil où |FAR - FRR| est minimal
        eer_seuil  = min(
            SEUILS_A_TESTER,
            key=lambda s: abs(metriques[s]["FAR"] - metriques[s]["FRR"])
        )
        eer_valeur = (metriques[eer_seuil]["FAR"] + metriques[eer_seuil]["FRR"]) / 2

        # ✅ CORRECTION 3 : Calcul du seuil optimal réel (meilleure précision)
        seuil_optimal = max(
            SEUILS_A_TESTER,
            key=lambda s: metriques[s]["precision"]
        )

        return metriques, eer_seuil, round(eer_valeur, 2), seuil_optimal


    # ──────────────────────────────────────────────────────
    # ÉTAPE 4 : Afficher et sauvegarder le rapport
    # ──────────────────────────────────────────────────────

    def afficher_rapport(self, metriques, eer_seuil, eer_valeur, seuil_optimal):
        """
        ✅ CORRECTION 4 : Le seuil optimal affiché est calculé depuis les données réelles,
        pas figé à 80 en dur.
        """

        print("\n" + "="*65)
        print("     RAPPORT DE PERFORMANCES — SYSTÈME BIOMÉTRIQUE")
        print("="*65)

        print(f"\n{'Seuil':>8} | {'FAR (%)':>10} | {'FRR (%)':>10} | "
              f"{'Précision':>10} | Note")
        print("-"*70)

        for seuil in SEUILS_A_TESTER:
            m          = metriques[seuil]
            eer_marker = " ← EER"         if seuil == eer_seuil    else ""
            optimal    = " ★ OPTIMAL"     if seuil == seuil_optimal else ""
            print(
                f"{seuil:>8} | {m['FAR']:>10.2f} | {m['FRR']:>10.2f} | "
                f"{m['precision']:>10.2f} |{eer_marker}{optimal}"
            )

        print("="*65)
        print(f"\n📊 RÉSULTATS CLÉS :")
        print(f"   EER              = {eer_valeur:.2f}%  (au seuil = {eer_seuil})")
        print(f"   Seuil optimal    = {seuil_optimal}  (meilleure précision = {metriques[seuil_optimal]['precision']:.2f}%)")
        print(f"   FAR au seuil optimal = {metriques[seuil_optimal]['FAR']:.2f}%")
        print(f"   FRR au seuil optimal = {metriques[seuil_optimal]['FRR']:.2f}%")

        print(f"\n📌 INTERPRÉTATION :")
        far_opt = metriques[seuil_optimal]["FAR"]
        frr_opt = metriques[seuil_optimal]["FRR"]

        if far_opt < 5 and frr_opt < 10:
            print("   ✅ Système performant : FAR faible et FRR acceptable")
        elif far_opt > 20:
            print("   ⚠️  FAR élevé : risque de sécurité")
            print(f"   → Recommandation : utiliser un seuil ≤ {seuil_optimal - 10}")
            print("   → Réentraîner avec plus de photos variées (50-100 par personne)")
        elif frr_opt > 30:
            print("   ⚠️  FRR élevé : trop de rejets")
            print(f"   → Recommandation : augmenter le seuil à {seuil_optimal + 10}")

        print(f"\n   • Seuil bas  (ex: 40)  → FAR↓ sécurité↑  mais FRR↑ inconfort↑")
        print(f"   • Seuil haut (ex: 120) → FRR↓ confort↑   mais FAR↑ risque↑")
        print(f"   • EER ({eer_seuil}) = meilleur compromis théorique")
        print(f"   • Optimal ({seuil_optimal}) = meilleur compromis sur vos données")
        print("="*65)

        return metriques[seuil_optimal]


    def sauvegarder_rapport_json(self, metriques, eer_seuil, eer_valeur, seuil_optimal):

        rapport = {
            "date":              datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "eer_seuil":         eer_seuil,
            "eer_valeur":        eer_valeur,
            # ✅ CORRECTION 5 : seuil_systeme calculé dynamiquement
            "seuil_systeme":     seuil_optimal,
            "metriques_par_seuil": metriques
        }

        chemin = f"{DOSSIER_RESULTATS}/rapport_metriques.json"
        with open(chemin, "w", encoding="utf-8") as f:
            json.dump(rapport, f, indent=2, ensure_ascii=False)

        print(f"\n💾 Rapport sauvegardé → {chemin}")
        return chemin


# ============================================================
# PROGRAMME PRINCIPAL
# ============================================================

def main():

    testeur = TesteurPerformances()

    print("\n" + "="*55)
    print("   TEST DE PERFORMANCES — SYSTÈME BIOMÉTRIQUE LBPH")
    print("="*55)

    if not testeur.recognizer.modele_entraine:
        print("❌ ERREUR : Aucun modèle entraîné !")
        print("   → Lancez d'abord main.py et entraînez le modèle")
        return

    print("\n📋 ÉTAPES DU TEST :")
    print("   1. Capturer votre visage (AUTORISÉ)  — 20 photos")
    print("   2. Capturer visage inconnu 1          — 20 photos")
    print("   3. Capturer visage inconnu 2          — 20 photos")
    print("   4. Calculer FAR / FRR / EER")
    print("\nAppuyez sur ENTRÉE pour commencer...")
    input()

    # ── PHASE 1 : Visage autorisé ────────────────────────────
    print("\n🟢 PHASE 1 : Votre visage (AUTORISÉ)")
    print("   Vous allez être filmé — restez face à la caméra")
    nom_autorise = input("   Votre prénom : ").strip() or "autorise"
    input("   Appuyez sur ENTRÉE quand vous êtes prêt...")

    photos_autorises = testeur.capturer_photos_test(
        nom_autorise, "autorise", NB_TESTS_PAR_PERSONNE
    )

    if len(photos_autorises) < 5:
        print("⚠️  Trop peu de photos capturées. Recommencez.")
        return

    # ── PHASE 2 : Visages inconnus ───────────────────────────
    photos_inconnus = []

    for i in range(1, 3):
        print(f"\n🔴 PHASE {i+1} : Visage INCONNU {i}")
        print("   Demandez à quelqu'un d'autre de se placer devant la caméra")
        nom_inconnu = input(f"   Nom de la personne {i} : ").strip() or f"inconnu_{i}"
        input("   Appuyez sur ENTRÉE quand prêt...")

        photos = testeur.capturer_photos_test(
            nom_inconnu, "inconnu", NB_TESTS_PAR_PERSONNE
        )
        photos_inconnus.extend(photos)

    if len(photos_inconnus) < 5:
        print("⚠️  Trop peu de photos inconnus. Utilisation de données de secours.")
        photos_inconnus = photos_autorises[:10]

    # ── PHASE 3 : Calcul des métriques ──────────────────────
    print("\n⚙️  Calcul des métriques en cours...")

    # ✅ CORRECTION 6 : On passe le seuil 80 uniquement pour le premier appel
    # (juste pour avoir des résultats bruts), le vrai seuil sera calculé ensuite
    res_autorises = testeur.tester_photos(photos_autorises, "autorise", seuil=80)
    res_inconnus  = testeur.tester_photos(photos_inconnus,  "inconnu",  seuil=80)

    # ✅ CORRECTION 3 : calculer_metriques retourne maintenant aussi seuil_optimal
    metriques, eer_seuil, eer_valeur, seuil_optimal = testeur.calculer_metriques(
        res_autorises, res_inconnus
    )

    # ── PHASE 4 : Rapport ────────────────────────────────────
    # ✅ CORRECTION 4 : afficher_rapport reçoit seuil_optimal
    testeur.afficher_rapport(metriques, eer_seuil, eer_valeur, seuil_optimal)
    testeur.sauvegarder_rapport_json(metriques, eer_seuil, eer_valeur, seuil_optimal)

    # ── Recalcul des résultats avec le seuil optimal ─────────
    res_autorises_opt = testeur.tester_photos(photos_autorises, "autorise", seuil=seuil_optimal)
    res_inconnus_opt  = testeur.tester_photos(photos_inconnus,  "inconnu",  seuil=seuil_optimal)

    # Scores individuels
    print(f"\n📊 SCORES INDIVIDUELS — Visage autorisé (seuil={seuil_optimal}) :")
    print(f"   {'Photo':<15} {'Score LBPH':>12} {'Décision':>20}")
    print(f"   {'-'*50}")
    for r in res_autorises_opt[:10]:
        ok = "✓" if r["correct"] else "✗"
        print(f"   {r['photo']:<15} {r['score']:>12.1f} {r['decision']:>20} {ok}")

    print(f"\n📊 SCORES INDIVIDUELS — Visages inconnus (seuil={seuil_optimal}) :")
    print(f"   {'Photo':<15} {'Score LBPH':>12} {'Décision':>20}")
    print(f"   {'-'*50}")
    for r in res_inconnus_opt[:10]:
        ok = "✓" if r["correct"] else "✗"
        print(f"   {r['photo']:<15} {r['score']:>12.1f} {r['decision']:>20} {ok}")

    print(f"\n✅ Test terminé ! Résultats dans '{DOSSIER_RESULTATS}/'")
    print(f"   → Seuil recommandé pour votre système : {seuil_optimal}")
    print("   → Utilisez ces données pour rédiger le rapport\n")

















if __name__ == "__main__":
    main()

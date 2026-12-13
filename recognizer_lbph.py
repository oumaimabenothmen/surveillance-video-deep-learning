# ============================================================
# FICHIER : recognizer_lbph.py  (ANCIENNE VERSION — LBPH, gardée pour la comparaison)
# ============================================================

import cv2
import numpy as np
import os
import time


class Recognizer:

    def __init__(self):
        self.modele = cv2.face.LBPHFaceRecognizer_create()
        chemin = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.detecteur = cv2.CascadeClassifier(chemin)
        self.chemin_modele = "modele_visages.yml"

        # ── Seuil corrigé selon les tests de performance ─────
        # Scores autorisés  : 35–48  → bien en dessous de 50
        # Scores inconnus   : 63–93  → bien au dessus de 50
        # EER = 0% au seuil 50 → séparation parfaite
        self.seuil_confiance = 50    # ← WAS 45, NOW 50
        # ────────────────────────────────────────────────────

        self.db = None   # Injecté depuis main.py

        if os.path.exists(self.chemin_modele):
            self.modele.read(self.chemin_modele)
            self.modele_entraine = True
            print("✅ Modèle de reconnaissance chargé")
        else:
            self.modele_entraine = False
            print("ℹ️  Aucun modèle trouvé — entraînement nécessaire")


    def capturer_visages(self, nom_personne, id_personne, nb_photos=30):
        """
        Capture exactement nb_photos photos, UNE PAR UNE,
        avec un délai de 0.3 seconde entre chaque capture.
        """
        os.makedirs("photos_visages", exist_ok=True)
        webcam = cv2.VideoCapture(0)

        if not webcam.isOpened():
            print("❌ Webcam introuvable")
            return False

        print(f"📸 Capture de '{nom_personne}' — Regardez la caméra !")

        compteur         = 0
        derniere_capture = 0

        while compteur < nb_photos:
            ret, frame = webcam.read()
            if not ret:
                break

            gris    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            visages = self.detecteur.detectMultiScale(
                gris, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
            )

            maintenant = time.time()

            if len(visages) > 0 and (maintenant - derniere_capture) >= 0.3:

                visages_tries = sorted(
                    visages, key=lambda v: v[2] * v[3], reverse=True
                )
                x, y, w, h   = visages_tries[0]
                compteur     += 1
                derniere_capture = maintenant

                visage_rogne = gris[y:y+h, x:x+w]
                visage_redim = cv2.resize(visage_rogne, (200, 200))
                chemin_photo = f"photos_visages/id{id_personne}_{compteur}.jpg"
                cv2.imwrite(chemin_photo, visage_redim)

                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    f"Photo {compteur}/{nb_photos}",
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
                )

            elif len(visages) == 0:
                cv2.putText(
                    frame,
                    "Aucun visage — placez-vous face a la camera",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2
                )
            else:
                for (x, y, w, h) in visages:
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 165, 0), 2)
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
                    (0, 255, 0), -1
                )

            cv2.imshow(
                f"Capture — {nom_personne}  [{compteur}/{nb_photos}]  (Q pour annuler)",
                frame
            )

            if cv2.waitKey(30) & 0xFF == ord('q'):
                break

        webcam.release()
        cv2.destroyAllWindows()
        print(f"✅ {compteur} photos capturées pour '{nom_personne}'")
        return compteur > 0


    def entrainer(self):
        visages = []
        labels  = []
        dossier = "photos_visages"

        if not os.path.exists(dossier):
            print("❌ Aucun dossier de photos trouvé")
            return False

        for fichier in os.listdir(dossier):
            if not fichier.endswith(".jpg"):
                continue
            try:
                id_personne = int(fichier.split("_")[0].replace("id", ""))
            except:
                continue

            chemin = os.path.join(dossier, fichier)
            image  = cv2.imread(chemin, cv2.IMREAD_GRAYSCALE)
            if image is not None:
                visages.append(image)
                labels.append(id_personne)

        if len(visages) == 0:
            print("❌ Aucune photo trouvée")
            return False

        print(f"🧠 Entraînement sur {len(visages)} photos...")
        self.modele.train(visages, np.array(labels))
        self.modele.save(self.chemin_modele)
        self.modele_entraine = True
        print("✅ Modèle entraîné et sauvegardé !")
        return True


    def reconnaitre(self, frame):
        """
        Reconnaît les visages ET consulte la BDD pour le vrai statut.
        Retourne : frame_annotee, resultats [{nom, statut, confiance}]
        """
        resultats = []
        gris      = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        visages = self.detecteur.detectMultiScale(
            gris, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
        )

        for (x, y, w, h) in visages:
            visage_rogne = cv2.resize(gris[y:y+h, x:x+w], (200, 200))

            if self.modele_entraine:
                id_predit, confiance = self.modele.predict(visage_rogne)

                if confiance < self.seuil_confiance:
                    # ── Reconnu → consulter la BDD ──────────
                    if self.db is not None:
                        nom, statut = self.db.get_statut_par_id(id_predit)
                    else:
                        nom, statut = f"ID:{id_predit}", "autorise"

                    if statut == "autorise":
                        couleur   = (0, 255, 0)      # Vert
                        label_aff = f"{nom} ✓ ({int(confiance)})"
                    else:
                        couleur   = (0, 165, 255)    # Orange
                        label_aff = f"{nom} ✗ ({int(confiance)})"

                else:
                    # ── Inconnu ──────────────────────────────
                    nom       = "Inconnu"
                    statut    = "inconnu"
                    couleur   = (0, 0, 255)          # Rouge
                    label_aff = f"Inconnu ({int(confiance)})"

                resultats.append({
                    "nom":       nom,
                    "statut":    statut,
                    "confiance": int(confiance)
                })

            else:
                statut    = "non_entraine"
                label_aff = "? (non entraine)"
                couleur   = (255, 165, 0)
                resultats.append({
                    "nom":       "?",
                    "statut":    statut,
                    "confiance": 0
                })

            # Dessiner rectangle + étiquette
            cv2.rectangle(frame, (x, y), (x+w, y+h), couleur, 2)
            cv2.rectangle(frame, (x, y-30), (x+w, y), couleur, -1)
            cv2.putText(
                frame, label_aff,
                (x+4, y-8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255, 255, 255), 1
            )

        return frame, resultats
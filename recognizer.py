# ============================================================
# FICHIER : recognizer.py   (VERSION DEEP LEARNING)
# RÔLE    : Reconnaître les visages avec deux réseaux de neurones (CNN)
#
#   1. YuNet  (CNN de détection)   → trouve les visages + 5 points clés
#                                    (yeux, nez, coins de la bouche)
#   2. SFace  (CNN de reconnaissance, MobileFaceNet entraîné avec la
#              perte SFace sur MS-Celeb-1M) → transforme chaque visage
#              en une EMPREINTE de 128 nombres ("embedding")
#
#   Deux photos de la même personne → empreintes proches (cosinus élevé)
#   Deux personnes différentes      → empreintes éloignées
#
# Remplace l'ancien système Haar Cascade + LBPH (voir recognizer_lbph.py).
# Avantage : pas besoin de "ré-entraîner" un modèle à chaque nouvelle
# personne → on calcule juste ses empreintes (apprentissage "few-shot").
# ============================================================

import cv2
import numpy as np
import os
import time

DOSSIER_MODELES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "modeles")
MODELE_DETECTION = os.path.join(DOSSIER_MODELES, "face_detection_yunet_2023mar.onnx")
MODELE_RECONNAISSANCE = os.path.join(DOSSIER_MODELES, "face_recognition_sface_2021dec.onnx")


def creer_detecteur(score_min=0.8):
    """Crée le détecteur YuNet (compatible OpenCV 4.5.4+ et 5.x)."""
    fabrique = getattr(cv2, "FaceDetectorYN_create", None) or cv2.FaceDetectorYN.create
    return fabrique(MODELE_DETECTION, "", (320, 320), score_min, 0.3, 5000)


def creer_reconnaisseur():
    fabrique = getattr(cv2, "FaceRecognizerSF_create", None) or cv2.FaceRecognizerSF.create
    return fabrique(MODELE_RECONNAISSANCE, "")


def detecter_visages(detecteur, image):
    """Retourne un tableau N x 15 (boîte x,y,w,h + 5 points clés + score)."""
    h, w = image.shape[:2]
    detecteur.setInputSize((w, h))
    _, visages = detecteur.detect(image)
    return visages if visages is not None else np.zeros((0, 15), np.float32)


class Recognizer:

    def __init__(self):
        self.detecteur = creer_detecteur()
        self.detecteur_photos = creer_detecteur(0.3)   # plus tolérant pour les photos déjà recadrées
        self.reseau = creer_reconnaisseur()
        self.chemin_modele = os.path.join(DOSSIER_MODELES, "empreintes_visages.npz")

        # Seuil de similarité cosinus recommandé pour SFace : 0.363
        # (au-dessus → même personne). Ajustable avec test_comparaison_dl.py
        self.seuil_confiance = 0.363

        self.db = None   # Injecté depuis main.py
        self.empreintes = np.zeros((0, 128), np.float32)
        self.labels = np.zeros((0,), np.int64)

        if os.path.exists(self.chemin_modele):
            d = np.load(self.chemin_modele)
            self.empreintes, self.labels = d["empreintes"], d["labels"]
            self.modele_entraine = len(self.labels) > 0
            print(f"✅ Empreintes chargées ({len(self.labels)} visages, {len(set(self.labels.tolist()))} personnes)")
        else:
            self.modele_entraine = False
            print("ℹ️  Aucune empreinte trouvée — cliquez sur 'Entraîner'")

    # ------------------------------------------------------------
    # Empreinte d'un visage
    # ------------------------------------------------------------
    def empreinte(self, image, visage):
        """Aligne le visage (grâce aux 5 points clés) puis calcule son empreinte normalisée."""
        aligne = self.reseau.alignCrop(image, visage)
        e = self.reseau.feature(aligne).flatten().astype(np.float32)
        return e / (np.linalg.norm(e) + 1e-9), aligne

    def empreinte_photo(self, image):
        """Empreinte d'une photo de la base (photo alignée 112x112, ou ancien recadrage 200x200)."""
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        if image.shape[:2] == (112, 112):            # déjà aligné par capturer_visages
            e = self.reseau.feature(image).flatten().astype(np.float32)
            return e / (np.linalg.norm(e) + 1e-9)
        # ancienne photo (visage recadré) : on ajoute une marge pour que YuNet le retrouve
        grand = cv2.copyMakeBorder(image, 120, 120, 120, 120, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        visages = detecter_visages(self.detecteur_photos, grand)
        if len(visages):
            return self.empreinte(grand, visages[np.argmax(visages[:, -1])])[0]
        e = self.reseau.feature(cv2.resize(image, (112, 112))).flatten().astype(np.float32)
        return e / (np.linalg.norm(e) + 1e-9)

    def identifier(self, e):
        """Compare une empreinte à toute la base → (id le plus proche, similarité cosinus)."""
        if not self.modele_entraine:
            return None, 0.0
        sims = self.empreintes @ e
        meilleur_id, meilleur_score = None, -1.0
        for id_p in np.unique(self.labels):
            s = np.sort(sims[self.labels == id_p])[-3:].mean()   # moyenne des 3 photos les plus proches
            if s > meilleur_score:
                meilleur_id, meilleur_score = int(id_p), float(s)
        return meilleur_id, meilleur_score

    # ------------------------------------------------------------
    # Capture des photos d'une personne
    # ------------------------------------------------------------
    def capturer_visages(self, nom_personne, id_personne, nb_photos=30):
        os.makedirs("photos_visages", exist_ok=True)
        webcam = cv2.VideoCapture(0)
        if not webcam.isOpened():
            print("❌ Webcam introuvable")
            return False

        print(f"📸 Capture de '{nom_personne}' — Regardez la caméra et bougez légèrement la tête !")
        compteur, derniere_capture = 0, 0

        while compteur < nb_photos:
            ret, frame = webcam.read()
            if not ret:
                break
            visages = detecter_visages(self.detecteur, frame)
            maintenant = time.time()

            if len(visages) > 0 and (maintenant - derniere_capture) >= 0.3:
                v = visages[np.argmax(visages[:, 2] * visages[:, 3])]      # le plus grand visage
                _, aligne = self.empreinte(frame, v)
                compteur += 1
                derniere_capture = maintenant
                cv2.imwrite(f"photos_visages/id{id_personne}_{compteur}.jpg", aligne)   # 112x112 aligné, couleur
                x, y, w, h = v[:4].astype(int)
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame, f"Photo {compteur}/{nb_photos}", (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            elif len(visages) == 0:
                cv2.putText(frame, "Aucun visage - placez-vous face a la camera", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)

            progression = int((compteur / nb_photos) * frame.shape[1])
            cv2.rectangle(frame, (0, frame.shape[0] - 12), (progression, frame.shape[0]), (0, 255, 0), -1)
            cv2.imshow(f"Capture - {nom_personne}  [{compteur}/{nb_photos}]  (Q pour annuler)", frame)
            if cv2.waitKey(30) & 0xFF == ord('q'):
                break

        webcam.release()
        cv2.destroyAllWindows()
        print(f"✅ {compteur} photos capturées pour '{nom_personne}'")
        return compteur > 0

    # ------------------------------------------------------------
    # "Entraînement" : calcul des empreintes de toutes les photos
    # ------------------------------------------------------------
    def entrainer(self):
        dossier = "photos_visages"
        if not os.path.exists(dossier):
            print("❌ Aucun dossier de photos trouvé")
            return False

        empreintes, labels = [], []
        for fichier in sorted(os.listdir(dossier)):
            if not fichier.lower().endswith((".jpg", ".png")):
                continue
            try:
                id_personne = int(fichier.split("_")[0].replace("id", ""))
            except ValueError:
                continue
            image = cv2.imread(os.path.join(dossier, fichier))
            if image is not None:
                empreintes.append(self.empreinte_photo(image))
                labels.append(id_personne)

        if not empreintes:
            print("❌ Aucune photo trouvée")
            return False

        print(f"🧠 Calcul des empreintes CNN de {len(empreintes)} photos...")
        self.empreintes = np.stack(empreintes).astype(np.float32)
        self.labels = np.array(labels, np.int64)
        os.makedirs(DOSSIER_MODELES, exist_ok=True)
        np.savez(self.chemin_modele, empreintes=self.empreintes, labels=self.labels)
        self.modele_entraine = True
        print("✅ Empreintes calculées et sauvegardées !")
        return True

    # ------------------------------------------------------------
    # Reconnaissance en temps réel
    # ------------------------------------------------------------
    def reconnaitre(self, frame):
        """
        Reconnaît les visages ET consulte la BDD pour le vrai statut.
        Retourne : frame_annotee, resultats [{nom, statut, confiance}]
        (confiance = similarité cosinus x 100)
        """
        resultats = []
        visages = detecter_visages(self.detecteur, frame)

        for v in visages:
            x, y, w, h = v[:4].astype(int)
            if self.modele_entraine:
                e, _ = self.empreinte(frame, v)
                id_predit, sim = self.identifier(e)
                confiance = int(round(sim * 100))
                if sim >= self.seuil_confiance:
                    if self.db is not None:
                        nom, statut = self.db.get_statut_par_id(id_predit)
                    else:
                        nom, statut = f"ID:{id_predit}", "autorise"
                    couleur = (0, 255, 0) if statut == "autorise" else (0, 165, 255)
                    label_aff = f"{nom} {'OK' if statut == 'autorise' else 'X'} ({confiance}%)"
                else:
                    nom, statut, couleur = "Inconnu", "inconnu", (0, 0, 255)
                    label_aff = f"Inconnu ({confiance}%)"
                resultats.append({"nom": nom, "statut": statut, "confiance": confiance})
            else:
                statut, label_aff, couleur = "non_entraine", "? (non entraine)", (255, 165, 0)
                resultats.append({"nom": "?", "statut": statut, "confiance": 0})

            cv2.rectangle(frame, (x, y), (x + w, y + h), couleur, 2)
            cv2.rectangle(frame, (x, y - 30), (x + w, y), couleur, -1)
            cv2.putText(frame, label_aff, (x + 4, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            for i in range(5):      # points clés détectés par le CNN
                cv2.circle(frame, (int(v[4 + 2 * i]), int(v[5 + 2 * i])), 2, (255, 255, 0), -1)

        return frame, resultats

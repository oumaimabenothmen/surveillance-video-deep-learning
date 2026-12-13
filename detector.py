# ============================================================
# FICHIER : detector.py   (VERSION DEEP LEARNING)
# RÔLE    : Détecter les visages avec le CNN YuNet
#           (remplace Haar Cascade — voir detector_haar.py)
# ============================================================

import cv2
from recognizer import creer_detecteur, detecter_visages


class DetecteurVisages:

    def __init__(self):
        self.detecteur = creer_detecteur()
        print("✅ Détecteur de visages CNN (YuNet) chargé avec succès")

    def detecter(self, frame):
        """
        Retourne :
            frame_annotee : image avec rectangles + 5 points clés
            nb_visages    : nombre de visages détectés
        """
        visages = detecter_visages(self.detecteur, frame)
        for v in visages:
            x, y, w, h = v[:4].astype(int)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, f"Visage {v[-1]:.2f}", (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            for i in range(5):
                cv2.circle(frame, (int(v[4 + 2 * i]), int(v[5 + 2 * i])), 2, (255, 255, 0), -1)
        return frame, len(visages)

# ============================================================
# FICHIER : detector_haar.py  (ANCIENNE VERSION — Haar Cascade, gardée pour la comparaison)
# RÔLE    : Détecter les visages dans une image
# ============================================================

import cv2

class DetecteurVisages:

    def __init__(self):
        """
        Charge le modèle Haar Cascade au démarrage.
        Ce modèle est inclus avec OpenCV — pas de téléchargement nécessaire.
        """

        # cv2.data.haarcascades = dossier où OpenCV stocke ses modèles
        chemin_modele = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

        # Charger le modèle de détection de visages
        self.detecteur = cv2.CascadeClassifier(chemin_modele)

        # Vérifier que le modèle s'est bien chargé
        if self.detecteur.empty():
            raise Exception("❌ Modèle Haar Cascade introuvable !")

        print("✅ Détecteur de visages chargé avec succès")


    def detecter(self, frame):
        """
        Détecte les visages dans une image et dessine des rectangles.

        Paramètre :
            frame : image OpenCV (en couleur BGR)

        Retourne :
            frame_annotee : image avec rectangles dessinés
            nb_visages    : nombre de visages détectés
        """

        # Étape 1 : Convertir l'image en niveaux de gris
        # Haar Cascade fonctionne mieux en noir & blanc (plus rapide)
        gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Étape 2 : Lancer la détection
        # detectMultiScale = cherche des visages à différentes tailles
        visages = self.detecteur.detectMultiScale(
            gris,
            scaleFactor=1.1,    # Réduit l'image de 10% à chaque étape (détecte les visages loin/proches)
            minNeighbors=5,     # Nombre minimum de détections pour valider un visage (évite les faux positifs)
            minSize=(40, 40)    # Taille minimale d'un visage en pixels (ignore les trop petits)
        )

        # Étape 3 : Dessiner un rectangle autour de chaque visage
        for (x, y, largeur, hauteur) in visages:
            # Rectangle vert autour du visage
            # (x, y) = coin haut-gauche | (x+w, y+h) = coin bas-droite
            cv2.rectangle(
                frame,
                (x, y),                          # Point de départ
                (x + largeur, y + hauteur),      # Point d'arrivée
                (0, 255, 0),                     # Couleur : vert (format BGR)
                2                                # Épaisseur du trait en pixels
            )

            # Étiquette au-dessus du rectangle
            cv2.putText(
                frame,
                "Visage",                        # Texte affiché
                (x, y - 8),                      # Position (légèrement au-dessus du rectangle)
                cv2.FONT_HERSHEY_SIMPLEX,        # Police de texte
                0.6,                             # Taille du texte
                (0, 255, 0),                     # Couleur : vert
                2                                # Épaisseur
            )

        # Retourner l'image annotée + le nombre de visages trouvés
        return frame, len(visages)

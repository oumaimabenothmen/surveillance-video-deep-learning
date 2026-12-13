# ============================================================
# FICHIER : watermark.py
# RÔLE    : Tatouer et lire des informations cachées dans les images
# MÉTHODE : LSB (Least Significant Bit) — bit le moins significatif
# ============================================================
#
# PRINCIPE DU LSB :
# Chaque pixel = 3 valeurs (Rouge, Vert, Bleu) entre 0 et 255
# En binaire : 255 = 11111111, 200 = 11001000
# Le DERNIER bit change la valeur de 1 seulement → invisible !
# On remplace ce dernier bit par les bits de notre message caché.
#
# Exemple :
#   Pixel rouge = 200 = 11001000
#   On veut cacher le bit "1"
#   Résultat    = 201 = 11001001  ← différence invisible !
# ============================================================

import cv2
import numpy as np
from datetime import datetime
import os


class Watermark:

    def __init__(self):
        # Marqueur de début et fin du message caché
        # Permet de savoir où commence et où finit le message
        self.MARQUEUR_DEBUT = "###DEBUT###"
        self.MARQUEUR_FIN   = "###FIN###"


    # ============================================================
    # FONCTION PRINCIPALE : Tatouer une image
    # ============================================================

    def tatouer(self, image, id_camera="CAM01", info_supplementaire=""):
        """
        Cache un message invisible dans l'image.

        Le message contient :
            - La date et l'heure de la capture
            - L'ID de la caméra
            - Le statut (autorisé/inconnu)
            - Toute info supplémentaire

        Paramètres :
            image              : image OpenCV (numpy array)
            id_camera          : identifiant de la caméra
            info_supplementaire: texte supplémentaire (ex: nom de la personne)

        Retourne :
            image_tatouee : image avec le message caché dedans
            message       : le texte qui a été caché
        """

        # 1. Construire le message à cacher
        maintenant = datetime.now()
        message = (
            f"{self.MARQUEUR_DEBUT}"
            f"DATE:{maintenant.strftime('%Y-%m-%d')}|"
            f"HEURE:{maintenant.strftime('%H:%M:%S')}|"
            f"CAMERA:{id_camera}|"
            f"INFO:{info_supplementaire}"
            f"{self.MARQUEUR_FIN}"
        )

        print(f"💧 Tatouage du message : {message}")

        # 2. Faire une copie de l'image pour ne pas modifier l'original
        image_tatouee = image.copy()

        # 3. Convertir le message en suite de bits (0 et 1)
        bits = self._texte_vers_bits(message)

        # 4. Vérifier que l'image est assez grande pour contenir le message
        # Chaque pixel peut cacher 1 bit (dans le canal Rouge)
        hauteur, largeur = image_tatouee.shape[:2]
        capacite_max = hauteur * largeur   # nombre de bits qu'on peut cacher

        if len(bits) > capacite_max:
            print(f"❌ Message trop long ! ({len(bits)} bits > {capacite_max} max)")
            return image_tatouee, message

        # 5. Cacher les bits dans les pixels (canal Rouge uniquement)
        index_bit = 0   # position dans notre liste de bits

        for ligne in range(hauteur):
            for colonne in range(largeur):

                # On a caché tous les bits → on arrête
                if index_bit >= len(bits):
                    break

                # Lire la valeur actuelle du pixel (B, G, R)
                bleu, vert, rouge = image_tatouee[ligne, colonne]

                # Remplacer le dernier bit du canal Rouge
                # & 0b11111110 : met le dernier bit à 0
                # | bits[index_bit] : met notre bit à la place
                rouge_modifie = (int(rouge) & 0b11111110) | bits[index_bit]

                # Remettre le pixel modifié dans l'image
                image_tatouee[ligne, colonne] = [bleu, vert, rouge_modifie]

                index_bit += 1

            if index_bit >= len(bits):
                break

        print(f"✅ Tatouage terminé ! {len(bits)} bits cachés dans l'image.")
        return image_tatouee, message


    # ============================================================
    # LIRE le tatouage d'une image
    # ============================================================

    def lire_tatouage(self, image):
        """
        Extrait et lit le message caché dans une image tatouée.

        Retourne :
            message : le texte caché, ou None si pas de tatouage trouvé
        """

        bits_extraits = []
        hauteur, largeur = image.shape[:2]

        # Lire le dernier bit de chaque pixel (canal Rouge)
        for ligne in range(hauteur):
            for colonne in range(largeur):
                bleu, vert, rouge = image[ligne, colonne]
                # Extraire le dernier bit : & 1 garde uniquement le bit 0
                bits_extraits.append(int(rouge) & 1)

        # Convertir les bits en texte
        texte_complet = self._bits_vers_texte(bits_extraits)

        # Chercher notre message entre les marqueurs
        if self.MARQUEUR_DEBUT in texte_complet and self.MARQUEUR_FIN in texte_complet:
            debut = texte_complet.find(self.MARQUEUR_DEBUT) + len(self.MARQUEUR_DEBUT)
            fin   = texte_complet.find(self.MARQUEUR_FIN)
            message = texte_complet[debut:fin]
            print(f"✅ Tatouage lu avec succès : {message}")
            return message
        else:
            print("ℹ️  Aucun tatouage trouvé dans cette image.")
            return None


    # ============================================================
    # SAUVEGARDER une capture tatouée
    # ============================================================

    def sauvegarder_capture(self, image, nom_personne="inconnu", id_camera="CAM01"):
        """
        Tatoue l'image puis la sauvegarde dans le dossier 'captures/'.

        Retourne :
            chemin_sauvegarde : chemin du fichier sauvegardé
            message_cache     : le texte caché dans l'image
        """

        # Créer le dossier captures s'il n'existe pas
        os.makedirs("captures", exist_ok=True)

        # Tatouer l'image avec les informations
        image_tatouee, message = self.tatouer(
            image,
            id_camera=id_camera,
            info_supplementaire=nom_personne
        )

        # Nom du fichier avec date et heure
        horodatage = datetime.now().strftime("%Y%m%d_%H%M%S")
        nom_fichier = f"captures/capture_{nom_personne}_{horodatage}.png"

        # IMPORTANT : Sauvegarder en PNG (pas JPEG !)
        # Le JPEG compresse l'image et DÉTRUIT le tatouage LSB
        # Le PNG est sans perte → le tatouage reste intact
        cv2.imwrite(nom_fichier, image_tatouee)

        print(f"💾 Capture sauvegardée : {nom_fichier}")
        return nom_fichier, message


    # ============================================================
    # TESTER la robustesse du tatouage
    # ============================================================

    def tester_robustesse(self, chemin_image_png):
        """
        Teste si le tatouage survit à une compression JPEG.
        (Requis dans les livrables du projet)

        Retourne un rapport sous forme de texte.
        """

        rapport = []
        rapport.append("=" * 50)
        rapport.append("RAPPORT DE ROBUSTESSE DU TATOUAGE LSB")
        rapport.append("=" * 50)

        # Lire l'image originale tatouée (PNG)
        image_originale = cv2.imread(chemin_image_png)
        if image_originale is None:
            return "❌ Fichier introuvable : " + chemin_image_png

        # Lire le tatouage original
        message_original = self.lire_tatouage(image_originale)
        rapport.append(f"\n✅ Message original : {message_original}")

        # Test 1 : Compression JPEG qualité 90%
        chemin_jpg_90 = chemin_image_png.replace(".png", "_q90.jpg")
        cv2.imwrite(chemin_jpg_90, image_originale, [cv2.IMWRITE_JPEG_QUALITY, 90])
        image_jpg_90 = cv2.imread(chemin_jpg_90)
        message_jpg_90 = self.lire_tatouage(image_jpg_90)
        survie_90 = message_jpg_90 is not None
        rapport.append(f"\nTest JPEG qualité 90% : {'✅ SURVÉCU' if survie_90 else '❌ DÉTRUIT'}")

        # Test 2 : Compression JPEG qualité 70%
        chemin_jpg_70 = chemin_image_png.replace(".png", "_q70.jpg")
        cv2.imwrite(chemin_jpg_70, image_originale, [cv2.IMWRITE_JPEG_QUALITY, 70])
        image_jpg_70 = cv2.imread(chemin_jpg_70)
        message_jpg_70 = self.lire_tatouage(image_jpg_70)
        survie_70 = message_jpg_70 is not None
        rapport.append(f"Test JPEG qualité 70% : {'✅ SURVÉCU' if survie_70 else '❌ DÉTRUIT'}")

        # Test 3 : Compression JPEG qualité 50%
        chemin_jpg_50 = chemin_image_png.replace(".png", "_q50.jpg")
        cv2.imwrite(chemin_jpg_50, image_originale, [cv2.IMWRITE_JPEG_QUALITY, 50])
        image_jpg_50 = cv2.imread(chemin_jpg_50)
        message_jpg_50 = self.lire_tatouage(image_jpg_50)
        survie_50 = message_jpg_50 is not None
        rapport.append(f"Test JPEG qualité 50% : {'✅ SURVÉCU' if survie_50 else '❌ DÉTRUIT'}")

        rapport.append("\n" + "=" * 50)
        rapport.append("CONCLUSION :")
        rapport.append("Le LSB est fragile face à la compression JPEG.")
        rapport.append("→ Toujours sauvegarder les captures en PNG !")
        rapport.append("=" * 50)

        texte_rapport = "\n".join(rapport)
        print(texte_rapport)
        return texte_rapport


    # ============================================================
    # FONCTIONS UTILITAIRES (conversion texte ↔ bits)
    # ============================================================

    def _texte_vers_bits(self, texte):
        """
        Convertit un texte en liste de bits (0 et 1).

        Exemple : "A" → 65 en décimal → 01000001 en binaire → [0,1,0,0,0,0,0,1]
        """
        bits = []
        for caractere in texte:
            # ord() = code ASCII du caractère (ex: 'A' = 65)
            valeur = ord(caractere)
            # Convertir en 8 bits (un octet par caractère)
            for i in range(7, -1, -1):   # de 7 à 0
                bits.append((valeur >> i) & 1)
        return bits

    def _bits_vers_texte(self, bits):
        """
        Convertit une liste de bits en texte.
        Inverse de _texte_vers_bits().
        """
        texte = ""
        # Regrouper les bits par paquets de 8 (1 octet = 1 caractère)
        for i in range(0, len(bits) - 7, 8):
            octet = bits[i:i+8]
            valeur = 0
            for bit in octet:
                valeur = (valeur << 1) | bit
            # Ignorer les caractères non-imprimables
            if 32 <= valeur <= 126:
                texte += chr(valeur)
            else:
                texte += "?"
        return texte

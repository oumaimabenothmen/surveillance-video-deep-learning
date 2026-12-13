# ============================================================
# FICHIER : watermark_dl.py   (VERSION DEEP LEARNING)
# RÔLE    : Tatouer les captures avec un réseau de neurones
#           (remplace le LSB — voir watermark.py, gardé pour la comparaison)
#
# POURQUOI ?
#   Le LSB cache le message dans le dernier bit des pixels → une simple
#   compression JPEG (même qualité 95) l'efface à 100 %
#   (voir resultats_attaques/rapport_attaques.json).
#   Notre encodeur/décodeur a été ENTRAÎNÉ avec des attaques JPEG, bruit,
#   flou et redimensionnement → le message survit.
#
# CE QUI EST CACHÉ DANS L'IMAGE (32 bits) :
#   - 16 bits : numéro de la capture (jusqu'à 65 535 captures)
#   - 16 bits : code de contrôle CRC-16 → détecte les erreurs, et avec le
#               décodage "Chase" corrige les bits les moins sûrs
#   Les détails (date, heure, caméra, personne) sont stockés dans la table
#   SQLite "tatouages" → le tatouage sert de "clé" vers ces informations.
# ============================================================

import os
import sqlite3
from datetime import datetime

import cv2
import numpy as np
import torch

from reseau_tatouage import Encodeur, Decodeur, NB_BITS

DOSSIER = os.path.dirname(os.path.abspath(__file__))
CHEMIN_MODELE = os.path.join(DOSSIER, "modeles", "tatouage_dl.pth")


def crc16(bits):
    """CRC-16-CCITT (polynôme 0x1021) d'une liste de bits."""
    crc = 0xFFFF
    for b in bits:
        fb = ((crc >> 15) & 1) ^ int(b)
        crc = (crc << 1) & 0xFFFF
        if fb:
            crc ^= 0x1021
    return [(crc >> (15 - i)) & 1 for i in range(16)]


def id_vers_bits(n):
    """16 bits de numéro de capture + 16 bits de contrôle CRC-16."""
    bits = [(n >> (15 - i)) & 1 for i in range(16)]
    return bits + crc16(bits)


def bits_vers_id(bits):
    bits = [int(b) for b in bits]
    if crc16(bits[:16]) != bits[16:]:
        return None
    n = 0
    for b in bits[:16]:
        n = (n << 1) | b
    return n


def decoder_chase(logits, nb_incertains=6):
    """
    Correction d'erreurs "Chase" : le réseau donne pour chaque bit une
    confiance (|logit|). Si le CRC est faux, on essaie d'inverser les bits
    les MOINS sûrs (jusqu'à 6 → 64 combinaisons), du plus probable au moins
    probable, et on garde la 1re combinaison dont le CRC est correct.
    """
    import itertools
    logits = np.asarray(logits, dtype=np.float64)
    bits = (logits > 0).astype(int)
    fiab = np.abs(logits)
    faibles = np.argsort(fiab)[:nb_incertains]
    candidats = []
    for k in range(nb_incertains + 1):
        for combo in itertools.combinations(faibles, k):
            candidats.append((fiab[list(combo)].sum(), combo))
    for _, combo in sorted(candidats, key=lambda c: c[0]):
        b = bits.copy(); b[list(combo)] ^= 1
        n = bits_vers_id(b)
        if n is not None:
            return n, b.tolist(), len(combo)
    return None, bits.tolist(), -1


class WatermarkDL:

    def __init__(self, chemin_bdd="surveillance.db", force=0.6):
        # force : compromis invisibilité / robustesse (0.6 → PSNR ≈ 29-30 dB, résiste au JPEG 75)
        self.force = force
        self.encodeur, self.decodeur = Encodeur(), Decodeur()
        ck = torch.load(CHEMIN_MODELE, map_location="cpu")
        self.encodeur.load_state_dict(ck["encodeur"]); self.decodeur.load_state_dict(ck["decodeur"])
        self.encodeur.eval(); self.decodeur.eval()

        self.connexion = sqlite3.connect(chemin_bdd, check_same_thread=False)
        self.connexion.execute("""
            CREATE TABLE IF NOT EXISTS tatouages (
                id      INTEGER PRIMARY KEY AUTOINCREMENT,
                date    TEXT, heure TEXT, camera TEXT, info TEXT, fichier TEXT
            )""")
        self.connexion.commit()
        print("✅ Tatouage par réseau de neurones chargé")

    # ---------- conversions OpenCV (BGR uint8) <-> tenseur (RGB [0,1]) ----------
    @staticmethod
    def _vers_tenseur(image):
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255

    @staticmethod
    def _vers_image(t):
        rgb = (t[0].permute(1, 2, 0).clamp(0, 1).numpy() * 255).round().astype(np.uint8)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    # ---------- bas niveau : cacher / lire 32 bits ----------
    @torch.no_grad()
    def cacher_bits(self, image, bits, force=None):
        h, w = image.shape[:2]
        if h % 32 or w % 32:   # le réseau travaille par pavés de 32 px → on complète par effet miroir
            grand = cv2.copyMakeBorder(image, 0, (-h) % 32, 0, (-w) % 32, cv2.BORDER_REFLECT)
            return self.cacher_bits(grand, bits, force)[:h, :w]
        msg = torch.tensor(bits, dtype=torch.float32)[None]
        return self._vers_image(self.encodeur(self._vers_tenseur(image), msg, force or self.force))

    @torch.no_grad()
    def lire_logits(self, image):
        h, w = image.shape[:2]
        return self.decodeur(self._vers_tenseur(image[:h - h % 32, :w - w % 32]))[0].numpy()

    def lire_bits(self, image):
        """Retourne (bits corrigés, confiance moyenne entre 0 et 1)."""
        logits = self.lire_logits(image)
        _, bits, _ = decoder_chase(logits)
        confiance = float(np.mean(2 / (1 + np.exp(-np.abs(logits))) - 1))
        return bits, confiance

    # ---------- même interface que l'ancien watermark.py ----------
    def tatouer(self, image, id_camera="CAM01", info_supplementaire="", fichier=""):
        maintenant = datetime.now()
        date, heure = maintenant.strftime('%Y-%m-%d'), maintenant.strftime('%H:%M:%S')
        cur = self.connexion.execute(
            "INSERT INTO tatouages (date, heure, camera, info, fichier) VALUES (?,?,?,?,?)",
            (date, heure, id_camera, info_supplementaire, fichier))
        self.connexion.commit()
        id_capture = cur.lastrowid
        message = f"DATE:{date}|HEURE:{heure}|CAMERA:{id_camera}|INFO:{info_supplementaire}"
        print(f"💧 Tatouage neuronal : capture n°{id_capture} → {message}")
        return self.cacher_bits(image, id_vers_bits(id_capture)), message

    def lire_tatouage(self, image):
        logits = self.lire_logits(image)
        confiance = float(np.mean(2 / (1 + np.exp(-np.abs(logits))) - 1))
        id_capture, _, nb_corriges = decoder_chase(logits)
        if id_capture is None:
            print(f"ℹ️  Aucun tatouage valide trouvé (CRC incorrect, confiance {confiance:.2f})")
            return None
        ligne = self.connexion.execute(
            "SELECT date, heure, camera, info FROM tatouages WHERE id = ?", (id_capture,)).fetchone()
        if ligne is None:
            print(f"ℹ️  Tatouage n°{id_capture} lu mais absent de la base")
            return None
        message = f"DATE:{ligne[0]}|HEURE:{ligne[1]}|CAMERA:{ligne[2]}|INFO:{ligne[3]}"
        print(f"✅ Tatouage lu (capture n°{id_capture}, {nb_corriges} bit(s) corrigé(s), confiance {confiance:.2f}) : {message}")
        return message

    def sauvegarder_capture(self, image, nom_personne="inconnu", id_camera="CAM01", format_image="png"):
        """Le tatouage neuronal résiste au JPEG → on peut aussi sauvegarder en .jpg."""
        os.makedirs("captures", exist_ok=True)
        horodatage = datetime.now().strftime("%Y%m%d_%H%M%S")
        nom_fichier = f"captures/capture_{nom_personne}_{horodatage}.{format_image}"
        image_tatouee, message = self.tatouer(image, id_camera, nom_personne, nom_fichier)
        if format_image == "jpg":
            cv2.imwrite(nom_fichier, image_tatouee, [cv2.IMWRITE_JPEG_QUALITY, 90])
        else:
            cv2.imwrite(nom_fichier, image_tatouee)
        print(f"💾 Capture sauvegardée : {nom_fichier}")
        return nom_fichier, message

    def tester_robustesse(self, chemin_image):
        image = cv2.imread(chemin_image)
        bits = id_vers_bits(12345)
        tat = self.cacher_bits(image, bits)
        lignes = ["RAPPORT DE ROBUSTESSE DU TATOUAGE NEURONAL", "=" * 45]
        for q in [95, 90, 75, 50, 25, 10]:
            ok, buf = cv2.imencode(".jpg", tat, [cv2.IMWRITE_JPEG_QUALITY, q])
            lu, _ = self.lire_bits(cv2.imdecode(buf, cv2.IMREAD_COLOR))
            ber = np.mean(np.array(lu) != np.array(bits))
            lignes.append(f"JPEG qualité {q:3d} : BER = {100*ber:5.2f} %  → {'✅ survit' if bits_vers_id(lu) == 12345 else '❌ perdu'}")
        rapport = "\n".join(lignes)
        print(rapport)
        return rapport

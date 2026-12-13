# ============================================================
# FICHIER : database.py
# ============================================================

import sqlite3
import os


class BaseDonnees:

    def __init__(self):
        os.makedirs("photos_visages", exist_ok=True)
        os.makedirs("captures", exist_ok=True)

        self.connexion = sqlite3.connect("surveillance.db")
        self.curseur = self.connexion.cursor()

        self.curseur.execute("""
            CREATE TABLE IF NOT EXISTS personnes (
                id      INTEGER PRIMARY KEY AUTOINCREMENT,
                nom     TEXT NOT NULL,
                statut  TEXT DEFAULT 'autorise'
            )
        """)
        self.connexion.commit()
        print("✅ Base de données prête")


    def ajouter_personne(self, nom, statut="autorise"):
        self.curseur.execute(
            "INSERT INTO personnes (nom, statut) VALUES (?, ?)",
            (nom, statut)
        )
        self.connexion.commit()
        return self.curseur.lastrowid


    def get_toutes_personnes(self):
        self.curseur.execute("SELECT id, nom, statut FROM personnes")
        return self.curseur.fetchall()


    def get_personne_par_id(self, id_personne):
        self.curseur.execute(
            "SELECT id, nom, statut FROM personnes WHERE id = ?",
            (id_personne,)
        )
        return self.curseur.fetchone()


    def get_statut_par_id(self, id_personne):
        """Retourne (nom, statut) d'une personne par son ID."""
        resultat = self.get_personne_par_id(id_personne)
        if resultat:
            return resultat[1], resultat[2]   # (nom, statut)
        return "Inconnu", "inconnu"


    def fermer(self):
        self.connexion.close()
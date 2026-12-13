# ============================================================
# PROJET : Surveillance Vidéo Intelligente — VERSION DEEP LEARNING
#   - Détection + reconnaissance faciale : CNN YuNet + SFace
#   - Tatouage des captures : réseau encodeur/décodeur résistant au JPEG
# ============================================================

import tkinter as tk
from tkinter import Label, Button, Entry, messagebox, filedialog
import cv2
import time
from PIL import Image, ImageTk
from database import BaseDonnees
from recognizer import Recognizer
from watermark_dl import WatermarkDL


class AppSurveillance:

    def __init__(self, fenetre):

        self.fenetre = fenetre
        self.fenetre.title("Surveillance Vidéo Intelligente — Deep Learning")
        self.fenetre.configure(bg="#1e1e2e")
        self.fenetre.resizable(True, True)

        self.webcam_active = False
        self.capture = None
        self.derniere_frame = None
        self.dernier_statut = "inconnu"

        # Résolution d'affichage de la webcam
        self.VIDEO_LARGEUR = 800
        self.VIDEO_HAUTEUR = 600

        # ── Contrôle capture automatique ────────────────────
        self.derniere_capture_auto = 0
        self.DELAI_CAPTURE_AUTO = 10      # secondes entre chaque capture auto
        # ────────────────────────────────────────────────────

        self.db = BaseDonnees()
        self.recognizer = Recognizer()
        self.recognizer.db = self.db      # pour afficher le vrai nom + statut depuis la BDD
        self.watermark = WatermarkDL()

        self._construire_interface()
        self.fenetre.protocol("WM_DELETE_WINDOW", self.fermer_application)


    def _construire_interface(self):

        # Titre
        Label(
            self.fenetre,
            text="Surveillance Video Intelligente",
            font=("Arial", 14, "bold"),
            fg="white", bg="#1e1e2e"
        ).pack(pady=8)

        # ─── Zone vidéo ─────────────────────────────────────
        self.cadre_video = tk.Frame(
            self.fenetre,
            width=self.VIDEO_LARGEUR,
            height=self.VIDEO_HAUTEUR,
            bg="#313244"
        )
        self.cadre_video.pack(padx=10, pady=5)
        self.cadre_video.pack_propagate(False)

        self.label_video = Label(
            self.cadre_video,
            text="[ Webcam eteinte ]",
            font=("Arial", 14),
            fg="gray",
            bg="#313244"
        )
        self.label_video.pack(expand=True, fill="both")

        # ─── Statut reconnaissance ───────────────────────────
        self.label_statut_reconnaissance = Label(
            self.fenetre,
            text="",
            font=("Arial", 13, "bold"),
            fg="white", bg="#1e1e2e"
        )
        self.label_statut_reconnaissance.pack(pady=3)

        # ─── Panneau d'alerte ────────────────────────────────
        self.cadre_alerte = tk.Frame(self.fenetre, bg="#1e1e2e")
        self.cadre_alerte.pack(fill="x", padx=15, pady=2)

        self.label_alerte = Label(
            self.cadre_alerte,
            text="",
            font=("Arial", 11, "bold"),
            fg="white", bg="#1e1e2e",
            wraplength=700
        )
        self.label_alerte.pack()

        # ============================================
        # SECTION : ENREGISTREMENT
        # ============================================
        cadre_enreg = tk.LabelFrame(
            self.fenetre,
            text="  Enregistrer une personne  ",
            font=("Arial", 10, "bold"),
            fg="#a6e3a1", bg="#1e1e2e", bd=1, relief="groove"
        )
        cadre_enreg.pack(fill="x", padx=15, pady=5)

        ligne1 = tk.Frame(cadre_enreg, bg="#1e1e2e")
        ligne1.pack(pady=6)

        Label(ligne1, text="Nom :", font=("Arial", 11),
              fg="white", bg="#1e1e2e").pack(side="left", padx=5)

        self.champ_nom = Entry(
            ligne1, font=("Arial", 11),
            bg="#313244", fg="white", insertbackground="white", width=18
        )
        self.champ_nom.pack(side="left", padx=5)

        # ─── Statut de la personne à enregistrer ────────────
        self.var_statut_personne = tk.StringVar(value="autorise")

        cadre_radio = tk.Frame(ligne1, bg="#1e1e2e")
        cadre_radio.pack(side="left", padx=10)

        tk.Radiobutton(
            cadre_radio, text="Autorisée",
            variable=self.var_statut_personne, value="autorise",
            font=("Arial", 10), fg="#a6e3a1", bg="#1e1e2e",
            selectcolor="#313244", activebackground="#1e1e2e"
        ).pack(side="left", padx=4)

        tk.Radiobutton(
            cadre_radio, text="Non autorisée",
            variable=self.var_statut_personne, value="non_autorise",
            font=("Arial", 10), fg="#f38ba8", bg="#1e1e2e",
            selectcolor="#313244", activebackground="#1e1e2e"
        ).pack(side="left", padx=4)

        Button(
            ligne1, text="Capturer visage",
            font=("Arial", 10, "bold"), bg="#89b4fa", fg="#1e1e2e",
            width=16, height=1, cursor="hand2",
            command=self.capturer_visage
        ).pack(side="left", padx=5)

        Button(
            cadre_enreg, text="Entrainer le modele",
            font=("Arial", 10, "bold"), bg="#cba6f7", fg="#1e1e2e",
            width=22, height=1, cursor="hand2",
            command=self.entrainer_modele
        ).pack(pady=(0, 6))

        # ============================================
        # SECTION : TATOUAGE
        # ============================================
        cadre_tatouage = tk.LabelFrame(
            self.fenetre,
            text="  Tatouage des captures  ",
            font=("Arial", 10, "bold"),
            fg="#f9e2af", bg="#1e1e2e", bd=1, relief="groove"
        )
        cadre_tatouage.pack(fill="x", padx=15, pady=5)

        ligne_tatouage = tk.Frame(cadre_tatouage, bg="#1e1e2e")
        ligne_tatouage.pack(pady=6)

        self.bouton_capturer_tatouer = Button(
            ligne_tatouage,
            text="Capturer & Tatouer",
            font=("Arial", 11, "bold"),
            bg="#f9e2af", fg="#1e1e2e",
            width=20, height=2,
            cursor="hand2",
            state="disabled",
            command=self.capturer_et_tatouer
        )
        self.bouton_capturer_tatouer.grid(row=0, column=0, padx=8)

        Button(
            ligne_tatouage,
            text="Verifier tatouage",
            font=("Arial", 11, "bold"),
            bg="#313244", fg="#f9e2af",
            width=18, height=2,
            cursor="hand2",
            command=self.verifier_tatouage
        ).grid(row=0, column=1, padx=8)

        self.label_message_tatoue = Label(
            cadre_tatouage,
            text="Aucune capture tatouée pour l'instant",
            font=("Arial", 9),
            fg="#6c7086", bg="#1e1e2e",
            wraplength=700
        )
        self.label_message_tatoue.pack(pady=(0, 6))

        # ============================================
        # SECTION : WEBCAM
        # ============================================
        cadre_webcam = tk.Frame(self.fenetre, bg="#1e1e2e")
        cadre_webcam.pack(pady=6)

        self.bouton_demarrer = Button(
            cadre_webcam, text="DEMARRER",
            font=("Arial", 11, "bold"), bg="green", fg="white",
            width=14, height=2, command=self.demarrer
        )
        self.bouton_demarrer.grid(row=0, column=0, padx=8)

        self.bouton_arreter = Button(
            cadre_webcam, text="ARRETER",
            font=("Arial", 11, "bold"), bg="red", fg="white",
            width=14, height=2, state="disabled", command=self.arreter
        )
        self.bouton_arreter.grid(row=0, column=1, padx=8)

        self.label_statut = Label(
            self.fenetre,
            text="En attente...",
            font=("Arial", 10), fg="gray", bg="#1e1e2e"
        )
        self.label_statut.pack(pady=5)


    # ============================================================
    # GESTION DES 3 TYPES D'ACTEURS
    # ============================================================

    def _traiter_statut(self, resultats):
        """
        3 types d'acteurs :
          1. autorisé       → Accès enregistré
          2. non_autorisé   → Alerte + capture auto tatouée
          3. inconnu        → Alarme + capture auto tatouée
        """
        if not resultats:
            self.dernier_statut = "aucun"
            self.label_statut_reconnaissance.config(
                text="Aucun visage détecté", fg="gray"
            )
            self.label_alerte.config(text="", bg="#1e1e2e")
            self.cadre_alerte.config(bg="#1e1e2e")
            return

        statuts = [r["statut"] for r in resultats]

        if "inconnu" in statuts:
            self.dernier_statut = "inconnu"
            self.label_statut_reconnaissance.config(
                text="⚠  INCONNU DÉTECTÉ  ⚠", fg="#f38ba8"
            )
            self.label_alerte.config(
                text="🚨 ALARME — Personne inconnue ! Capture tatouée automatiquement.",
                fg="white", bg="#8b0000"
            )
            self.cadre_alerte.config(bg="#8b0000")
            self._tatouer_automatiquement()   # ← avec délai intégré

        elif "non_autorise" in statuts:
            noms = [r.get("nom", "?") for r in resultats if r["statut"] == "non_autorise"]
            self.dernier_statut = "non_autorise"
            self.label_statut_reconnaissance.config(
                text=f"🚫  ACCÈS REFUSÉ : {', '.join(noms)}", fg="#fab387"
            )
            self.label_alerte.config(
                text=f"⚠ ALERTE — Personne NON AUTORISÉE : {', '.join(noms)}. Capture tatouée.",
                fg="white", bg="#7d4e00"
            )
            self.cadre_alerte.config(bg="#7d4e00")
            self._tatouer_automatiquement()   # ← avec délai intégré

        elif "autorise" in statuts:
            noms = [r.get("nom", "?") for r in resultats if r["statut"] == "autorise"]
            self.dernier_statut = "autorise"
            self.label_statut_reconnaissance.config(
                text=f"✅  ACCÈS AUTORISÉ : {', '.join(noms)}", fg="#a6e3a1"
            )
            self.label_alerte.config(
                text=f"Accès enregistré pour : {', '.join(noms)}",
                fg="#a6e3a1", bg="#1e1e2e"
            )
            self.cadre_alerte.config(bg="#1e1e2e")

        else:
            self.dernier_statut = "non_entraine"
            self.label_statut_reconnaissance.config(
                text="Entraînez le modèle d'abord", fg="#f9e2af"
            )
            self.label_alerte.config(text="", bg="#1e1e2e")
            self.cadre_alerte.config(bg="#1e1e2e")


    def _tatouer_automatiquement(self):
        """
        Tatouage automatique avec délai de DELAI_CAPTURE_AUTO secondes.
        Évite de sauvegarder des centaines de photos par minute.
        """
        if self.derniere_frame is None:
            return

        maintenant = time.time()

        # ── Vérifier si le délai est écoulé ─────────────────
        if (maintenant - self.derniere_capture_auto) < self.DELAI_CAPTURE_AUTO:
            secondes_restantes = int(
                self.DELAI_CAPTURE_AUTO - (maintenant - self.derniere_capture_auto)
            )
            self.label_message_tatoue.config(
                text=f"⏱ Prochaine capture auto dans {secondes_restantes}s...",
                fg="#6c7086"
            )
            return
        # ────────────────────────────────────────────────────

        try:
            chemin, message = self.watermark.sauvegarder_capture(
                self.derniere_frame,
                nom_personne=self.dernier_statut,
                id_camera="CAM01"
            )
            self.derniere_capture_auto = maintenant   # ← Mettre à jour le timer

            self.label_message_tatoue.config(
                text=f"[AUTO] Sauvegardé : {chemin} | Message : {message}",
                fg="#f38ba8"
            )
            print(f"📸 Capture auto : {chemin}")

        except Exception as e:
            print(f"Erreur tatouage auto : {e}")


    # ============================================================
    # TATOUAGE MANUEL
    # ============================================================

    def capturer_et_tatouer(self):
        if self.derniere_frame is None:
            messagebox.showwarning("Attention", "Démarrez la webcam d'abord !")
            return

        chemin, message = self.watermark.sauvegarder_capture(
            self.derniere_frame,
            nom_personne=self.dernier_statut,
            id_camera="CAM01"
        )

        self.label_message_tatoue.config(
            text=f"Sauvegardé : {chemin}\nMessage caché : {message}",
            fg="#f9e2af"
        )

        messagebox.showinfo(
            "Capture tatouée !",
            f"Image sauvegardée :\n{chemin}\n\nMessage caché dans les pixels :\n{message}"
        )


    def verifier_tatouage(self):
        import os, glob

        # Choisir n'importe quelle image (PNG, ou JPEG reçue par WhatsApp/mail...)
        dernier_fichier = filedialog.askopenfilename(
            title="Choisir une capture à vérifier",
            initialdir="captures",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.webp *.bmp"), ("Tous", "*.*")]
        )
        if not dernier_fichier:
            fichiers = glob.glob("captures/*.png") + glob.glob("captures/*.jpg")
            if not fichiers:
                messagebox.showwarning(
                    "Aucune capture",
                    "Aucune capture trouvée !\nCapturez d'abord une image."
                )
                return
            dernier_fichier = max(fichiers, key=os.path.getmtime)
        image = cv2.imread(dernier_fichier)
        message = self.watermark.lire_tatouage(image)

        if message:
            messagebox.showinfo(
                "Tatouage vérifié !",
                f"Fichier : {dernier_fichier}\n\nMessage extrait :\n{message}"
            )
            self.label_message_tatoue.config(
                text=f"Message lu : {message}",
                fg="#a6e3a1"
            )
        else:
            messagebox.showwarning(
                "Aucun tatouage",
                "Aucun tatouage trouvé dans cette image."
            )


    # ============================================================
    # ENREGISTREMENT
    # ============================================================

    def capturer_visage(self):
        nom = self.champ_nom.get().strip()
        if not nom:
            messagebox.showwarning("Attention", "Entrez d'abord un prénom !")
            return
        if self.webcam_active:
            self.arreter()

        statut_choisi = self.var_statut_personne.get()
        id_personne = self.db.ajouter_personne(nom, statut=statut_choisi)

        self.label_statut.config(
            text=f"Capture de {nom} ({statut_choisi})...", fg="#89b4fa"
        )
        self.fenetre.update()
        succes = self.recognizer.capturer_visages(nom, id_personne, nb_photos=30)

        if succes:
            self.label_statut.config(
                text=f"{nom} ({statut_choisi}) enregistré(e) ! Cliquez Entraîner.",
                fg="#a6e3a1"
            )
            messagebox.showinfo(
                "Succès",
                f"30 photos de '{nom}' capturées !\n"
                f"Statut : {statut_choisi}\n\n"
                f"Cliquez sur 'Entrainer le modele'"
            )
        else:
            self.label_statut.config(text="Échec de la capture", fg="red")


    def entrainer_modele(self):
        self.label_statut.config(text="Entraînement...", fg="#cba6f7")
        self.fenetre.update()
        succes = self.recognizer.entrainer()
        if succes:
            self.label_statut.config(text="Modèle entraîné ! Démarrez.", fg="#a6e3a1")
            messagebox.showinfo("Succès", "Modèle entraîné !\nAppuyez sur DEMARRER.")
        else:
            messagebox.showerror("Erreur", "Capturez d'abord un visage !")


    # ============================================================
    # WEBCAM
    # ============================================================

    def demarrer(self):
        self.capture = cv2.VideoCapture(0)
        if not self.capture.isOpened():
            self.label_statut.config(text="Webcam introuvable !", fg="red")
            return
        self.webcam_active = True
        self.bouton_demarrer.config(state="disabled")
        self.bouton_arreter.config(state="normal")
        self.bouton_capturer_tatouer.config(state="normal")
        self.label_statut.config(text="Webcam active", fg="green")
        self.afficher_video()


    def arreter(self):
        self.webcam_active = False
        if self.capture:
            self.capture.release()
            self.capture = None
        self.bouton_demarrer.config(state="normal")
        self.bouton_arreter.config(state="disabled")
        self.bouton_capturer_tatouer.config(state="disabled")
        self.label_video.config(image="", text="[ Webcam eteinte ]")
        self.label_statut_reconnaissance.config(text="")
        self.label_alerte.config(text="", bg="#1e1e2e")
        self.cadre_alerte.config(bg="#1e1e2e")
        self.label_statut.config(text="Arrêté", fg="gray")


    def afficher_video(self):
        if not self.webcam_active:
            return

        ret, frame = self.capture.read()

        if ret:
            self.derniere_frame = frame.copy()

            frame_annotee, resultats = self.recognizer.reconnaitre(frame)

            # Logique des 3 acteurs
            self._traiter_statut(resultats)

            # Affichage vidéo
            frame_rgb = cv2.cvtColor(frame_annotee, cv2.COLOR_BGR2RGB)
            frame_redim = cv2.resize(frame_rgb, (self.VIDEO_LARGEUR, self.VIDEO_HAUTEUR))
            image_pil = Image.fromarray(frame_redim)
            image_tk = ImageTk.PhotoImage(image_pil)
            self.label_video.config(image=image_tk, text="")
            self.label_video.image = image_tk

        self.fenetre.after(30, self.afficher_video)


    def fermer_application(self):
        self.arreter()
        self.db.fermer()
        self.fenetre.destroy()


# ============================================================



































# ============================================================
if __name__ == "__main__":
    fenetre_principale = tk.Tk()
    app = AppSurveillance(fenetre_principale)
    fenetre_principale.mainloop()
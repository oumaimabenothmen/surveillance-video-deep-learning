# Plateforme de Surveillance Vidéo Intelligente avec Tatouage des Captures — version Deep Learning

## 1. Ce qui a changé

| Partie | Ancienne version | Nouvelle version (deep learning) | Fichier |
|---|---|---|---|
| Détection de visages | Haar Cascade (2001) | **CNN YuNet** : boîte + 5 points clés (yeux, nez, bouche) | `detector.py`, `recognizer.py` |
| Reconnaissance | LBPH (histogrammes de textures) | **CNN SFace** : empreinte de 128 nombres par visage, comparée par similarité cosinus | `recognizer.py` |
| Tatouage | LSB (dernier bit du canal rouge) | **Réseau encodeur/décodeur entraîné avec des attaques** (JPEG, bruit, flou, redimensionnement) | `reseau_tatouage.py`, `watermark_dl.py` |
| Correction d'erreurs | aucune | **CRC-16 + décodage Chase** (corrige les bits les moins sûrs) | `watermark_dl.py` |

Les anciennes versions sont conservées pour la comparaison : `detector_haar.py`, `recognizer_lbph.py`, `watermark.py`.

## 2. Pourquoi ?

Le rapport `resultats_attaques/rapport_attaques.json` de l'ancienne version montrait que **le tatouage LSB était détruit à 100 % par une simple compression JPEG, même à la qualité 95**. Or une capture envoyée par mail ou par une messagerie est presque toujours recompressée. Le tatouage ne pouvait donc pas servir de preuve.

## 3. Le réseau de tatouage (expliqué simplement)

```
 image ─┐
        ├─► ENCODEUR ─► image tatouée ─► [ATTAQUES pendant l'entraînement] ─► DÉCODEUR ─► 32 bits
 32 bits┘   (CNN)        (invisible)      JPEG réel / JPEG différentiable /     (CNN)
                                          bruit / flou / redimensionnement
```

- **Encodeur** : 32 motifs (« porteuses ») appris, un par bit. Le bit choisit le signe du motif. Le motif est répété en pavés de 32×32 sur toute l'image. Un CNN calcule un **masque** (on cache plus fort dans les zones texturées) et un CNN de **raffinement** adapte la retouche au contenu de l'image.
- **Décodeur** : un CNN nettoie l'image, puis on fait la **moyenne de tous les pavés** de 32×32 (le message est le même partout, donc le signal se renforce et le contenu de l'image s'efface). Un second CNN lit ensuite les 32 bits.
- **Couche d'attaques** : entre les deux réseaux, l'image est attaquée au hasard. Le JPEG est simulé de deux façons : un vrai JPEG avec gradient « straight-through », et un **JPEG différentiable** (DCT 8×8 + arrondi doux, Shin & Song 2017), pour que l'encodeur apprenne à placer le message dans des fréquences qui survivent à la compression.
- **Fonction de perte** : erreur sur le message (entropie croisée binaire) + erreur sur l'image (MSE, pour l'invisibilité).
- **Message** : 16 bits de numéro de capture + 16 bits de CRC-16. Les détails (date, heure, caméra, personne) sont stockés dans la table SQLite `tatouages`. Le tatouage sert de clé vers ces informations.
- **Entraînement** : 300 images naturelles de BSDS500 (train + val), découpes de 96 puis 128 px, 2 × 5 000 étapes, Adam. Le test se fait sur des images jamais vues (BSDS500 test + captures du projet).

## 4. Résultats (`python test_comparaison_dl.py --images DOSSIER`)

**Tatouage** : 30 images de test, force 0.6.

| Attaque | Message récupéré — LSB | Message récupéré — réseau |
|---|---|---|
| aucune | 100 % | 100 % |
| JPEG 95 / 90 / 75 | **0 %** | **100 %** |
| JPEG 50 | 0 % | 87 % |
| JPEG 25 | 0 % | 50 % |
| bruit gaussien σ = 2 → 50 | 0 % | **100 %** |
| flou 3×3 / 5×5 | 0 % | 100 % / 97 % |
| redimensionnement 75 % / 50 % | 0 % | 100 % / 90 % |
| luminosité +20 | 97 % | 100 % |
| JPEG 10 | 0 % | 0 % |
| « WhatsApp » (½ taille + JPEG 70) | 0 % | 3 % |

- **Invisibilité** : PSNR ≈ 29,3 dB (LSB : 93 dB, mais le message LSB ne survit à rien).
- **Fausses alarmes** : sur 290 images non tatouées, 1 seule donne un CRC valide par hasard (0,3 %).
- Graphiques : `resultats_dl/tatouage_lsb_vs_dl.png`, `resultats_dl/courbe_apprentissage.png`, et `resultats_dl/exemple_*.png` (original / tatouée / différence ×10).

**Compromis invisibilité / robustesse** (paramètre `force` de `WatermarkDL`) :

| force | PSNR | JPEG 75 | JPEG 50 | JPEG 25 |
|---|---|---|---|---|
| 1.0 | 24,9 dB | 100 % | 100 % | 65 % |
| 0.75 | 27,6 dB | 100 % | 83 % | 61 % |
| **0.6 (par défaut)** | **29,3 dB** | **100 %** | **83 %** | **48 %** |
| 0.5 | 30,4 dB | 96 % | 78 % | 35 % |

**Reconnaissance faciale** : sur les photos de `photos_visages/`, le CNN identifie correctement **100 %** des photos de test, contre **90 %** pour LBPH.

⚠️ Les photos id1, id2 et id3 montrent **la même personne** sous 3 éclairages différents, et quelques photos id3 sont de fausses détections de Haar (un rideau). Le test « inconnu » n'a donc pas de sens avec ces données : le CNN reconnaît, à juste titre, que c'est la même personne, alors que LBPH sépare surtout des **éclairages**. Pour un vrai test, il faut supprimer `photos_visages/`, enregistrer les **3 membres de l'équipe** avec l'application (bouton de capture, 30 photos chacun), puis relancer `test_comparaison_dl.py`.

## 5. Installation et lancement

```bash
pip install -r requirements.txt
python main.py                      # l'application
python test_comparaison_dl.py       # comparaison ancien / nouveau (résultats dans resultats_dl/)
python entrainer_tatouage.py --images DOSSIER_IMAGES --etapes 5000    # ré-entraîner le tatouage (GPU conseillé)
```

Après les captures de visages, cliquez sur **Entraîner** : le système calcule les empreintes CNN de chaque photo (fichier `modeles/empreintes_visages.npz`).

## 6. Limites (à mettre dans le rapport)

- Les compressions très fortes (JPEG 10) et la combinaison réduction de taille + JPEG (type WhatsApp) détruisent encore le message. Pistes d'amélioration : entraîner plus longtemps sur GPU avec plus d'images (COCO), et ajouter cette combinaison aux attaques de l'entraînement.
- Le recadrage n'est pas supporté, car le décodeur suppose que les pavés de 32 px sont alignés sur le coin de l'image.
- Le tatouage ajoute une légère texture visible sur les zones très lisses quand la force dépasse 0.6.
- La reconnaissance faciale doit être évaluée sur de vraies personnes différentes (voir la section 4).

## 7. Références

- Zhu et al., *HiDDeN: Hiding Data with Deep Networks*, ECCV 2018
- Shin & Song, *JPEG-resistant Adversarial Images*, NIPS Workshop 2017 (JPEG différentiable)
- Wu et al., *YuNet: A Tiny Millisecond-level Face Detector*, 2023, OpenCV Zoo
- Zhong et al., *SFace: Sigmoid-constrained Hypersphere Loss for Robust Face Recognition*, IEEE TIP 2021
- Martin et al., BSDS500 (Berkeley Segmentation Dataset)

## Modèle SFace à télécharger
Télécharger face_recognition_sface_2021dec.onnx depuis https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface et le placer dans le dossier modeles/.

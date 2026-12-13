# ============================================================
# FICHIER : reseau_tatouage.py
# RÔLE    : Réseaux de neurones du tatouage (architecture type HiDDeN)
#
# PRINCIPE (bêtement) :
#   - ENCODEUR : reçoit l'image + un message de 32 bits
#                → produit une petite "retouche" invisible ajoutée à l'image
#   - DÉCODEUR : reçoit l'image tatouée (éventuellement compressée en JPEG,
#                bruitée, floutée, redimensionnée) → retrouve les 32 bits
#   - COUCHE D'ATTAQUES : pendant l'entraînement, on attaque l'image entre
#                l'encodeur et le décodeur → les deux réseaux APPRENNENT à
#                survivre au JPEG (ce que le LSB ne peut pas faire).
#
# Référence : Zhu et al., "HiDDeN: Hiding Data with Deep Networks", ECCV 2018
# ============================================================

import random
import torch
import torch.nn as nn
import torch.nn.functional as F

NB_BITS = 32        # taille du message caché
ALPHA = 0.06        # amplitude max de la retouche (contrôle l'invisibilité)


def bloc(c_in, c_out, stride=1):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class Encodeur(nn.Module):
    """
    Encodeur à "porteuses apprises" + masque perceptuel :
      - 32 motifs (porteuses) appris par le réseau, un par bit ; le bit choisit le signe du motif
      - un CNN calcule un MASQUE : où cacher plus fort (zones texturées) ou moins fort (zones lisses)
      - un CNN de raffinement adapte la retouche au contenu de l'image
    """
    def __init__(self, nb_bits=NB_BITS, c=32, periode=32):
        super().__init__()
        self.periode = periode
        self.porteuses = nn.Parameter(torch.randn(nb_bits, 3, periode, periode) * 0.5)
        self.masque = nn.Sequential(bloc(3, c), bloc(c, c), nn.Conv2d(c, 1, 3, 1, 1), nn.Sigmoid())
        self.raffinement = nn.Sequential(bloc(6, c), bloc(c, c), nn.Conv2d(c, 3, 3, 1, 1))

    def forward(self, image, message, force=1.0):
        """image : [B,3,H,W] dans [0,1] | message : [B,nb_bits] de 0/1"""
        B, _, H, W = image.shape
        signes = message * 2 - 1
        motif = torch.einsum("bk,kchw->bchw", signes, self.porteuses)        # [B,3,p,p]
        reps = (-(-H // self.periode), -(-W // self.periode))
        motif = motif.repeat(1, 1, reps[0], reps[1])[:, :, :H, :W]          # pavage sur toute l'image
        r = motif + self.raffinement(torch.cat([motif, image], 1))
        retouche = torch.tanh(r) * (0.3 + 0.7 * self.masque(image))
        return (image + force * ALPHA * retouche).clamp(0, 1)


class Decodeur(nn.Module):
    """
    Décodeur : un CNN nettoie l'image, puis on fait la MOYENNE de tous les pavés
    de 32x32 (le même message est répété partout → la moyenne renforce le signal
    et efface le contenu de l'image), puis un 2e CNN lit les 32 bits.
    """
    def __init__(self, nb_bits=NB_BITS, c=32, periode=32):
        super().__init__()
        self.periode = periode
        self.nettoyage = nn.Sequential(bloc(3, c), bloc(c, c), bloc(c, c), nn.Conv2d(c, 8, 3, 1, 1))
        self.lecture = nn.Sequential(bloc(8, c, 2), bloc(c, c, 2), bloc(c, c, 2))   # 32 → 4
        self.sortie = nn.Linear(c * 4 * 4, nb_bits)

    def forward(self, image):
        p = self.periode
        B, _, H, W = image.shape
        H2, W2 = H - H % p, W - W % p
        f = self.nettoyage(image[:, :, :H2, :W2])
        f = f.view(B, 8, H2 // p, p, W2 // p, p).mean(dim=(2, 4))       # moyenne des pavés → [B,8,p,p]
        return self.sortie(self.lecture(f).flatten(1))                  # logits : >0 → bit 1


# ------------------------------------------------------------
# Couche d'attaques (utilisée seulement pendant l'entraînement)
# ------------------------------------------------------------
def jpeg_reel(x, qualite):
    """Vraie compression JPEG (non différentiable) + astuce 'straight-through'."""
    from torchvision.io import encode_jpeg, decode_jpeg
    u8 = (x.detach().clamp(0, 1) * 255).round().to(torch.uint8).cpu()
    out = torch.stack([decode_jpeg(encode_jpeg(im, quality=int(qualite))) for im in u8])
    out = out.to(x.device).float() / 255
    return x + (out - x).detach()      # le gradient passe "à travers" le JPEG


# --- JPEG DIFFÉRENTIABLE (Shin & Song, 2017) : le gradient "voit" la compression ---
_LUM = torch.tensor([[16,11,10,16,24,40,51,61],[12,12,14,19,26,58,60,55],[14,13,16,24,40,57,69,56],
    [14,17,22,29,51,87,80,62],[18,22,37,56,68,109,103,77],[24,35,55,64,81,104,113,92],
    [49,64,78,87,103,121,120,101],[72,92,95,98,112,100,103,99]], dtype=torch.float32)
_CHR = torch.full((8, 8), 99.0); _CHR[:4, :4] = torch.tensor([[17,18,24,47],[18,21,26,66],[24,26,56,99],[47,66,99,99]], dtype=torch.float32)
_n = torch.arange(8, dtype=torch.float32)
_DCT = torch.cos((2 * _n[None, :] + 1) * _n[:, None] * torch.pi / 16) * torch.where(_n[:, None] == 0, (1 / 8) ** 0.5, (2 / 8) ** 0.5)


def jpeg_differentiable(x, qualite):
    s = 5000 / qualite if qualite < 50 else 200 - 2 * qualite
    tables = [((t * s + 50) / 100).floor().clamp(min=1).to(x.device) for t in (_LUM, _CHR, _CHR)]
    D = _DCT.to(x.device)
    r, g, b = x[:, 0] * 255, x[:, 1] * 255, x[:, 2] * 255
    ycc = [0.299 * r + 0.587 * g + 0.114 * b - 128,
           -0.168736 * r - 0.331264 * g + 0.5 * b,
           0.5 * r - 0.418688 * g - 0.081312 * b]
    B, H, W = r.shape
    sortie = []
    for k, c in enumerate(ycc):
        if k > 0:   # sous-échantillonnage de la chrominance (4:2:0)
            c = F.interpolate(F.avg_pool2d(c[:, None], 2), scale_factor=2, mode="nearest")[:, 0]
        blocs = c.view(B, H // 8, 8, W // 8, 8).permute(0, 1, 3, 2, 4)
        coef = D @ blocs @ D.T
        q = coef / tables[k]
        q = torch.round(q) + (q - torch.round(q)) ** 3          # arrondi "doux" différentiable
        c = (D.T @ (q * tables[k]) @ D).permute(0, 1, 3, 2, 4).reshape(B, H, W)
        sortie.append(c)
    y, cb, cr = sortie[0] + 128, sortie[1], sortie[2]
    rgb = torch.stack([y + 1.402 * cr, y - 0.344136 * cb - 0.714136 * cr, y + 1.772 * cb], 1)
    return (rgb / 255).clamp(0, 1)


def flou(x, sigma):
    k = 5
    t = torch.arange(k, device=x.device).float() - k // 2
    g = torch.exp(-t ** 2 / (2 * sigma ** 2)); g = g / g.sum()
    noyau = (g[:, None] * g[None, :])[None, None].repeat(3, 1, 1, 1)
    return F.conv2d(F.pad(x, (2, 2, 2, 2), mode="reflect"), noyau, groups=3)


def attaque_aleatoire(x, p_attaque=1.0):
    r = random.random() if random.random() < p_attaque else 1.0
    if r < 0.25:
        x = jpeg_reel(x, random.randint(25, 95))
    elif r < 0.45:
        x = jpeg_differentiable(x, random.randint(25, 95))
    elif r < 0.60:
        x = x + torch.randn_like(x) * random.uniform(0, 20 / 255)
    elif r < 0.70:
        x = flou(x, random.uniform(0.4, 1.2))
    elif r < 0.80:
        H, W = x.shape[-2:]; s = random.uniform(0.5, 0.9)
        x = F.interpolate(F.interpolate(x, scale_factor=s, mode="bilinear", align_corners=False),
                          size=(H, W), mode="bilinear", align_corners=False)
    # sinon : pas d'attaque
    # quantification 8 bits (comme une vraie image sauvegardée)
    return x + ((x * 255).round() / 255 - x).detach()

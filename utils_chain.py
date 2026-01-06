import torch
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import f1_score
import math

def bernoulli_ll_missing(x_true, probs, mask_obs, eps=1e-6):
    """
    On calcule log p(x_miss_true | probs) uniquement sur les pixels manquants.
    """
    B = x_true.size(0)

    # On met tout à plat, (B, 784)
    x = x_true.detach().cpu().view(B, -1).double()
    p = probs.detach().cpu().view(B, -1).double()
    p = torch.nan_to_num(p, nan=0.5, posinf=1.0 - eps, neginf=eps).clamp(eps, 1 - eps)

    # On récupère le masque des pixels manquants
    miss = (1 - mask_obs.detach().cpu().view(B, -1)).double()

    # BCE pixel par pixel, puis on prend l'opposé pour avoir un log-likelihood
    bce = F.binary_cross_entropy(p, x, reduction="none")   
    ll_pix = -bce * miss
    ll_pix = torch.nan_to_num(ll_pix, nan=-1e6, posinf=-1e6, neginf=-1e6)

    # On somme sur les pixels : un score par image
    return ll_pix.sum(dim=1)  # (B,)


def f1_missing(x_true, x_hat, mask_obs):
    """
    On calcule le F1 uniquement sur les pixels manquants.
    On binarise x_hat avec un seuil à 0.5.
    """
    miss = (1 - mask_obs).bool().cpu().numpy().reshape(-1)

    yt = x_true.detach().cpu().numpy().reshape(-1)[miss]
    yp = (x_hat.detach().cpu().numpy().reshape(-1)[miss] > 0.5).astype(float)

    return f1_score(yt, yp)

# fonctions utiles pour expériences sur logp distribution
def bernoulli_logprob_pixels(x, probs, eps=1e-6):
    """
    renvoie la log-proba par pixel log p(x|probs) pour une Bernoulli
    sortie: (B,784)
    """
    # on met en vecteur (B,784)
    x = x.view(x.size(0), -1)
    # on met aussi probs en vecteur et on évite p=0 ou p=1 (sinon log explode)
    p = probs.view(probs.size(0), -1).clamp(eps, 1 - eps)
    # log Bernoulli = x log p + (1-x) log(1-p) 
    return x * torch.log(p) + (1 - x) * torch.log(1 - p)


def log_p_xobs_given_z(x_curr, probs, mask_obs):
    """
    log p(x_obs | z) mask_obs=1 sur les pixels observés on utilise x_curr pour les pixels observés sortie: (B,)
    """
    # log-proba pixel par pixel (B,784)
    ll_pix = bernoulli_logprob_pixels(x_curr, probs)
    # on met le masque en (B,784)
    m = mask_obs.view(mask_obs.size(0), -1)
    # on garde juste les pixels observés puis on somme
    return (ll_pix * m).sum(dim=1)


def log_p_xmiss_true_given_probs(x_true, probs, mask_obs):
    """
    métrique pour évaluer: log p(x_miss_true | probs) on somme seulement sur les pixels manquants (mask=0) sortie: (B,)
    """
    # log-proba pixel par pixel avec la vraie image (B,784)
    ll_pix = bernoulli_logprob_pixels(x_true, probs)
    # masque des pixels manquants (B,784)
    miss = (1 - mask_obs).view(mask_obs.size(0), -1)
    # on garde juste les pixels manquants puis on somme
    return (ll_pix * miss).sum(dim=1)

def log_standard_normal(z):
    # log N(z;0,I) puis somme sur les dimensions : (B,)
    return (-0.5 * (z**2 + math.log(2*math.pi))).sum(dim=1)
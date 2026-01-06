# Projet ComputStat - Imputation d'images MNIST avec VAE

## But du projet

Ce projet vise à reconstruire les pixels manquants ($x_{miss}$) d'images MNIST partiellement observées ($x_{obs}$) en utilisant un VAE pré-entraîné. 

Il s'agit de **reproduire et étendre** les résultats du papier *"Leveraging the Exact Likelihood of Deep Latent Variable Models"* (NeurIPS 2018). L'enjeu est de réussir à échantillonner correctement la variable latente $z$ malgré les données manquantes.

On compare trois stratégies d'échantillonnage (MCMC) :
- **Pseudo-Gibbs** : L'approche naïve (rapide mais biaisée).
- **Metropolis-within-Gibbs (MwG)** : L'approche du papier (plus rigoureuse mathématiquement).
- **Mixture MwG** : Notre contribution (ajout d'une Random Walk pour mieux explorer l'espace latent).

L'évaluation repose sur :
- Le **Score F1** : Pour mesurer la qualité de la reconstruction binaire.
- Le **Log-Likelihood** ($\log p(x_{miss}^{true} | z)$) : Pour voir si le modèle attribue une haute probabilité aux vrais pixels cachés.
## Fichiers principaux

### `EXP.ipynb`
Le notebook principal avec toutes les expériences. C'est là qu'on lance les différentes méthodes, qu'on compare les résultats, et qu'on génère les graphiques.

### `VAE.py`
Le modèle VAE (Variational Autoencoder). C'est un réseau de neurones qui apprend à encoder les images en une représentation latente z, puis à les décoder. On peut aussi l'entraîner avec ce fichier, mais ici on utilise un modèle pré-entraîné (`vae_mnist_paper.pth`).

### `sampler.py`
Contient les différentes méthodes d'échantillonnage :
- **`pseudo_gibbs_step`** : La méthode la plus simple. On encode l'image, on décode, et on remplace directement les pixels manquants avec les probabilités du décodeur.
- **`metropolis_within_gibbs_step`** : Méthode plus sophistiquée avec Metropolis-Hastings sur la variable latente z. On propose un nouveau z, on accepte ou on refuse selon un critère, puis on remplit les pixels manquants.
- **`metropolis_within_gibbs_step_mixture`** : Variante où la proposition pour z est un mélange entre une proposition indépendante (basée sur l'encodeur) et une random-walk (petit pas autour de z courant).

### `run_chain.py`
Fonctions pour lancer les chaînes MCMC et suivre leur évolution :
- **`run_chain_with_tracking`** : Lance une chaîne et enregistre l'évolution du F1 et du log-likelihood au cours des itérations.
- **`run_mwg_multichain`** : Lance plusieurs chaînes indépendantes en parallèle pour voir la stabilité.
- **`run_chain_with_tracking_mixture`** : Version avec la méthode mixture.
- **`run_chain_mean_last`** : Compare la moyenne postérieure vs le dernier échantillon.

### `utils_chain.py`
Fonctions utilitaires pour calculer les métriques :
- **`f1_missing`** : Calcule le F1 uniquement sur les pixels manquants.
- **`bernoulli_ll_missing`** : Calcule le log-likelihood sur les pixels manquants.
- D'autres fonctions pour les calculs de probabilités.

### `utils_plot.py`
Fonctions pour créer et sauvegarder les graphiques :
- **`plot_evolution`** : Trace l'évolution du F1 et log-likelihood au cours des itérations.
- **`plot_evolution_triplet`** : Compare trois méthodes côte à côte.
- **`show_grid`** : Affiche une grille d'images (vraie image, image masquée, reconstruction méthode A, reconstruction méthode B).
- **`show_grid_triplet`** : Même chose mais pour trois méthodes.



## Expériences réalisées

Les résultats sont dans le dossier `results/`. Voici ce qui a été testé :

### `exp_recompute_classic_1`
Recomputation de résultats classiques pour vérification.

### `exp_mean_vs_last_1`
Compare si c'est mieux d'utiliser la moyenne postérieure (moyenne de tous les échantillons après burn-in) ou juste le dernier échantillon pour la reconstruction.

### `exp_compare_classic_vs_adaptive_1`
Compare la méthode MwG classique (proposal scale fixe) vs adaptative (le scale s'adapte automatiquement pour viser un taux d'acceptation cible). Testé sur différents types de masques : top, bottom, center, et MAR80 (Missing At Random 80%).

### `exp_compare_classic_vs_multichain_1`
Teste l'effet de lancer plusieurs chaînes en parallèle et de moyenner les résultats pour voir si ça stabilise.

### `exp_compare_classic_vs_mix_1`
Compare trois méthodes :
- Pseudo-Gibbs (la plus simple)
- MwG classique
- MwG avec proposal mixture (mélange indépendance + random-walk)

### `exp_grid_mixture_global_1`
Grid search pour trouver les meilleurs hyperparamètres (alpha et sigma) pour la méthode mixture. Les heatmaps montrent les performances selon les valeurs testées.

### `exp_logp_hists_1`
Analyse la distribution du log-likelihood pour comprendre comment les méthodes se comportent.

### `exp_variance_study_1`
Étude de la variance des résultats pour comprendre la stabilité des méthodes.

## Types de masques testés

- **top** : Le haut de l'image est masqué
- **bottom** : Le bas de l'image est masqué  
- **center** : Le centre de l'image est masqué
- **MAR80** : 80% des pixels sont masqués aléatoirement

## Comment utiliser

1. Installer les dépendances (torch, torchvision, matplotlib, sklearn, etc.)
2. Le modèle VAE pré-entraîné est déjà dans `vae_mnist_paper.pth`
3. Ouvrir `EXP.ipynb` et exécuter les cellules pour lancer les expériences
4. Les résultats sont sauvegardés dans `results/`


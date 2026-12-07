# 🩺 Aide au dépistage du cancer du sein – TP de classification

Application **Streamlit** du TP2 (Master 2 Génie logiciel – Université Assane Seck de Ziguinchor).
Elle prédit si une tumeur est **bénigne** ou **maligne** à partir de 30 mesures (jeu Breast Cancer Wisconsin).

## Fonctionnalités
- **Prédire** : saisie manuelle des 30 mesures, exemple du jeu de test, ou import d'un fichier CSV.
- **Choix du modèle** (régression logistique, k-NN, forêt, arbre) et **du seuil de décision** (0,30 recommandé).
- **Performances** : comparaison des 4 modèles, matrice de confusion, courbe rappel/précision selon le seuil, courbe ROC.
- **Données** : répartition des classes, nuage de points, statistiques.

## Lancer l'application en local
```bash
pip install -r requirements.txt
streamlit run app.py
```
L'application s'ouvre sur http://localhost:8501.

## Fichiers
| Fichier | Rôle |
|---|---|
| `app.py` | l'application (entraîne les modèles au démarrage, aucun fichier de modèle à charger) |
| `requirements.txt` | bibliothèques à installer |
| `exemple_patientes.csv` | 5 patientes d'exemple à importer dans l'onglet « Prédire » |

## Déployer sur Streamlit Community Cloud (gratuit)
1. Créer un compte sur https://github.com puis un **nouveau dépôt public** (ex. `tp2-cancer-sein-streamlit`).
2. Y envoyer `app.py`, `requirements.txt`, `README.md` et `exemple_patientes.csv`
   (bouton **Add file → Upload files**, puis **Commit changes**).
3. Aller sur https://share.streamlit.io et se connecter avec GitHub.
4. Cliquer sur **Create app** → **Deploy a public app from GitHub** :
   - **Repository** : votre dépôt
   - **Branch** : `main`
   - **Main file path** : `app.py`
5. Cliquer sur **Deploy** et attendre 2 à 5 minutes. L'adresse est du type `https://votre-nom.streamlit.app`.
6. Copier ce lien dans le rapport du TP (section « Déploiement sur Streamlit »).

> Si l'application est endormie après une période sans visite, cliquer sur **Yes, get this app back up!**.

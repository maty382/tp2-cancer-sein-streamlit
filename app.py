"""
Application Streamlit : aide au dépistage du cancer du sein (TP2 de classification).
Master 2 Génie logiciel - Université Assane Seck de Ziguinchor.

Le modèle est entraîné au démarrage sur le jeu Breast Cancer Wisconsin de scikit-learn
(569 tumeurs, 30 mesures). La classe 1 = tumeur maligne, la classe 0 = tumeur bénigne.
"""

import numpy as np                                   # calcul numérique
import pandas as pd                                  # tableaux de données
import matplotlib.pyplot as plt                      # graphiques
import streamlit as st                               # l'interface web

from sklearn.datasets import load_breast_cancer      # le jeu de données
from sklearn.model_selection import train_test_split # découpage train / test
from sklearn.pipeline import make_pipeline           # enchaîne standardisation + modèle
from sklearn.preprocessing import StandardScaler     # standardisation
from sklearn.neighbors import KNeighborsClassifier   # k plus proches voisins
from sklearn.linear_model import LogisticRegression  # régression logistique
from sklearn.tree import DecisionTreeClassifier      # arbre de décision
from sklearn.ensemble import RandomForestClassifier  # forêt aléatoire
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, roc_curve, roc_auc_score)

# ----------------------------------------------------------------------------
# Configuration de la page
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Dépistage du cancer du sein", page_icon="🩺", layout="wide")


# ----------------------------------------------------------------------------
# Chargement des données et entraînement des modèles (faits une seule fois grâce au cache)
# ----------------------------------------------------------------------------
@st.cache_data
def charger_donnees():
    bc = load_breast_cancer(as_frame=True)           # on charge le jeu de données
    X = bc.data                                      # les 30 mesures
    y = 1 - bc.target                                # on inverse : 1 = maligne, 0 = bénigne
    return X, y


@st.cache_resource
def entrainer_modeles():
    X, y = charger_donnees()
    # même découpage que dans le TP : 70 % train, 30 % test, graine 42, classes stratifiées
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y)

    modeles = {
        "Régression logistique": make_pipeline(StandardScaler(), LogisticRegression()),
        "k-NN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "Forêt aléatoire": RandomForestClassifier(n_estimators=200, random_state=0),
        "Arbre (profondeur 3)": DecisionTreeClassifier(max_depth=3, random_state=0),
    }
    for nom, modele in modeles.items():              # on entraîne chaque modèle sur le train
        modele.fit(X_train, y_train)
    return modeles, X_train, X_test, y_train, y_test


X, y = charger_donnees()
modeles, X_train, X_test, y_train, y_test = entrainer_modeles()
colonnes = list(X.columns)                           # noms des 30 variables


def diagnostic_texte(proba, seuil):
    """Transforme une probabilité en diagnostic selon le seuil choisi."""
    return "maligne" if proba >= seuil else "bénigne"


# ----------------------------------------------------------------------------
# Barre latérale : choix du modèle et du seuil
# ----------------------------------------------------------------------------
st.sidebar.title("⚙️ Paramètres")
nom_modele = st.sidebar.selectbox(
    "Modèle", list(modeles.keys()),
    help="Dans le TP, la régression logistique est celle qui rate le moins de cancers.")
seuil = st.sidebar.slider(
    "Seuil de décision", min_value=0.05, max_value=0.95, value=0.30, step=0.05,
    help="Une tumeur est classée « maligne » si sa probabilité atteint ce seuil. "
         "Baisser le seuil détecte plus de cancers mais crée plus de fausses alertes.")
st.sidebar.info("Seuil recommandé dans le TP : **0,30** avec la régression logistique "
                "(2 cancers ratés au lieu de 4 avec 0,50).")
modele = modeles[nom_modele]                          # le modèle choisi par l'utilisateur

st.sidebar.warning("⚠️ Outil pédagogique : il ne remplace pas l'avis d'un médecin.")

# ----------------------------------------------------------------------------
# Titre et onglets
# ----------------------------------------------------------------------------
st.title("🩺 Aide au dépistage du cancer du sein")
st.caption("TP de classification – Master 2 Génie logiciel – Université Assane Seck de Ziguinchor")

onglet_pred, onglet_perf, onglet_data, onglet_info = st.tabs(
    ["🔍 Prédire", "📊 Performances", "🗂️ Données", "ℹ️ À propos"])


# ============================================================================
# ONGLET 1 : PRÉDIRE
# ============================================================================
def afficher_resultat(proba, seuil):
    """Affiche le résultat d'une prédiction pour une patiente."""
    colonne1, colonne2 = st.columns(2)
    colonne1.metric("Probabilité d'être maligne", f"{proba * 100:.1f} %")
    colonne2.metric("Seuil utilisé", f"{seuil * 100:.0f} %")
    st.progress(min(max(float(proba), 0.0), 1.0))     # barre de probabilité
    if proba >= seuil:
        st.error("🔴 Tumeur classée **MALIGNE** : un examen complémentaire est recommandé.")
    else:
        st.success("🟢 Tumeur classée **BÉNIGNE**.")


with onglet_pred:
    st.subheader("Prédire le diagnostic d'une tumeur")
    mode = st.radio(
        "Comment fournir les mesures ?",
        ["Saisie manuelle", "Exemple du jeu de test", "Importer un fichier CSV"],
        horizontal=True)

    # ---------------------------------------------------- mode 1 : saisie manuelle
    if mode == "Saisie manuelle":
        depart = st.radio(
            "Valeurs de départ",
            ["Tumeur typique bénigne", "Tumeur typique maligne"], horizontal=True,
            help="Les 30 champs sont remplis avec la valeur médiane de cette classe ; modifiez-les ensuite.")
        classe = 0 if depart == "Tumeur typique bénigne" else 1
        medianes = X_train[y_train == classe].median()   # valeur médiane de chaque mesure pour cette classe

        valeurs = {}                                     # on stocke ici les 30 valeurs saisies
        groupes = [("Mesures moyennes (mean)", "mean "),
                   ("Erreurs standard (error)", " error"),
                   ("Pires valeurs (worst)", "worst ")]
        for titre, motif in groupes:
            with st.expander(titre, expanded=(motif == "mean ")):
                colonnes_groupe = [c for c in colonnes if (c.startswith(motif) or c.endswith(motif))]
                cases = st.columns(3)                    # 3 colonnes d'affichage
                for i, nom in enumerate(colonnes_groupe):
                    minimum, maximum = float(X[nom].min()), float(X[nom].max())
                    valeurs[nom] = cases[i % 3].number_input(
                        nom, min_value=0.0, value=float(round(medianes[nom], 5)),
                        step=float((maximum - minimum) / 100), format="%.5f",
                        key=f"{classe}_{nom}")

        ligne = pd.DataFrame([valeurs])[colonnes]        # une ligne avec les 30 colonnes dans le bon ordre
        proba = modele.predict_proba(ligne)[0, 1]        # probabilité d'être maligne
        st.markdown("---")
        afficher_resultat(proba, seuil)

    # ---------------------------------------------------- mode 2 : exemple du jeu de test
    elif mode == "Exemple du jeu de test":
        st.write("Choisissez une patiente du jeu de test (jamais vue par le modèle pendant l'entraînement).")
        position = st.selectbox(
            "Patiente", range(len(X_test)),
            format_func=lambda i: f"Patiente n°{X_test.index[i]}")
        ligne = X_test.iloc[[position]]                  # la ligne choisie (tableau à 1 ligne)
        proba = modele.predict_proba(ligne)[0, 1]
        vrai = "maligne" if y_test.iloc[position] == 1 else "bénigne"
        afficher_resultat(proba, seuil)
        st.markdown("---")
        if diagnostic_texte(proba, seuil) == vrai:
            st.info(f"✅ Diagnostic réel : **{vrai}** → le modèle a **raison**.")
        else:
            st.warning(f"❌ Diagnostic réel : **{vrai}** → le modèle s'est **trompé**.")
        with st.expander("Voir les 30 mesures de cette patiente"):
            st.dataframe(ligne.T.rename(columns={ligne.index[0]: "valeur"}))

    # ---------------------------------------------------- mode 3 : fichier CSV
    else:
        st.write("Importez un fichier CSV avec les **30 colonnes de mesures** "
                 "(et éventuellement une colonne `patiente` pour identifier chaque ligne).")
        fichier = st.file_uploader("Fichier CSV", type="csv")
        if fichier is not None:
            donnees = pd.read_csv(fichier)
            manquantes = [c for c in colonnes if c not in donnees.columns]   # colonnes absentes
            if manquantes:
                st.error(f"Colonnes manquantes ({len(manquantes)}) : {', '.join(manquantes[:5])} ...")
            else:
                probas = modele.predict_proba(donnees[colonnes])[:, 1]        # probabilités pour chaque ligne
                resultat = pd.DataFrame({
                    "patiente": donnees["patiente"] if "patiente" in donnees.columns else donnees.index + 1,
                    "probabilité maligne": (probas * 100).round(1),
                    "diagnostic": [diagnostic_texte(p, seuil) for p in probas],
                })
                st.dataframe(resultat)
                nb_malignes = int((probas >= seuil).sum())
                st.write(f"**{nb_malignes}** patiente(s) classée(s) maligne(s) sur {len(resultat)}.")
                st.download_button("⬇️ Télécharger les résultats (CSV)",
                                   resultat.to_csv(index=False).encode("utf-8"),
                                   file_name="resultats_diagnostic.csv", mime="text/csv")
        else:
            st.caption("Un fichier d'exemple (`exemple_patientes.csv`) est fourni avec l'application.")


# ============================================================================
# ONGLET 2 : PERFORMANCES
# ============================================================================
with onglet_perf:
    st.subheader(f"Performances sur le jeu de test ({len(X_test)} tumeurs, {int(y_test.sum())} malignes)")
    st.caption(f"Les calculs utilisent le seuil choisi dans la barre latérale : **{seuil:.2f}**")

    # tableau comparatif des 4 modèles
    lignes = []
    for nom, m in modeles.items():
        proba_test = m.predict_proba(X_test)[:, 1]                  # probabilités sur le test
        pred = (proba_test >= seuil).astype(int)                    # classes prédites avec le seuil
        vn, fp, fn, vp = confusion_matrix(y_test, pred).ravel()     # les 4 cases de la matrice
        lignes.append({
            "Modèle": nom,
            "Exactitude": round(accuracy_score(y_test, pred), 3),
            "Précision": round(precision_score(y_test, pred, zero_division=0), 3),
            "Rappel": round(recall_score(y_test, pred), 3),
            "F1": round(f1_score(y_test, pred), 3),
            "Cancers ratés (FN)": int(fn),
            "Fausses alertes (FP)": int(fp),
        })
    st.dataframe(pd.DataFrame(lignes).set_index("Modèle"))

    # matrice de confusion et courbes pour le modèle choisi
    proba_test = modele.predict_proba(X_test)[:, 1]
    pred = (proba_test >= seuil).astype(int)
    vn, fp, fn, vp = confusion_matrix(y_test, pred).ravel()

    gauche, milieu, droite = st.columns(3)

    with gauche:
        st.markdown(f"**Matrice de confusion – {nom_modele}**")
        fig, ax = plt.subplots(figsize=(4, 3.6))
        ax.imshow([[vn, fp], [fn, vp]], cmap="Blues")               # carte de couleurs de la matrice
        for (i, j), valeur in np.ndenumerate([[vn, fp], [fn, vp]]): # on écrit le nombre dans chaque case
            ax.text(j, i, int(valeur), ha="center", va="center", fontsize=16,
                    color="white" if valeur > 60 else "black")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Prédit\nbénigne", "Prédit\nmaligne"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["Vraie\nbénigne", "Vraie\nmaligne"])
        st.pyplot(fig)
        st.caption(f"{fn} cancer(s) raté(s), {fp} fausse(s) alerte(s).")

    with milieu:
        st.markdown("**Rappel et précision selon le seuil**")
        seuils = np.arange(0.05, 0.96, 0.05)                        # seuils de 0,05 à 0,95
        rappels = [recall_score(y_test, (proba_test >= s).astype(int)) for s in seuils]
        precisions = [precision_score(y_test, (proba_test >= s).astype(int), zero_division=0) for s in seuils]
        fig, ax = plt.subplots(figsize=(4, 3.6))
        ax.plot(seuils, rappels, marker="o", label="Rappel")
        ax.plot(seuils, precisions, marker="s", label="Précision")
        ax.axvline(seuil, color="red", linestyle="--", label="Seuil choisi")
        ax.set_xlabel("Seuil"); ax.set_ylim(0.5, 1.02); ax.legend()
        st.pyplot(fig)
        st.caption("Plus le seuil baisse, plus le rappel monte et plus la précision baisse.")

    with droite:
        st.markdown("**Courbe ROC**")
        taux_fp, taux_vp, _ = roc_curve(y_test, proba_test)         # points de la courbe ROC
        fig, ax = plt.subplots(figsize=(4, 3.6))
        ax.plot(taux_fp, taux_vp, label=f"AUC = {roc_auc_score(y_test, proba_test):.3f}")
        ax.plot([0, 1], [0, 1], "k--", label="Hasard")
        ax.set_xlabel("Taux de faux positifs"); ax.set_ylabel("Taux de vrais positifs (rappel)")
        ax.legend()
        st.pyplot(fig)


# ============================================================================
# ONGLET 3 : DONNÉES
# ============================================================================
with onglet_data:
    st.subheader("Le jeu de données Breast Cancer Wisconsin")
    c1, c2, c3 = st.columns(3)
    c1.metric("Tumeurs", X.shape[0])
    c2.metric("Variables", X.shape[1])
    c3.metric("Malignes", f"{y.mean() * 100:.1f} %")

    st.markdown("**Répartition des classes**")
    comptage = y.map({0: "bénigne", 1: "maligne"}).value_counts()
    st.bar_chart(comptage)

    st.markdown("**Nuage de points de deux variables**")
    a, b = st.columns(2)
    var_x = a.selectbox("Variable en abscisse", colonnes, index=colonnes.index("mean radius"))
    var_y = b.selectbox("Variable en ordonnée", colonnes, index=colonnes.index("mean concave points"))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(X.loc[y == 0, var_x], X.loc[y == 0, var_y], c="tab:green", s=15, alpha=0.6, label="bénigne")
    ax.scatter(X.loc[y == 1, var_x], X.loc[y == 1, var_y], c="tab:red", s=15, alpha=0.6, label="maligne")
    ax.set_xlabel(var_x); ax.set_ylabel(var_y); ax.legend()
    st.pyplot(fig)

    with st.expander("Statistiques descriptives des 30 variables"):
        st.dataframe(X.describe().T.round(3))


# ============================================================================
# ONGLET 4 : À PROPOS
# ============================================================================
with onglet_info:
    st.subheader("À propos de cette application")
    st.markdown("""
**Objectif.** Prédire si une tumeur du sein est **bénigne** ou **maligne** à partir de 30 mesures
faites sur des images de cellules, puis évaluer le modèle selon le **coût des erreurs**.

**Méthode (voir le rapport du TP).**
1. Données : 569 tumeurs (212 malignes, 357 bénignes), aucune valeur manquante.
2. Découpage 70 % / 30 % **stratifié**, `random_state=42`.
3. Les modèles sensibles à l'échelle (k-NN, régression logistique) sont placés dans un **pipeline** avec
   `StandardScaler` : la standardisation est apprise sur le train seulement (**pas de fuite de données**).
4. Comparaison de 4 modèles ; la **régression logistique** rate le moins de cancers (4 avec le seuil 0,5).
5. **Seuil 0,30** : 2 cancers ratés au lieu de 4, pour une seule fausse alerte.

**Pourquoi le rappel est prioritaire ?** Un cancer raté (faux négatif) est bien plus grave qu'une
fausse alerte (faux positif), qui entraîne seulement un examen complémentaire.

**Limites.** Peu de données (569 patientes, un seul jeu), test de 171 tumeurs seulement, résultats non
garantis dans un autre hôpital. **Cet outil est pédagogique et ne remplace pas l'avis d'un médecin.**
""")

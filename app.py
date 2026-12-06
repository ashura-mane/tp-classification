import io
from contextlib import redirect_stdout

import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="TP Classification", page_icon="🩺", layout="wide")

PRE = """
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
bc = load_breast_cancer(as_frame=True)
X = bc.data
y = 1 - bc.target
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
"""

ETAPES = {
"Étape 1 : Charger les données": ("""from sklearn.datasets import load_breast_cancer
bc = load_breast_cancer(as_frame=True)
X = bc.data
y = 1 - bc.target   # 1 = maligne (classe positive)
print(X.shape)
print(X.head())""",
"569 tumeurs et 30 variables. C'est une classification binaire : bénigne (0) ou maligne (1)."),

"Étape 2 : Explorer les données": ("""print(y.value_counts())
print(y.value_counts(normalize=True))
print("Valeurs manquantes :", X.isna().sum().sum())
print(X[["mean radius", "mean area", "mean smoothness"]].describe())""",
"212 tumeurs malignes (environ 37 %), aucune valeur manquante. Les échelles sont très différentes (mean area jusqu'à 2501, mean smoothness jusqu'à 0,16), ce qui gêne k-NN."),

"Étape 3 : Séparer entraînement et test": ("""from sklearn.model_selection import train_test_split
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
print("Entraînement :", X_tr.shape)
print("Test :", X_te.shape)
print("Malignes dans le test :", y_te.sum())""",
"stratify=y garde la même proportion de tumeurs malignes dans l'entraînement et le test."),

"Étape 4 : Base de référence": ("""from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, recall_score
ref = DummyClassifier(strategy="most_frequent")
ref.fit(X_tr, y_tr)
p_ref = ref.predict(X_te)
print("Exactitude :", accuracy_score(y_te, p_ref))
print("Rappel :", recall_score(y_te, p_ref))""",
"Le modèle prédit toujours « bénigne » : exactitude de 62,6 % mais rappel 0, il ne détecte aucun cancer."),

"Étape 5 : Premier k-NN": ("""from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, recall_score

brut = KNeighborsClassifier(n_neighbors=5).fit(X_tr, y_tr)
p_brut = brut.predict(X_te)
print("Sans standardisation : exactitude", round(accuracy_score(y_te, p_brut), 3),
      "rappel", round(recall_score(y_te, p_brut), 3))

knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
knn.fit(X_tr, y_tr)
p_knn = knn.predict(X_te)
print("Avec standardisation : exactitude", round(accuracy_score(y_te, p_knn), 3),
      "rappel", round(recall_score(y_te, p_knn), 3))""",
"La standardisation améliore le rappel (0,906 contre 0,828). Dans le pipeline, la moyenne et l'écart-type sont appris sur l'entraînement seulement : pas de fuite de données."),

"Étape 6 : Matrice de confusion": ("""from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report
knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)).fit(X_tr, y_tr)
p_knn = knn.predict(X_te)
print(confusion_matrix(y_te, p_knn))
print(classification_report(y_te, p_knn, target_names=["bénigne", "maligne"], digits=3))""",
"6 tumeurs malignes sont ratées. Précision = 58/(58+0) = 1,000 et rappel = 58/(58+6) = 0,906. Pour un dépistage, le rappel compte le plus."),

"Étape 7 : Choisir k": ("""from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
import matplotlib.pyplot as plt
valeurs_k = [1, 3, 5, 9, 15, 25]
rappels = []
for k in valeurs_k:
    modele = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
    scores = cross_val_score(modele, X_tr, y_tr, cv=5, scoring="recall")
    rappels.append(scores.mean())
    print(k, round(scores.mean(), 4))
plt.plot(valeurs_k, rappels, marker="o")
plt.xlabel("k (nombre de voisins)")
plt.ylabel("Rappel moyen (validation croisée)")
plt.show()""",
"k = 9 donne le meilleur rappel (0,9253), à égalité avec k = 5. k = 1 : risque de surapprentissage ; k = 25 : sous-apprentissage. Un k impair évite les égalités."),

"Étape 8 : Comparer quatre modèles": ("""import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
modeles = {
    "k-NN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
    "Logistique": make_pipeline(StandardScaler(), LogisticRegression()),
    "Arbre (prof. 3)": DecisionTreeClassifier(max_depth=3, random_state=0),
    "Forêt": RandomForestClassifier(n_estimators=200, random_state=0),
}
resultats = []
for nom, modele in modeles.items():
    modele.fit(X_tr, y_tr)
    p = modele.predict(X_te)
    fn = confusion_matrix(y_te, p)[1, 0]
    resultats.append([nom, accuracy_score(y_te, p), precision_score(y_te, p),
                      recall_score(y_te, p), f1_score(y_te, p), fn])
print(pd.DataFrame(resultats, columns=["Modèle", "Exactitude", "Précision", "Rappel", "F1", "Cancers ratés"]).round(3).to_string(index=False))""",
"La régression logistique rate le moins de cancers (4). La forêt combine 200 arbres : le vote réduit les erreurs d'un arbre seul."),

"Étape 9 : Changer le seuil": ("""from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, recall_score, precision_score
logistique = make_pipeline(StandardScaler(), LogisticRegression()).fit(X_tr, y_tr)
proba = logistique.predict_proba(X_te)[:, 1]
for seuil in [0.5, 0.3, 0.05]:
    p = (proba >= seuil).astype(int)
    print("Seuil :", seuil)
    print(confusion_matrix(y_te, p))
    print("Rappel :", round(recall_score(y_te, p), 3), " Précision :", round(precision_score(y_te, p), 3))
    print()""",
"Seuil 0,5 : 4 cancers ratés. Seuil 0,3 : 2 ratés. Seuil 0,05 : aucun raté, mais 14 fausses alertes (précision 0,821). Un cancer raté coûte plus cher qu'une fausse alerte."),
}


@st.cache_resource
def base():
    ns = {}
    exec(PRE, ns)
    return ns


import numpy as np
import pandas as pd

BLEU, ROSE, VERT, GRIS = "#4f46e5", "#e11d48", "#10b981", "#94a3b8"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, p, label {font-family: 'Inter', sans-serif;}
.block-container {padding-top: 2rem; padding-bottom: 5rem; max-width: 1050px;}
h1, h2, h3 {font-family: 'Inter', sans-serif; letter-spacing: -0.02em;}
.hero {padding: 2.2rem 2.4rem; border-radius: 22px; margin-bottom: 1.6rem; color: white;
       background: linear-gradient(135deg, #312e81 0%, #4f46e5 55%, #7c3aed 100%);
       box-shadow: 0 18px 40px -18px rgba(79,70,229,.55);}
.hero h1 {margin: .2rem 0 .5rem 0; font-size: 2.3rem; font-weight: 800; color: white;}
.hero p {margin: 0; color: #e0e7ff; font-size: 1.05rem;}
.badge {display: inline-block; padding: .25rem .8rem; border-radius: 999px; font-size: .78rem;
        font-weight: 600; background: rgba(255,255,255,.18); color: white; letter-spacing: .04em;}
.chip {display:inline-block; padding:.2rem .7rem; border-radius:999px; background:#eef2ff; color:#4338ca;
       font-size:.8rem; font-weight:600; margin: 0 .35rem .35rem 0;}
div[data-testid="stMetric"] {background: white; border: 1px solid #e8ecf4; border-radius: 16px;
       padding: 1.1rem 1.3rem; box-shadow: 0 8px 24px -16px rgba(30,41,59,.35);}
div[data-testid="stMetricLabel"] p {color: #64748b; font-weight: 600; font-size: .85rem;}
div[data-testid="stMetricValue"] {font-weight: 800; color: #1e293b;}
.note {padding: 1.2rem 1.5rem; border-radius: 16px; background: linear-gradient(135deg,#ecfdf5,#f0fdfa);
       border: 1px solid #a7f3d0; color: #064e3b; line-height: 1.65; margin-top: .8rem;}
.note b {color: #047857;}
.stTabs [data-baseweb="tab"] {font-weight: 600; font-size: 1rem;}
section[data-testid="stSidebar"] {background: linear-gradient(180deg,#f8faff,#eef2ff);}
div[data-testid="stCodeBlock"] {border-radius: 14px;}
.stButton button {border-radius: 12px; font-weight: 600; padding: .5rem 1.4rem;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def figure(w=7, h=3.6):
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(w, h))
    ax.grid(axis="y", alpha=.25)
    return fig, ax


def cartes(items):
    cols = st.columns(len(items))
    for c, (lab, val) in zip(cols, items):
        c.metric(lab, val)


def visuel(nom, ns):
    from sklearn.metrics import confusion_matrix
    if nom.startswith("Étape 1 "):
        X = ns["X"]
        cartes([("Tumeurs", X.shape[0]), ("Variables", X.shape[1]), ("Classe positive", "Maligne (1)")])
        st.markdown("**Aperçu des données**")
        st.dataframe(X.head(), width="stretch")
    elif nom.startswith("Étape 2 "):
        y = ns["y"]
        n1, n0 = int(y.sum()), int((1 - y).sum())
        cartes([("Malignes", f"{n1} ({n1/len(y):.0%})"), ("Bénignes", f"{n0} ({n0/len(y):.0%})"),
                ("Valeurs manquantes", int(ns["X"].isna().sum().sum()))])
        c1, c2 = st.columns([1, 1.4])
        with c1:
            fig, ax = figure(4, 3.4)
            ax.bar(["Bénigne", "Maligne"], [n0, n1], color=[VERT, ROSE], width=.55)
            for i, v in enumerate([n0, n1]):
                ax.text(i, v + 5, v, ha="center", fontweight="bold")
            ax.set_ylabel("Nombre de tumeurs")
            st.pyplot(fig)
        with c2:
            st.markdown("**Statistiques descriptives**")
            st.dataframe(ns["X"][["mean radius", "mean area", "mean smoothness"]].describe().round(3),
                         width="stretch")
    elif nom.startswith("Étape 3 "):
        cartes([("Entraînement", ns["X_tr"].shape[0]), ("Test", ns["X_te"].shape[0]),
                ("Malignes dans le test", int(ns["y_te"].sum()))])
        fig, ax = figure(6, 1.6)
        n_tr, n_te = ns["X_tr"].shape[0], ns["X_te"].shape[0]
        ax.barh([0], [n_tr], color=BLEU, label="Entraînement (70 %)")
        ax.barh([0], [n_te], left=[n_tr], color=ROSE, label="Test (30 %)")
        ax.axis("off"); ax.legend(loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(.5, 0))
        st.pyplot(fig)
    elif nom.startswith("Étape 4 "):
        cartes([("Exactitude", f"{ns['accuracy_score'](ns['y_te'], ns['p_ref']):.1%}"),
                ("Rappel", f"{ns['recall_score'](ns['y_te'], ns['p_ref']):.0%}"),
                ("Cancers détectés", 0)])
        st.warning("Un modèle qui répond toujours « bénigne » a 62,6 % d'exactitude, mais ne détecte aucun cancer.")
    elif nom.startswith("Étape 5 "):
        a, r = ns["accuracy_score"], ns["recall_score"]
        yt = ns["y_te"]
        cartes([("Rappel sans standardisation", f"{r(yt, ns['p_brut']):.3f}"),
                ("Rappel avec standardisation", f"{r(yt, ns['p_knn']):.3f}"),
                ("Exactitude (standardisé)", f"{a(yt, ns['p_knn']):.3f}")])
        fig, ax = figure(6, 3.4)
        w = .35; x = np.arange(2)
        ax.bar(x - w/2, [a(yt, ns["p_brut"]), r(yt, ns["p_brut"])], w, color=GRIS, label="Sans standardisation")
        ax.bar(x + w/2, [a(yt, ns["p_knn"]), r(yt, ns["p_knn"])], w, color=BLEU, label="Avec standardisation")
        ax.set_xticks(x); ax.set_xticklabels(["Exactitude", "Rappel"]); ax.set_ylim(.6, 1.02); ax.legend(frameon=False)
        st.pyplot(fig)
    elif nom.startswith("Étape 6 "):
        cm = confusion_matrix(ns["y_te"], ns["p_knn"])
        vn, fp, fn, vp = cm.ravel()
        cartes([("Vrais positifs", vp), ("Cancers ratés (FN)", fn), ("Fausses alertes (FP)", fp), ("Vrais négatifs", vn)])
        fig, ax = figure(4.6, 3.8)
        ax.grid(False)
        ax.imshow(cm, cmap="Purples")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, v, ha="center", va="center", fontsize=20, fontweight="bold",
                    color="white" if v > cm.max() / 2 else "#1e293b")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Prédit bénigne", "Prédit maligne"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["Vraie bénigne", "Vraie maligne"])
        st.pyplot(fig)
    elif nom.startswith("Étape 7 "):
        k, r = ns["valeurs_k"], ns["rappels"]
        best = int(np.argmax(r))
        cartes([("Meilleur k", k[best]), ("Rappel correspondant", f"{r[best]:.4f}")])
        fig, ax = figure(7, 3.8)
        ax.plot(k, r, marker="o", color=BLEU, linewidth=2.5)
        ax.scatter([k[best]], [r[best]], s=180, color=ROSE, zorder=5, label=f"Meilleur : k = {k[best]}")
        ax.set_xlabel("k (nombre de voisins)"); ax.set_ylabel("Rappel moyen (validation croisée)")
        ax.set_xticks(k); ax.legend(frameon=False)
        st.pyplot(fig)
    elif nom.startswith("Étape 8 "):
        df = pd.DataFrame(ns["resultats"], columns=["Modèle", "Exactitude", "Précision", "Rappel", "F1", "Cancers ratés"])
        mi = df.loc[df["Cancers ratés"].idxmin()]
        cartes([("Meilleur modèle", mi["Modèle"]), ("Cancers ratés", int(mi["Cancers ratés"])), ("Rappel", f"{mi['Rappel']:.3f}")])
        fig, ax = figure(8, 3.4)
        cols = [ROSE if m == mi["Modèle"] else BLEU for m in df["Modèle"]]
        ax.barh(df["Modèle"], df["Rappel"], color=cols)
        for i, v in enumerate(df["Rappel"]):
            ax.text(v + .005, i, f"{v:.3f}", va="center", fontweight="bold")
        ax.set_xlim(.6, 1.05); ax.set_xlabel("Rappel"); ax.invert_yaxis()
        st.pyplot(fig)
        st.dataframe(df.set_index("Modèle").round(3), width="stretch")
    elif nom.startswith("Étape 9 "):
        proba, yt = ns["proba"], ns["y_te"].values
        seuil = st.slider("Choisir le seuil de décision", 0.05, 0.95, 0.30, 0.05)
        p = (proba >= seuil).astype(int)
        vn, fp, fn, vp = confusion_matrix(yt, p).ravel()
        cartes([("Rappel", f"{vp/(vp+fn):.3f}"), ("Précision", f"{vp/max(vp+fp,1):.3f}"),
                ("Cancers ratés", fn), ("Fausses alertes", fp)])
        seuils = np.arange(.05, .96, .05)
        fns = [((yt == 1) & (proba < t)).sum() for t in seuils]
        fps = [((yt == 0) & (proba >= t)).sum() for t in seuils]
        fig, ax = figure(7, 3.6)
        ax.plot(seuils, fns, color=ROSE, marker="o", label="Cancers ratés")
        ax.plot(seuils, fps, color=BLEU, marker="o", label="Fausses alertes")
        ax.axvline(seuil, color=GRIS, linestyle="--")
        ax.set_xlabel("Seuil"); ax.set_ylabel("Nombre de tumeurs"); ax.legend(frameon=False)
        st.pyplot(fig)


noms = ["Accueil"] + list(ETAPES)
if "etape" not in st.session_state:
    st.session_state.etape = noms[0]

st.sidebar.markdown("## 🩺 TP Classification")
st.sidebar.radio("Navigation", noms, key="etape")
st.sidebar.divider()
st.sidebar.caption("Classe positive (1) = tumeur maligne")
st.sidebar.caption("UASZ · Master 2 Génie logiciel")

choix = st.session_state.etape
idx = noms.index(choix)

if choix == "Accueil":
    st.markdown(
        '<div class="hero"><span class="badge">MACHINE LEARNING · CLASSIFICATION</span>'
        '<h1>Tumeur bénigne ou maligne ?</h1>'
        '<p>Construire un modèle qui détecte les tumeurs malignes, puis l\'évaluer correctement.</p></div>',
        unsafe_allow_html=True)
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import confusion_matrix, precision_score, recall_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    b = base()
    m = make_pipeline(StandardScaler(), LogisticRegression()).fit(b["X_tr"], b["y_tr"])
    p = (m.predict_proba(b["X_te"])[:, 1] >= 0.3).astype(int)
    st.markdown("#### Résultat final : régression logistique, seuil 0,3")
    cartes([("Rappel", f"{recall_score(b['y_te'], p):.3f}"), ("Précision", f"{precision_score(b['y_te'], p):.3f}"),
            ("Cancers ratés", int(confusion_matrix(b['y_te'], p)[1, 0])), ("Tumeurs testées", len(p))])
    st.write("")
    st.markdown("#### Données et méthode")
    pastilles = ["569 tumeurs", "30 mesures", "Jeu Breast Cancer Wisconsin", "70 % entraînement / 30 % test",
                 "k-NN", "Régression logistique", "Arbre", "Forêt aléatoire"]
    st.markdown("".join(f'<span class="chip">{t}</span>' for t in pastilles), unsafe_allow_html=True)
    st.info("Utilise le menu à gauche ou le bouton **Commencer** pour parcourir les 9 étapes du TP.")
else:
    code, texte = ETAPES[choix]
    st.markdown(
        f'<div class="hero"><span class="badge">ÉTAPE {idx} SUR {len(noms) - 1}</span>'
        f'<h1>{choix.split(" : ", 1)[1]}</h1>'
        '<p>Breast Cancer Wisconsin : prédire si une tumeur est bénigne ou maligne.</p></div>',
        unsafe_allow_html=True)
    ns = dict(base())
    plt.close("all")
    buf = io.StringIO()
    with redirect_stdout(buf):
        exec(code, ns)
    plt.close("all")
    t1, t2 = st.tabs(["📊 Résultat", "💻 Code"])
    with t1:
        visuel(choix, ns)
        st.markdown(f'<div class="note"><b>À retenir.</b> {texte}</div>', unsafe_allow_html=True)
    with t2:
        st.code(code, language="python")
        st.markdown("**Sortie du programme**")
        st.code(buf.getvalue(), language="text")

st.write("")
st.write("")
c1, c2, c3 = st.columns([1, 3, 1])
if idx > 0:
    c1.button("← Précédent", on_click=lambda: st.session_state.update(etape=noms[idx - 1]))
if idx < len(noms) - 1:
    c3.button("Commencer →" if idx == 0 else "Suivant →",
              on_click=lambda: st.session_state.update(etape=noms[idx + 1]))

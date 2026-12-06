import io
from contextlib import redirect_stdout

import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="TP Classification", page_icon="🩺", layout="centered")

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


CSS = """
<style>
.block-container {padding-top: 2.5rem; padding-bottom: 4rem; max-width: 880px;}
h1, h2, h3 {letter-spacing: -0.01em;}
.hero {padding: 1.6rem 1.8rem; border-radius: 16px; margin-bottom: 2rem;
       background: linear-gradient(135deg, #e8f1fb 0%, #f4effb 100%); border: 1px solid #e3e8f0;}
.hero h1 {margin: 0 0 .3rem 0; font-size: 2rem; color: #1f2d3d;}
.hero p {margin: 0; color: #55657a; font-size: 1rem;}
.badge {display: inline-block; padding: .2rem .7rem; border-radius: 999px; background: #1f77b4;
        color: white; font-size: .8rem; font-weight: 600; margin-bottom: .6rem;}
.section {margin: 2rem 0 .6rem 0; font-size: .85rem; font-weight: 700; letter-spacing: .08em;
          text-transform: uppercase; color: #7a8aa0;}
.note {padding: 1.1rem 1.3rem; border-radius: 12px; background: #f1f8f4; border-left: 5px solid #2e9e63;
       color: #1d3b2b; line-height: 1.6; margin-top: .4rem;}
section[data-testid="stSidebar"] {background: #f7f9fc;}
div[data-testid="stCodeBlock"] {border-radius: 12px;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

noms = list(ETAPES)
if "etape" not in st.session_state:
    st.session_state.etape = noms[0]

st.sidebar.markdown("### 🩺 TP Classification")
st.sidebar.radio("Choisir une étape", noms, key="etape")
st.sidebar.divider()
st.sidebar.caption("Classe positive (1) = tumeur maligne")
st.sidebar.caption("UASZ · Master 2 Génie logiciel")

choix = st.session_state.etape
idx = noms.index(choix)
code, texte = ETAPES[choix]

st.markdown(
    f'<div class="hero"><span class="badge">Étape {idx + 1} sur {len(noms)}</span>'
    f'<h1>{choix.split(" : ", 1)[1]}</h1>'
    '<p>Breast Cancer Wisconsin : prédire si une tumeur est bénigne ou maligne.</p></div>',
    unsafe_allow_html=True)
st.progress((idx + 1) / len(noms))

st.markdown('<div class="section">Code</div>', unsafe_allow_html=True)
st.code(code, language="python")

ns = dict(base())
plt.close("all")
buf = io.StringIO()
with redirect_stdout(buf):
    exec(code, ns)

st.markdown('<div class="section">Résultat</div>', unsafe_allow_html=True)
st.code(buf.getvalue(), language="text")
if plt.get_fignums():
    st.pyplot(plt.gcf())

st.markdown('<div class="section">Explication</div>', unsafe_allow_html=True)
st.markdown(f'<div class="note">{texte}</div>', unsafe_allow_html=True)

st.write("")
st.write("")
c1, c2, c3 = st.columns([1, 2, 1])
if idx > 0:
    c1.button("← Précédent", on_click=lambda: st.session_state.update(etape=noms[idx - 1]))
if idx < len(noms) - 1:
    c3.button("Suivant →", on_click=lambda: st.session_state.update(etape=noms[idx + 1]))

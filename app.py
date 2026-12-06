import io
from contextlib import redirect_stdout

import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="TP Classification", layout="wide")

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


st.sidebar.title("TP Classification")
choix = st.sidebar.radio("Choisir une étape", list(ETAPES))
st.sidebar.caption("Classe positive (1) = tumeur maligne")
st.sidebar.caption("UASZ · Master 2 Génie logiciel")

st.caption("Breast Cancer Wisconsin : prédire si une tumeur est bénigne ou maligne.")
st.header(choix)
code, texte = ETAPES[choix]
st.code(code, language="python")

ns = dict(base())
plt.close("all")
buf = io.StringIO()
with redirect_stdout(buf):
    exec(code, ns)
st.subheader("Résultat")
st.text(buf.getvalue())
if plt.get_fignums():
    st.pyplot(plt.gcf())
st.info(texte)

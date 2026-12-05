import pandas as pd
import streamlit as st
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

st.title("TP Classification : tumeur bénigne ou maligne ?")
st.caption("Projet pédagogique, ne remplace pas un avis médical.")


@st.cache_resource
def entrainer():
    bc = load_breast_cancer(as_frame=True)
    X, y = bc.data, 1 - bc.target  # 1 = maligne
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y)
    modele = make_pipeline(StandardScaler(), LogisticRegression())
    modele.fit(X_tr, y_tr)
    return modele, X_te, y_te


modele, X_te, y_te = entrainer()
seuil = st.slider("Seuil de décision", 0.05, 0.95, 0.30, 0.05)
proba = modele.predict_proba(X_te)[:, 1]
pred = (proba >= seuil).astype(int)

st.header("Performance sur le test")
c1, c2, c3 = st.columns(3)
c1.metric("Rappel", f"{recall_score(y_te, pred):.3f}")
c2.metric("Précision", f"{precision_score(y_te, pred, zero_division=0):.3f}")
c3.metric("Cancers ratés", int(((y_te == 1) & (pred == 0)).sum()))
st.table(pd.DataFrame(confusion_matrix(y_te, pred),
                      index=["Vraie bénigne", "Vraie maligne"],
                      columns=["Prédit bénigne", "Prédit maligne"]))

st.header("Tester une tumeur")
i = st.number_input("Numéro de la tumeur du test", 0, len(X_te) - 1, 0)
st.write("Probabilité d'être maligne :", f"{proba[i]:.1%}")
st.write("Prédiction :", "**Maligne**" if pred[i] else "**Bénigne**")
st.write("Vraie classe :", "Maligne" if y_te.iloc[i] else "Bénigne")
with st.expander("Voir les 30 mesures"):
    st.dataframe(X_te.iloc[[i]].T)

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

# configuration de la page
st.set_page_config(page_title="Segmentation client RFM", layout="wide")

# chargement du modele et du scaler sauvegardes depuis le notebook
kmeans = joblib.load('kmeans_model.pkl')
scaler = joblib.load('scaler.pkl')

# moyennes RFM reelles de chaque segment (centres ramenes a l'echelle d'origine)
moyennes_segments = scaler.inverse_transform(kmeans.cluster_centers_)

# description de chaque segment : nom, couleur, profil, conseil
segments = {
    0: {
        "nom": "Client standard",
        "couleur": "#5B7C99",
        "profil": "Achete de temps en temps, valeur moyenne.",
        "conseil": "Encourager des achats plus reguliers avec des offres ciblees."
    },
    1: {
        "nom": "Client a risque",
        "couleur": "#C0392B",
        "profil": "N'a pas achete depuis longtemps, peu frequent.",
        "conseil": "Lancer une campagne de relance pour le reactiver."
    },
    2: {
        "nom": "Client premium (VIP)",
        "couleur": "#8E44AD",
        "profil": "Peu nombreux mais depensent enormement.",
        "conseil": "Traitement prioritaire et programme VIP."
    },
    3: {
        "nom": "Client fidele",
        "couleur": "#27AE60",
        "profil": "Achete souvent et recemment, bonne valeur.",
        "conseil": "Recompenser la fidelite par un programme dedie."
    }
}

# style general
st.markdown("""
<style>
.bloc-titre {
    padding: 18px 22px;
    border-radius: 12px;
    color: white;
    margin-bottom: 18px;
}
.bloc-titre h2 { margin: 0; font-size: 26px; }
.bloc-titre p { margin: 4px 0 0 0; opacity: 0.92; }
.carte {
    background: #ffffff;
    border: 1px solid #e6e6e6;
    border-left: 5px solid #888;
    border-radius: 10px;
    padding: 16px 18px;
    margin-bottom: 12px;
}
.carte h4 { margin: 0 0 6px 0; color: #333; }
.carte p { margin: 0; color: #555; }
</style>
""", unsafe_allow_html=True)

# barre laterale : saisie
st.sidebar.title("Segmentation RFM")
st.sidebar.write("Saisir les valeurs du client.")
st.sidebar.markdown("---")

recency = st.sidebar.number_input("Recency (jours depuis le dernier achat)",
                                  min_value=0, value=30, step=1)
frequency = st.sidebar.number_input("Frequency (nombre de commandes)",
                                    min_value=0, value=5, step=1)
monetary = st.sidebar.number_input("Monetary (montant total depense)",
                                   min_value=0.0, value=1000.0, step=50.0)

st.sidebar.markdown("---")
bouton = st.sidebar.button("Predire le segment", use_container_width=True)
st.sidebar.caption("Modele : K-Means (4 segments) entraine sur les donnees RFM.")

# zone principale
st.title("Application de segmentation client")
st.write("Cette application predit le segment d'un client a partir de son profil RFM "
         "et le compare a la moyenne de son groupe.")

if bouton:
    # preparation de la donnee comme a l'entrainement (meme ordre R, F, M)
    x = np.array([[recency, frequency, monetary]])
    x_scaled = scaler.transform(x)
    cluster = int(kmeans.predict(x_scaled)[0])

    info = segments.get(cluster, {"nom": "Inconnu", "couleur": "#777",
                                  "profil": "", "conseil": ""})
    moy = moyennes_segments[cluster]

    # bandeau resultat colore
    st.markdown(f"""
    <div class="bloc-titre" style="background:{info['couleur']};">
        <h2>{info['nom']}</h2>
        <p>Cluster numero {cluster}</p>
    </div>
    """, unsafe_allow_html=True)

    # indicateurs : valeur du client et ecart avec la moyenne du segment
    c1, c2, c3 = st.columns(3)
    c1.metric("Recency", f"{recency}",
              delta=f"{recency - moy[0]:.0f} vs moyenne", delta_color="inverse")
    c2.metric("Frequency", f"{frequency}",
              delta=f"{frequency - moy[1]:.0f} vs moyenne")
    c3.metric("Monetary", f"{monetary:.0f}",
              delta=f"{monetary - moy[2]:.0f} vs moyenne")

    # profil et conseil
    st.markdown(f"""
    <div class="carte" style="border-left-color:{info['couleur']};">
        <h4>Profil du segment</h4>
        <p>{info['profil']}</p>
    </div>
    <div class="carte" style="border-left-color:{info['couleur']};">
        <h4>Recommandation marketing</h4>
        <p>{info['conseil']}</p>
    </div>
    """, unsafe_allow_html=True)

    # graphique : client vs moyenne du segment, une variable par sous-graphe
    st.subheader("Comparaison avec la moyenne du segment")
    variables = ["Recency", "Frequency", "Monetary"]
    valeurs_client = [recency, frequency, monetary]

    fig, axes = plt.subplots(1, 3, figsize=(10, 3))
    for i in range(3):
        axes[i].bar(["Ce client", "Moyenne"],
                    [valeurs_client[i], moy[i]],
                    color=[info["couleur"], "#cccccc"])
        axes[i].set_title(variables[i])
        axes[i].spines["top"].set_visible(False)
        axes[i].spines["right"].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig)

else:
    st.info("Renseignez les valeurs dans la barre laterale puis cliquez sur "
            "Predire le segment.")
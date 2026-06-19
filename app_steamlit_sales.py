import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

st.set_page_config(page_title="Dashboard segmentation RFM", layout="wide")

# ---------------------------------------------------------------
# chargement du modele, du scaler et des donnees RFM
# ---------------------------------------------------------------
@st.cache_resource
def charger_modele():
    kmeans = joblib.load('kmeans_model.pkl')
    scaler = joblib.load('scaler.pkl')
    return kmeans, scaler

@st.cache_data
def charger_donnees():
    rfm = pd.read_csv('rfm.csv')
    return rfm

kmeans, scaler = charger_modele()
rfm = charger_donnees()

# on attribue le cluster a chaque client avec le modele (meme ordre R, F, M)
X = rfm[['Recency', 'Frequency', 'Monetary']].values
rfm['Cluster'] = kmeans.predict(scaler.transform(X))

# moyennes RFM reelles de chaque segment
moyennes_segments = scaler.inverse_transform(kmeans.cluster_centers_)

# description de chaque segment : nom, couleur, profil, conseil
segments = {
    0: {"nom": "Client standard", "couleur": "#5B7C99",
        "profil": "Achete de temps en temps, valeur moyenne.",
        "conseil": "Encourager des achats plus reguliers avec des offres ciblees."},
    1: {"nom": "Client a risque", "couleur": "#C0392B",
        "profil": "N'a pas achete depuis longtemps, peu frequent.",
        "conseil": "Lancer une campagne de relance pour le reactiver."},
    2: {"nom": "Client premium (VIP)", "couleur": "#8E44AD",
        "profil": "Peu nombreux mais depensent enormement.",
        "conseil": "Traitement prioritaire et programme VIP."},
    3: {"nom": "Client fidele", "couleur": "#27AE60",
        "profil": "Achete souvent et recemment, bonne valeur.",
        "conseil": "Recompenser la fidelite par un programme dedie."}
}
clusters_ordre = sorted(segments.keys())
couleurs = [segments[c]["couleur"] for c in clusters_ordre]
noms_courts = [segments[c]["nom"] for c in clusters_ordre]

# ---------------------------------------------------------------
# style
# ---------------------------------------------------------------
st.markdown("""
<style>
.bloc-titre { padding: 18px 22px; border-radius: 12px; color: white; margin-bottom: 18px; }
.bloc-titre h2 { margin: 0; font-size: 26px; }
.bloc-titre p { margin: 4px 0 0 0; opacity: 0.92; }
.carte { background: #ffffff; border: 1px solid #e6e6e6; border-left: 5px solid #888;
         border-radius: 10px; padding: 16px 18px; margin-bottom: 12px; }
.carte h4 { margin: 0 0 6px 0; color: #333; }
.carte p { margin: 0; color: #555; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------
# barre laterale : saisie pour la prediction
# ---------------------------------------------------------------
st.sidebar.title("Segmentation RFM")
st.sidebar.write("Saisir les valeurs d'un client pour la prediction.")
st.sidebar.markdown("---")
recency = st.sidebar.number_input("Recency (jours depuis le dernier achat)", min_value=0, value=30, step=1)
frequency = st.sidebar.number_input("Frequency (nombre de commandes)", min_value=0, value=5, step=1)
monetary = st.sidebar.number_input("Monetary (montant total depense)", min_value=0.0, value=1000.0, step=50.0)
st.sidebar.markdown("---")
bouton = st.sidebar.button("Predire le segment", use_container_width=True)
st.sidebar.caption("Modele : K-Means (4 segments) entraine sur les donnees RFM.")

# ---------------------------------------------------------------
# titre principal et onglets
# ---------------------------------------------------------------
st.title("Dashboard de segmentation client RFM")

onglet1, onglet2 = st.tabs(["Vue d'ensemble", "Prediction client"])

# ===============================================================
# ONGLET 1 : VUE D'ENSEMBLE
# ===============================================================
with onglet1:
    # indicateurs cles
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Nombre de clients", f"{len(rfm)}")
    k2.metric("Nombre de segments", f"{rfm['Cluster'].nunique()}")
    k3.metric("Chiffre d'affaires total", f"{rfm['Monetary'].sum():,.0f}".replace(",", " "))
    k4.metric("Panier moyen", f"{rfm['Monetary'].mean():,.0f}".replace(",", " "))

    st.markdown("---")

    col_a, col_b = st.columns(2)

    # repartition des clients par segment
    with col_a:
        st.subheader("Nombre de clients par segment")
        counts = rfm['Cluster'].value_counts().sort_index()
        fig1, ax1 = plt.subplots(figsize=(5, 3.5))
        ax1.bar(noms_courts, [counts.get(c, 0) for c in clusters_ordre], color=couleurs)
        ax1.set_ylabel("Nombre de clients")
        plt.setp(ax1.get_xticklabels(), rotation=20, ha="right", fontsize=8)
        ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
        fig1.tight_layout()
        st.pyplot(fig1)

    # chiffre d'affaires par segment
    with col_b:
        st.subheader("Chiffre d'affaires par segment")
        ca = rfm.groupby('Cluster')['Monetary'].sum()
        fig2, ax2 = plt.subplots(figsize=(5, 3.5))
        ax2.bar(noms_courts, [ca.get(c, 0) for c in clusters_ordre], color=couleurs)
        ax2.set_ylabel("Montant total depense")
        plt.setp(ax2.get_xticklabels(), rotation=20, ha="right", fontsize=8)
        ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
        fig2.tight_layout()
        st.pyplot(fig2)

    st.markdown("---")

    # profil moyen de chaque segment
    st.subheader("Profil moyen de chaque segment")
    profil = rfm.groupby('Cluster')[['Recency', 'Frequency', 'Monetary']].mean().round(1)
    profil['Nb clients'] = rfm['Cluster'].value_counts().sort_index()
    profil['Segment'] = [segments[c]["nom"] for c in profil.index]
    st.dataframe(profil[['Segment', 'Recency', 'Frequency', 'Monetary', 'Nb clients']],
                 use_container_width=True)

    st.markdown("---")

    # nuages de points colores par segment
    st.subheader("Repartition des clients (couleur = segment)")
    col_c, col_d = st.columns(2)

    with col_c:
        fig3, ax3 = plt.subplots(figsize=(5, 4))
        for c in clusters_ordre:
            sous = rfm[rfm['Cluster'] == c]
            ax3.scatter(sous['Recency'], sous['Monetary'], s=10,
                        c=segments[c]["couleur"], label=segments[c]["nom"])
        ax3.scatter(moyennes_segments[:, 0], moyennes_segments[:, 2],
                    s=200, c='yellow', edgecolors='black', label='centres')
        ax3.set_yscale('log')
        ax3.set_xlabel("Recency (jours)"); ax3.set_ylabel("Monetary (echelle log)")
        ax3.legend(fontsize=7)
        ax3.spines["top"].set_visible(False); ax3.spines["right"].set_visible(False)
        fig3.tight_layout()
        st.pyplot(fig3)

    with col_d:
        fig4, ax4 = plt.subplots(figsize=(5, 4))
        for c in clusters_ordre:
            sous = rfm[rfm['Cluster'] == c]
            ax4.scatter(sous['Frequency'], sous['Monetary'], s=10,
                        c=segments[c]["couleur"], label=segments[c]["nom"])
        ax4.scatter(moyennes_segments[:, 1], moyennes_segments[:, 2],
                    s=200, c='yellow', edgecolors='black', label='centres')
        ax4.set_yscale('log')
        ax4.set_xlabel("Frequency"); ax4.set_ylabel("Monetary (echelle log)")
        ax4.legend(fontsize=7)
        ax4.spines["top"].set_visible(False); ax4.spines["right"].set_visible(False)
        fig4.tight_layout()
        st.pyplot(fig4)

# ===============================================================
# ONGLET 2 : PREDICTION CLIENT
# ===============================================================
with onglet2:
    st.write("Renseignez les valeurs dans la barre laterale puis cliquez sur "
             "Predire le segment.")

    if bouton:
        x = np.array([[recency, frequency, monetary]])
        cluster = int(kmeans.predict(scaler.transform(x))[0])
        info = segments.get(cluster, {"nom": "Inconnu", "couleur": "#777", "profil": "", "conseil": ""})
        moy = moyennes_segments[cluster]

        st.markdown(f"""
        <div class="bloc-titre" style="background:{info['couleur']};">
            <h2>{info['nom']}</h2>
            <p>Cluster numero {cluster}</p>
        </div>
        """, unsafe_allow_html=True)

        c1, c2, c3 = st.columns(3)
        c1.metric("Recency", f"{recency}", delta=f"{recency - moy[0]:.0f} vs moyenne", delta_color="inverse")
        c2.metric("Frequency", f"{frequency}", delta=f"{frequency - moy[1]:.0f} vs moyenne")
        c3.metric("Monetary", f"{monetary:.0f}", delta=f"{monetary - moy[2]:.0f} vs moyenne")

        st.markdown(f"""
        <div class="carte" style="border-left-color:{info['couleur']};">
            <h4>Profil du segment</h4><p>{info['profil']}</p>
        </div>
        <div class="carte" style="border-left-color:{info['couleur']};">
            <h4>Recommandation marketing</h4><p>{info['conseil']}</p>
        </div>
        """, unsafe_allow_html=True)

        col_g, col_h = st.columns(2)

        # comparaison client vs moyenne du segment
        with col_g:
            st.subheader("Comparaison avec la moyenne du segment")
            variables = ["Recency", "Frequency", "Monetary"]
            valeurs_client = [recency, frequency, monetary]
            fig5, axes = plt.subplots(1, 3, figsize=(7, 3))
            for i in range(3):
                axes[i].bar(["Client", "Moyenne"], [valeurs_client[i], moy[i]],
                            color=[info["couleur"], "#cccccc"])
                axes[i].set_title(variables[i], fontsize=9)
                axes[i].spines["top"].set_visible(False); axes[i].spines["right"].set_visible(False)
            fig5.tight_layout()
            st.pyplot(fig5)

        # position du client dans la population
        with col_h:
            st.subheader("Position du client dans la base")
            fig6, ax6 = plt.subplots(figsize=(5, 3.4))
            ax6.scatter(rfm['Recency'], rfm['Monetary'], s=8, c="#dddddd")
            ax6.scatter([recency], [max(monetary, 1)], s=180, c=info["couleur"],
                        edgecolors='black', marker='*', label='Ce client')
            ax6.set_yscale('log')
            ax6.set_xlabel("Recency (jours)"); ax6.set_ylabel("Monetary (echelle log)")
            ax6.legend(fontsize=8)
            ax6.spines["top"].set_visible(False); ax6.spines["right"].set_visible(False)
            fig6.tight_layout()
            st.pyplot(fig6)

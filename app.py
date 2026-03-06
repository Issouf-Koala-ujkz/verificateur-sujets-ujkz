import streamlit as st
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# ===========================================
# CONFIGURATION DE LA PAGE
# ===========================================
st.set_page_config(
    page_title="Vérificateur de Sujets UJKZ",
    page_icon="🎓",
    layout="wide"
)

# ===========================================
# TITRE ET DESCRIPTION
# ===========================================
st.title("🎓 Vérificateur d'Originalité de Sujets de Mémoire")
st.markdown("""
Cette application analyse votre sujet de mémoire et le compare à **plus de 480 publications** 
de l'Université Joseph Ki-Zerbo (UJKZ) pour vérifier son originalité.
""")

# ===========================================
# CHARGEMENT DES DONNÉES
# ===========================================
@st.cache_resource
def charger_modele():
    return SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

@st.cache_data
def charger_sujets():
    with open('tous_les_sujets.txt', 'r', encoding='utf-8') as f:
        sujets = [ligne.strip() for ligne in f.readlines() if ligne.strip()]
    return sujets

@st.cache_data
def calculer_empreintes(_modele, sujets):
    return _modele.encode(sujets)

with st.spinner("Chargement du modèle d'IA et des données..."):
    modele = charger_modele()
    sujets = charger_sujets()
    empreintes = calculer_empreintes(modele, sujets)

st.sidebar.success(f"✅ {len(sujets)} sujets chargés")

# ===========================================
# FONCTION DE VÉRIFICATION AMÉLIORÉE
# ===========================================
def verifier_sujet(nouveau_sujet):
    """Vérifie l'originalité avec analyse contextuelle"""
    
    empreinte_nouveau = modele.encode([nouveau_sujet])
    similarites = cosine_similarity(empreinte_nouveau, empreintes)[0]
    
    # Seuil de pertinence augmenté à 50%
    indices = np.argsort(similarites)[-5:][::-1]
    
    resultats = []
    mots_cles = set(nouveau_sujet.lower().split())
    
    for idx in indices:
        score = similarites[idx]
        sujet_existant = sujets[idx]
        
        # Vérifier la pertinence contextuelle
        mots_sujet = set(sujet_existant.lower().split())
        mots_communs = mots_cles.intersection(mots_sujet)
        pertinence = len(mots_communs) / max(len(mots_cles), 1)
        
        # Ne garder que les résultats vraiment pertinents
        if score > 0.5 and pertinence > 0.1:
            resultats.append({
                'sujet': sujet_existant[:120] + "..." if len(sujet_existant) > 120 else sujet_existant,
                'score': f"{score:.1%}",
                'score_brut': score,
                'mots_communs': ', '.join(list(mots_communs)[:3])
            })
    
    return resultats

def analyser_originalite(score_max, resultats):
    """Analyse détaillée de l'originalité"""
    
    if score_max > 0.7:
        return "🔴 **NON ORIGINAL**", "Sujet très similaire à une publication existante"
    elif score_max > 0.5:
        return "🟠 **À VÉRIFIER**", f"Similarité modérée avec {len(resultats)} publication(s)"
    else:
        return "🟢 **ORIGINAL**", "Aucune similarité significative trouvée"

# ===========================================
# INTERFACE PRINCIPALE
# ===========================================
col1, col2 = st.columns([2, 1])

with col1:
    sujet_input = st.text_area(
        "📝 **Entrez votre sujet de mémoire :**",
        height=100,
        placeholder="Ex: Impact du changement climatique sur l'agriculture au Burkina Faso"
    )
    
    if st.button("🔍 Vérifier l'originalité", type="primary"):
        if sujet_input and len(sujet_input) > 10:
            with st.spinner("Analyse en cours..."):
                resultats = verifier_sujet(sujet_input)
            
            if resultats:
                st.subheader("📊 Résultats de l'analyse")
                
                score_max = max(r['score_brut'] for r in resultats)
                verdict, explication = analyser_originalite(score_max, resultats)
                
                # Métrique avec jauge de couleur
                if score_max > 0.7:
                    st.metric("Score de similarité maximal", f"{score_max:.1%}", delta_color="off")
                    st.error(f"**Verdict :** {verdict}")
                elif score_max > 0.5:
                    st.metric("Score de similarité maximal", f"{score_max:.1%}", delta_color="off")
                    st.warning(f"**Verdict :** {verdict}")
                else:
                    st.metric("Score de similarité maximal", f"{score_max:.1%}", delta_color="off")
                    st.success(f"**Verdict :** {verdict}")
                
                st.caption(explication)
                
                # Tableau des résultats
                st.subheader("📚 Publications similaires")
                
                df = pd.DataFrame(resultats)
                df = df[['sujet', 'score', 'mots_communs']].rename(columns={
                    'sujet': 'Titre de la publication',
                    'score': 'Similarité',
                    'mots_communs': 'Mots-clés communs'
                })
                
                st.dataframe(
                    df,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Titre de la publication": st.column_config.TextColumn(width="large"),
                        "Similarité": st.column_config.TextColumn(width="small"),
                        "Mots-clés communs": st.column_config.TextColumn(width="medium")
                    }
                )
                
                # Recommandations personnalisées
                st.subheader("💡 Recommandations")
                if score_max > 0.7:
                    st.error("""
                    **❌ Ce sujet est trop proche de travaux existants**
                    
                    **Pourquoi ?** Plus de 70% de similarité avec des publications de l'université.
                    
                    **Que faire ?**
                    - Consultez les publications listées ci-dessus
                    - Changez complètement votre angle d'approche
                    - Proposez un sujet dans un domaine différent
                    - Ou explorez un aspect non traité dans ces publications
                    """)
                elif score_max > 0.5:
                    st.warning("""
                    **⚠️ Ce sujet nécessite des ajustements**
                    
                    **Pourquoi ?** Similarité modérée (50-70%) avec des publications existantes.
                    
                    **Que faire ?**
                    - Lisez attentivement les publications similaires
                    - Identifiez ce qui a déjà été fait
                    - Proposez une approche originale différente
                    - Précisez votre angle de recherche dans le titre
                    """)
                else:
                    st.success("""
                    **✅ Ce sujet semble original !**
                    
                    **Pourquoi ?** Faible similarité (<50%) avec les publications existantes.
                    
                    **Conseils :**
                    - Vous pouvez poursuivre dans cette direction
                    - Consultez quand même les publications proches pour vous inspirer
                    - Affinez votre problématique
                    - Vérifiez que votre sujet est réalisable
                    """)
            else:
                st.success("""
                ✨ **AUCUNE PUBLICATION SIMILAIRE TROUVÉE !**
                
                Votre sujet semble complètement original par rapport à la base de l'UJKZ.
                
                **C'est excellent !** Vous pouvez développer ce sujet en toute confiance.
                """)
        else:
            st.warning("⚠️ Veuillez entrer un sujet (minimum 10 caractères)")

with col2:
    st.subheader("📊 Base de connaissances")
    st.metric("Publications analysées", len(sujets))
    
    st.subheader("💡 Comment ça marche")
    st.markdown("""
    1. **Empreinte numérique** de votre sujet
    2. **Comparaison** avec 480+ publications
    3. **Score de similarité** (0-100%)
    4. **Analyse contextuelle** des mots-clés
    """)
    
    st.subheader("🎯 Seuils d'alerte")
    st.markdown("""
    - **> 70%** : Sujet trop similaire 🔴
    - **50-70%** : À vérifier 🟠
    - **< 50%** : Original 🟢
    """)
    
    st.subheader("📝 Exemples à tester")
    st.markdown("""
    ```
    Analyse génétique du mil au Burkina Faso
    Télémédecine dans les zones rurales
    Impact des réseaux sociaux sur les étudiants
    Changement climatique et agriculture
    Éducation numérique au Burkina Faso
    ```
    """)

# ===========================================
# PIED DE PAGE
# ===========================================
st.divider()
st.caption("© 2026 - Projet de vérification d'originalité - UJKZ")
st.caption("Basé sur " + str(len(sujets)) + " publications scientifiques")
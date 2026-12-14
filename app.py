"""Détection des SMS indésirables avec BERT et le SVM linéaire exporté."""
import json
from pathlib import Path

import numpy as np
import streamlit as st
from transformers import AutoModel, AutoTokenizer

from extraction import extraire_embeddings

st.set_page_config(page_title="Filtre SMS", page_icon="✉️")
CONFIG = json.loads(Path(__file__).with_name("svm_bert.json").read_text(encoding="utf8"))


@st.cache_resource
def charger():
    import os
    nom = os.environ.get("BERT_LOCAL", CONFIG["modele"])
    return AutoTokenizer.from_pretrained(nom), AutoModel.from_pretrained(nom).eval()


def classer(sms):
    tokenizer, modele = charger()
    longueur = len(tokenizer(sms, truncation=False)["input_ids"])
    vecteur = extraire_embeddings([sms], modele, tokenizer, "cpu")[0]
    vecteur /= max(float(np.linalg.norm(vecteur)), 1e-12)
    score = vecteur @ np.asarray(CONFIG["poids"]) + CONFIG["biais"]
    return CONFIG["classes"][int(score > 0)], longueur > 512


st.title("Ce SMS ressemble-t-il à un spam ?")
st.write("Le modèle a appris à reconnaître les SMS en anglais. Utilisez un exemple fictif sans données personnelles.")
exemples = ["", "Are we still meeting for lunch tomorrow?", "WIN a FREE prize! Call 09012345678 now to claim £500!"]
def exemple():
    st.session_state.texte = st.session_state.choix
st.selectbox("Exemple facultatif", exemples, key="choix", on_change=exemple,
             format_func=lambda x: x or "Saisir mon propre SMS")
with st.form("analyse"):
    texte = st.text_area("SMS en anglais", key="texte", max_chars=3000)
    envoyer = st.form_submit_button("Analyser le SMS", type="primary")
if envoyer:
    if not texte.strip():
        st.warning("Saisissez un SMS avant de lancer l’analyse.")
    else:
        with st.spinner("Analyse en cours…"):
            classe, tronque = classer(texte)
        if classe == "spam":
            st.warning("Spam probable. Vérifiez l’expéditeur avant de répondre.")
        else:
            st.success("SMS probablement légitime.")
        if tronque:
            st.caption("BERT a limité l’analyse à 512 tokens, marqueurs compris.")
st.caption("BERT • SVM linéaire | Démonstration pédagogique. Une erreur de classement reste possible.")
with st.expander("Comment lire le résultat ?"):
    st.write("BERT représente le texte par 768 valeurs. Le SVM classe ce vecteur après normalisation. Le résultat ne garantit pas la sécurité du message.")
    st.write("Sur 1 035 SMS de test, le modèle a repéré 127 des 131 spams et signalé 7 messages légitimes par erreur.")

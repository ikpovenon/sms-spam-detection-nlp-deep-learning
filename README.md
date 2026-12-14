# Détection des SMS indésirables

**Projet UA3 · La Cité · IFM 30513 · Automne 2026**  
Sylvain Effohi, Ista Kpovenon et Emile Nibasumba

Quel compromis choisir entre les spams manqués, les messages légitimes signalés à tort et le coût de calcul ? Nous comparons trois représentations du texte avec le même SVM linéaire.

[Notebook avec résultats](notebooks/01_sms_spam_detection.ipynb) · [Présentation avec notes](Detection_SMS.pptx) · [Application Streamlit](app.py)

## Résultats sur les 1 035 SMS de test

| Représentation | Dimensions | Exactitude | Précision spam | Rappel spam | F1 spam | Fausses alertes | Spams manqués |
|---|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF | 6 048 | 98,65 % | 95,35 % | 93,89 % | 94,62 % | 6 | 8 |
| BERT | 768 | 98,94 % | 94,78 % | 96,95 % | **95,85 %** | 7 | 4 |
| BERT + autoencodeur | 64 | 98,36 % | 89,58 % | 98,47 % | 93,82 % | 15 | 2 |

La démonstration utilise BERT et le SVM. Elle détecte 127 des 131 spams sur ce test. Compresser les vecteurs par 12 accélère la prédiction du SVM mais produit huit fausses alertes de plus. BERT reste nécessaire pour les deux dernières approches.

## Lancer la démonstration

Environnement testé sous Linux avec Python 3.12 et PyTorch CPU. Depuis la racine du dépôt, sous PowerShell avec Python 3.12 installé, exécuter les commandes suivantes.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Sous Linux, utiliser `python3.12 -m venv .venv` puis `.venv/bin/python` comme interpréteur. Le premier lancement télécharge [BERT-base-cased](https://huggingface.co/google-bert/bert-base-cased) depuis Hugging Face. Une copie locale est utilisable avec la variable BERT_LOCAL. Les coefficients du classificateur sont dans `svm_bert.json`. Aucune phase d’apprentissage n’est requise pour l’application.

Tester « Are we still meeting for lunch tomorrow? » et « WIN a FREE prize! Call 09012345678 now to claim £500! ». Utiliser des exemples fictifs en anglais. Le modèle peut se tromper et limite chaque entrée à 512 tokens, marqueurs inclus.

## Reproduire l’expérience

Dans le même environnement, installer `requirements-notebook.txt` puis lancer JupyterLab.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-notebook.txt
.\.venv\Scripts\python.exe -m jupyter lab
```

Ouvrir le notebook, sélectionner le noyau de cet environnement et exécuter toutes les cellules dans l’ordre. Le premier passage nécessite Internet pour télécharger les ressources NLTK et BERT. Le notebook régénère les matrices dans `data/processed`, les poids de l’autoencodeur dans `models` et les coefficients du SVM dans `svm_bert.json`.

1. Nous supprimons 403 doublons sur les 5 574 lignes du corpus [SMS Spam Collection de l’UCI](https://archive.ics.uci.edu/dataset/228/sms+spam+collection). Le partage stratifié avec la graine 42 donne 4 136 SMS d’entraînement et 1 035 SMS de test.
2. TF-IDF utilise le texte nettoyé et lemmatisé. BERT utilise le texte original et la moyenne des vecteurs hors remplissage.
3. L’autoencodeur apprend sur 3 308 vecteurs et utilise 828 vecteurs pour la validation. Son architecture suit les dimensions 768 → 256 → 64 → 256 → 768.
4. Le SVM pondère les classes et utilise la norme L2. Le notebook compare les trois matrices de confusion et vérifie les décisions exportées.

## Vérification et limites

Une seconde exécution CPU a reproduit les trois matrices de confusion. Les embeddings ont été recalculés par lots puis réutilisés pour la vérification des cellules. La meilleure époque est passée de 31 à 39 et la MSE de test de 0,008629 à 0,008553. Les diapositives et les sorties de référence conservent les valeurs de l’expérience initiale. Les temps du SVM excluent la préparation des vecteurs.

Les résultats reposent sur une seule séparation. Après nettoyage, 17 textes distincts sont communs aux deux ensembles. Une évaluation sur des messages plus récents regroupés par similarité permettrait de mieux mesurer la généralisation.

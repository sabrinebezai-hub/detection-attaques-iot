# Détection intelligente des attaques dans les objets connectés (IoT)

Projet d'intelligence artificielle, EST Kénitra (2026-2027).
Réalisé par Sabrine Bezai, Romaissae Ettabet et Fariss Kajji. Encadré par Pr. Youness Abouqora.

Classification binaire (Attaque / Bénin) sur le dataset CIC-IoT.

## Résultats sur le test

| Modèle | Accuracy | F1 macro |
|---|---|---|
| Random Forest | 99,39 % | 0,941 |
| XGBoost | 99,20 % | 0,925 |
| LSTM | 98,78 % | 0,893 |
| Régression logistique | 98,25 % | 0,859 |

## Lancer le code

1. `pip install -r requirements.txt`
2. Mettre `clean_train.csv`, `clean_validation.csv` et `clean_test.csv` à côté du notebook (trop gros pour GitHub).
3. Ouvrir `detection_iot.ipynb` et exécuter toutes les cellules.

Les figures sont dans `resultats/`. `predire.py` sert à utiliser les modèles sauvegardés.

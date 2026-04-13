

# DB details
| GroupeConcept       | Champ                | Colonnes             |
|--------------------|----------------------|----------------------|
| Identité           | PERSONNE             |id_personne (PK),nom,prenom,age,sexe,nationalite_francaise
| Habitudes          | PROFIL_PHYSIQUE      |id_profil (PK),taille,poids,smoker,sport_licence
| Situation socio-pro| SITUATION_SOCIALE    |id_situation (PK),niveau_etude,situation_familiale,region,revenu_estime_mois, nb_enfants, quotient_caf
| Compte             | COMPTE               |id_compte (PK),date_creation_compte,score_credit,risque_personnel
| Crédit / prêt      | CREDIT               |id_credit (PK),historique_credits,loyer_mensuel,montant_pret

# Creation DB si inexistante
Si DB sources non existante, utiliser les scripts dans /project
- create_db.py
- import_csv.py pour importer le CSV dans la DB


# Mes idees
1. **ALL_FEATURES** : modele sur l'ensemble des colonnes/features (tel qu'actuellement determiné par le preprocessing)

2. **BUSINESS_3_FEATURES** : modèle sur 3 colonnes/features: age, revenu, niveau_etude

3. **SELECT_KBEST_7** : modèle sur une selection de 7 features via: SelectKBest

4. **RF_IMPORTANCE_7** : modèlesur une selection de 7 features via Random Forest / Gradient Boosting




## API
 Lancement API: uv run uvicorn api:app --reload

### 4 terminaisons :
 - http://127.0.0.1:8000/health [GET] pour health de l'API
 - http://127.0.0.1:8000/personnes [GET] pour consulter des utilisateurs
 - http://127.0.0.1:8000/personnes/id [GET]  pour consulter 1 utilisateur selon id
 - http://127.0.0.1:8000/personnes  [POST] pour ajouter des utilisateurs
 - http://127.0.0.1:8000/personnes/id [DELETE]  pour supprimer 1 utilisateur selon id

### Swagger
http://127.0.0.1:8000/docs


## MODELES avec entrainement

### Chargementdes données de la DB via API

### Preprocessing
Utilisation de la fonction "preprocessing()" du fichier /modules/preprocess.py pour nettoyer/standardiser les données

### Dashboard pour suivi des entrainements via mlflow
Lancement web "http://127.0.0.1:5000"

### Logging LOGURU

### Lancement MLFLoW Server
uvx mlflow server --host 127.0.0.1 --port 5000

Resultat avec screenshot de tensorflow dans le fichier M3BRIEF3.pdf
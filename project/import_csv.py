import csv
from datetime import datetime

from models import Compte, Credit, Personne, ProfilPhysique, SituationSociale
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

# ==========
# Utils
# ==========


def bool_from_str(value):
    if value is None or value == "":
        return None
    return value.lower() == "oui"


def float_or_none(value):
    return float(value) if value not in ("", None) else None


def int_or_none(value):
    return int(value) if value not in ("", None) else None


def date_or_none(value):
    if value in ("", None):
        return None
    return datetime.strptime(value, "%Y-%m-%d").date()


# ==========
# Connexion DB
# ==========

engine = create_engine("sqlite:///database.db")
Session = sessionmaker(bind=engine)
session = Session()

# ==========
# Lecture CSV
# ==========

# CSV_PATH = "sources/data-all-684bf775c031b265646213-5-692db467bf949154256294.csv"
# nouveau CSV
CSV_PATH = (
    "sources/data-all-complete-684bf9cd92797851623245-1-692db972733a4917746473.csv"
)

with open(CSV_PATH, newline="", encoding="utf-8") as csvfile:
    reader = csv.DictReader(csvfile)

    for row in reader:
        # ---- PERSONNE ----
        personne = Personne(
            nom=row["nom"],
            prenom=row["prenom"],
            age=int_or_none(row["age"]),
            sexe=row["sexe"],
            nationalite_francaise=bool_from_str(row["nationalité_francaise"]),
        )

        session.add(personne)
        session.flush()  # récupère id_personne

        # ---- PROFIL PHYSIQUE ----
        profil = ProfilPhysique(
            taille=float_or_none(row["taille"]),
            poids=float_or_none(row["poids"]),
            smoker=bool_from_str(row["smoker"]),
            sport_licence=bool_from_str(row["sport_licence"]),
            personne=personne,
        )

        # ---- SITUATION SOCIALE ----
        situation = SituationSociale(
            niveau_etude=row["niveau_etude"],
            situation_familiale=row["situation_familiale"] or None,
            region=row["region"],
            revenu_estime_mois=float_or_none(row["revenu_estime_mois"]),
            nombre_enfants=float_or_none(row["nb_enfants"]),
            quotient_caf=float_or_none(row["quotient_caf"]),
            personne=personne,
        )

        # ---- COMPTE ----
        compte = Compte(
            date_creation_compte=date_or_none(row["date_creation_compte"]),
            score_credit=float_or_none(row["score_credit"]),
            risque_personnel=float_or_none(row["risque_personnel"]),
            personne=personne,
        )

        session.add_all([profil, situation, compte])
        session.flush()

        # ---- CREDIT (optionnel) ----
        if row["montant_pret"] not in ("", None) or row["loyer_mensuel"] not in (
            "",
            None,
        ):
            credit = Credit(
                historique_credits=row["historique_credits"] or None,
                loyer_mensuel=float_or_none(row["loyer_mensuel"]),
                montant_pret=float_or_none(row["montant_pret"]),
                compte=compte,
            )
            session.add(credit)

# ==========
# Commit final
# ==========

session.commit()
session.close()

print("✅ Import CSV terminé avec succès.")

from sqlalchemy import Boolean, Column, Date, Float, ForeignKey, Integer, String
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()


class Personne(Base):
    __tablename__ = "personne"

    id_personne = Column(Integer, primary_key=True)
    nom = Column(String, nullable=False)
    prenom = Column(String, nullable=False)
    age = Column(Integer)
    sexe = Column(String(1))
    nationalite_francaise = Column(Boolean)

    profil = relationship("ProfilPhysique", uselist=False, back_populates="personne")
    situation = relationship(
        "SituationSociale", uselist=False, back_populates="personne"
    )
    compte = relationship("Compte", uselist=False, back_populates="personne")


class ProfilPhysique(Base):
    __tablename__ = "profil_physique"

    id_profil = Column(Integer, primary_key=True)
    taille = Column(Float)
    poids = Column(Float)
    smoker = Column(Boolean)
    sport_licence = Column(Boolean)

    id_personne = Column(Integer, ForeignKey("personne.id_personne"), unique=True)
    personne = relationship("Personne", back_populates="profil")


class SituationSociale(Base):
    __tablename__ = "situation_sociale"

    id_situation = Column(Integer, primary_key=True)
    niveau_etude = Column(String)
    situation_familiale = Column(String)
    region = Column(String)
    revenu_estime_mois = Column(Float)

    statut_professionnel = Column(String)
    nombre_enfants = Column(Integer)
    quotient_caf = Column(Float)

    id_personne = Column(Integer, ForeignKey("personne.id_personne"), unique=True)
    personne = relationship("Personne", back_populates="situation")


class Compte(Base):
    __tablename__ = "compte"

    id_compte = Column(Integer, primary_key=True)
    date_creation_compte = Column(Date)
    score_credit = Column(Float)
    risque_personnel = Column(Float)

    id_personne = Column(Integer, ForeignKey("personne.id_personne"), unique=True)
    personne = relationship("Personne", back_populates="compte")
    credit = relationship("Credit", uselist=False, back_populates="compte")


class Credit(Base):
    __tablename__ = "credit"

    id_credit = Column(Integer, primary_key=True)
    historique_credits = Column(String)
    loyer_mensuel = Column(Float)
    montant_pret = Column(Float)

    id_compte = Column(Integer, ForeignKey("compte.id_compte"), unique=True)
    compte = relationship("Compte", back_populates="credit")

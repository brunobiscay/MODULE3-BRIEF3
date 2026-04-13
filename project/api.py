import traceback
from contextlib import asynccontextmanager
from datetime import date
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from loguru import logger
from models import Compte, Personne
from pydantic import BaseModel
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import joinedload, sessionmaker

# ======================================================
# LOGGING
# ======================================================

logger.add(
    "api.log",
    rotation="5 MB",
    retention="5 days",
    level="DEBUG",
    backtrace=True,
    diagnose=True,
)


# ======================================================
# DATABASE
# ======================================================

DATABASE_URL = "sqlite:///database.db"

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},
)

SessionLocal = sessionmaker(bind=engine)


# ======================================================
# LIFESPAN
# ======================================================


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("🚀 Démarrage de l'API FastAPI")
    yield
    logger.info("🛑 Arrêt de l'API FastAPI")


# ======================================================
# FASTAPI APP
# ======================================================

app = FastAPI(
    title="API Crédit – MERISE",
    version="1.0",
    lifespan=lifespan,
)


# ======================================================
# ✅ FLATTEN UTILITY
# ======================================================


def flatten_dict(d, parent_key="", sep="."):
    """
    Transforme récursivement un dictionnaire imbriqué
    en dictionnaire à clés plates :
    {a: {b: 1}} → {"a.b": 1}
    """
    items = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(flatten_dict(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


# ======================================================
# MIDDLEWARE GESTION DES ERREURS
# ======================================================


@app.middleware("http")
async def log_exceptions_middleware(request: Request, call_next):
    try:
        return await call_next(request)
    except Exception as exc:
        logger.error(
            "❌ Exception non gérée dans l'API\n"
            f"➡️ Méthode: {request.method}\n"
            f"➡️ URL: {request.url}\n"
            f"➡️ Détails: {repr(exc)}\n"
            f"{traceback.format_exc()}"
        )
        return JSONResponse(
            status_code=500, content={"detail": "Internal Server Error"}
        )


# ======================================================
# SCHEMAS PYDANTIC (INCHANGÉS)
# ======================================================


class SituationSocialeOut(BaseModel):
    niveau_etude: Optional[str]
    situation_familiale: Optional[str]
    region: Optional[str]
    revenu_estime_mois: Optional[float]
    statut_professionnel: Optional[str]
    nombre_enfants: Optional[int]
    quotient_caf: Optional[float]

    class Config:
        from_attributes = True


class ProfilPhysiqueOut(BaseModel):
    taille: Optional[float]
    poids: Optional[float]
    smoker: Optional[bool]
    sport_licence: Optional[bool]

    class Config:
        from_attributes = True


class CreditOut(BaseModel):
    historique_credits: Optional[str]
    loyer_mensuel: Optional[float]
    montant_pret: Optional[float]

    class Config:
        from_attributes = True


class CompteOut(BaseModel):
    date_creation_compte: Optional[date]
    score_credit: Optional[float]
    risque_personnel: Optional[float]
    credit: Optional[CreditOut]

    class Config:
        from_attributes = True


class PersonneFullOut(BaseModel):
    id_personne: int
    nom: str
    prenom: str
    age: Optional[int]
    sexe: Optional[str]
    nationalite_francaise: Optional[bool]
    profil: Optional[ProfilPhysiqueOut]
    situation: Optional[SituationSocialeOut]
    compte: Optional[CompteOut]

    class Config:
        from_attributes = True


class PersonneCreate(BaseModel):
    nom: str
    prenom: str
    age: Optional[int]
    sexe: Optional[str]
    nationalite_francaise: Optional[bool]

    class Config:
        from_attributes = True


# ======================================================
# ROUTES
# ======================================================


@app.get("/personnes")
def get_personnes():
    logger.info("GET /personnes")
    db = SessionLocal()
    try:
        personnes = (
            db.query(Personne)
            .options(
                joinedload(Personne.profil),
                joinedload(Personne.situation),
                joinedload(Personne.compte).joinedload(Compte.credit),
            )
            .all()
        )

        # ✅ FLATTEN DE LA RÉPONSE
        result = []
        for p in personnes:
            data = PersonneFullOut.model_validate(p).model_dump()
            flat = flatten_dict(data)
            result.append(flat)

        return result

    except HTTPException:
        raise  # on laisse FastAPI gérer

    except Exception:
        logger.exception("Erreur lors de la récupération de toutes les personnes")
        raise HTTPException(
            status_code=500,
            detail="Erreur interne",
        )
    finally:
        db.close()


# Terminaison PAI non requises mais pratiques


# @app.get("/personnes/{personne_id}", response_model=PersonneFullOut)
@app.get("/personnes/{personne_id}")
def get_personne(personne_id: int):
    logger.info(f"GET /personnes/{personne_id}")
    db = SessionLocal()
    try:
        personne = (
            db.query(Personne)
            .options(
                joinedload(Personne.profil),
                joinedload(Personne.situation),
                joinedload(Personne.compte).joinedload(Compte.credit),
            )
            .filter(Personne.id_personne == personne_id)
            .first()
        )

        if not personne:
            logger.warning(f"Personne {personne_id} introuvable")
            raise HTTPException(status_code=404, detail="Personne introuvable")
        else:
            # ✅ FLATTEN DE LA RÉPONSE
            data = PersonneFullOut.model_validate(personne).model_dump()
            flat = flatten_dict(data)

            return flat

    except HTTPException:
        raise  # on laisse FastAPI gérer

    except Exception:
        logger.exception(f"Erreur lors de la récupération de la personne {personne_id}")
        raise HTTPException(
            status_code=500,
            detail="Erreur interne",
        )

    finally:
        db.close()


# @app.get("/personnes/nom/{nom}", response_model=List[PersonneFullOut])
@app.get("/personnes/nom/{nom}")
def get_personnes_by_nom(nom: str):
    logger.info(f"GET /personnes/nom/{nom}")
    db = SessionLocal()
    try:
        personnes = (
            db.query(Personne)
            .options(
                joinedload(Personne.profil),
                joinedload(Personne.situation),
                joinedload(Personne.compte).joinedload(Compte.credit),
            )
            .filter(Personne.nom == nom)
            .all()
        )

        if not personnes:
            logger.warning(f"Aucune personne trouvée pour le nom '{nom}'")
            raise HTTPException(
                status_code=404, detail=f"Aucune personne trouvée pour le nom '{nom}'"
            )

        # ✅ FLATTEN DE LA RÉPONSE
        result = []
        for p in personnes:
            data = PersonneFullOut.model_validate(p).model_dump()
            flat = flatten_dict(data)
            result.append(flat)

        return result

    finally:
        db.close()


@app.post("/personnes", response_model=PersonneFullOut, status_code=201)
def create_personne(data: PersonneCreate):
    logger.info("POST /personnes")
    db = SessionLocal()
    try:
        personne = Personne(**data.dict())
        db.add(personne)
        db.commit()
        db.refresh(personne)
        return personne
    finally:
        db.close()


@app.delete("/personnes/{personne_id}", status_code=204)
def delete_personne(personne_id: int):
    logger.info(f"DELETE /personnes/{personne_id}")
    db = SessionLocal()
    try:
        personne = (
            db.query(Personne).filter(Personne.id_personne == personne_id).first()
        )

        if not personne:
            raise HTTPException(status_code=404, detail="Personne introuvable")

        db.delete(personne)
        db.commit()

        return  # 204 No Content

    finally:
        db.close()


@app.get("/health")
def health_check():
    try:
        inspector = inspect(engine)
        tables = inspector.get_table_names()

        db_info = {}

        with engine.connect() as conn:
            for table in tables:
                result = conn.execute(text(f"SELECT COUNT(*) FROM {table}"))
                count = result.scalar()
                db_info[table] = count

        return {
            "status": "ok",
            "database": {
                "url": DATABASE_URL,
                "dialect": engine.dialect.name,
                "tables": db_info,
            },
        }

    except Exception as exc:
        logger.error(f"❌ Health check failed: {repr(exc)}")
        return {
            "status": "error",
            "error": str(exc),
        }

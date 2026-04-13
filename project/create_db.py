from models import Base
from sqlalchemy import create_engine

# Création du moteur SQLite
engine = create_engine("sqlite:///database.db", echo=True)

# Création physique des tables
Base.metadata.create_all(engine)

print("✅ Base de données SQLite créée avec succès.")

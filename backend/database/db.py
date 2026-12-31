import os
from pymongo.mongo_client import MongoClient
try:  # load a local .env file when python-dotenv is installed
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass
from fastapi import HTTPException

MONGO_URI = os.getenv("MONGO_URI")  # your MongoDB Atlas connection string, from .env

def get_db():
    try:
        # Create a new client and connect to the server
        client = MongoClient(MONGO_URI)
        
        # Send a ping to confirm a successful connection
        client.admin.command('ping')
        
        # Return the specific database instance we want to use
        db = client.financial_copilot
        return db
    except Exception as err:
        print(f"Database connection failed: {err}")
        raise HTTPException(status_code=500, detail="Database connection failed")

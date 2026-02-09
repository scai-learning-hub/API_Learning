from pymongo import MongoClient
from dotenv import load_dotenv
import os

load_dotenv()   # THIS IS REQUIRED

mongo_url = os.getenv("MONGO_URL")
db_name = os.getenv("DB_NAME")
collection_name = os.getenv("COLLECTION_NAME")

print(mongo_url, db_name, collection_name)  # debug once

client = MongoClient(mongo_url)
db = client[db_name]
collection = db[collection_name]

collection.insert_one({"test": 0})
print("Success")

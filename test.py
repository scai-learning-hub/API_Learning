from fastapi import FastAPI

app=FastAPI()



@app.get("/")
def read_root():
    return {"message": "Hello"}



@app.get("/first_api")
def read_first_api():
    return {"message": "This is my first API"}
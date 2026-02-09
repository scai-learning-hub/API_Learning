from fastapi import FastAPI , HTTPException
from models import Employee,MannyEmployees,DeleteRequest

from database import collection

from fastapi.responses import JSONResponse


app=FastAPI()



@app.get("/welcome")
def new():
    return {"message":"This First API Works Well"}


@app.post("/add_data")
def first_logic(emp:Employee):
    collection.insert_one(emp.dict())
    return {"message":"Success"}

@app.post("/add_many_data")
def add_multiple_records(employees:MannyEmployees):

    employee_list=[emp.dict() for emp in employees.employees]
    print(employee_list)

    collection.insert_many(employee_list)

    return {"Message":"Sucess"}



@app.get("/find_all")
def find_records():
    employees=list(collection.find({},{"_id":0}))
    # employees=list(collection.find({},{"_id":0,}))
    print(employees)

    return JSONResponse(content=employees)



@app.delete('/delete_by_name')
def delete_by_name(request:DeleteRequest):
    result=collection.delete_many({"name":request.name})
    if result.deleted_count==0:
        raise HTTPException (status_code=404 , detail="No Record Found To Delete")

    return {"Message":"Sucess"}

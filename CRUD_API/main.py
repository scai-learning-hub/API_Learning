from fastapi import FastAPI, HTTPException
from models import Employee, MannyEmployees, DeleteRequest
from database import collection
from fastapi.responses import JSONResponse


app = FastAPI()


@app.get("/")
def first():
    return {"message": "Welcome to School OF Core AI API Lerning Session"}


@app.post("/add_data")
def second(emp: Employee):
    collection.insert_one(emp.dict())
    return {"message": "Data added successfully"}

@app.post("/add-multiple")
def third(employees: MannyEmployees):
    emp_list = [emp.dict() for emp in employees.employees]
    collection.insert_many(emp_list)
    return {"message": "Multiple employees added successfully"}


@app.get('/find_all')
def find_all():
    employees = list(collection.find({}, {'_id': 0}))
    return JSONResponse(content=employees)


@app.delete('/delete_by_name')
def delete_by_name(request: DeleteRequest):
    result = collection.delete_many({"name": request.name})
    if result.deleted_count == 0:
        raise HTTPException(status_code=404, detail="No records found to delete")   
    return {"message": f"Deleted {result.deleted_count} record(s) with name {request.name}"}
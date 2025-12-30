from pydantic import BaseModel
from typing import List, Optional



class Employee(BaseModel):
    name: str
    age: int
    email: str
    role: str

class MannyEmployees(BaseModel):
    employees: List[Employee]

class DeleteRequest(BaseModel):
    name: str
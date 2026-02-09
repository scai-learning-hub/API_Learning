# Feb API Session

A FastAPI-based application with MongoDB integration for employee management and image classification using ResNet50.

## Project Overview

This project consists of two main applications:

1. **Employee Management API** - CRUD operations for managing employee records in MongoDB
2. **Image Classification API** - ResNet50-based image classification with a web interface

## Project Structure

```
feb_api_session/
├── main.py              # Employee management API endpoints
├── new.py              # Image classification API endpoints
├── models.py           # Pydantic data models
├── database.py         # MongoDB connection setup
├── templates/
│   └── index.html      # Web interface for image upload
├── test.ipynb          # Jupyter notebook for testing
└── test.json           # Test data file
```

## Features

### Employee Management API (main.py)

- **Welcome Endpoint**: `GET /welcome` - Test API connectivity
- **Add Single Employee**: `POST /add_data` - Insert a single employee record
- **Add Multiple Employees**: `POST /add_many_data` - Batch insert employee records
- **Retrieve All Employees**: `GET /find_all` - Fetch all employee records
- **Delete by Name**: `DELETE /delete_by_name` - Remove employees by name

### Image Classification API (new.py)

- **Web Interface**: `GET /` - HTML interface for uploading images
- **Image Classification**: `POST /predict` - Classify uploaded images using ResNet50
- **GPU Support**: Automatic detection and use of CUDA when available

## Data Models

### Employee Model
```python
class Employee(BaseModel):
    name: str
    age: int
    email: str
    role: str
```

### MannyEmployees Model
```python
class MannyEmployees(BaseModel):
    employees: List[Employee]
```

### DeleteRequest Model
```python
class DeleteRequest(BaseModel):
    name: str
```

## Setup & Installation

### Prerequisites

- Python 3.8+
- MongoDB instance
- CUDA GPU (optional, for faster image classification)

### Installation Steps

1. **Clone or navigate to the project directory**
   ```bash
   cd e:\feb_api_session
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install fastapi uvicorn pymongo python-dotenv pydantic torch torchvision pillow jinja2
   ```

4. **Setup environment variables**
   Create a `.env` file with:
   ```
   MONGO_URL=mongodb://localhost:27017
   DB_NAME=your_database_name
   COLLECTION_NAME=employees
   ```

5. **Initialize database connection**
   ```bash
   python database.py
   ```

## Usage

### Running the Employee API

```bash
uvicorn main:app --reload
```

API will be available at `http://localhost:8000`

### Running the Image Classification API

```bash
uvicorn new:app --reload
```

Web interface available at `http://localhost:8000`

### Example Requests

**Add Employee:**
```bash
curl -X POST "http://localhost:8000/add_data" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "John Doe",
    "age": 30,
    "email": "john@example.com",
    "role": "Developer"
  }'
```

**Get All Employees:**
```bash
curl "http://localhost:8000/find_all"
```

**Delete Employee:**
```bash
curl -X DELETE "http://localhost:8000/delete_by_name" \
  -H "Content-Type: application/json" \
  -d '{"name": "John Doe"}'
```

## API Endpoints Documentation

### Employee Management Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/welcome` | Test endpoint returning welcome message |
| POST | `/add_data` | Add single employee |
| POST | `/add_many_data` | Add multiple employees |
| GET | `/find_all` | Retrieve all employees |
| DELETE | `/delete_by_name` | Delete employees by name |

### Image Classification Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Web interface for image upload |
| POST | `/predict` | Classify uploaded image using ResNet50 |

## Technologies Used

- **FastAPI** - Modern web framework for building APIs
- **MongoDB** - NoSQL database for employee records
- **Pydantic** - Data validation using Python type hints
- **PyTorch** - Deep learning framework
- **Torchvision** - Pre-trained models (ResNet50)
- **Jinja2** - Template engine for HTML rendering
- **Pillow** - Image processing library
- **python-dotenv** - Environment variable management

## Model Details

The image classification uses:
- **Model**: ResNet50
- **Weights**: DEFAULT (pre-trained on ImageNet)
- **Default Top-K**: 5 (returns top 5 predictions)
- **Device**: Automatically uses CUDA if available, otherwise CPU

## Error Handling

- **404 Not Found**: When attempting to delete non-existent records
- **500 Server Error**: When invalid image format is uploaded
- **400 Bad Request**: When required fields are missing in request body

## Notes

- The database connection includes a test insert to verify MongoDB connectivity
- Employee records are stored without the MongoDB `_id` field in responses
- Image preprocessing is applied according to ResNet50 specifications
- The API supports GPU acceleration for faster image classification

## Testing

Use the provided `test.ipynb` Jupyter notebook to test API endpoints and functionality.

## License

This project is provided as-is for educational purposes.

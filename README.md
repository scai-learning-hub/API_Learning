# ResNet50 Image Classifier API

A high-performance image classification API powered by PyTorch's ResNet50 model, featuring both REST API endpoints and an interactive web UI built with FastAPI and Gradio.

## 🚀 Features

- **Pre-trained ResNet50 Model**: Leverages PyTorch's ResNet50 with ImageNet weights for 1000-class image classification
- **FastAPI REST API**: High-performance async API endpoints for programmatic access
- **Interactive Gradio UI**: User-friendly web interface for image uploads and predictions
- **GPU Support**: Automatic GPU acceleration when CUDA is available
- **Top-K Predictions**: Configurable number of top predictions with confidence scores
- **Health Check Endpoint**: Monitor API status and device information
- **Performance Metrics**: Includes inference latency tracking

## 📋 Prerequisites

- Python 3.8+
- CUDA-compatible GPU (optional, for faster inference)

## 🔧 Installation

1. Clone the repository:
```bash
git clone https://github.com/scai-learning-hub/API_Learning.git
cd API_Learning
```

2. Install required dependencies:
```bash
pip install torch torchvision pillow fastapi uvicorn gradio python-multipart
```

## 🎯 Usage

### Starting the Server

Run the application:
```bash
python app.py
```

Or using uvicorn for production:
```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

The server will start with:
- **API Base URL**: http://localhost:7860
- **Gradio UI**: http://localhost:7860/ui
- **API Docs**: http://localhost:7860/docs (Swagger UI)

### Environment Variables

Configure the application using environment variables:

| Variable | Description | Default |
|----------|-------------|---------|
| `Sample_Dir` | Directory for sample images | `Sample_Images` |
| `TopK` | Default number of top predictions | `5` |

Example:
```bash
export Sample_Dir="./my_images"
export TopK="10"
python app.py
```

## 📡 API Endpoints

### Health Check
```http
GET /health
```

**Response:**
```json
{
  "status": "Ok",
  "Device": "cuda"
}
```

### Image Classification
```http
POST /predict
```

**Parameters:**
- `file` (required): Image file (JPEG, PNG, WebP)
- `topk` (optional): Number of top predictions (default: 5)

**Example Request (cURL):**
```bash
curl -X POST "http://localhost:7860/predict?topk=5" \
  -F "file=@/path/to/image.jpg"
```

**Example Response:**
```json
{
  "filename": "cat.jpg",
  "device": "cuda",
  "latency_ms": 45.23,
  "topk": 5,
  "predictions": [
    {
      "class_id": 281,
      "label": "tabby cat",
      "probability": 0.892456
    },
    {
      "class_id": 282,
      "label": "tiger cat",
      "probability": 0.067234
    }
  ]
}
```

### Python Client Example

```python
import requests

# Classify an image
with open('image.jpg', 'rb') as f:
    response = requests.post(
        'http://localhost:7860/predict',
        files={'file': f},
        params={'topk': 5}
    )
    
result = response.json()
print(f"Top prediction: {result['predictions'][0]['label']}")
print(f"Confidence: {result['predictions'][0]['probability']:.2%}")
```

## 🎨 Web UI

Access the interactive Gradio interface at http://localhost:7860/ui

**Features:**
- Upload images directly from your browser
- Adjust Top-K slider for number of predictions
- View predictions with confidence scores in real-time
- See inference device and latency information

## 🏗️ Project Structure

```
gradio_api/
├── app.py              # Main application file
├── README.md           # This file
├── test.py             # Test scripts
├── iris_model.joblib   # Sample model file
├── dummy.txt           # Dummy file
└── Sample_Dir/         # Sample images directory (optional)
```

## 🔍 Model Information

- **Architecture**: ResNet50 (Deep Residual Network)
- **Training Dataset**: ImageNet (1000 classes)
- **Input Size**: 224x224 RGB images
- **Output**: 1000 class probabilities
- **Preprocessing**: Automatic normalization and resizing

## ⚡ Performance

- **GPU Inference**: ~10-50ms per image (depending on GPU)
- **CPU Inference**: ~100-300ms per image
- **Batch Processing**: Supported via API
- **Concurrent Requests**: Handled by FastAPI async workers

## 🛠️ Development

### Running Tests
```bash
python test.py
```

### API Documentation
Interactive API documentation is available at:
- Swagger UI: http://localhost:7860/docs
- ReDoc: http://localhost:7860/redoc

## 📝 Supported Image Formats

- JPEG (.jpg, .jpeg)
- PNG (.png)
- WebP (.webp)

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is part of the SCAI Learning Hub API Learning repository.

## 🙏 Acknowledgments

- PyTorch Team for the ResNet50 implementation
- FastAPI for the high-performance web framework
- Gradio for the interactive UI components

## 📧 Contact

For questions or support, please open an issue on the GitHub repository.

---

**Note**: This API is designed for educational purposes and demonstration of ML model deployment techniques.

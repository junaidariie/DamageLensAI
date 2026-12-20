# DamageLens AI — React Frontend

Dark-themed React frontend for the DamageLens AI FastAPI backend.

## Install & Run

```bash
cd DamageLensAI-Frontend
npm install
npm start
```

App opens at http://localhost:3000

The frontend is configured to call the FastAPI backend deployed on AWS EC2:
`http://13.233.163.83:8000`

API documentation: `http://13.233.163.83:8000/docs`

The backend loads its ONNX and PyTorch model files from an AWS S3 bucket at startup.

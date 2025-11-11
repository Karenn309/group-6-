# Brain MRI Tumor Detection API

Instructions to run locally (Windows cmd).

Prerequisites

- Python 3.10+ (for local venv)

1. Local (Windows cmd)

Create and activate a virtual environment, then install dependencies:

```cmd
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Start the server:

```cmd
uvicorn main:app --reload
```

Open http://127.0.0.1:8000/ in the browser. Use the web UI in `static/index.html` to upload an MRI image and get a prediction.

Notes:

- If you get an error about multipart/form-data, install:
  ```cmd
  pip install python-multipart
  ```
- If TensorFlow complains about NumPy ABI, install a matching NumPy (for example: `pip install "numpy<2"`).


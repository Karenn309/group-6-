import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from model_service import ModelService
from io import BytesIO
from PIL import Image

svc = ModelService(model_path='brain_mri_model')
svc.use_dummy_model(positive_prob=0.8)
img = Image.new('RGB', svc.img_size, color=(255,0,0))
buf = BytesIO()
img.save(buf, format='JPEG')
image_bytes = buf.getvalue()
print('Calling predict...')
print(svc.predict(image_bytes))

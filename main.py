from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
import uvicorn
import numpy as np
from PIL import Image, ImageOps
import io
import os

# Suppress TensorFlow logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
try:
    import tensorflow as tf
    from tensorflow.keras.models import load_model
    from tensorflow.keras.layers import DepthwiseConv2D
except ImportError:
    exit() # pip tensorflow

# MobileNet
class FixedDepthwiseConv2D(DepthwiseConv2D):
    def __init__(self, **kwargs):
        kwargs.pop('groups', None)
        super().__init__(**kwargs)

# Parameters
# Load the model globally when the server starts
MODEL_PATH = "keras_model.h5"
LABELS_PATH = "labels.txt"

# Load the model with the Custom Object Fix
print("Loading model")
model = load_model(MODEL_PATH, compile=False, custom_objects={'DepthwiseConv2D': FixedDepthwiseConv2D})

# Load labels
with open(LABELS_PATH, "r") as f:
    class_names = [line.strip() for line in f.readlines()]

@app.get("/")
def read_root():
    return {"message": "AI API is running! Send a POST request to /predict with an image file."}

@app.post("/predict")
async def predict_image(file: UploadFile = File(...)):
    try:
        # Preprocess the image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        
        size = (224, 224)
        image = ImageOps.fit(image, size, Image.Resampling.LANCZOS)
        image_array = np.asarray(image)
        normalized_image_array = (image_array.astype(np.float32) / 127.5) - 1
        
        data = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)
        data[0] = normalized_image_array
        
        # Prediction
        prediction = model.predict(data, verbose=0)
        index = np.argmax(prediction)
        confidence = float(prediction[0][index]) # Convert to standard Python float for JSON
        
        class_name = class_names[index]
        if len(class_name.split(" ", 1)) > 1 and class_name.split(" ", 1)[0].isdigit():
             class_name = class_name.split(" ", 1)[1]

        # Return the result to the user
        return JSONResponse(content={
            "filename": file.filename,
            "prediction": class_name,
            "confidence": round(confidence * 100, 2)
        })

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

# This allows us to run it locally for testing
if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8080, reload=True)
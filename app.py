import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
import cv2
import pickle
from skimage.feature import hog

IMG_SIZE = 128
CLASS_NAMES = ['Non-Nodule', 'Nodule'] 

IMAGE_SIZE = (128, 128)
HOG_PARAMS = {
"orientations": 9,
"pixels_per_cell": (8, 8),
"cells_per_block": (2, 2),
"block_norm": "L2-Hys",
"visualize": True
}

def extract_hog(image):
    features, hog_image = hog(
        image,
        orientations=HOG_PARAMS["orientations"],
        pixels_per_cell=HOG_PARAMS["pixels_per_cell"],
        cells_per_block=HOG_PARAMS["cells_per_block"],
        block_norm=HOG_PARAMS["block_norm"],
        visualize=HOG_PARAMS["visualize"]
    )
    return features, hog_image

@st.cache_resource
def load_classification_model():
   
    model_path = './model.pkl' 
    try:
      with open(model_path, 'rb') as file:
        model = pickle.load(file)

        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

model = load_classification_model()

st.title("Lung Nodule Classification")

if model is None:
    st.stop()
    
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("L")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    with st.spinner('Preprocessing'):
        
        img = image.resize((IMG_SIZE, IMG_SIZE))
        
        img_array = np.array(img, dtype=np.float32)
        img_array = cv2.convertScaleAbs(img_array, alpha=1.3, beta=1)
        img_array = cv2.normalize(img_array, None, alpha=0, beta=255,norm_type=cv2.NORM_MINMAX)
        img_array = img_array / 255.0 

        hog_features, _ = extract_hog(img_array)
        
        hog_features = np.array(hog_features).reshape(1, -1)

        predictions = model.predict(hog_features)
        
    probability_nodule = predictions[0]

    if probability_nodule >= 0.5:
        predicted_class = CLASS_NAMES[1]  
        confidence = probability_nodule
    else:
        predicted_class = CLASS_NAMES[0] 
        confidence = 1.0 - probability_nodule
    
    st.subheader("Prediction Results")
    
    confidence = float(np.clip(confidence, 0.0, 1.0))
    st.markdown(f"**Predicted Class:** **{predicted_class}**")
    st.write(f"**Confidence:** {confidence*100:.2f}%")
    st.progress(confidence)

    st.markdown(f"*(Raw Probability of 'Nodule': {probability_nodule:.4f})*")
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision import models
import tensorflow as tf
from tensorflow.keras.models import load_model
import cv2
import numpy as np
from PIL import Image
import io
import base64
import os

app = Flask(__name__)
CORS(app)

# Device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Get the directory where this script is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Model file paths - using the new folder structure
MODELS_DIR = os.path.join(BASE_DIR, 'models')
CLASSIFICATION_MODEL_PATH = os.path.join(MODELS_DIR, 'model_resnet_acc_92.16.pth')
SEGMENTATION_MODEL_PATH = os.path.join(MODELS_DIR, 'brain_tumor_segmentation_unet.h5')

# Load PyTorch Classification Model
def load_classification_model():
    if not os.path.exists(CLASSIFICATION_MODEL_PATH):
        print(f"Warning: Classification model file '{CLASSIFICATION_MODEL_PATH}' not found!")
        return None, None
    
    try:
        checkpoint = torch.load(CLASSIFICATION_MODEL_PATH, map_location=device)
        if 'fc.weight' in checkpoint:
            num_classes = checkpoint['fc.weight'].shape[0]
            print(f"Detected {num_classes} classes in the saved model")
        else:
            print("Could not determine number of classes, defaulting to 2")
            num_classes = 2
        
        # Create model with correct number of classes
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        model.load_state_dict(checkpoint)
        model.to(device)
        model.eval()
        
        print("Classification model loaded successfully!")
        return model, num_classes
    except Exception as e:
        print(f"Error loading classification model: {e}")
        return None, None

# Load TensorFlow Segmentation Model
def load_segmentation_model():
    if not os.path.exists(SEGMENTATION_MODEL_PATH):
        print(f"Warning: Segmentation model file '{SEGMENTATION_MODEL_PATH}' not found!")
        return None
    
    try:
        model = load_model(SEGMENTATION_MODEL_PATH)
        print("Segmentation model loaded successfully!")
        return model
    except Exception as e:
        print(f"Error loading segmentation model: {e}")
        return None


classification_model, num_classes = load_classification_model()
segmentation_model = load_segmentation_model()

if num_classes == 2:
    class_names = ['No Tumor', 'Tumor']
else:
    class_names = [f'Class_{i}' for i in range(num_classes)]

print(f"Using {num_classes} classes: {class_names}")
print(f"Models loaded. Classification: {classification_model is not None}, Segmentation: {segmentation_model is not None}")

# Image preprocessing for classification
transform_classification = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def preprocess_image_for_classification(image_bytes):
    image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    image_tensor = transform_classification(image).unsqueeze(0)
    return image_tensor.to(device)

def preprocess_image_for_segmentation(image_bytes):
    image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    image_array = np.array(image)
    image_resized = cv2.resize(image_array, (128, 128))
    image_normalized = image_resized.astype(np.float32) / 255.0
    image_batch = np.expand_dims(image_normalized, axis=0)
    return image_batch, image_array

def create_segmentation_overlay(original_image, mask, alpha=0.5):
    # Resize mask to match original image size
    mask_resized = cv2.resize(mask, (original_image.shape[1], original_image.shape[0]))
    
    # Create colored mask (red for tumor)
    colored_mask = np.zeros_like(original_image)
    colored_mask[:, :, 2] = mask_resized * 255 
    
    # Blend original image with colored mask
    overlay = cv2.addWeighted(original_image, 1-alpha, colored_mask, alpha, 0)
    return overlay

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/classify', methods=['POST'])
def classify_image():
    try:
        if classification_model is None:
            return jsonify({'error': 'Classification model not loaded. Please check the model file.'}), 500
        if 'image' not in request.files:
            return jsonify({'error': 'No image provided'}), 400
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({'error': 'No image selected'}), 400
        
        # Read image bytes
        image_bytes = file.read()
        
        # Preprocess image
        image_tensor = preprocess_image_for_classification(image_bytes)
        
        # Make prediction
        with torch.no_grad():
            outputs = classification_model(image_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            probs = probabilities.cpu().numpy()[0]
        
        # Prepare results
        results = []
        for i, class_name in enumerate(class_names):
            results.append({
                'class': class_name,
                'confidence': float(probs[i] * 100)
            })
        
        # Sort by confidence
        results.sort(key=lambda x: x['confidence'], reverse=True)
        
        return jsonify({
            'success': True,
            'results': results,
            'predicted_class': results[0]['class'],
            'max_confidence': results[0]['confidence'],
            'model_classes': len(class_names)
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/segment', methods=['POST'])
def segment_image():
    try:
        if segmentation_model is None:
            return jsonify({'error': 'Segmentation model not loaded. Please check the model file.'}), 500
        if 'image' not in request.files:
            return jsonify({'error': 'No image provided'}), 400
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({'error': 'No image selected'}), 400
        
        # Read image bytes
        image_bytes = file.read()
        
        # Preprocess image
        image_batch, original_image = preprocess_image_for_segmentation(image_bytes)
        
        # Make prediction
        prediction = segmentation_model.predict(image_batch, verbose=0)[0]
        mask = (prediction > 0.5).astype(np.uint8).squeeze() * 255
        
        # Calculate tumor area
        tumor_pixels = np.sum(mask > 0)
        total_pixels = mask.shape[0] * mask.shape[1]
        tumor_percentage = (tumor_pixels / total_pixels) * 100
        
        # Create segmentation overlay
        overlay = create_segmentation_overlay(original_image, mask)
        
        # Convert images to base64 for web display
        def image_to_base64(img_array):
            img_pil = Image.fromarray(img_array.astype(np.uint8))
            buffer = io.BytesIO()
            img_pil.save(buffer, format='PNG')
            img_str = base64.b64encode(buffer.getvalue()).decode()
            return f"data:image/png;base64,{img_str}"
        
        original_b64 = image_to_base64(original_image)
        mask_b64 = image_to_base64(np.stack([mask, mask, mask], axis=-1))
        overlay_b64 = image_to_base64(overlay)
        
        return jsonify({
            'success': True,
            'original_image': original_b64,
            'mask_image': mask_b64,
            'overlay_image': overlay_b64,
            'tumor_area_percentage': float(tumor_percentage),
            'tumor_detected': bool(tumor_pixels > 100)
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy', 
        'classification_model_loaded': classification_model is not None,
        'segmentation_model_loaded': segmentation_model is not None,
        'number_of_classes': len(class_names),
        'class_names': class_names,
        'models_path': {
            'classification': CLASSIFICATION_MODEL_PATH,
            'segmentation': SEGMENTATION_MODEL_PATH
        }
    })

@app.route('/info', methods=['GET'])
def model_info():
    return jsonify({
        'classification': {
            'loaded': classification_model is not None,
            'classes': len(class_names),
            'class_names': class_names
        },
        'segmentation': {
            'loaded': segmentation_model is not None,
            'input_size': [128, 128],
            'output': 'Binary mask'
        }
    })

if __name__ == '__main__':
    print("Starting Flask server...")
    print(f"Classification model loaded: {classification_model is not None}")
    print(f"Segmentation model loaded: {segmentation_model is not None}")
    print(f"Number of classes: {len(class_names)}")
    print(f"Class names: {class_names}")
    print(f"Server will run on:")
    print(f"http://127.0.0.1:5000")
    print(f"http://192.168.1.4:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)
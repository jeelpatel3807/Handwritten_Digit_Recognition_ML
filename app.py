import os
import numpy as np
from flask import Flask, request, jsonify, render_template
import joblib
from PIL import Image, ImageOps
import io
import base64

app = Flask(__name__)

# Load the trained model
MODEL_PATH = "mnist_model.pkl"
try:
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
        print("Model loaded successfully.")
    else:
        print(f"Warning: Model not found at '{MODEL_PATH}'. Please run train.py first.")
        model = None
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

def preprocess_image(image):
    """Preprocess the user drawn or uploaded image to match MNIST format."""
    # Convert to grayscale
    image = image.convert('L')
    # Resize to 28x28
    image = image.resize((28, 28), Image.Resampling.LANCZOS)
    
    # Invert colors (MNIST is white text on black background)
    image = ImageOps.invert(image)
    
    # Convert image to numpy array
    img_array = np.array(image)
    
    # Normalize pixel values
    img_array = img_array / 255.0
    
    # Flatten it into a 1D array of length 784 for MLP
    img_array = img_array.reshape(1, -1)
    
    return img_array

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model not trained or not found. Run train.py first.'}), 500
        
    try:
        data = request.json
        if 'image' not in data:
            return jsonify({'error': 'No image data provided.'}), 400
            
        image_data = data['image']
        
        # Strip the data:image/png;base64, part containing the header
        if "," in image_data:
            header, encoded = image_data.split(",", 1)
        else:
            encoded = image_data
            
        # Decode the image
        img_bytes = base64.b64decode(encoded)
        image = Image.open(io.BytesIO(img_bytes))
        
        # Preprocess the image
        processed_img = preprocess_image(image)
        
        # Predict the digit
        prediction = model.predict(processed_img)
        prob = model.predict_proba(processed_img)
        predicted_digit = int(prediction[0])
        confidence = float(np.max(prob[0]))
        
        return jsonify({
            'digit': predicted_digit,
            'confidence': confidence
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    print("Starting Flask server...")
    app.run(debug=True, port=5000)

import numpy as np
from flask import Flask, request, jsonify, send_from_directory
from tensorflow.keras.models import load_model
from PIL import Image
import io
import base64
import cv2

app = Flask(__name__)
model = load_model('mnist_digit_classifier.h5')
print("✅ Model loaded successfully!")

@app.route('/')
def serve_index():
    return send_from_directory('.', 'index.html')

def preprocess_image(image_data):
    img_str = image_data.split(',')[1]
    img_bytes = base64.b64decode(img_str)
    img_array = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_GRAYSCALE)

    # --- ADVANCED PREPROCESSING --- #
    # Find the bounding box of the digit
    contours, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.zeros((1, 28, 28, 1)) # Return blank if no digit

    # Get the bounding box of the largest contour
    x, y, w, h = cv2.boundingRect(contours[0])
    digit_roi = img[y:y+h, x:x+w]

    # Create a new 28x28 black canvas
    canvas = np.zeros((28, 28), dtype=np.uint8)
    
    # Resize the digit to fit into a 20x20 box (to match MNIST proportions)
    if w > h:
        new_w = 20
        new_h = int(h * (20/w))
    else:
        new_h = 20
        new_w = int(w * (20/h))
    
    resized_digit = cv2.resize(digit_roi, (new_w, new_h))

    # Paste the resized digit into the center of the canvas
    start_x = (28 - new_w) // 2
    start_y = (28 - new_h) // 2
    canvas[start_y:start_y+new_h, start_x:start_x+new_w] = resized_digit

    # Reshape and normalize
    processed_image = canvas.reshape(1, 28, 28).astype('float32') / 255.0
    cv2.imwrite('last_prediction_centered.png', canvas) # Save for debugging
    
    return processed_image

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    image_data = data['image']
    
    processed_image = preprocess_image(image_data)
    
    prediction = model.predict(processed_image)
    predicted_digit = int(np.argmax(prediction))
    
    return jsonify({'digit': predicted_digit})

if __name__ == '__main__':
    app.run(debug=True)
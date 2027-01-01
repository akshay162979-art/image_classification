
import os
import uuid
import numpy as np

from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from werkzeug.utils import secure_filename

app = Flask(__name__)

# Configuration
UPLOAD_FOLDER = 'static/uploads'
MODEL_PATH = 'image_classifier_models.keras'

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load trained model
try:
    model = load_model(MODEL_PATH)
    print("Model loaded successfully!")
    print("Model output shape:", model.output_shape)

except Exception as e:
    print("Error loading model:", e)
    raise

# Image dimensions used during training
IMG_HEIGHT = 256
IMG_WIDTH = 256


def predict_image(img_path):

    # Load and resize image
    img = image.load_img(
        img_path,
        target_size=(IMG_HEIGHT, IMG_WIDTH)
    )

    # Convert image to array
    img_array = image.img_to_array(img)

    # Normalize image
    img_array = img_array / 255.0

    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)

    # Model prediction
    prediction = model.predict(img_array, verbose=0)

    # Binary classification
    score = float(np.asarray(prediction).reshape(-1)[0])

    if score < 0.5:
        predicted_class = "Biodegradable"
        confidence = (1 - score) * 100
    else:
        predicted_class = "Non Biodegradable"
        confidence = score * 100

    return predicted_class, round(confidence, 2)


@app.route('/', methods=['GET', 'POST'])
def index():

    predicted_class = None
    confidence = None
    filename = None
    error = None

    if request.method == 'POST':

        if 'file' not in request.files:
            error = 'Please select an image.'

        else:
            file = request.files['file']

            if file.filename == '':
                error = 'No image selected.'

            elif not file.filename.lower().endswith(
                ('.png', '.jpg', '.jpeg')
            ):
                error = 'Please upload JPG, JPEG or PNG images.'

            else:
                original_name = secure_filename(file.filename)

                # Generate unique filename
                filename = f"{uuid.uuid4().hex}_{original_name}"

                filepath = os.path.join(
                    app.config['UPLOAD_FOLDER'],
                    filename
                )

                try:
                    file.save(filepath)

                    predicted_class, confidence = predict_image(filepath)

                except Exception as e:
                    error = f'Prediction error: {str(e)}'

    return render_template(
        'index.html',
        predicted_class=predicted_class,
        confidence=confidence,
        filename=filename,
        error=error
    )


if __name__ == '__main__':
    app.run(debug=True)

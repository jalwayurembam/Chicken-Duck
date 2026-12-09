import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path
import base64
import io

from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path
import base64
import io

app = Flask(__name__, template_folder=".")

# Load trained CNN model
model = tf.keras.models.load_model(
    Path(__file__).parent / "duck_chicken_cnn.keras",
    compile=False
)

classes = ["Chicken", "Duck"]

@app.route("/", methods=["GET", "POST"])
def home():

    prediction = ""
    confidence = 0
    image_data = ""
    error = ""

    if request.method == "POST":

        try:

            # Receive uploaded image
            file = request.files["image"]

            # Read original image
            img = Image.open(file).convert("RGB")

            # Convert image to Base64 for display
            buffer = io.BytesIO()
            img.save(buffer, format="JPEG")

            image_data = (
                "data:image/jpeg;base64,"
                + base64.b64encode(
                    buffer.getvalue()
                ).decode("utf-8")
            )

            # Prepare image for CNN
            resized_img = img.resize((128, 128))

            img_array = np.array(
                resized_img, dtype=np.float32
            )

            img_array = np.expand_dims(img_array, axis=0)

            # Predict
            result = model.predict(img_array, verbose=0)

            scores = np.asarray(result).reshape(-1)

            # Support binary sigmoid output
            if scores.size == 1:
                p = float(scores[0])
                scores = np.array([1 - p, p])

            index = np.argmax(scores)

            # Prediction label only
            prediction = classes[index]

            # Numeric confidence only
            confidence = round(
                float(scores[index]) * 100, 2
            )

            print("Prediction:", prediction)
            print("Confidence:", confidence)
            print("Image received:", file.filename)

        except Exception as e:
            error = str(e)
            print("Error:", error)

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        image_data=image_data,
        error=error
    )


if __name__ == "__main__":
    app.run(port=5000)
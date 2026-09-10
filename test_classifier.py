import tensorflow as tf
import numpy as np
from PIL import Image


# =========================================================
# SETTINGS
# =========================================================

MODEL_PATH = "models/warli_vit_classifier.keras"
IMAGE_PATH = "data/test/test.jpg"


# =========================================================
# LOAD MODEL
# =========================================================

print("=" * 60)
print("LOADING WARLI CLASSIFIER")
print("=" * 60)

print("TensorFlow:", tf.__version__)
print("Keras:", tf.keras.__version__)

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print("\nClassifier loaded successfully!")

print("\nModel input shape:")
print(model.input_shape)

print("\nModel output shape:")
print(model.output_shape)

print("\nModel summary:")
model.summary()


# =========================================================
# LOAD IMAGE
# =========================================================

print("\n" + "=" * 60)
print("LOADING IMAGE")
print("=" * 60)

image = Image.open(
    IMAGE_PATH
).convert("RGB")

print("Original image size:")
print(image.size)


# =========================================================
# PREPROCESS
# =========================================================

# Most image classifiers use 224x224.
# We will first inspect the model's expected input.

input_shape = model.input_shape

height = input_shape[1]
width = input_shape[2]

print("\nModel expects:")
print(width, "x", height)


image = image.resize(
    (width, height)
)

image_array = np.array(
    image
).astype("float32") / 255.0

image_batch = np.expand_dims(
    image_array,
    axis=0
)

print("\nPreprocessed image shape:")
print(image_batch.shape)

print("Input minimum:")
print(image_batch.min())

print("Input maximum:")
print(image_batch.max())


# =========================================================
# PREDICTION
# =========================================================

print("\n" + "=" * 60)
print("RUNNING CLASSIFICATION")
print("=" * 60)

prediction = model.predict(
    image_batch,
    verbose=0
)

print("\nRaw prediction:")
print(prediction)

print("\nPrediction shape:")
print(prediction.shape)


# =========================================================
# INTERPRET OUTPUT
# =========================================================

if prediction.ndim == 2 and prediction.shape[1] == 1:

    probability = float(
        prediction[0][0]
    )

    print("\nBinary classifier output:")
    print("Probability:", probability)

    if probability >= 0.5:
        print("Predicted class: Warli")
    else:
        print("Predicted class: Not Warli")

elif prediction.ndim == 2:

    probabilities = prediction[0]

    predicted_class = int(
        np.argmax(probabilities)
    )

    confidence = float(
        probabilities[predicted_class]
    )

    print("\nPredicted class index:")
    print(predicted_class)

    print("\nConfidence:")
    print(confidence)

    print("\nConfidence percentage:")
    print(
        f"{confidence * 100:.2f}%"
    )

else:

    print(
        "\nUnexpected model output format."
    )


print("\n" + "=" * 60)
print("CLASSIFIER TEST COMPLETE")
print("=" * 60)
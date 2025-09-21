import tensorflow as tf
from keras.models import load_model
from keras.layers import Layer

# Define a custom layer to replace 'NotEqual'
class NotEqualLayer(Layer):
    def __init__(self, **kwargs):
        super(NotEqualLayer, self).__init__(**kwargs)

    def call(self, inputs, **kwargs):
        x, y = inputs
        return tf.not_equal(x, y)

# Register the custom layer and load the model
try:
    model = load_model('image_captioning_model.h5', custom_objects={'NotEqual': NotEqualLayer})
    print("✅ Model loaded successfully!")
    model.summary()  # Optional: show model architecture
except Exception as e:
    print("❌ Error loading model:", e)

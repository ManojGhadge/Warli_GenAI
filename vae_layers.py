import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


# =========================================================
# VAE SAMPLING LAYER
# =========================================================

@keras.utils.register_keras_serializable(
    package="Custom",
    name="Sampling"
)
class Sampling(layers.Layer):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def call(self, inputs):

        z_mean, z_log_var = inputs

        epsilon = tf.random.normal(
            shape=tf.shape(z_mean),
            mean=0.0,
            stddev=1.0
        )

        return (
            z_mean
            + tf.exp(0.5 * z_log_var) * epsilon
        )

    def get_config(self):

        config = super().get_config()

        return config
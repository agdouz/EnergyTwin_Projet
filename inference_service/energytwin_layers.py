"""Custom Keras layer of the notebook (needed to reload the LSTM + attention model)."""
import keras
from keras import layers


@keras.saving.register_keras_serializable()
class TemporalAttention(layers.Layer):
    def __init__(self, units, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.proj = layers.Dense(units, activation="tanh")
        self.score = layers.Dense(1, use_bias=False)

    def call(self, h):
        e = self.score(self.proj(h))
        alpha = keras.ops.softmax(e, axis=1)
        context = keras.ops.sum(alpha * h, axis=1)
        return context, keras.ops.squeeze(alpha, axis=-1)

    def get_config(self):
        return {**super().get_config(), "units": self.units}

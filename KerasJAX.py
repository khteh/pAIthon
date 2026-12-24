import os
os.environ.setdefault("KERAS_BACKEND", "jax") # must be set before anything imports keras
import numpy, keras, jax
from keras import ops
from keras.optimizers import Adam
from utils.GPU import InitializeGPU
"""
Use Keras 3 and JAX to optimize J(w) = w**2 - 10w + 25 = (w - 5) ** 2
So, w = 5 to optimize J(w) to the minimum of 0.
"""

class Basic():
    _w = None
    _x = None
    _optimizer = None
    _epochs:int = None

    def __init__(self, epochs: int):
        self._epochs = epochs
        self._w = keras.Variable(0.0, dtype="float32") # JAX computes in 32 bits unless jax_enable_x64 is set
        self._x = numpy.array([1, -10, 25], dtype=numpy.float32) # This is the coefficients of the w parameter in the cost function
        self._optimizer = Adam(0.1)
        self._optimizer.build([self._w]) # creates the optimizer's own variables: Adam's moments and the iteration count

    def _cost(self, w):
        return self._x[0] * w ** 2 + self._x[1] * w + self._x[2] # Forward propagation. JAX differentiates this function to get dJ/dw.

    def _MakeTrainStep(self):
        """
        Builds a jitted training step. JAX functions are pure: the step takes the values of w and of the optimizer's variables, and returns their new values.
        jax.value_and_grad(f)(w) returns f(w) and df/dw. It takes the place of TensorFlow's GradientTape: JAX differentiates the function, so there is no tape to record.
        """
        def step(w, optimizer_variables):
            loss, gradient = jax.value_and_grad(self._cost)(w)
            [w], optimizer_variables = self._optimizer.stateless_apply(optimizer_variables, [gradient], [w])
            return w, optimizer_variables, loss
        return jax.jit(step)

    def Train(self):
        train_step = self._MakeTrainStep()
        w, optimizer_variables = self._w.value, [v.value for v in self._optimizer.variables]
        for _ in range(self._epochs):
            w, optimizer_variables, _loss = train_step(w, optimizer_variables)
        self._w.assign(w) # write the trained value back into the Keras variable
        return self._w

def NumpyChannelLast():
    batch_size = 1
    image_channels = 2
    image_size = 3
    data = numpy.ones((batch_size, image_channels, image_size, image_size))
    data[:, :, 0] = 0
    print(f"data: {data.shape} {data}")
    data_transposed = ops.transpose(data, axes=[0,2,3,1])
    print(f"data_transposed: {type(data_transposed)} {data_transposed.shape} {data_transposed}")

if __name__ == "__main__":
    InitializeGPU()
    simple = Basic(1000)
    w = simple.Train()
    assert numpy.allclose(w, 5.0), f"Unexpected gradients. Expect 5.0 but get {w}"
    print(f"w: {float(w.value)}")
    NumpyChannelLast()

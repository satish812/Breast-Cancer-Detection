"""Prediction and Grad-CAM heat map for one image. Works with Keras on TensorFlow or PyTorch."""
import keras
import matplotlib
import numpy as np
from keras.applications.vgg16 import preprocess_input
from PIL import Image

SIZE = 224


def load_image(path):
    """RGB, resized the same way as in training."""
    return np.asarray(Image.open(path).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR), dtype=np.uint8)


def explain(model, image, layer="block5_conv3"):
    """Returns the probability of malignant and a 224x224 heat map of what pushed the model towards its answer."""
    both = keras.Model(model.input, [model.get_layer(layer).output, model.output])
    x = preprocess_input(image[None].astype("float32"))
    if keras.backend.backend() == "tensorflow":
        import tensorflow as tf
        with tf.GradientTape() as tape:
            maps, p = both(x)
            p = p[0, 0]
            target = tf.math.log(p + 1e-7) if p > 0.5 else tf.math.log(1 - p + 1e-7)
        grads = tape.gradient(target, maps)
        maps, grads, p = maps[0].numpy(), grads[0].numpy(), float(p.detach())
    else:
        import torch
        with torch.enable_grad():
            maps, p = both(x)
            maps.retain_grad()
            p = p[0, 0]
            (torch.log(p + 1e-7) if p > 0.5 else torch.log(1 - p + 1e-7)).backward()
        maps, grads, p = maps[0].detach().cpu().numpy(), maps.grad[0].cpu().numpy(), float(p.detach())
    heat = np.maximum((maps * grads.mean((0, 1))).sum(-1), 0)
    heat[:2], heat[-2:], heat[:, :2], heat[:, -2:] = 0, 0, 0, 0  # the model never sees these border cells (see train.py)
    heat = heat / heat.max() if heat.max() > 0 else heat
    heat = Image.fromarray((heat * 255).astype("uint8")).resize((SIZE, SIZE), Image.BICUBIC)
    return p, np.asarray(heat) / 255.0


def overlay(image, heat):
    """The heat map on top of the photo, strongest where the model looked most."""
    colour = matplotlib.colormaps["jet"](heat)[..., :3] * 255
    a = 0.5 * heat[..., None]
    return (image * (1 - a) + colour * a).astype("uint8")

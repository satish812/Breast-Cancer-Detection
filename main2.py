"""Desktop app: pick an image, see the prediction and where the model looked.
Train first:  python train.py --save-model
"""
import tkinter as tk
from tkinter import filedialog

import keras
from PIL import Image, ImageTk

from gradcam import explain, load_image, overlay

model = keras.models.load_model("breast_cancer_vgg16.keras")


def choose():
    path = filedialog.askopenfilename(filetypes=[("Images", "*.png *.jpg *.jpeg")])
    if not path:
        return
    image = load_image(path)
    p, heat = explain(model, image)
    for label, picture in ((left, image), (right, overlay(image, heat))):
        label.photo = ImageTk.PhotoImage(Image.fromarray(picture).resize((320, 320)))
        label.config(image=label.photo)
    answer, sure = ("malignant", p) if p > 0.5 else ("benign", 1 - p)
    result.config(text=f"The model says {answer} ({sure:.0%}).\nThe warm areas pushed it towards that answer.\nThis is a student project, not a diagnosis.")


root = tk.Tk()
root.title("Breast cancer image classifier")
root.configure(bg="white")
tk.Button(root, text="Select image", command=choose, font=("Arial", 14)).grid(row=0, column=0, columnspan=2, pady=14)
left, right = tk.Label(root, bg="white"), tk.Label(root, bg="white")
left.grid(row=1, column=0, padx=10)
right.grid(row=1, column=1, padx=10)
result = tk.Label(root, bg="white", font=("Arial", 13), justify="center")
result.grid(row=2, column=0, columnspan=2, pady=14)
root.mainloop()

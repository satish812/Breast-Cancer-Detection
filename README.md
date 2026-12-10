# Breast Cancer Detection with VGG16 and Grad-CAM

A deep learning project that sorts breast tissue photos into **benign** or **malignant**, and shows which part of the photo led to the answer.

> A student project for learning. It is not a medical tool and must not be used for diagnosis.

## Results

Every photo was tested by a model that had **never seen that patient** (5-fold cross-validation, 1,820 photos, 81 patients, BreakHis 400X).

| | First version | Now | Guessing |
|---|---:|---:|---:|
| ROC AUC | 0.54 | **0.89** | 0.50 |
| PR AUC | 0.69 | **0.93** | 0.68 |
| Accuracy per photo | not recorded | **83%** | 68% |
| Malignant photos found | not recorded | **85%** | |
| Benign photos right | not recorded | **79%** | |
| Patients right (average of their photos) | not recorded | **72 of 81** | |

ROC AUC changes between groups of patients: 0.84, 0.96, 0.89, 0.91, 0.88. With only 81 patients, expect results to move that much on new data. The first version was measured on a different split, so compare the two columns as a rough guide.

It still makes mistakes: 183 of 1232 malignant photos were called benign.

| ROC curve | Precision and recall |
|---|---|
| ![ROC curve](roc_curve.png) | ![Precision and recall](precision_recall_curve.png) |

![Predicted probabilities](probability_distribution.png)

## Where the model looked

Photos of patients the model never saw in training. Each group has two right answers and one mistake, picked at random.

![Grad-CAM examples](gradcam_examples.png)

## What was wrong, and how it was fixed

| Problem in the first version | Fix |
|---|---|
| Photos of one patient could be in both training and testing | Split by patient |
| Images were scaled to 0-1, not the way VGG16 expects | VGG16's own `preprocess_input` |
| All of VGG16 was frozen | The last block is trained too |
| 13 million new weights for 1,820 photos | A small head with average pooling |
| Learning was too slow (SGD, 0.0001) | Adam with a falling learning rate |
| The app read colours in the wrong order (BGR) | RGB everywhere, one shared loading function |

**The heat map found one more.** After these fixes the score was already 0.90. But 52% of the Grad-CAM heat sat on the top strip of the photos, even when a photo was turned upside down. VGG16 pads images with zeros, and the model was reading that empty border. Its outer cells are now cut off, so it has to use the tissue. The score stayed almost the same (0.89), and the top strip's share fell to 29%. The heat still leans towards the outer parts, so read these maps as a rough guide, not as proof.

## Run it

```bash
git clone https://github.com/satish812/Breast-Cancer-Detection.git
cd Breast-Cancer-Detection
pip install -r requirements.txt
```

Get the [BreakHis dataset](https://www.kaggle.com/datasets/waseemalastal/breakhis-breast-cancer-histopathological-dataset) and point to its 400X folder:

```bash
python train.py --data path/to/classificacao_binaria/400X --save-model
python main2.py
```

The first command repeats the test above, writes `results.json` and the charts, then trains the model used by the app. It took about 15 minutes on a laptop RTX 3050. The second opens the app: pick a photo, see the answer and the heat map.

It uses Keras 3. These results were made with the PyTorch backend (`KERAS_BACKEND=torch`).

## Files

| File | What it does |
|---|---|
| `train.py` | Loads the photos, splits by patient, trains, tests and draws the charts |
| `gradcam.py` | Prediction and heat map for one photo |
| `main2.py` | Desktop app |
| `results.json` | The numbers in this README |

## Paper

The related paper, *Breast Cancer Detection with Enhanced Interpretability Using VGGNet-19 and Grad-CAM*, is published by Springer (ICMSLE 2025): [doi.org/10.1007/978-981-96-7059-8_40](https://doi.org/10.1007/978-981-96-7059-8_40). This repository uses VGG16 and its own test, so its numbers are separate from the paper's.

Dataset: Spanhol et al., *A Dataset for Breast Cancer Histopathological Image Classification*, IEEE TBME, 2016.

## Author

Oleti Satish Varma, [@satish812](https://github.com/satish812). Started as a B.Tech final-year team project at SRKR Engineering College.

# Traffic Sign Recognition

A small convolutional network in PyTorch that recognises the 43 traffic signs of the German Traffic Sign Recognition Benchmark (GTSRB), including eight speed limits and the stop sign. It comes with a FastAPI app where you can upload a photo.

![One training image per class](reports/figures/samples.png)

## Results

Measured on the official test set of 12,630 images, used once after all tuning was finished.

| | Logistic regression | CNN |
|---|---|---|
| Accuracy | 79.4% | **99.3%** |
| Macro F1 | 0.729 | **0.989** |
| Accuracy on speed limit signs | 77.7% | **99.7%** |
| Stop signs found (recall) | 83.7% | **100%** (270 of 270) |
| Wrong predictions | 2,604 | **90** |

![F1 per class](reports/figures/f1_by_class.png)

The weakest class is "Snow or ice": 26 of its 150 test images were taken for "Slippery road". Both are red triangles with a small dark symbol, and little of that detail is left at 32x32 pixels. The mistakes the network was most sure about are speed limits on very dark photos:

![Most confident mistakes](reports/figures/worst_mistakes.png)

## How it works

1. **Data and EDA.** 39,209 training images. The largest class has 2,250 images and the smallest 210.
2. **Preprocessing.** Labels are checked for missing values and images are resized to 32x32. Each image is scaled to mean 0 and standard deviation 1, because many photos are very dark. Training images are also rotated, zoomed, shifted and changed in contrast at random. They are not mirrored, since "keep left" would become "keep right".
3. **Models.** The baseline is logistic regression on greyscale pixels after PCA. The complex model is a CNN with three convolution blocks and about 820,000 parameters.
4. **Tuning.** `GridSearchCV` for the baseline (12 settings) and `RandomizedSearchCV` for the CNN (8 settings), both with 3 folds on every fifth training image.
5. **Evaluation.** Accuracy, macro F1, precision and recall per class, a confusion matrix, and a separate check of speed limits and stop signs.

### Splitting by sign, not by photo

The training set was cut from video, so each physical sign appears in about 30 almost identical frames. With a random split, frames of the same sign end up in both training and validation, and the validation score looks too good. Here all frames of a sign stay on the same side, in the validation split and in every tuning fold.

The full walkthrough is in [`notebooks/traffic_sign_recognition.ipynb`](notebooks/traffic_sign_recognition.ipynb).

## Run it

Python 3.10 or newer.

```bash
pip install -r requirements.txt

# use the included model
python -m src.predict path/to/sign.jpg
uvicorn app.main:app --reload      # web page at http://127.0.0.1:8000

# train it again
python -m src.download             # about 340 MB
python -m src.train                # about 20 minutes on 2 CPU cores, uses a GPU if there is one

python -m pytest                   # tests, no dataset needed
```

On Google Colab, choose a GPU runtime, clone the repository, `cd` into it and run the same commands with `!` in front.

## Files

```
src/         download.py, data.py, model.py, train.py, predict.py, plots.py, classes.py
app/         FastAPI app
notebooks/   walkthrough with outputs
reports/     metrics, per-class report and figures
models/      trained network (3 MB)
tests/       tests
data/        empty, filled by src/download.py
```

## Limits

- It classifies a photo that is already cropped around one sign. It does not find signs in a street scene.
- It always answers with one of the 43 classes, even if the photo shows something else.
- It only knows German signs, and was tested only on this benchmark. It is a study project and not something to put in a real vehicle.

## Data

GTSRB, from the [Institut für Neuroinformatik, Ruhr-Universität Bochum](https://benchmark.ini.rub.de/). The dataset is not included here. `src/download.py` fetches it from a [GitHub copy](https://github.com/agonzalezhidalgo/dataset_ger) and checks the image counts.

> J. Stallkamp, M. Schlipsing, J. Salmen, C. Igel. Man vs. computer: Benchmarking machine learning algorithms for traffic sign recognition. Neural Networks 32, 323-332, 2012.

The code is under the MIT licence.

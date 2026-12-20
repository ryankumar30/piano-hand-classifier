# Piano Hand Position Classifier

Classifies piano finger position as **curved (good)** or **flat (bad)** from side-view photos of my own hand. Fine-tunes a pretrained ResNet-18 with fastai and serves it with a Gradio demo.

## Results
<!-- TODO: fill in from the Colab notebook output -->
| | Accuracy |
|---|---|
| Baseline (always guess the larger class) | [X]% |
| Model, held-out test set ([N] photos) | [X]% ([K]/[N] correct) |

Confusion matrix on the test set: [paste or describe]

## Data
- Training: 39 handheld side-view photos (20 curved, 19 flat), taken in one session; 20% held out for validation during training
- Test set: 29 propped-phone photos (14 curved, 15 flat), taken on a different day with different lighting and camera position; never used for training
- Labels: curved = fingers gently arched, flat = fingers straight along the keys; wrist height kept the same
- Raw photos are not in this repo (privacy and size)

## Method
- Pretrained ResNet-18 (ImageNet), fine-tuned for 5 epochs with fastai (`fine_tune`)
- Images resized to 224x224; light augmentation (small rotation, zoom, lighting, warp)
- Evaluated on the separate test session, compared against a majority-class baseline

## What went wrong / error analysis
<!-- TODO: in your own words. Which photos did it miss, and why do you think so? -->
- [fill in]

## Limitations
- One person's hand, one piano, about 70 photos. Results may not carry over to other hands, pianos or cameras.
- A small test set means a few photos swing the accuracy by several points.
- "Curved vs. flat" is my own labeling. I have not had a teacher review the labels.

## Run it
1. Train: open `train_piano_classifier.ipynb` in Google Colab with a GPU and your `data.zip`.
2. Put the exported `model.pkl` next to `app.py`.
3. `pip install -r requirements.txt` then `python app.py`

## Files
- `train_piano_classifier.ipynb`: data loading, training, evaluation
- `app.py`: Gradio demo
- `requirements.txt`

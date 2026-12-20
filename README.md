# Piano Hand Position Classifier

Classifies piano finger position as **curved (good)** or **flat (bad)** from photos of my own hand. Fine-tunes a pretrained ResNet-18 with fastai and serves it with a Gradio demo.

## Results

| Experiment | Accuracy | Baseline |
|---|---|---|
| 5-fold cross-validation, all 39 photos, one session and setup | 89.7% (35/39) | 51.3% |
| Trained on 39 photos, tested on 29 photos from a different day and camera setup | 51.7% (15/29) | 51.7% |

**Cross-validation confusion matrix** (rows = actual, columns = predicted, order: bad, good):

|  | pred. bad | pred. good |
|---|---|---|
| actual bad | 17 | 2 |
| actual good | 2 | 18 |

**Main takeaway:** the model can separate curved from flat fingers when photos match its training setup, but it did not carry over to a different camera distance, background and lighting. On that harder test it predicted "bad" for all 29 photos.

## Data
- 39 handheld photos (20 curved, 19 flat), taken in one session
- 29 test photos (14 curved, 15 flat), taken on a different day with a propped phone, different lighting and camera position; never used for training
- Labels: curved = fingers gently arched, flat = fingers straight along the keys; wrist height kept the same
- Raw photos are not in this repo (privacy and size)

## Method
- Pretrained ResNet-18 (ImageNet), fine-tuned with fastai
- Images resized to 224x224; light augmentation (small rotation, zoom, lighting, warp)
- Run 1: 5 epochs, tested on the separate session
- Run 2: 10 epochs, 5-fold stratified cross-validation, so every photo is tested once by a model that never saw it
- Compared against a majority-class baseline

## Error analysis
- **Run 1:** The six most confident mistakes were all curved ("good") photos predicted as "bad" with about 99-100% confidence. These test photos show the camera far back, a small hand, and a chair and wall in the background, unlike the close-up training photos. My guess is the model learned the setup, not finger shape. I haven't tested that guess.
- **Run 2:** It missed 4 of 39 photos (good_006, good_020, bad_010, bad_019). [In your own words: what do these photos have in common?]

## Limitations
- One person's hand, one piano, about 70 photos. Results may not carry over to other hands, pianos or cameras.
- Cross-validation photos are all from one session, so near-identical shots may appear in both training and testing folds. The 89.7% is probably optimistic.
- Each photo moves the cross-validation accuracy by about 2.5 points.
- "Curved vs. flat" is my own labeling. A piano teacher has not reviewed the labels.

## Next steps
- Take new training photos at the same distance and setup as the test session, then re-run the cross-session test
- Have a piano teacher check borderline labels

## Run it
1. Train: open `02_cross_validation.ipynb` in Google Colab with a GPU and your `data.zip`. It exports `model.pkl`.
2. Put `model.pkl` next to `app.py`.
3. `pip install -r requirements.txt`, then `python app.py`

## Files
- `01_first_run_cross_session.ipynb`: first run, trained on handheld photos and tested on a different session
- `02_cross_validation.ipynb`: 5-fold cross-validation on all 39 photos, and exports the demo model
- `app.py`: Gradio demo
- `requirements.txt`

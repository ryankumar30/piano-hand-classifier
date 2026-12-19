# Piano Hand Position Classifier (in progress)

Classifies piano hand position from side-view photos.

## Plan
- Collect and label my own photos
- Fine-tune a pretrained image model
- Test on photos from a separate session
- Build a small demo

## Label definitions
- **Good:** fingers naturally curved
- **Bad:**  fingers flat and straight

## Data
- Training: 39 handheld side-view photos (20 curved, 19 flat), taken in one session
- Test set: 29 propped-phone photos (14 curved, 15 flat), taken on a different day, with different lighting and camera position
- Labels: curved = fingers gently arched, flat = fingers straight along the keys; wrist height kept the same
- Limitations: all photos are of one person's hand on one piano, so results may not carry over to other hands or pianos

## Status
Data collected. Next: set up Colab and train a first model.


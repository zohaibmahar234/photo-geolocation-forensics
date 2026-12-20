# Project 2 — Find Where a Photo Was Taken

A frozen CLIP image encoder plus a small classification head predicts which
of ~1,000 geographic cells a street-view photo was taken in, then the top
few cells are blended into a single (lat, lon) point.

- **Task**: classification into geographic cells, refined to coordinates
- **Model**: frozen CLIP ViT-B/32 image encoder + a classification head
- **Metric**: distance error in km, country accuracy, GeoGuessr-style Geoscore

## 1. Quick correctness check (no download, ~20 seconds, CPU)

```bash
pip install torch numpy pandas scikit-learn
python demo.py
```

This generates synthetic "CLIP features" that are a noisy function of lat/lon
(real CLIP features of real photos also roughly encode location, which is
exactly why this approach works at all), then runs the actual k-means
cell-fitting, classifier head, weighted-point prediction and Geoscore code.
You should see the loss drop and distance error fall clearly below the
"always predict the most common cell" baseline — that's the pipeline working.

## 2. Full training on the real data (Kaggle/Colab free GPU)

1. Get **OpenStreetView-5M** from Hugging Face:
   https://huggingface.co/datasets/osv5m/osv5m (CC BY-SA 4.0). It's 259GB in
   full — download the 5 test zips plus a handful of the 98 training zips to
   start; no training image sits within 1km of a test image, so you can
   safely use a subset for both.
2. Extract CLIP features once (so training never re-touches the images):
   ```bash
   pip install open_clip_torch pillow
   python src/extract_features.py --image_dir data/osv5m/images \\
       --meta_csv data/osv5m/train.csv --out features/train.npz
   python src/extract_features.py --image_dir data/osv5m/images \\
       --meta_csv data/osv5m/test.csv --out features/test.npz
   ```
3. Train the head:
   ```bash
   python src/train_head.py --train_npz features/train.npz \\
       --test_npz features/test.npz --n_cells 1000 --epochs 15
   ```
   See `notebooks/train_on_kaggle_or_colab.ipynb` for a ready-to-run version.

## Build steps (what the code does)

1. **Extract features once** — `extract_features.py` runs every image through
   a frozen CLIP encoder and saves the vectors, so training is fast and never
   touches the raw images again.
2. **Make the cells** — `geo_cells.GeoCells.fit()` clusters training
   coordinates on the unit sphere (not raw lat/lon degrees, which distort
   near the poles and across the antimeridian) with k-means; each cluster is
   one class.
3. **Train the head** — `train_head.py`: a small MLP, cross-entropy over the
   cells, from cached CLIP vectors.
4. **Predict a point** — `GeoCells.predict_point()` takes the most likely
   cells and averages the ones close to the best cell, weighted by
   probability.
5. **Evaluate** — distance error (haversine), country accuracy, and Geoscore,
   always reported against the "always predict the most common cell"
   baseline.

## Country accuracy

The code above reports distance and Geoscore directly from predicted
coordinates; turning a (lat, lon) into a country name needs a reverse
geocoder. `pip install reverse_geocoder` and call
`reverse_geocoder.search([(lat, lon)])` to get the nearest country for both
the prediction and the ground truth, then compare.

## Results to expect

In the OSV-5M paper, a frozen CLIP ViT-B/32 encoder with a regression head
reached a Geoscore of 2052 and an average error of 2992 km; their best model
reached a Geoscore of 3361, 1814 km average error and 68% country accuracy.
Expect your first model to land between the two, and look at which countries
it confuses — a model trained on a small subset of the 98 training zips will
do noticeably worse than one trained on the full set.

## Data license

OSV-5M is CC BY-SA 4.0 — credit the dataset and keep any derivative data
under a compatible license.

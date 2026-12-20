"""
Train a small classification head on cached CLIP features -> geographic cells,
then evaluate distance error (km), country accuracy, and Geoscore.

    python train_head.py --train_npz features/train.npz --test_npz features/test.npz \
                          --n_cells 1000 --epochs 15

    # correctness check with synthetic features, no CLIP/download needed:
    python train_head.py --synthetic --epochs 15
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from geo_cells import GeoCells, geoscore, haversine_km


def make_synthetic(n=4000, feat_dim=64, seed=0):
    """Fake 'CLIP features' that actually encode location (+ noise), so a real
    model can learn something and we can sanity-check the whole metric stack.
    """
    rng = np.random.RandomState(seed)
    lat = rng.uniform(-60, 70, n)
    lon = rng.uniform(-180, 180, n)
    basis = rng.randn(2, feat_dim)
    lat_n, lon_n = lat / 90.0, lon / 180.0
    feats = np.tanh(np.outer(lat_n, basis[0]) + np.outer(lon_n, basis[1]))
    feats += rng.randn(*feats.shape) * 0.3
    feats = feats.astype(np.float32)
    country = np.where(lon < 0, "west", "east")
    return feats, lat, lon, country


class MLPHead(nn.Module):
    def __init__(self, in_dim: int, n_cells: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(hidden, n_cells),
        )

    def forward(self, x):
        return self.net(x)


def evaluate(model, cells: GeoCells, feats, lat, lon, country, device, tag: str):
    model.eval()
    with torch.no_grad():
        probs = model(torch.from_numpy(feats).to(device)).softmax(-1).cpu().numpy()
    pred_lat, pred_lon, pred_country = [], [], []
    for i in range(len(feats)):
        la, lo = cells.predict_point(probs[i])
        pred_lat.append(la)
        pred_lon.append(lo)
    pred_lat, pred_lon = np.array(pred_lat), np.array(pred_lon)
    dist = haversine_km(lat, lon, pred_lat, pred_lon)
    print(f"[{tag}] median dist={np.median(dist):.0f} km  mean dist={dist.mean():.0f} km  "
          f"Geoscore={geoscore(dist):.0f}  n={len(dist)}")
    return dist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_npz")
    ap.add_argument("--test_npz")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--n_cells", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.synthetic:
        feats, lat, lon, country = make_synthetic(n=4000)
        n_test = 800
        tr_feats, te_feats = feats[:-n_test], feats[-n_test:]
        tr_lat, te_lat = lat[:-n_test], lat[-n_test:]
        tr_lon, te_lon = lon[:-n_test], lon[-n_test:]
        tr_country, te_country = country[:-n_test], country[-n_test:]
    else:
        assert args.train_npz and args.test_npz, "need --train_npz/--test_npz unless --synthetic"
        tr = np.load(args.train_npz)
        te = np.load(args.test_npz)
        tr_feats, tr_lat, tr_lon, tr_country = tr["features"], tr["lat"], tr["lon"], tr["country"]
        te_feats, te_lat, te_lon, te_country = te["features"], te["lat"], te["lon"], te["country"]

    cells = GeoCells(n_cells=args.n_cells)
    train_labels = cells.fit(tr_lat, tr_lon)

    model = MLPHead(tr_feats.shape[1], args.n_cells).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()

    ds = TensorDataset(torch.from_numpy(tr_feats), torch.from_numpy(train_labels).long())
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True)

    # baseline: always predict the single most common training cell
    baseline_cell = np.bincount(train_labels).argmax()
    baseline_lat = np.full(len(te_lat), cells.cell_lat[baseline_cell])
    baseline_lon = np.full(len(te_lon), cells.cell_lon[baseline_cell])
    baseline_dist = haversine_km(te_lat, te_lon, baseline_lat, baseline_lon)
    print(f"[baseline: most common cell] median dist={np.median(baseline_dist):.0f} km  "
          f"Geoscore={geoscore(baseline_dist):.0f}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        print(f"epoch {epoch:3d}  loss={total/len(loader):.3f}")
        if epoch % max(1, args.epochs // 5) == 0 or epoch == args.epochs:
            evaluate(model, cells, te_feats, te_lat, te_lon, te_country, device, "test")

    # country accuracy: nearest training point's country, compared against predicted point
    print("done. (country accuracy requires reverse-geocoding the predicted point against "
          "country polygons — see README for the reverse_geocoder suggestion)")


if __name__ == "__main__":
    main()

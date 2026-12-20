"""
Smoke test with synthetic 'CLIP features' that actually encode lat/lon (plus
noise), so the whole stack — k-means cells, classifier head, weighted-point
prediction, haversine distance, Geoscore, and the most-common-cell baseline —
can be checked for correctness in under a minute, no CLIP install or 259GB
download needed.
"""
import subprocess
import sys

if __name__ == "__main__":
    subprocess.run([sys.executable, "src/train_head.py", "--synthetic", "--epochs", "10"], check=True)

"""Download the two external datasets used in the k-NN graph experiments into data/.

* MNIST: original IDX files, from the public mirror https://github.com/fgnt/mnist
  -> data/mnist_train.npz (60000 x 784 uint8 images, labels)
* COIL-20 (processed, 1440 images of 128 x 128, 20 objects x 72 views; Nene, Nayar & Murase, 1996),
  from the R package AccelBenchmark, https://github.com/bhtang127/AccelBenchmark
  -> data/coil20_128.npz (1440 x 16384 float32 images, labels "obj1".."obj20"); needs `pip install rdata`

Digits, wine and iris come with scikit-learn and need no download.
Usage: python download_data.py [mnist] [coil20]
"""
import gzip, os, sys, urllib.request
import numpy as np

os.makedirs("data", exist_ok=True)
MNIST = "https://raw.githubusercontent.com/fgnt/mnist/master/"
COIL = "https://raw.githubusercontent.com/bhtang127/AccelBenchmark/master/data/COIL_20.RData"


def fetch(url, path):
    if not os.path.exists(path):
        print("downloading", url, flush=True)
        urllib.request.urlretrieve(url, path)
    return path


def idx(path):
    b = gzip.open(path).read(); magic = int.from_bytes(b[:4], "big"); n = int.from_bytes(b[4:8], "big")
    if magic == 2051:
        r, c = int.from_bytes(b[8:12], "big"), int.from_bytes(b[12:16], "big")
        return np.frombuffer(b, np.uint8, offset=16).reshape(n, r * c)
    assert magic == 2049
    return np.frombuffer(b, np.uint8, offset=8)


def mnist():
    X = idx(fetch(MNIST + "train-images-idx3-ubyte.gz", "data/train-images-idx3-ubyte.gz"))
    y = idx(fetch(MNIST + "train-labels-idx1-ubyte.gz", "data/train-labels-idx1-ubyte.gz")).astype(int)
    assert X.shape == (60000, 784)
    assert np.bincount(y).tolist() == [5923, 6742, 5958, 6131, 5842, 5421, 5918, 6265, 5851, 5949], "unexpected MNIST labels"
    np.savez_compressed("data/mnist_train.npz", X=X, y=y)
    print("MNIST ok:", X.shape)


def coil20():
    import rdata
    path = fetch(COIL, "data/COIL_20.RData")
    obj = rdata.conversion.convert(rdata.parser.parse_file(path))
    obj = obj[list(obj.keys())[0]]
    X, lab = np.asarray(obj["X"], dtype=np.float32), np.asarray(obj["label"])
    assert X.shape == (1440, 16384), X.shape
    assert all(c == 72 for c in np.unique(lab, return_counts=True)[1]), "expected 72 views per object"
    np.savez_compressed("data/coil20_128.npz", X=X, y=lab)
    print("COIL-20 ok:", X.shape)


if __name__ == "__main__":
    for name in (sys.argv[1:] or ["mnist", "coil20"]):
        {"mnist": mnist, "coil20": coil20}[name]()

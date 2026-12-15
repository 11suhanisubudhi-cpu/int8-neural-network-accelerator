
import os
import gzip
import struct
import urllib.request
import numpy as np

# MNIST download location
BASE_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"

DATA_DIR = "shared/data/mnist/raw"

FILES = [
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz"
]


def download_mnist():

    os.makedirs(DATA_DIR, exist_ok=True)

    for filename in FILES:

        filepath = os.path.join(DATA_DIR, filename)

        if os.path.exists(filepath):
            print(filename, "already downloaded")
            continue

        url = BASE_URL + filename

        print("Downloading:", filename)

        urllib.request.urlretrieve(url, filepath)

    print("\nMNIST download complete!")


def load_images(filename):

    filepath = os.path.join(DATA_DIR, filename)

    with gzip.open(filepath, "rb") as file:

        magic, count, rows, cols = struct.unpack(
            ">IIII", file.read(16)
        )

        if magic != 2051:
            raise ValueError("Invalid image file")

        images = np.frombuffer(
            file.read(), dtype=np.uint8
        )

        images = images.reshape(count, rows * cols)

    return images


def load_labels(filename):

    filepath = os.path.join(DATA_DIR, filename)

    with gzip.open(filepath, "rb") as file:

        magic, count = struct.unpack(
            ">II", file.read(8)
        )

        if magic != 2049:
            raise ValueError("Invalid label file")

        labels = np.frombuffer(
            file.read(), dtype=np.uint8
        )

    return labels


def load_mnist():

    download_mnist()

    train_images = load_images("train-images-idx3-ubyte.gz")
    train_labels = load_labels("train-labels-idx1-ubyte.gz")

    test_images = load_images("t10k-images-idx3-ubyte.gz")
    test_labels = load_labels("t10k-labels-idx1-ubyte.gz")

    # Normalize pixel values from 0-255 to 0-1
    train_images = train_images.astype(np.float32) / 255.0
    test_images = test_images.astype(np.float32) / 255.0

    return train_images, train_labels, test_images, test_labels

#!/usr/bin/env bash

# downloading MNIST dataset

DATA_DIR="data"

URLS="
https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz
https://storage.googleapis.com/cvdf-datasets/mnist/train-labels-idx1-ubyte.gz
https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images-idx3-ubyte.gz
https://storage.googleapis.com/cvdf-datasets/mnist/t10k-labels-idx1-ubyte.gz
"

mkdir -p "$DATA_DIR"

cd "$DATA_DIR"

for url in $URLS:
do
    curl -O "$url"
done

cd ..

# unzip

gunzip data/*

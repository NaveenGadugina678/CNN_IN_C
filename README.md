# CNN IN C

writting convolution neural network in C and training it on MNIST dataset.


### Current files structure
.
├── compile_flags.txt  
├── data  
│   ├── t10k-images-idx3-ubyte  
│   ├── t10k-labels-idx1-ubyte  
│   ├── train-images-idx3-ubyte  
│   └── train-labels-idx1-ubyte  
├── download.sh  
├── image.pgm  
├── Makefile  
├── README.md  
└── src  
    ├── main.c  
    ├── mat  
    │   ├── mat.c  
    │   └── mat.h  
    ├── plt  
    │   ├── plt.c  
    │   └── plt.h  
    └── rng  
        ├── rng.c  
        └── rng.h  
  
### mat
It is a matrix library written from scratch.  
### plt
It is a plotting library used to plot histograms and matrix heat map.  
### rng
It is a random number generator library.

- Everything is influenced by [*Richard*](https://www.youtube.com/@richardvdoost)

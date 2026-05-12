# Parallel Image Processing Toolkit

A Python desktop application for parallel image processing using multiprocessing and OpenCV.

# Overview

Modern image processing operations such as Gaussian Blur, Sobel Edge Detection, and Laplacian Filtering are computationally intensive, especially for high-resolution images. Sequential execution often becomes slow because a single CPU core processes the entire image alone.

This project solves that problem by implementing parallel image processing using Python Multiprocessing, where an image is divided into multiple chunks and processed simultaneously across multiple physical CPU cores.

The application also provides real-time benchmarking and CPU usage monitoring to compare sequential and parallel execution performance.


## Features

- Gaussian Blur
- Sobel Filter
- Laplacian Filter
- Multiprocessing Benchmark
- CPU Core Monitoring
- Parallel vs Sequential Comparison

## Technologies

- Python
- Tkinter
- OpenCV
- NumPy
- Multiprocessing
- Psutil

## Run

```bash
pip install -r requirements.txt
python parallel_image_processing.py
```
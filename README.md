# CUDA-Image-Processing
# GPU-Accelerated Image Processing using CUDA

## Overview
This project implements a GPU-accelerated image processing pipeline using CUDA. 
A batch of 100+ images is processed using parallel GPU kernels for grayscale 
conversion and edge detection.

## Objective
To demonstrate the performance benefits and scalability of GPU computing 
compared to CPU execution for image processing tasks.

## Technologies Used
- CUDA (GPU computing)
- OpenCV (image handling)
- C++ (implementation)

## Dataset
A dataset of over 100 images was used. For scalability testing, images were 
duplicated to simulate batch processing workloads.

## Implementation Details
1. Images are loaded from disk using OpenCV.
2. Data is transferred from CPU to GPU using cudaMemcpy.
3. CUDA kernels perform:
   - RGB to Grayscale conversion
   - Edge detection
4. Results are copied back to CPU and saved.

## Performance Comparison

| Method | Time |
|--------|------|
| CPU    | 503 ms |
| GPU    | 646 ms |

## Analysis
Although GPU parallelization is implemented, the observed execution time is 
higher than CPU execution due to:
- Memory transfer overhead between CPU and GPU
- Small image size (low computational load)

GPU acceleration becomes more effective for larger datasets and more complex 
operations.

## How to Run
1. Enable GPU in Google Colab
2. Install dependencies:
   apt-get install libopencv-dev
3. Compile:
   nvcc main.cu -o program `pkg-config --cflags --libs opencv4`
4. Run:
   ./program

## Output
- Processed images saved in /output folder
- Execution logs printed in terminal

## Conclusion
The project successfully demonstrates GPU-based image processing and highlights 
the importance of workload size in achieving performance gains.

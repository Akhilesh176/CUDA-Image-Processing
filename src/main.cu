#include <opencv2/opencv.hpp>
#include <iostream>
#include <chrono>

using namespace cv;
using namespace std;

// ---------------- GPU KERNELS ----------------
__global__ void rgbToGray(unsigned char* input, unsigned char* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int i = (y * width + x) * 3;

        unsigned char b = input[i];
        unsigned char g = input[i + 1];
        unsigned char r = input[i + 2];

        output[y * width + x] = 0.299*r + 0.587*g + 0.114*b;
    }
}

__global__ void edgeDetect(unsigned char* gray, unsigned char* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x > 0 && y > 0 && x < width-1 && y < height-1) {
        int gx = gray[y*width + (x+1)] - gray[y*width + (x-1)];
        int gy = gray[(y+1)*width + x] - gray[(y-1)*width + x];

        int val = abs(gx) + abs(gy);
        output[y*width + x] = min(255, val);
    }
}

// ---------------- CPU VERSION ----------------
void cpuProcess(Mat& img, Mat& output) {
    Mat gray, edges;

    cvtColor(img, gray, COLOR_BGR2GRAY);

    // simple edge (Sobel)
    Mat gx, gy;
    Sobel(gray, gx, CV_16S, 1, 0);
    Sobel(gray, gy, CV_16S, 0, 1);

    convertScaleAbs(gx, gx);
    convertScaleAbs(gy, gy);

    addWeighted(gx, 0.5, gy, 0.5, 0, edges);

    output = edges;
}

// ---------------- MAIN ----------------
int main() {
    vector<String> filenames;
    glob("input/*.jpg", filenames);

    if (filenames.size() == 0) {
        cout << "No images found!" << endl;
        return -1;
    }

    // -------- CPU TIMING --------
    auto cpu_start = chrono::high_resolution_clock::now();

    for (int i = 0; i < filenames.size(); i++) {
        Mat img = imread(filenames[i]);
        if (img.empty()) continue;

        Mat out;
        cpuProcess(img, out);
    }

    auto cpu_end = chrono::high_resolution_clock::now();

    // -------- GPU TIMING --------
    auto gpu_start = chrono::high_resolution_clock::now();

    for (int i = 0; i < filenames.size(); i++) {

        Mat img = imread(filenames[i]);
        if (img.empty()) continue;

        int width = img.cols;
        int height = img.rows;

        unsigned char *d_input, *d_gray, *d_edge;

        cudaMalloc(&d_input, width * height * 3);
        cudaMalloc(&d_gray, width * height);
        cudaMalloc(&d_edge, width * height);

        cudaMemcpy(d_input, img.data, width * height * 3, cudaMemcpyHostToDevice);

        dim3 block(16,16);
        dim3 grid((width+15)/16, (height+15)/16);

        rgbToGray<<<grid, block>>>(d_input, d_gray, width, height);
        edgeDetect<<<grid, block>>>(d_gray, d_edge, width, height);

        cudaDeviceSynchronize();

        Mat output(height, width, CV_8UC1);
        cudaMemcpy(output.data, d_edge, width * height, cudaMemcpyDeviceToHost);

        cudaFree(d_input);
        cudaFree(d_gray);
        cudaFree(d_edge);
    }

    auto gpu_end = chrono::high_resolution_clock::now();

    // -------- PRINT RESULTS --------
    long cpu_time = chrono::duration_cast<chrono::milliseconds>(cpu_end - cpu_start).count();
    long gpu_time = chrono::duration_cast<chrono::milliseconds>(gpu_end - gpu_start).count();

    cout << "Processed " << filenames.size() << " images\n";
    cout << "CPU Time: " << cpu_time << " ms\n";
    cout << "GPU Time: " << gpu_time << " ms\n";

    return 0;
}

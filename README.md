# Exp3-Sobel-edge-detection-filter-using-CUDA-to-enhance-the-performance-of-image-processing-tasks.
<h3>AIM:</h3>
<h3>ENTER YOUR NAME : MUTHUAKASH M</h3>
<h3>ENTER YOUR REGISTER NO : 212225230194</h3>
<h3>EX. NO : 03</h3>
<h3>DATE : 29/11/2026</h3>
<h1> <align=center> Sobel edge detection filter using CUDA </h3>
  Implement Sobel edge detection filtern using GPU.</h3>
Experiment Details:
  
## AIM:
  The Sobel operator is a popular edge detection method that computes the gradient of the image intensity at each pixel. It uses convolution with two kernels to determine the gradient in both the x and y directions. This lab focuses on utilizing CUDA to parallelize the Sobel filter implementation for efficient processing of images.

Code Overview: You will work with the provided CUDA implementation of the Sobel edge detection filter. The code reads an input image, applies the Sobel filter in parallel on the GPU, and writes the result to an output image.
## EQUIPMENTS REQUIRED:
Hardware – PCs with NVIDIA GPU & CUDA NVCC
Google Colab with NVCC Compiler
CUDA Toolkit and OpenCV installed.
A sample image for testing.

## PROCEDURE:
Tasks: 
a. Modify the Kernel:

Update the kernel to handle color images by converting them to grayscale before applying the Sobel filter.
Implement boundary checks to avoid reading out of bounds for pixels on the image edges.

b. Performance Analysis:

Measure the performance (execution time) of the Sobel filter with different image sizes (e.g., 256x256, 512x512, 1024x1024).
Analyze how the block size (e.g., 8x8, 16x16, 32x32) affects the execution time and output quality.

c. Comparison:

Compare the output of your CUDA Sobel filter with a CPU-based Sobel filter implemented using OpenCV.
Discuss the differences in execution time and output quality.

## PROGRAM:
```c

%%writefile sobelEdgeDetectionFilter.cu
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>
#include <opencv2/opencv.hpp>

using namespace cv;

__global__ void sobelFilter(unsigned char *srcImage, unsigned char *dstImage, unsigned int width, unsigned int height)
{
      int x = blockIdx.x * blockDim.x + threadIdx.x;
      int y = blockIdx.y * blockDim.y + threadIdx.y;

      float Kx[3][3] = {{1,0,-1},{2,0,-2},{1,0,-1}};
      float Ky[3][3] = {{1,2,1},{0,0,0},{-1,-2,-1}};

      if ((x >= 1) && (x < width - 1) && (y >= 1) && (y < height - 1))
      {
        float Gx = 0;

        for (int ky = -1; ky <= 1; ky++)
        {
          for (int kx = -1; kx <= 1; kx++)
          {
            float fl = srcImage[(y + ky) * width + (x + kx)];
            Gx += fl * Kx[ky + 1][kx + 1];
          }
        }

        float Gx_abs = Gx < 0 ? -Gx : Gx;

        // Gradient in y-direction
        float Gy = 0;

        for (int ky = -1; ky <= 1; ky++)
        {
            for (int kx = -1; kx <= 1; kx++)
            {
                float fl = srcImage[(y + ky) * width + (x + kx)];
                Gy += fl * Ky[ky + 1][kx + 1];
            }
        }

        float Gy_abs = Gy < 0 ? -Gy : Gy;

        float magnitude = sqrtf(Gx_abs * Gx_abs + Gy_abs * Gy_abs);

        if (magnitude > 255)
            magnitude = 255;

        dstImage[y * width + x] = (unsigned char)magnitude;
      }
}

void checkCudaErrors(cudaError_t r) {
    if (r != cudaSuccess) {
        fprintf(stderr, "CUDA Error: %s\n", cudaGetErrorString(r));
        exit(EXIT_FAILURE);
    }
}

int main() {
    // Read input image
    Mat image = imread("/content/images.jpeg", IMREAD_COLOR);

    if (image.empty()) {
        printf("Error: Image not found.\n");
        return -1;
    }

    // Convert image to grayscale
    Mat grayImage;
    cvtColor(image, grayImage, COLOR_BGR2GRAY);

    int width = grayImage.cols;
    int height = grayImage.rows;
    size_t imageSize = width * height * sizeof(unsigned char);

    // Allocate host memory for output image
    unsigned char *h_outputImage = (unsigned char *)malloc(imageSize);
    if (h_outputImage == nullptr) {
        fprintf(stderr, "Failed to allocate host memory\n");
        return -1;
    }

    // Allocate device memory
    unsigned char *d_inputImage, *d_outputImage;
    checkCudaErrors(cudaMalloc(&d_inputImage, imageSize));
    checkCudaErrors(cudaMalloc(&d_outputImage, imageSize));

    checkCudaErrors(cudaMemcpy(d_inputImage, grayImage.data, imageSize, cudaMemcpyHostToDevice));

    checkCudaErrors(cudaMemset(d_outputImage, 0, imageSize));

    // Define CUDA events for timing
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Launch kernel
    dim3 blockSize(16, 16);
    dim3 gridSize(ceil(width / 16.0), ceil(height / 16.0));

    cudaEventRecord(start);
    sobelFilter<<<gridSize, blockSize>>>(d_inputImage, d_outputImage, width, height);
    checkCudaErrors(cudaGetLastError());
    cudaEventRecord(stop);

    // Synchronize events
    cudaEventSynchronize(stop);

    // Calculate elapsed time
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);

    // Copy result back to host
    checkCudaErrors(cudaMemcpy(h_outputImage, d_outputImage, imageSize, cudaMemcpyDeviceToHost));

    // Write output image
    Mat outputImage(height, width, CV_8UC1, h_outputImage);
    imwrite("output_sobel.jpeg", outputImage);

    // Free memory
    free(h_outputImage);
    cudaFree(d_inputImage);
    cudaFree(d_outputImage);

    // Destroy CUDA events
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    // Print elapsed time
    printf("Total time taken: %f milliseconds\n", milliseconds);

    return 0;
}

```
## OUTPUT:

<img width="515" height="409" alt="image" src="https://github.com/user-attachments/assets/6abf3599-dd6b-4a05-a1c1-8fc25766b960" />

## RESULT:
Thus, the program has been executed by using CUDA to perform Sobel edge detection on an image using GPU acceleration to identify and highlight edges efficiently.


Questions:

What challenges did you face while implementing the Sobel filter for color images?

The main challenges were handling the different color channels (Red, Green, and Blue), managing image memory, and performing convolution operations correctly.

The Sobel filter requires calculating horizontal and vertical gradients using two 3×3 kernels. Processing multiple color channels increases computational complexity.

To simplify the implementation, the input color image was converted into grayscale using OpenCV's cvtColor() function. This allowed the CUDA kernel to process a single intensity channel efficiently.



How did changing the block size influence the performance of your CUDA implementation?

Block size determines how many CUDA threads execute together in a thread block.
- Smaller block sizes may increase the number of blocks required to process an image.
- Larger block sizes can improve GPU utilization, but may increase resource usage.
- A suitable block size helps achieve better parallel execution.
- The performance also depends on image dimensions and GPU architecture.


What were the differences in output between the CUDA and CPU implementations? Discuss any discrepancies.

The CUDA implementation uses GPU parallel processing, whereas a CPU implementation generally processes image pixels using CPU execution.

Both implementations should produce similar edge-detection results when they use the same Sobel kernels and boundary-handling method.

Possible differences include:
- Minor pixel-value differences due to floating-point calculations.
- Differences caused by rounding and integer conversion.
- Differences in handling image boundaries.
- Differences in execution time because of parallel processing.

  
Suggest potential optimizations for improving the performance of the Sobel filter.

The following optimizations can improve CUDA performance:

1. Optimize block size: Experiment with different block dimensions to identify the most efficient configuration.

2. Use shared memory: Store frequently accessed neighboring pixels in shared memory to reduce global memory accesses.

3. Reduce calculations: Simplify convolution operations and avoid unnecessary calculations.

4. Improve memory access: Use coalesced memory access to improve data transfer efficiency.

5. Use constant memory: Store Sobel kernel coefficients in constant memory for faster access.

6. Optimize memory transfers: Minimize unnecessary transfers between CPU and GPU.

7. Use CUDA streams: Overlap memory transfers and kernel execution where possible.



Deliverables:

Modified CUDA code with comments explaining your changes.

1. Modified CUDA Code
The experiment uses the following CUDA implementation:
- sobelEdgeDetectionFilter.cu
- Reads the input image using OpenCV.
- Converts the color image into grayscale.
- Allocates memory on the GPU.
- Executes the Sobel filter using CUDA threads.
- Copies the processed image back to the CPU.
- Saves the result as output_sobel.jpeg.
The implementation uses a 16 × 16 CUDA block size.



A report summarizing your findings, including graphs of execution times and a comparison of outputs.

0.108320 ms
CUDA kernel execution time

Measured using CUDA events with a 16 × 16 block configuration.


Tools Required:

Google Colab



NVIDIA CUDA Toolkit (NVCC)



NVIDIA GPU (Tesla T4)



Python



OpenCV library



CUDA C/C++



Matplotlib library



NumPy library

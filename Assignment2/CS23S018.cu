%%writefile /kaggle/working/cs6023a2/tester/code/code.cu
// ver2.2
/**
*   CS6023: GPU Programming 
*   Assignment 2
*   
*   Please don't change any existing code in this file.
*
*   Please add necessary memory APIs for your implementation. Use cudaFree() 
*   to free up memory as soon as you're done with an allocation. 
*   This will ensure that you don't run out of memory while running
*   large test cases. Use the minimum required memory for your 
*   implementation. DO NOT change the kernel configuration parameters.
*/

#include <chrono>
#include <fstream>
#include <iostream>
#include <stdio.h>
#include <cuda.h>

using namespace std;

using std::cin;
using std::cout;

typedef long long ll;

// filter stored in constant memory
__constant__ long int const_K[50*50]; 

__global__ void k_filter(long int *d_mat, long int *d_filter, long int *d_ans, int m, int n, int k){
    
    // a row of d_mat stored in shared mem
    extern __shared__ long int rowOfA[];
    long int currCol = threadIdx.x;
    long int currRow = blockIdx.x;
    long int sum = 0;
    
    // Each thread loops k times
    for(long int r = 0; r < k; r++){
        
        // check if valid row of filter, boundary condition
        long int validRow = currRow - (k/2) + r;

        if(validRow < 0 || validRow >= m){
            // invalid row of filter, do nothing
        } else {
            // valid row of filter
            
            // copy row of A corresponding to row of filter
            //for(long int i = 0; i < n; i++){
            //    rowOfA[i] = d_mat[(currRow - (k/2) + r)*n + i];
            //}
            
            // change in late submission
            rowOfA[currCol] = d_mat[(currRow - (k/2) + r)*n + currCol];
            __syncthreads();
            
            // compute 
            for(long int c = 0; c < k; c++){
                long int validCol = currCol - (k/2) + c;
                
                if(validCol < 0 || validCol >= n){
                    // boundary condition
                } else {
                    sum = sum + rowOfA[validCol]*const_K[r*k + c];
                }
            }
            
            __syncthreads();
        }
    }
    
    d_ans[currRow*n + currCol] = sum;
}

int main(int argc, char** argv) {

    int m,n,k;
    cin>>m>>n>>k;


    long int* h_mat = new long int[m * n];
    long int* h_filter = new long int[k * k];

    long int* h_ans = new long int[m * n];


    for (long int i = 0; i < m * n; i++) {
        cin>>h_mat[i];
    }

    for (long int i = 0; i < k * k; i++) {
        cin>>h_filter[i];
    }

    /**
     * 
     * DO NOT CHANGE ANYTHING ABOVE THIS LINE
     * 
    **/

    /****************************************************Start Here***********************************************************/
    
    // Matrices on device
    long int *d_mat, *d_filter, *d_ans;
    
    cudaMalloc(&d_mat, sizeof(long int)*(m*n));
    cudaMemcpy(d_mat, h_mat, sizeof(long int)*(m*n), cudaMemcpyHostToDevice);
    
    cudaMalloc(&d_filter, sizeof(long int)*(k*k));
    cudaMemcpy(d_filter, h_filter, sizeof(long int)*(k*k), cudaMemcpyHostToDevice);
    
    cudaMalloc(&d_ans, sizeof(long int)*(m*n));
    
    cudaMemcpyToSymbol(const_K, h_filter, sizeof(long int)*k*k);
    
    auto start = std::chrono::high_resolution_clock::now();//keep it just before the kernel launch
    
    // one block computes one row, one thread computes one element
    k_filter<<<m, n, n*sizeof(long int)>>>(d_mat, d_filter, d_ans, m, n, k);
    cudaDeviceSynchronize();
    
    auto end = std::chrono::high_resolution_clock::now();//keep it just after the kernel launch
    
    cudaMemcpy(h_ans, d_ans, sizeof(long int)*(m*n), cudaMemcpyDeviceToHost);
    
    /*$$$$$$$$$$$$$$$$$$$$$$$$Make sure your final output from the device is stored in h_ans.$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$*/
    std::chrono::duration<double> elapsed1 = end - start;
    /**
     * 
     * DO NOT CHANGE ANYTHING BELOW THIS LINE
     * 
    */


    
    std::ofstream file("cuda.out");
    if (file.is_open()) {
        for (long int i = 0; i < m; i++) {
            for (long int j = 0; j < n; j++) {
                file << h_ans[i * n + j] << " ";
            }
            file << "\n";
        }
        file.close();
    } else {
        std::cout << "Unable to open file";
    }

    std::ofstream file2("cuda_timing.out");
    if(file2.is_open()) {
        file2 << elapsed1.count() << "\n";
        file2.close();
    } else {
        std::cout << "Unable to open file";
    }

    return 0;
}
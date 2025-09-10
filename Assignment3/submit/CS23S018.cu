// ver 2
/*
	CS 6023 Assignment 3. 
	Do not make any changes to the boiler plate code or the other files in the folder.
	Use cudaFree to deallocate any memory not in usage.
	Optimize as much as possible.
*/

#include "SceneNode.h"
#include <queue>
#include "Renderer.h"
#include <stdio.h>
#include <string.h>
#include <cuda.h>
#include <chrono>


void readFile (const char *fileName, std::vector<SceneNode*> &scenes, std::vector<std::vector<int> > &edges, std::vector<std::vector<int> > &translations, int &frameSizeX, int &frameSizeY) {
	/* Function for parsing input file*/

	FILE *inputFile = NULL;
	// Read the file for input. 
	if ((inputFile = fopen (fileName, "r")) == NULL) {
		printf ("Failed at opening the file %s\n", fileName) ;
		return ;
	}

	// Input the header information.
	int numMeshes ;
	fscanf (inputFile, "%d", &numMeshes) ;
	fscanf (inputFile, "%d %d", &frameSizeX, &frameSizeY) ;
	

	// Input all meshes and store them inside a vector.
	int meshX, meshY ;
	int globalPositionX, globalPositionY; // top left corner of the matrix.
	int opacity ;
	int* currMesh ;
	for (int i=0; i<numMeshes; i++) {
		fscanf (inputFile, "%d %d", &meshX, &meshY) ;
		fscanf (inputFile, "%d %d", &globalPositionX, &globalPositionY) ;
		fscanf (inputFile, "%d", &opacity) ;
		currMesh = (int*) malloc (sizeof (int) * meshX * meshY) ;
		for (int j=0; j<meshX; j++) {
			for (int k=0; k<meshY; k++) {
				fscanf (inputFile, "%d", &currMesh[j*meshY+k]) ;
			}
		}
		//Create a Scene out of the mesh.
		SceneNode* scene = new SceneNode (i, currMesh, meshX, meshY, globalPositionX, globalPositionY, opacity) ; 
		scenes.push_back (scene) ;
	}

	// Input all relations and store them in edges.
	int relations;
	fscanf (inputFile, "%d", &relations) ;
	int u, v ; 
	for (int i=0; i<relations; i++) {
		fscanf (inputFile, "%d %d", &u, &v) ;
		edges.push_back ({u,v}) ;
	}

	// Input all translations.
	int numTranslations ;
	fscanf (inputFile, "%d", &numTranslations) ;
	std::vector<int> command (3, 0) ;
	for (int i=0; i<numTranslations; i++) {
		fscanf (inputFile, "%d %d %d", &command[0], &command[1], &command[2]) ;
		translations.push_back (command) ;
	}
}


void writeFile (const char* outputFileName, int *hFinalPng, int frameSizeX, int frameSizeY) {
	/* Function for writing the final png into a file.*/
	FILE *outputFile = NULL; 
	if ((outputFile = fopen (outputFileName, "w")) == NULL) {
		printf ("Failed while opening output file\n") ;
	}
	
	for (int i=0; i<frameSizeX; i++) {
		for (int j=0; j<frameSizeY; j++) {
			fprintf (outputFile, "%d ", hFinalPng[i*frameSizeY+j]) ;
		}
		fprintf (outputFile, "\n") ;
	}
}

__device__ void dfs(int V, int E, int node, int dx, int dy, int *offset, int *csr, int start, int end, int *globalCoordinatesX, int *globalCoordinatesY){
    // translate
	atomicAdd(&globalCoordinatesX[node], dx);
	atomicAdd(&globalCoordinatesY[node], dy);    
    int nextNode, nextStart, nextEnd;
	for(int i = start; i < end; i++){
		// recurse
        nextNode = csr[i];
        nextStart = offset[nextNode];
        if (nextNode + 1 < V) { nextEnd = offset[nextNode + 1]; } else { nextEnd = E; }
		dfs(V, E, nextNode, dx, dy, offset, csr, nextStart, nextEnd, globalCoordinatesX, globalCoordinatesY);
	}
    
}

__global__ void translate(int V, int E, int *offset, int *csr, int *opacity, 
                            int *globalCoordinatesX, int *globalCoordinatesY, 
                            int *frameSizeX, int *frameSizeY, 
                            int *n, int *c, int *a, int numTranslations){
	long int threadId = blockIdx.x*1024 + threadIdx.x;

	if(threadId < numTranslations){
		int currNode = n[threadId];
		int dx = 0; int dy = 0;
    
        switch (c[threadId])
		{
		case 0: // up
			dx = -a[threadId];
			break;
		case 1: // down
			dx = a[threadId];
			break;
		case 2: // left
			dy = -a[threadId];
			break;
		case 3: // right
			dy = a[threadId];
			break;
		}

		int start = offset[currNode]; int end; 

		if (currNode + 1 < V) { end = offset[currNode + 1]; } 
        else { end = E; }
        
		dfs(V, E, currNode, dx, dy, offset, csr, start, end, globalCoordinatesX, globalCoordinatesY);
	}
}

__global__ void kernel(long int V, int E, int *opacity, int *frame, 
                            int *globalCoordinatesX, int *globalCoordinatesY, 
                            int *frameSizeX, int *frameSizeY, 
                            int outSizeX, int outSizeY){
    long int threadId = blockIdx.x*1024 + threadIdx.x;
    
    if(threadId < outSizeX*outSizeY){
        long int pixelX = threadId / outSizeY;
        long int pixelY = threadId % outSizeY;
        long int maxOpacity, currOpacity;
        maxOpacity = -1;
        
        for(long int i = 0; i < V; i++){
            long int SX, SY, EX, EY;
            SX = globalCoordinatesX[i];
            SY = globalCoordinatesY[i];
            EX = SX + frameSizeX[i] - 1;
            EY = SY + frameSizeY[i] - 1;
            if(SX <= pixelX && pixelX <= EX && SY <= pixelY && pixelY <= EY){
                currOpacity = opacity[i];
                if(currOpacity > maxOpacity){
                    maxOpacity = currOpacity;
                    frame[threadId] = i;
                }
            }
        }
        if(maxOpacity == -1){
            frame[threadId] = -1;
        }
    }
    
}

__global__ void updatePng(int V, int **meshAddrs, int *frame, int *globalCoordinatesX, int *globalCoordinatesY, int *frameSizeX, int *frameSizeY, int outSizeX, int outSizeY, int pixels){
    long int threadId = blockIdx.x*1024 + threadIdx.x;
    long int node; long int nodePixel;
    
    if(threadId < pixels){
        long int pixelX = threadId / outSizeY;
        long int pixelY = threadId % outSizeY;
        node = frame[threadId];
        if(node == -1){
            frame[threadId] = 0;
        } else {
            nodePixel = meshAddrs[node][(pixelX - globalCoordinatesX[node]) * frameSizeY[node] + (pixelY - globalCoordinatesY[node])];
            frame[threadId] = nodePixel;
        }    
    }
}

int main (int argc, char **argv) {
	
	// Read the scenes into memory from File.
	const char *inputFileName = argv[1] ;
	int* hFinalPng ; 

	int frameSizeX, frameSizeY ;
	std::vector<SceneNode*> scenes ;
	std::vector<std::vector<int> > edges ;
	std::vector<std::vector<int> > translations ;
	readFile (inputFileName, scenes, edges, translations, frameSizeX, frameSizeY) ;
	hFinalPng = (int*) malloc (sizeof (int) * frameSizeX * frameSizeY) ;
	
	// Make the scene graph from the matrices.
    Renderer* scene = new Renderer(scenes, edges) ;

	// Basic information.
	int V = scenes.size () ;
	int E = edges.size () ;
	int numTranslations = translations.size () ;

	// Convert the scene graph into a csr.
	scene->make_csr () ; // Returns the Compressed Sparse Row representation for the graph.
	int *hOffset = scene->get_h_offset () ;  
	int *hCsr = scene->get_h_csr () ;
	int *hOpacity = scene->get_opacity () ; // hOpacity[vertexNumber] contains opacity of vertex vertexNumber.
	int **hMesh = scene->get_mesh_csr () ; // hMesh[vertexNumber] contains the mesh attached to vertex vertexNumber.
	int *hGlobalCoordinatesX = scene->getGlobalCoordinatesX () ; // hGlobalCoordinatesX[vertexNumber] contains the X coordinate of the vertex vertexNumber.
	int *hGlobalCoordinatesY = scene->getGlobalCoordinatesY () ; // hGlobalCoordinatesY[vertexNumber] contains the Y coordinate of the vertex vertexNumber.
	int *hFrameSizeX = scene->getFrameSizeX () ; // hFrameSizeX[vertexNumber] contains the vertical size of the mesh attached to vertex vertexNumber.
	int *hFrameSizeY = scene->getFrameSizeY () ; // hFrameSizeY[vertexNumber] contains the horizontal size of the mesh attached to vertex vertexNumber.

	auto start = std::chrono::high_resolution_clock::now () ;


	// Code begins here.
	// Do not change anything above this comment.
    
//*********************************************************************************************************// 
    
    int *dOffset, *dCsr, *dOpacity, *dGlobalCoordinatesX, *dGlobalCoordinatesY, *dFrameSizeX, *dFrameSizeY;
    
    cudaMalloc(&dOffset, sizeof(int) * V);
    cudaMalloc(&dCsr, sizeof(int) * E);
    cudaMalloc(&dOpacity, sizeof(int) * V);
    cudaMalloc(&dGlobalCoordinatesX, sizeof(int) * V);
    cudaMalloc(&dGlobalCoordinatesY, sizeof(int) * V);
    cudaMalloc(&dFrameSizeX, sizeof(int) * V);
    cudaMalloc(&dFrameSizeY, sizeof(int) * V);
    
    cudaMemcpy(dOffset, hOffset, sizeof(int) * V, cudaMemcpyHostToDevice);
    cudaMemcpy(dCsr, hCsr, sizeof(int) * E, cudaMemcpyHostToDevice);
    cudaMemcpy(dOpacity, hOpacity, sizeof(int) * V, cudaMemcpyHostToDevice);
    cudaMemcpy(dGlobalCoordinatesX, hGlobalCoordinatesX, sizeof(int) * V, cudaMemcpyHostToDevice);
    cudaMemcpy(dGlobalCoordinatesY, hGlobalCoordinatesY, sizeof(int) * V, cudaMemcpyHostToDevice);
    cudaMemcpy(dFrameSizeX, hFrameSizeX, sizeof(int) * V, cudaMemcpyHostToDevice);
    cudaMemcpy(dFrameSizeY, hFrameSizeY, sizeof(int) * V, cudaMemcpyHostToDevice);
    
    int *nodes = (int *) malloc(sizeof(int)*numTranslations);
	int *commands = (int *) malloc(sizeof(int)*numTranslations);
	int *amount = (int *) malloc(sizeof(int)*numTranslations);

	for(int i = 0; i < numTranslations; i++){
		nodes[i] = translations[i][0];
		commands[i] = translations[i][1];
		amount[i] = translations[i][2];
	}

	int *d_nodes, *d_commands, *d_amount;
	
	cudaMalloc(&d_nodes, sizeof(int)*numTranslations);
	cudaMalloc(&d_commands, sizeof(int)*numTranslations);
	cudaMalloc(&d_amount, sizeof(int)*numTranslations);

	cudaMemcpy(d_nodes, nodes, sizeof(int)*numTranslations, cudaMemcpyHostToDevice);
	cudaMemcpy(d_commands, commands, sizeof(int)*numTranslations, cudaMemcpyHostToDevice);
	cudaMemcpy(d_amount, amount, sizeof(int)*numTranslations, cudaMemcpyHostToDevice);
    
    int threads = 1024;
    int blocks = ceil(float(numTranslations)/1024);
    
   	translate<<<blocks, threads>>>(V, E, dOffset, dCsr, dOpacity, dGlobalCoordinatesX, dGlobalCoordinatesY, 
                                    dFrameSizeX, dFrameSizeY, d_nodes, d_commands, d_amount, numTranslations);
    cudaDeviceSynchronize();

    cudaMemcpy(hGlobalCoordinatesX, dGlobalCoordinatesX, sizeof(int)*V, cudaMemcpyDeviceToHost);
    cudaMemcpy(hGlobalCoordinatesY, dGlobalCoordinatesY, sizeof(int)*V, cudaMemcpyDeviceToHost); 

    cudaFree(dOffset); cudaFree(dCsr); cudaFree(d_nodes); cudaFree(d_commands); cudaFree(d_amount);

    int pixels = frameSizeX*frameSizeY;
    blocks = ceil(float(pixels)/1024);

    int *dframe;
    cudaMalloc(&dframe, sizeof(int)*pixels);

    kernel<<<blocks, threads>>>(V, E, dOpacity, dframe, dGlobalCoordinatesX, dGlobalCoordinatesY, 
                                dFrameSizeX, dFrameSizeY, frameSizeX, frameSizeY);
       
    cudaDeviceSynchronize();

    // ---------------------------------------------------------UPDATE-----------------------------//    
    int *hMeshAddr[V];
    int **dMeshAddr;
    
    for(int i = 0; i < V; i++){
        cudaError_t err = cudaMalloc(&hMeshAddr[i], sizeof(int) * hFrameSizeX[i] * hFrameSizeY[i]);
    }
    
    for(int i = 0; i < V; i++){
        cudaError_t err = cudaMemcpy(hMeshAddr[i], hMesh[i], sizeof(int) * hFrameSizeX[i] * hFrameSizeY[i], cudaMemcpyHostToDevice);
    }
    
    cudaMalloc(&dMeshAddr, sizeof(int *) * V);
    cudaMemcpy(dMeshAddr, hMeshAddr, sizeof(int *) * V, cudaMemcpyHostToDevice);
    
    updatePng<<<blocks,threads>>>(V, dMeshAddr, dframe, dGlobalCoordinatesX, dGlobalCoordinatesY, dFrameSizeX, dFrameSizeY, frameSizeX, frameSizeY, pixels);
    cudaDeviceSynchronize();
    
    cudaMemcpy(hFinalPng, dframe, sizeof(int)*pixels, cudaMemcpyDeviceToHost);

    // ---------------------------------------------------------UPDATE-----------------------------//
    
//*********************************************************************************************************//

	// Do not change anything below this comment.
	// Code ends here.

	auto end  = std::chrono::high_resolution_clock::now () ;

	std::chrono::duration<double, std::micro> timeTaken = end-start;

	printf ("execution time : %f\n", timeTaken) ;
	// Write output matrix to file.
	const char *outputFileName = argv[2] ;
	writeFile (outputFileName, hFinalPng, frameSizeX, frameSizeY) ;	

}
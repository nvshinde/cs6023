nvcc -std=c++17 -I /usr/local/cuda-12.1/include -L /usr/local/cuda-12.1/lib64 -c SceneNode.cc -o SceneNode.o     
nvcc -std=c++17 -I /usr/local/cuda-12.1/include -L /usr/local/cuda-12.1/lib64 -c Renderer.cc -o Renderer.o
nvcc -std=c++17 -I /usr/local/cuda-12.1/include -L /usr/local/cuda-12.1/lib64 SceneNode.o Renderer.o main.cu -o main.out
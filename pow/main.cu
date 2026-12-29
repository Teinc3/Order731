#include <stdint.h>
#include <iterator>
#include <cuda_runtime.h>


constexpr size_t BLOCK_SIZE = 256;
constexpr uint32_t BASE_TASK_BITS = 16;


struct Request {
    uint32_t req_id, bits, seedA, seedB, targetHash;
};

struct ChunkMeta {
   uint32_t req_id, offset; 
};

struct Response {
    uint32_t req_id, preimage;
};

struct ChunkMeta {
    uint32_t req_idx, offset;
};



__global__ void findPreImage(
    const Request *requests, const ChunkMeta *chunks, uint32_t *d_out
) {
    // blockIdx.x: number of blockDim.x offsets 
    // blockIdx.y: chunkIdx
    ChunkMeta chunk = chunks[blockIdx.y];
    uint32_t idx = threadIdx.x + blockDim.x * blockIdx.x + (chunk.offset << BASE_TASK_BITS);
    Request request = requests[chunk.req_idx];

    if (idx >= (1u << request.bits))
    {
        return;
    }

    uint32_t tempL, tempU, hash;
    tempL = request.seedA + idx;
    tempU = request.seedB + idx;
    hash = (tempL + tempU) & 0x7FFFFFFFu;

    for (int round = 1; round <= 16; round++)
    {
        hash ^= hash >> round;
        hash >>= 1 + (tempL & 3);
        hash = (hash * (7 + ((tempL | tempU) & 1023))) & 1073741823;
        hash += tempU & 65535;
        tempL >>= 1 + (hash & 1);
        tempU >>= 1 + (tempL & 1);
    }

    if ((hash & 1073741823) == request.targetHash)
    {
        atomicMin(&d_out[chunk.req_idx], idx);
    }
}


__host__ int main(int argc, char **argv)
{
    return 0;
}

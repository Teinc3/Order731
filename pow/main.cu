#include <condition_variable>
#include <cuda_runtime.h>
#include <mutex>
#include <stdio.h>
#include <stdint.h>
#include <thread>
#include <vector>

#ifdef _WIN32
    #include <fcntl.h>
    #include <io.h>
#endif


constexpr size_t BLOCK_SIZE = 256;
constexpr uint32_t BASE_TASK_BITS = 16;
constexpr uint32_t MAX_BITLENGTH = 30;

const uint32_t BLOCKS_PER_CHUNK = (1u << BASE_TASK_BITS) / BLOCK_SIZE;
const uint32_t MAX_CHUNKS_BATCH = 1u << (MAX_BITLENGTH - BASE_TASK_BITS);


struct Request {
    uint32_t req_id, bits, seedA, seedB, targetHash;
};

struct Response {
    uint32_t req_id, preimage;
};

struct ChunkMeta {
    uint32_t req_idx, offset;
};


static std::mutex mtx;
static std::condition_variable cv;
static std::vector<Request> q;
static bool eof_recv = false;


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


__host__ void stdin_reader()
{
    Request request;
    while (fread(&request, sizeof(Request), 1, stdin) == 1)
    {
        {
            std::lock_guard<std::mutex> lk(mtx);
            q.push_back(request);
        }
        cv.notify_one();
    }
    // EOF
    {
        std::lock_guard<std::mutex> lk(mtx);
        eof_recv = true;
    }
    cv.notify_one();
}

__host__ int main(void)
{
    if (
        _setmode(_fileno(stdin), _O_BINARY) == -1
        || _setmode(_fileno(stdout), _O_BINARY) == -1
    )
    {
        fprintf(stderr, "Failed to set stdio to binary.");
        return 1;
    }

    int deviceCount;
    cudaError_t err = cudaGetDeviceCount(&deviceCount);

    if (err != cudaSuccess || deviceCount <= 0)
    {
        fprintf(stderr, "No CUDA devices detected.");
        return 1;
    }

    int device = 0;
    cudaSetDevice(device);

    // Malloc
    size_t res_size = MAX_CHUNKS_BATCH * sizeof(uint32_t);
    size_t req_size = MAX_CHUNKS_BATCH * sizeof(Request);
    size_t resp_size = MAX_CHUNKS_BATCH * sizeof(Response);
    size_t cnk_size = MAX_CHUNKS_BATCH * sizeof(ChunkMeta);

    Request *d_req;
    uint32_t *h_res, *d_res;
    Response *h_resp;
    ChunkMeta *h_cnk, *d_cnk;
    std::vector<Request> h_req;

    h_res = (uint32_t*)malloc(res_size);
    h_resp = (Response*)malloc(resp_size);
    h_cnk = (ChunkMeta*)malloc(cnk_size);

    cudaMalloc(&d_req, req_size);
    cudaMalloc(&d_res, res_size);
    cudaMalloc(&d_cnk, cnk_size);

    std::thread reader(stdin_reader);

    while (true)
    {
        std::unique_lock<std::mutex> lk(mtx);
        cv.wait(lk, []
        {
            return !q.empty() || eof_recv;
        });

        if (q.empty() && eof_recv)
        {
            break;
        }

        h_req.swap(q);
        lk.unlock();

        // Process current batch
        uint32_t reqIdx = 0;
        while (reqIdx < h_req.size()) 
        {
            uint32_t reqCount = 0, chunkCount = 0, reqOffset = reqIdx;
            // Chunk requests
            while (reqIdx < h_req.size())
            {
                Request req = h_req[reqIdx];
                if (req.bits > MAX_BITLENGTH)
                {
                    Response tempResp { req.req_id, 0 };
                    if (reqCount > 0)
                    {
                        break; // Skip, Dispatches non-broken requests to kernel
                    }

                    // Otherwise restart from new base and buffer, no flush
                    fwrite(&tempResp, sizeof(Response), 1, stdout);
                    reqIdx++;
                    reqOffset = reqIdx;
                    continue;
                }

                uint32_t reqChunks = 1u << (
                    req.bits >= BASE_TASK_BITS ? req.bits - BASE_TASK_BITS : 0
                );
                if (reqChunks + chunkCount > MAX_CHUNKS_BATCH)
                {
                    break;
                }

                // Allocate reqChunks 
                for (uint32_t offset = 0; offset < reqChunks; ++offset)
                {
                    h_cnk[chunkCount + offset] = ChunkMeta{reqCount, offset};
                }

                chunkCount += reqChunks;
                reqIdx++;
                reqCount++;
            }

            if (reqCount == 0)
            {
                continue; // Bad request - goes to outer loop
            }

            // Spinup Kernel
            size_t reqSize = reqCount * sizeof(Request);
            size_t chunkSize = chunkCount * sizeof(ChunkMeta);
            size_t resSize = reqCount * sizeof(uint32_t);

            cudaMemcpy(d_req, h_req.data() + reqOffset, reqSize, cudaMemcpyHostToDevice);
            cudaMemcpy(d_cnk, h_cnk, chunkSize, cudaMemcpyHostToDevice);
            cudaMemset(d_res, 0xFFFFFFFFu, resSize);

            dim3 gridDims = dim3(BLOCKS_PER_CHUNK, chunkCount);
            findPreImage<<<gridDims, BLOCK_SIZE>>>(d_req, d_cnk, d_res);

            cudaMemcpy(h_res, d_res, resSize, cudaMemcpyDeviceToHost);

            // Coalesce responses, and output.
            for (uint32_t i = 0; i < reqCount; i++)
            {
                uint32_t req_id = h_req[i + reqOffset].req_id;
                uint32_t preimage = h_res[i] == 0xFFFFFFFFu ? 0u : h_res[i];
                h_resp[i] = Response{req_id, preimage};
            }

            fwrite(h_resp, sizeof(Response), reqCount, stdout);
            fflush(stdout);
        }

        // Wipe array and flush
        h_req.clear();
        fflush(stdout);
    }

    // Cleanup & Free
    reader.join();

    cudaFree(d_req);
    cudaFree(d_res);
    cudaFree(d_cnk);

    // h_req cleans up itself
    free(h_resp);
    free(h_res);
    free(h_cnk);

    return 0;
}

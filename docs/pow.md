# Proof of Work (POW) Module
The POW module is written in C++/CUDA for parallelisation of the preimage
bruteforce algorithm.

## Internal Architecture
```mermaid
flowchart TD
    STDIN["STDIN: binary 20B Request stream"] --> Reader

    subgraph ReaderThread["Reader Thread (stdin_reader)"]
        Reader["fread 20B Request"] --> Push["Lock mtx, push to q, notify cv"]
    end

    Push --> Queue[("Shared Queue q (mtx + cv + eof)")]
    Queue --> Wait

    subgraph MainThread["Main Thread (Batch + GPU + Writer)"]
        Wait["Wait cv, swap q into h_req"] --> Slice["Slice batch and chunk along grid.y"]
        Slice --> H2D["cudaMemcpy H2D and cudaMemset d_out = 0xFF"]
        D2H["cudaMemcpy D2H into h_res"] --> Post["Map 0xFFFFFFFF to 0, pack 8B Responses"]
        Post --> Write["fwrite batch and fflush"]
    end

    subgraph GPU["CUDA Device"]
        Kernel["findPreImage (256 threads per block)"] --> Atomic["On match: atomicMin on d_out"]
    end

    H2D --> Kernel
    Atomic --> D2H
    Write --> STDOUT["STDOUT: binary 8B Response stream"]
```

### Threads
The module consists of two threads, one looping reads from STDIN and dispatching
results to the queue, and the main thread that reads from the queue, chunks
requests and dispatches them to the kernel, atomicMins the results and writes
them to STDOUT.

### Chunking
The blockSize is set to 2^8 = 256 threads arranged in a 1D pattern. By default,
a 2^16 searchspace allocates 2^8 = 256 blocks along gridSize.x as one batch.
For a 2^19 searchspace, the chunking algorithm breaks it into 2^(19-16) = 8
separate batches alongs gridSize.y.

### Kernel
`findPreImage` implements a replica of the `bruteForceFindPreimage` in
`HashGenerator.js` with the outerloop parallelised per thread.

In JavaScript, the operator `>>>=` ressembles an unsigned right shift.
As none of the bits we read from experience integer-32 overflow, we use unsigned
int-32 in the kernel implementation. 

## API
See [api.md](/docs/api.md#pow-module) for payload and buffer size specification.

## Expected Searchspace
- On connection, the required bitLength is 16.
- On heartbeat (keepAlive), the required bitLength is 19.

## Throughput Results
### Hardware Specification
- CPU: AMD Ryzen 7 5800X, 16-process Node.js v24.11.1 running `ref/HashGenerator.js`
- NVIDIA GeForce RTX 3070 prewarmed, `build/pow.exe` over binary STDIO

### Results
| Workload | Total Search Space | Node.js (16) | CUDA PoW | Speedup | GPU Throughput |
|---|---|---|---|---|---|
| 64 × 30-bit | 68,719,476,736 | 129,982.9 ms (0.49 solves/s, 213.92 MHz) | 3,244.9 ms (19.7 solves/s) | 40.1x | 21.18 GHz |
| 5000 × 19-bit | 2,621,440,000 | 6,099.3 ms (819.77 solves/s, 218.04 MHz) | 382.8 ms* (13,063.3 solves/s) | 15.9x* | 6.85 GHz* |
| 4500 × 16-bit + 500 × 19-bit (mixed) | 557,056,000 | 1,317.8 ms (3,794.09 solves/s, 208.01 MHz) | 33.6 ms (148,590.2 solves/s) | 39.2x | 16.55 GHz |

### Notes
- 100% preimage match across all 10,064 requests.
- JS exits early on the first matching candidate (~50% of search space scanned on average, Poisson Distribution with lambda = 2^(bits-30)), while GPU always scans the full space and tiebreaks via `atomicMin` to prevent warp divergence. Raw speedup is roughly 2× wall-time speedup (~99× faster than 16 CPU threads at steady state, `21.18 GHz` vs `214 MHz`).
- `5000 x 19-bit` hit a one-off ~250 ms latency dip, an earlier burst with 2500 challenges ran in `66.8 ms` (`19.62 GHz`).

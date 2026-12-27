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

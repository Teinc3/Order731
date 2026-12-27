# API Specification

## POW Module
Communicates via STDIO in binary.

### Payload Structure
```cpp
struct Request { // 20B
    uint32_t req_id, bits, seedA, seedB, targetHash;
};

struct Response { // 8B
    uint32_t req_id, preimage;
};
```

### Buffer Size
TBD

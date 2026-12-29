NVCC ?= nvcc
ARCH ?= native
NVCCFLAGS := -O3 -std=c++17 -arch=$(ARCH)

ifeq ($(OS),Windows_NT)
SHELL := cmd.exe
POW_BIN := build/pow.exe
MKDIR := if not exist build mkdir build
RM := if exist build rmdir /s /q build
else
POW_BIN := build/pow
MKDIR := mkdir -p build
RM := rm -rf build
NVCCFLAGS += -Xcompiler -pthread
endif

.PHONY: all pow clean

all: pow

pow: $(POW_BIN)

$(POW_BIN): pow/main.cu
	$(MKDIR)
	$(NVCC) $(NVCCFLAGS) pow/main.cu -o $(POW_BIN)

clean:
	$(RM)

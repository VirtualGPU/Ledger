CUDA ?= /usr/local/cuda
CUPTI_INC ?= $(firstword $(wildcard $(CUDA)/extras/CUPTI/include $(CUDA)/targets/*/include))
CUPTI_LIB ?= $(firstword $(wildcard $(CUDA)/extras/CUPTI/lib64 $(CUDA)/targets/*/lib))

# Link both libraries by file name. A pip-installed CUDA ships libcupti.so.<N> without the libcupti.so
# that -lcupti looks for, and a container gets the driver's libcuda.so.1 without a libcuda.so.
CUPTI_SO ?= $(firstword $(wildcard $(CUPTI_LIB)/libcupti.so $(CUPTI_LIB)/libcupti.so.*))
CUDA_SO ?= $(firstword $(wildcard $(CUDA)/lib64/stubs/libcuda.so $(CUDA)/targets/*/lib/stubs/libcuda.so) -l:libcuda.so.1)

libledger.so: ledger_cupti.cc
	$(CXX) -O2 -std=c++17 -shared -fPIC -o $@ $< -I$(CUDA)/include -I$(CUPTI_INC) \
		-L$(CUDA)/lib64 -Wl,-rpath,$(CUPTI_LIB) $(CUPTI_SO) $(CUDA_SO) -ldl

clean:
	rm -f libledger.so

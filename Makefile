CXX := clang++
FLAGS := -std=c++20 -O3 -Wall -Wextra -Werror -fPIC -shared
UNAME := $(shell uname -s)
ifeq ($(UNAME),Darwin)
SUFFIX := dylib
METAL := build/metal.dylib
else
SUFFIX := so
endif

.PHONY: all test clean
all: build/cpu.$(SUFFIX) $(METAL)
build:
	mkdir -p build
build/cpu.$(SUFFIX): tensor_compiler/runtime/cpu_runtime.cpp | build
	$(CXX) $(FLAGS) $< -o $@
build/metal.dylib: tensor_compiler/runtime/metal_runtime.mm | build
	$(CXX) $(FLAGS) -fobjc-arc $< -framework Metal -framework Foundation -o $@
test: all
	python3 -m pytest -q
clean:
	rm -rf build

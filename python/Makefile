# Build the SAM Python extension (sam.so from pysam.cpp).
#
# Dependency paths come from config/config.generated.mk (written by `make config`).
# Build from the SAM root with: make python (or: make python PYTHON=/path/to/python).

SAM_ROOT ?= $(abspath $(CURDIR)/..)
CONFIG_DIR ?= $(SAM_ROOT)/config

include $(CONFIG_DIR)/config.mk
include $(CONFIG_DIR)/make.d/pretty.mk

# The interpreter you will `import sam` from (must have pybind11 installed).
# Override with `make PYTHON=/path/to/python`.
PYTHON ?= $(shell \
  best=""; fb=""; \
  for p in "$$CONDA_PREFIX/bin/python3" python3 "$$HOME/miniforge3/bin/python3" \
           python3.14 python3.13 python3.12 python3.11 python3.10; do \
    command -v "$$p" >/dev/null 2>&1 || continue; \
    "$$p" -c 'import pybind11' >/dev/null 2>&1 || continue; \
    [ -z "$$fb" ] && fb="$$p"; \
    if "$$p" -c 'import ipykernel' >/dev/null 2>&1; then best="$$p"; break; fi; \
  done; \
  echo "$${best:-$${fb:-python3}}")
$(info [python] building for PYTHON=$(PYTHON))
PYBIND_INCLUDES := $(shell $(PYTHON) -m pybind11 --includes)
ifeq ($(strip $(PYBIND_INCLUDES)),)
$(warning PYTHON=$(PYTHON) has no pybind11; pass 'make python PYTHON=/path/to/python' with an interpreter that has pybind11 (e.g. a conda env or venv).)
endif

# Python extension link flags (macOS resolves Python symbols at load time).
UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
SOFLAGS := -shared -undefined dynamic_lookup
else
SOFLAGS := -shared
endif

# Header dependency tracking
DEPFLAGS := -MMD -MP -MF sam.d -MT sam.so

.PHONY: all clean
all: sam.so

sam.so: pysam.cpp $(SAM_LIB)
	$(call pretty_print,CXX,$@)
	$(Q)$(CXX) $(CXXFLAGS) $(DEPFLAGS) $(PYBIND_INCLUDES) $(SOFLAGS) $< -o $@ $(SAM_LIB) $(LDFLAGS)

-include sam.d

clean:
	rm -f sam.so sam.d

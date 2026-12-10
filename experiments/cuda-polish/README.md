# CUDA kernel, profiling and final-reduction experiment

`baseline/` contains the CUDA source/header snapshot from commit e049218,
before these changes. It is compiled separately so every comparison includes
the actual previous implementation, not just a switch inside the new version.

Build: `bash scripts/build-cuda-polish.sh` on the Polus frontend.
Run: `bsub < scripts/polus-cuda-polish.lsf` through LSF.

The first phase varies BX/DEPTH, CUDA event allocation, and final reduction
independently. The second phase confirms the selected shape combined with
preallocated events and GPU reduction against the previous implementation.
All reported configurations retain per-step analytic and modal error checks.

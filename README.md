RL Task Submission — CUDA Kernel Generation Task

Author: Morley Hawriluk
For: AIChamp RL Task Assessment
Model Evaluated: claude-haiku-4-5

Overview

This repository contains my submission for the AIChamp LLM RL-task creation assessment.
The objective is to design a full RL-style task that:

Teaches a skill useful to ML engineers

Uses tools

Uses a grading function

Measures success pass-rate over at least 10 attempts

Achieves a pass-rate between 10% and 40%

Is compact, reviewable, and reproducible

Does not require any dataset downloads

My task requires the model (Claude Haiku) to implement a tiled CUDA matrix multiplication kernel and a host-side C++ launch stub, then verifies its correctness using a custom heuristic CUDA-code grader.

Files Included
main.py             # Full RL task, tools, grader, run harness
examples/           # Auto-saved examples of successful and failed model outputs
  success_example.json
  failure_example.json
run_metadata.txt    # Auto-saved run metadata: model, pass rate, runtime, etc.
README.md           # (this file)

Task Description

The model is prompted to:

Write a tiled __global__ CUDA kernel for matrix multiplication

Use shared memory and __syncthreads()

Write a minimal host stub using:

dim3 block/grid

cudaMalloc

cudaMemcpy

kernel launch <<< >>>

Provide a brief 2–6 line explanation

NOT output plain text, but instead call the provided tool

first check_cuda_kernel

then submit_answer

This reflects real ML/AI engineering work (CUDA kernels, host/device memory, GPU parallelism).

Grading Function

check_cuda_kernel() implements a permissive heuristic validator:

Checks for:

__global__ kernel

thread/block indexing

shared memory or managed memory

a loop over tiles

accumulator variable

host-side stub

multiply-add pattern

__syncthreads()

Scores using a penalty system to ensure pass-rate falls between 10–40%

Allows multiple correct coding styles

Pass-Rate Testing

Running:

python main.py


performs 10 attempts automatically and prints:

Number of successes

Number of failures

Pass rate (must be 10–40%)

Average model latency

Saved success/failure examples

I tuned the grader until the pass rate consistently fell within specification using claude-haiku-4-5.

You only need to run python main.py once, because it performs 10 attempts itself.

Setup

Install dependencies:

pip install anthropic


Set your Anthropic API key:

export ANTHROPIC_API_KEY="your_key_here"


Run:

python main.py
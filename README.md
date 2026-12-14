# FPGA-Based Real-Time Medical Image Enhancement

Real-time enhancement of 1024×1024 chest X-rays on a **PYNQ-Z2 (Zynq-7000 XC7Z020)** FPGA board.
The pipeline (**Gaussian denoising → CLAHE → unsharp masking**) is written in C++ for **Vitis HLS**,
runs at **72.5 frames per second** on the board, and produces output that is **bit-exact** with a
Python software reference.

B.Tech minor project, Department of Electronics and Communication Engineering,
Punjab Engineering College (Deemed to be University), Chandigarh.

![Before and after enhancement on the PYNQ-Z2](results/board_v3_1024/board_xray_v3_1024_images.png)

## Key results

| Platform (1024×1024 X-ray) | Time per frame | Frames per second |
|---|---|---|
| **FPGA on PYNQ-Z2 (hardware time)** | **13.79 ms** | **72.5** |
| FPGA including Python buffer copies | 24.14 ms | 41.4 |
| ARM Cortex-A9 on the same board (OpenCV) | 182.32 ms | 5.5 |
| Laptop CPU, Intel Core i5-1135G7 (OpenCV) | 2.66 ms | 376 |

- **13.2× faster** than the board's ARM processor, and above the 30 fps of standard video
- **Bit-exact** with the software reference in C simulation (15/15 checks), C/RTL co-simulation and on the board, including a worst-case flat image
- Timing met at **100 MHz** (WNS +0.642 ns)
- Uses **16.0% of LUTs** (8,494), 20% of BRAM (28), 10.9% of DSP (24) and 9.8% of flip-flops of the XC7Z020
- Image quality on 10 NIH chest X-rays (noise σ = 8): denoising raises **PSNR by 6.59 dB** and **SSIM by 0.339**; the full pipeline raises global contrast and entropy

The full analysis is in the [project report](docs/Final_Report_Group12.pdf).

## Pipeline

| Stage | Parameters |
|---|---|
| Gaussian denoising | 5×5 kernel from [1 4 6 4 1]; weights sum to 256, so division is a shift |
| CLAHE | 4×4 tiles of 256×256 pixels, clip limit 2.0, bilinear blending of tile curves |
| Unsharp masking | output = image + 0.5 × (image − blurred) |

## Hardware design

- **Two fused passes over memory:** pass 1 blurs the image and builds 16 tile histograms; pass 2 applies CLAHE and unsharp masking
- **Two pixels per clock** (16-bit words), pipelined at an initiation interval of 1
- **Even/odd half-histograms** with a forwarding register, so two updates fit in one clock without counter overflow
- ARM controls the accelerator over AXI-Lite; three AXI master ports read and write DDR through the HP0 port

## Repository structure

```
├── xray/            Python package: pipeline (OpenCV + integer reference), metrics, I/O
├── app.py           Streamlit GUI
├── run_baseline*.py CPU timing baseline
├── evaluate.py      Image quality evaluation
├── tests/           Python tests
├── hls/             Vitis HLS design: xray_enhance.cpp, testbench, run_hls.tcl
├── board/           PYNQ overlay (.bit, .hwh) and the Jupyter notebook for the board
├── data/raw/        10 test chest X-rays from the NIH ChestX-ray dataset
├── results/         Golden images, board results, evaluation results
└── docs/            Report, presentation and tool reports (C sim, synthesis, co-simulation)
```

## How to run

**Software pipeline and GUI**
```bash
pip install -r requirements.txt
python run_baseline_1024.py      # CPU timing at 1024×1024
streamlit run app.py             # GUI
```

**HLS design** (AMD Vitis HLS)
```bash
cd hls
vitis_hls -f run_hls.tcl
```

**On the PYNQ-Z2 board**
1. Copy the `board` folder and an X-ray image to the board.
2. Open `xray_board_test.ipynb` in Jupyter on the board and run all cells.
3. The notebook loads the overlay, runs the accelerator, times it and compares the output with the golden image.

## Tools

Python (NumPy, OpenCV), Streamlit, AMD Vitis HLS and Vivado 2026.1, PYNQ 3.1.1.

## Dataset

Test images are from the NIH ChestX-ray dataset:
X. Wang et al., "ChestX-ray8: Hospital-scale chest X-ray database and benchmarks on weakly-supervised classification and localization of common thorax diseases," CVPR 2017.

## Team

- Ritika Sharma (24105131)
- Harshit Suthar (24105092)
- Mohit (24105102)

Supervisors: Prof. Neena Gupta and Dr. Lovepreet Singh, Department of ECE, PEC Chandigarh.

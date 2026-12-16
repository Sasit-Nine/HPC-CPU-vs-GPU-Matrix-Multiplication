# Lab 4: CUDA C++ Matrix Multiplication, CPU vs GPU

เปรียบเทียบการคูณเมทริกซ์ `C = A × B` ระหว่าง CPU (Sequential, Nested Loop 3 ชั้น) และ GPU (CUDA, 1 Thread ต่อ 1 สมาชิกผลลัพธ์)
โดยเปลี่ยนขนาดเมทริกซ์ (256, 512, 1024, 2048) และจำนวน Threads ต่อ Block (32 – 1024) แล้ววัดเวลา, Speedup และความถูกต้อง (Max Abs Error, RMSE)

## โครงสร้าง

```
.
├── src/
│   ├── cpu.cu                 # matrixMulCPU() + จับเวลาด้วย std::chrono
│   ├── gpu.cu                 # matrixMulGPU() kernel + จับเวลาด้วย CUDA Events
│   └── dataset_loader.cuh     # อ่านไฟล์ dataset .bin
├── datasets/                  # dataset_<N>.bin (A, B ชุดเดียวกันทุกการทดลอง)
├── tools/test_loader.cu       # ทดสอบว่าอ่าน dataset ได้ถูกต้อง
├── scripts/run_all.sh         # รันทุก Configuration หลายรอบ แล้วสรุปเวลาเป็น CSV
├── outputs/                   # ผลลัพธ์จากการรัน (ไม่ได้ commit ไฟล์ผลลัพธ์)
├── report/                    # รายงาน .docx และกราฟ
└── Makefile
```

## สิ่งที่ต้องมี

- NVIDIA GPU + driver (`nvidia-smi` ใช้งานได้)
- CUDA Toolkit (`nvcc`)
- Linux / WSL และ `make`

## เครื่องที่ใช้ทดลอง

| รายการ | ค่า |
|---|---|
| GPU | NVIDIA GeForce GTX 1080 Ti (Slurm partition `nvidia-gtx1080`) |
| Compute Capability | 6.1 |
| SMs | 28 |
| Max Threads per Block | 1024 |
| GPU Memory | 11,264 MiB |
| CUDA | Toolkit 12.4 (nvcc V12.4.131), Driver 550.163.01 |

## Build

```bash
make            # ได้ไฟล์ ./cpu และ ./gpu ที่ root ของโปรเจกต์
```

ถ้าไม่มี `make`:

```bash
nvcc -O2 -std=c++17 -o cpu src/cpu.cu
nvcc -O2 -std=c++17 -o gpu src/gpu.cu
```

## วิธีรัน

> ต้องรันจาก **root ของโปรเจกต์** เพราะโปรแกรมอ่าน `./datasets/` และเขียน `./outputs/` แบบ relative path

```bash
./cpu <N>                    # N = 256 | 512 | 1024 | 2048
./gpu <N> <threadsPerBlock>  # threadsPerBlock = 32 | 64 | 128 | 256 | 512 | 1024
```

ตัวอย่าง:

```bash
./cpu 1024
./gpu 1024 128
```

บนคลัสเตอร์ Slurm ต้องรันผ่าน `srun` เพราะ login node ไม่มี GPU:

```bash
srun -p nvidia-gtx1080 ./gpu 1024 128
srun -p nvidia-gtx1080 ./scripts/run_all.sh
```

แต่ละครั้งจะพิมพ์ Execution Time และเขียนเมทริกซ์ผลลัพธ์ลงไฟล์

| โปรแกรม | ไฟล์ผลลัพธ์ |
|---|---|
| CPU | `outputs/cpu_result_<N>.txt` |
| GPU | `outputs/gpu_result_<N>_threads_<T>.txt` |

บรรทัดแรกของไฟล์คือขนาดเมทริกซ์ บรรทัดที่สองคือเวลา (ms) ที่เหลือคือเมทริกซ์ C

### รันทุก Configuration ทีเดียว

```bash
make run-all                     # รันซ้ำ 5 รอบ เก็บที่ outputs/summary.csv
RUNS=3 SIZES="1024" ./scripts/run_all.sh    # กำหนดจำนวนรอบ / ขนาดเองได้
```

> ขนาด 2048 บน CPU ใช้เวลาประมาณ 40–80 วินาทีต่อรอบ

### ตรวจความถูกต้องของผลลัพธ์

```bash
python3 scripts/check_accuracy.py --csv outputs/accuracy.csv
```

ใช้ผล CPU เป็น Reference แล้วเทียบกับไฟล์ GPU ทุกไฟล์ (Max Abs Error, RMSE และจำนวนค่าที่ไม่ตรง)
และตรวจผล CPU ซ้ำกับ A × B ที่คำนวณใหม่จาก dataset ด้วย numpy ต้องติดตั้ง `numpy` ก่อน

### ทดสอบการอ่าน dataset

```bash
make test_loader
cd datasets && ../test_loader    # อ่าน dataset_256.bin แล้วพิมพ์ 10 ค่าแรกของ A และ B
```

## รูปแบบไฟล์ dataset

ไฟล์ `datasets/dataset_<N>.bin` เป็น binary (little-endian):

| ลำดับ | ชนิด | ขนาด |
|---|---|---|
| N | `int32` | 4 bytes |
| เมทริกซ์ A (row-major) | `int32[N*N]` | 4·N² bytes |
| เมทริกซ์ B (row-major) | `int32[N*N]` | 4·N² bytes |

## วิธีวัดเวลา

- **CPU**: เวลาเฉพาะ `matrixMulCPU()` (ไม่รวมการโหลดไฟล์)
- **GPU**: End-to-End วัดด้วย CUDA Events ครอบ `cudaMalloc` → `cudaMemcpy` H→D → kernel → `cudaMemcpy` D→H
- Speedup = T_CPU / T_GPU

## สรุปผล (N = 1024)

| Processing | Time (ms) | Speedup |
|---|---:|---:|
| CPU (เฉลี่ย 5 รอบ) | 5,210.99 | 1.00 |
| GPU 32 Threads | 11.47 | 454.41 |
| GPU 64 Threads | 10.44 | 498.92 |
| **GPU 128 Threads** | **10.17** | **512.20** |
| GPU 256 Threads | 15.11 | 344.94 |
| GPU 512 Threads | 10.78 | 483.38 |
| GPU 1024 Threads | 11.57 | 450.49 |

ผลลัพธ์ GPU ตรงกับ CPU ทุกตำแหน่ง (Max Abs Error = 0, RMSE = 0) เพราะใช้ `int32`
รายละเอียดและกราฟทั้งหมดอยู่ใน [`report/`](report/)

## ข้อควรรู้

- เวอร์ชันแรกของ `src/gpu.cu` ไม่ได้เรียก `cudaEventSynchronize(stop)` ก่อน `cudaEventElapsedTime()` บางครั้งจึงได้เวลาเป็น `0 ms`
  แก้แล้วในเวอร์ชันปัจจุบัน และรันใหม่เฉพาะ Configuration ที่ได้ 0 ms หรือยังไม่เคยรัน (ทำเครื่องหมาย † ไว้ในรายงาน)
- เวลา GPU ในรายงานวัดเพียงครั้งเดียวต่อ Configuration ถ้าต้องการค่าเฉลี่ยให้รัน `scripts/run_all.sh`

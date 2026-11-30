# Packed INT4 CUDA 커널 벤치마크

`packed_int4.py`는 를 더하기 전 행렬곱(GEMM)의 호출당 시간을 측정한다. 기본 모드에서는 가중치와 BF16 활성값을 모두 합성한다. --artifact를 지정하면 실제 GPTQ W4 가중치를 사용하며, 활성값은 같은 방식으로 합성한다. 기본 크기 `M=1, N=192, K=192`는 뇌 U-Net의 배치 1에서 두 번째 timestep 임베딩 선형층과 같다. 측정 범위는 bias를 더하기 전의 행렬곱이다. 같은 W4 가중치를 BF16 경로와 packed INT4 경로로 실행했을 때의 슬라이스당 전체 복원 시간은 `brain_packed_slice.py`에서 측정한다. 이 시간에는 coarse 100회, refine 20회와 마지막 SENSE DC가 포함된다.

CUDA를 지원하는 PyTorch 환경을 활성화한 뒤 저장소 루트에서 실행한다. 아래 명령의 `python`은 활성 환경의 인터프리터를 사용한다.

```bash
python benchmarks/packed_int4.py \
  --out "unet_gptq_runs/packed-kernel/linear-$(date +%Y%m%d-%H%M%S).json"
```

## 뇌 FLAIR 100k GPTQ 가중치로 실행

아래 명령은 기존 train 분할에서 보정용으로 지정한 검사 3개의 슬라이스 인덱스 8을 한 장씩 사용한다. 각 FP 원본의 coarse 100회와 refine 20회에서 모든 Conv2d·Linear 입력을 수집한다. Conv2d는 호출당 균일 간격으로 최대 64개 패치를 사용한다. 대칭 W4, 그룹 크기 64, block 크기 128, damping 0.01이며 bias와 정규화 파라미터는 FP로 보존한다. 기존 비교용 FP에서 저장한 실제 난수와 마스크를 W4 복원에 재사용한다.

```bash
trial=brain-data/local-100k
out="$trial/w4-g64-$(date +%Y%m%d-%H%M%S)"
for kind in model ema; do
  bash scratch/brain-data/local-100k/run.sh brain_w4 --weight-kind "$kind" --out "$out/$kind" || break
  bash scratch/brain-data/local-100k/run.sh brain_fp --weight-kind "$kind" --sampler coarse_refine \
    --w4-dir "$out/$kind" --noise-dir "$trial/recon/coarse-refine-fp-seed1" --out "$out/$kind/recon" || break
  python benchmarks/packed_int4.py \
    --artifact "scratch/$out/$kind" --out "scratch/$out/$kind/linear-speed.json" || break
  python benchmarks/packed_int4.py \
    --artifact "scratch/$out/$kind" --layer middle.blocks.0.conv2.weight --m 3200 \
    --out "scratch/$out/$kind/conv-gemm-speed.json" || break
done
```

`--artifact`는 검증한 `quantization.pt`에서 해당 층의 signed 4비트 코드와 scale을 읽는다. 입력 활성값은 고정 seed의 합성 BF16이다. 두 번째 속도 측정은 640×320 슬라이스의 80×40 bottleneck에서 3×3 Conv2d를 펼친 행렬곱(3200×1728 입력, 출력 192채널)을 모델링한다. 실제 특징맵을 패치로 펼치는 시간과 DC, 120회 전체 복원 시간은 측정에서 제외한다.

- GPU와 PyTorch 빌드가 CUDA용 `aten::_convert_weight_to_int4pack` 및 `aten::_weight_int4pack_mm`을 제공해야 한다. 프로그램은 4비트 값 두 개를 한 바이트에 넣고 CUDA 타일 형식으로 미리 패킹한다. W4 커널은 이 가중치와 그룹별 scale·offset, BF16 활성값을 직접 받는다. [PyTorch CUDA 구현](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cuda/int4mm.cu)
- 비교 기준은 같은 가중치를 미리 BF16으로 풀어 놓은 `torch.mm`이다. 두 출력의 상대 L2 오차가 0.02를 넘으면 측정을 중단한다. 기본값은 `--group-size 64`이며, `--m --n --k`로 행렬 크기를 바꿀 수 있다. N은 8의 배수, K는 그룹 크기의 배수여야 한다.
- 각 연산을 20회 워밍업한 후 CUDA Graph당 100회 호출을 캡처한다. 최초 replay를 마친 뒤 두 연산의 측정 순서를 번갈아 가며 각각 11번 잰다. CUDA 이벤트 구간은 graph replay만 포함한다. 패킹, 검증, 워밍업과 파일 저장은 구간 밖에 있다.
- JSON의 `samples_us`는 각 replay 시간을 호출 수로 나눈 값이고, `median_us`는 그 중앙값이다. `dense_over_packed_speedup`이 1보다 크면 해당 형상에서 packed 경로가 빠르다. 결과에는 GPU·PyTorch·CUDA 빌드·형상·그룹 크기·가중치 저장 바이트와 검증 오차도 들어간다. 뇌 체크포인트나 MRI 데이터 없이 실행할 수 있으며, U-Net의 Conv2d·DC 비용과 슬라이스 복원 시간은 측정 범위 밖이다.

## W4 한 슬라이스 전체 복원

`brain_packed_slice.py`는 같은 GPTQ 코드에서 두 실행 경로를 만든다. 두 경로 모두 그룹 scale을 BF16으로 먼저 반올림하고 bias도 BF16으로 별도 가산한다. 일반 경로는 BF16 가중치를 한 번 복원해 PyTorch Conv2d·Linear로 실행한다. packed 경로는 준비 단계에서 signed zero로 K·N의 끝을 패딩해 모든 층을 CUDA 타일 형식으로 한 번 패킹한다. 호출할 때마다 실제 입력 패치를 펼쳐 `aten::_weight_int4pack_mm`을 실행하고 패딩한 출력은 제거한다. 입력·출력 채널 수와 MRI 관측 격자는 원래 크기를 유지한다.

```bash
trial=brain-data/local-100k
out="$trial/w4-g64/slice-packed-$(date +%Y%m%d-%H%M%S)"
for kind in model ema; do
  bash scratch/brain-data/local-100k/run.sh packed_slice --weight-kind "$kind" \
    --artifact "$trial/w4-g64/$kind" --out "$out/$kind" --repeats 3 || break
done
```

실제 관측·마스크·기존 FP 난수 배열을 GPU에 준비한 뒤 ACS 감도 추정부터 coarse 100회와 refine 20회, 마지막 SENSE DC까지 동기화한 벽시계 시간으로 잰다. 입력 패치를 펼치고 복사하는 시간은 포함한다. 단계별 잔차 진단용 추가 FFT, 패킹, 파일 I/O, 품질 평가는 시간 구간 밖에 있다. 확산 상태와 epsilon은 FP32, 복소 측정 연산은 complex64이다. 새로운 코일·공간 형상마다 양 경로를 각각 한 장씩 워밍업하고 평가 슬라이스마다 순서를 교대해 각 3회 측정한다. 평균은 설정 점검용 1장을 제외한 검증 슬라이스 4장으로 계산한다.

슬라이스별 JSON에는 원본 검사 파일 경로·해시, 측정 순서, 개별 초/장, 층별 호출 수, 마스크·난수 해시와 영상 점수가 기록된다. 같은 이름의 NPZ에는 두 경로의 복소 복원 영상과 마스크가 들어간다. 이 파일들은 로컬 실험 출력 폴더에 보관한다. `metrics.csv`는 슬라이스별 중앙 시간과 세 품질 지표, 두 영상 간 상대 L2를 담는다. `summary.json`은 평가 4장의 평균, GPU 환경, 패킹 시간과 층별 사전 수치 검증을 기록한다.

## 한 슬라이스에서 합성곱 병목 찾기

아래 세 프로파일링 명령은 기본값으로 같은 검증 사례를 사용한다. 다른 검증 사례를 측정하려면 실험 설정의 `evaluation_records`에 포함된 행 번호를 `--record`로 지정한다.

```bash
bash scratch/brain-data/local-100k/run.sh conv_profile --weight-kind model \
  --out "brain-data/local-100k/w4-g64/conv-profile-$(date +%Y%m%d-%H%M%S)"
```

`brain_conv_profile.py`는 각 경로에서 슬라이스를 한 번 워밍업하고, 3회씩 교대로 전체 복원한다. 합성곱마다 같은 CUDA 스트림에 기록한 이벤트 쌍으로 호출 120회의 시간을 합산하고, 각 경로의 합계 중앙값 차이(packed − BF16)로 순위를 정한다. 이벤트 구간은 GPU 스트림 대기를 포함한다. 절대 시간은 프로파일링을 끈 전체 복원 결과에서 확인할 수 있다.

1위 층은 별도의 packed 전체 복원에서 입력 패치 준비, 행렬곱, 출력 재배열, bias·반환 구간으로 나눠 측정한다. 같은 패치 행렬곱 비교를 위해 실제 packed 경로를 두 번 더 재생한다. 각 호출에서 BF16 패치 행렬을 한 번 만들고 같은 텐서를 `torch.mm`과 `aten::_weight_int4pack_mm`에 전달한다. BF16 가중치에는 같은 그룹 scale과 0 패딩을 적용한다. 두 연산의 선후를 호출과 재생별로 바꾸며, 복원은 항상 packed 결과로 계속한다. 모든 프로파일링 실행의 최종 영상을 기존 슬라이스 결과와 정확 비교한다.

### 같은 실제 패치에서 GEMM만 측정

```bash
bash scratch/brain-data/local-100k/run.sh conv_profile --patch-gemm --weight-kind model \
  --out "brain-data/local-100k/w4-g64/fixed-patch-$(date +%Y%m%d-%H%M%S)"
```

`up_projections.2`의 첫 refine 호출에서 실제 packed 복원에 사용된 연속 BF16 패치 행렬을 보존한다. 두 경로 모두 이 행렬을 그대로 읽는다. `torch.mm`용 가중치는 signed W4 코드와 BF16으로 반올림한 그룹 scale로 미리 복원·패딩한다. INT4 경로는 같은 W4에서 미리 패킹된 타일로 `_weight_int4pack_mm`을 호출한다. 경로별 20회 워밍업 후 60회씩 순서를 교대해 한 번의 연산마다 CUDA 이벤트로 시간을 잰다. `summary.json`에는 형상, 패치 SHA-256, 일회성 패치 준비 시간, 기존 120회 패치 준비 평균, GEMM 중앙값과 bias 이전 출력 상대 L2가 들어 있다. 개별 시간과 실행 순서는 `gemm-samples.csv`에 저장한다.

### CUDA Graph 커널 목록

```bash
bash scratch/brain-data/local-100k/run.sh conv_profile --weight-kind model \
  --kernel-list --out "brain-data/local-100k/w4-g64/kernel-audit-$(date +%Y%m%d-%H%M%S)"
```

각 경로의 첫 coarse·첫 refine 호출에서 39개 합성곱의 실제 입력으로 eager ATen 연산을 기록한다. 이어 같은 입력에서 층 전체와 핵심 연산을 각각 CUDA Graph로 캡처·재생하고 드라이버의 `cuGraphDebugDotPrint`로 커널 이름을 읽는다. 층 전체의 replay 출력은 eager 출력과 정확히 비교한다. `layer-kernels.csv`에는 층·단계·입력 크기·eager 연산·핵심 연산의 커널 이름이 들어 있다. `kernel-symbols.json`은 전체 커널 목록을, `dot/`는 원본 그래프를 담는다.

`layer-ranking.csv`는 모든 합성곱 순위, `layer-event-ms.json`은 호출별 원자료, `target-breakdown.csv`와 `same-patch-gemm.csv`는 1위 층의 timestep별 측정값이다.
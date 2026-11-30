# 뇌 FLAIR coarse → refine FP 기준 복원

11월 23일의 s7/s8, phase-check ON, seed 1 실행을 기준으로 삼았다. 이 실행의 실제 인수는 coarse 100, refine 20, `num_samples=1`, `clip_denoised=True`, `dc_weight=0.5`였다. 함수 기본값은 coarse 표본 10개다. [실행 manifest] · [파일럿 coarse/refine 및 평균](../src/unet_gptq/diffusion/samplers.py) · [파일럿 DC](../src/unet_gptq/domain/data_consistency.py)

| 항목 | 파일럿 절차 | 뇌 FP에 적용한 연산 | FP/W4 짝에서 고정할 조건 |
|---|---|---|---|
| 입력 | 인접 복소 슬라이스 2장, 4채널, 합성 단일 코일 | 한 슬라이스의 Re/Im `[1,2,H,W]`. M2의 측정 ACS로 계산한 감도 S와 99백분위 정규화. 실제 코일별 k-space에 기존 검증 마스크 적용 | M0 manifest, 원본 파일·slice·mask SHA, ACS 폭 24, centered/ortho FFT, 동일 스케일 |
| 시간 격자 | 4,000점 cosine에서 coarse 100점과 refine 500점 격자를 각각 구성. refine은 500점 격자의 인덱스 19→0 사용 | 학습한 1,000점 cosine에서 같은 반올림 규칙으로 격자를 다시 구성. 모델에는 원래 학습 인덱스를 전달. coarse는 999→0, refine은 38, 36, …, 0 | 격자·순서·`trace[].t`와 stage별 실제 호출 수 |
| 역과정 | epsilon → 성분별 [-1,1]로 제한한 x0 → respaced DDPM posterior mean. coarse는 FIXED_LARGE, refine은 mean만 사용 | 동일한 계산을 뇌 모델의 epsilon과 누적 alpha로 수행. coarse에서 t>0일 때 분산은 유효 beta `1 − ᾱ_t/ᾱ_prev`. t=0과 refine에서 적용 분산은 0 | clipping, float32 모델 입력·측정 연산, 단계별 적용 분산 |
| 초기화·전달 | 각 coarse 표본은 Gaussian에서 시작. 마지막 **DC 후 상태**를 표본별로 얻어 평균한 뒤 그 평균을 refine 첫 입력으로 직접 사용 | K개 산술평균 후 refine 1회. 처음에 다시 노이징하지 않음. 모델 호출 수는 `100K+20`, K=1이면 120 | K, seed 1, 실제 초기 잡음·호출별 innovation 배열 |
| DC | coarse에서 이전 시점에 맞춘 관측, refine에서 실제 관측으로 역확산 sample의 측정 계수 혼합 | `A(x)=M F(Sx)`. 정규화한 관측을 y라 하면 coarse의 목표는 `b=√ᾱ_prev y + √(1−ᾱ_prev) A(ε̂)`. 마지막 coarse와 모든 refine은 `b=y`. **역확산 proposal u**에 `u − η A*(Au−b)`를 1회 적용 | 다중 코일 보폭 η=0.8. 정규화한 감도와 unitary FFT에서 ‖A‖²≤1이므로 고정 목표에 안정적인 보폭으로 선택 |
| 평가 | 파일럿 모델과 전처리로 FP 측정 | 고정 SHA의 `selected_fp.pt` (100k model), 검증 볼륨 1개는 설정 점검, 나머지 4개는 평가에 사용. 모두 슬라이스 인덱스 8 | denoiser 가중치만 교체. 동일한 마스크·noise bank와 케이스별 zero-filled 기준선 사용 |

**실행** — 저장소 루트에서 기존 로컬 stage, 마운트, 체크포인트를 사용한다. 아래 명령은 매번 새 출력 폴더를 만든다. 원래 4채널 파일럿은 기존 `run_exp`, 기존 M2는 `run.sh reconstruct`로도 실행할 수 있다.

같은 100k 스텝의 EMA FP를 복원하려면 아래 명령을 사용한다. `--noise-dir`은 일반 가중치 FP 실행에서 보존한 실제 난수 배열을 가리킨다. 마스크와 슬라이스 목록은 두 실행이 같은 YAML에서 읽는다.

각 NPZ는 실제 `mask`, 복소 `zero_filled`, `coarse`(평균), `refined`와 호출별 trace를 담는다. DC의 pre/post 잔차는 해당 단계 목표를 사용하고, 최종 점수는 실제 y와의 상대 L2 잔차를 사용한다. `metrics.csv`는 단계별 개별 점수와 평가 4장 평균을 담고 `summary.json`은 두 FP 실행의 일치 여부를 기록한다.

**난수 재사용** — 파일럿의 `p_sample`은 coarse 마지막과 refine에서도 정규 난수를 뽑지만 결과에는 더하지 않는다. 새 경로는 같은 슬롯 순서로 PCG64 float32 배열을 CPU에서 미리 생성해 격자 크기별 NPY로 보관한다. K=1이면 121개 배열(초기 1 + coarse 100 + refine 20) 중 초기 1개와 coarse innovation 99개가 상태에 기여한다. 두 번째 FP는 같은 seed로 배열을 독립 생성해 배열 전체·coarse 영상·최종 영상·trace를 정확 비교한다. 향후 W4는 저장된 mask와 NPY를 로드해 `coarse_refine(w4_denoiser, observed, mask, ..., noise=bank)`에 전달한다. FP 러너에서도 `--noise-dir "$out"`으로 저장된 배열을 다시 사용할 수 있다.

로컬 설정 파일 `configs/brain-coarse-refine.yaml`의 `calibration_records`에는 train 분할에서 보정할 서로 다른 세 행을 적는다. `setup_record`와 `evaluation_records`는 val 분할 내 점검·평가 행을 지정한다. 합성곱 프로파일러는 기본적으로 첫 평가 행을 사용하며, `--record`로 다른 평가 행을 지정할 수 있다. [샘플러](../src/unet_gptq/diffusion/brain_coarse_refine.py)

**실제 timestep 대조.** [호출 순서별 전체 목록]은 coarse 100행과 refine 20행에 격자 인덱스, 파일럿의 원래 학습 인덱스, 파일럿 U-Net에 전달되는 값, 뇌 U-Net에 전달된 값을 담는다. 11월 23일 파일럿은 호출별 진단을 꺼 두었으므로 manifest의 설정과 원본 `space_timesteps`·`_WrappedModel` 코드로 값을 복원했다. 파일럿은 `rescale_timesteps=true`라서 U-Net 입력은 원래 학습 인덱스의 ¼이다. 뇌 쪽은 5개 NPZ 각각의 `trace`와 대조했다. 두 격자 모두 위치 0에서 시작해 `(T−1)/(N−1)`씩 누적하며 반올림한다. Coarse는 N=100 전부를, refine은 N=500 중 낮은 20점을 역순으로 쓴다. 첫 coarse 호출의 파일럿 학습 인덱스는 3999, U-Net 입력은 999.75, 뇌 U-Net 입력은 정수 999다. 첫 refine 호출은 각각 152, 38.0, 38이다. 각 역과정은 해당 모델의 cosine 누적 alpha로 전이 계수를 계산한다.

프로젝트의 PyTorch 환경을 활성화한 뒤 저장소 루트에서 실행한다.

```bash
OMP_NUM_THREADS=1 python -m pytest -q tests/test_brain_coarse_refine.py
```

**이번 실행 기록.** 설정 점검 슬라이스를 제외한 4장의 magnitude NMSE 평균은 zero-filled 0.038707, coarse 0.037758, refine 0.029625였다. 검증 볼륨 한 곳에서는 refine 후 magnitude·complex NMSE가 zero-filled보다 높았다. 5장 모두 seed 1을 다시 생성했을 때 난수·coarse·refine·trace가 일치했다. [케이스별 점수] · [실제 호출 timestep과 재현성 로그]

| 항목 | 남긴 정보 |
| --- | --- |

| 개인 계정·커밋이 포함된 프로젝트 URL | 같은 저장소의 코드와 문서를 가리키는 상대 링크 |
| 내부 체크포인트의 부분 해시 문자열 | 파일 역할, 학습 스텝 |
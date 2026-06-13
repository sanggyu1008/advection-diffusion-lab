# Advection-Diffusion Lab

Advection-Diffusion Lab은 격자(grid) 위에서 **이류-확산 방정식**을 유한차분법으로 단계적으로 직접 풀어 보며, 오일러리안 수치모델의 핵심 구조를 이해하기 위한 개인 실습 프로젝트입니다.

실제 해양/대기 수치모델(이류·확산·반응 항을 격자에서 적분)로 넘어가기 전에, 1차원 선형 이류-확산이라는 **가장 단순한 PDE**에서 수치 스킴·안정성(CFL)·수치확산·보존성 같은 핵심 개념을 작은 규모에서 먼저 익히는 것을 목표로 합니다.

> 이 프로젝트는 4부작 해양 수치모델 실습 시리즈의 하나이며, [particle-tracking-lab](https://github.com/sanggyu1008/particle-tracking-lab) 의 **오일러리안 거울상**입니다(Stage 5에서 두 관점을 같은 double-gyre 속도장에서 직접 비교).
> - [lorenz-da-lab](https://github.com/sanggyu1008/lorenz-da-lab) — 모델에 관측을 *동화(자료동화)* 합니다.
> - [particle-tracking-lab](https://github.com/sanggyu1008/particle-tracking-lab) — 주어진 속도장을 *따라다닙니다(라그랑지안)*.
> - **advection-diffusion-lab** — 주어진 속도장 위에서 *트레이서를 수송(오일러리안)* 합니다. ← 현재 저장소
> - [shallow-water-lab](https://github.com/sanggyu1008/shallow-water-lab) — 흐름 자체를 *격자 PDE로 생성(전진모델)* 합니다.

---

## 1. 프로젝트 목표

이 저장소의 주요 목표는 다음과 같습니다.

1. 1차원 선형 이류방정식을 FTCS / upwind / Lax-Wendroff 로 풀고 비교
2. CFL 안정조건과 von Neumann 안정성 분석 이해
3. 수치확산(numerical diffusion)과 수치분산(numerical dispersion) 관찰
4. 1차원 확산방정식을 explicit / implicit 스킴으로 풀기
5. 이류와 확산을 결합하고 Péclet 수로 둘의 경쟁 이해
6. 2차원으로 확장하고, double-gyre 속도장에서 라그랑지안 입자추적과 비교
7. 경계조건과 보존성, TVD/flux limiter 실험

---

## 2. 학습 순서

전체 실습은 다음 순서로 진행합니다.

```text
01. 1차원 선형 이류와 유한차분 스킴 (FTCS / upwind / Lax-Wendroff)
02. 1차원 확산 (explicit / implicit)
03. 1차원 이류-확산 결합 (operator splitting, Péclet)
04. 2차원 이류-확산 (dimensional splitting, 회전장)
05. double-gyre 속도장에서의 트레이서 수송 (라그랑지안 vs 오일러리안)
06. 경계조건과 보존성 (finite-volume, flux limiter)
```

추천 노트북 구성은 다음과 같습니다.

```text
notebooks/
├── 01_advection_1d_schemes.ipynb
├── 02_diffusion_1d.ipynb
├── 03_advection_diffusion_1d.ipynb
├── 04_advection_diffusion_2d.ipynb
├── 05_tracer_in_double_gyre.ipynb
└── 06_boundaries_and_conservation.ipynb
```

---

## 3. 디렉토리 구조

```text
advection-diffusion-lab/
├── configs/
│   ├── schemes/
│   └── experiment/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── docs/
│
├── environment/
│   ├── environment.yml
│   └── requirements.txt
│
├── notebooks/
│
├── outputs/
│   ├── figures/
│   ├── fields/
│   └── logs/
│
├── src/
│   └── advection_diffusion/
│       ├── grids/        # 1D/2D 격자 (Grid1D, Grid2D)
│       ├── schemes/      # 이류/확산 스킴 (upwind, FTCS, Lax-Wendroff, implicit/CN, TVD limiter)
│       ├── boundaries/   # 경계조건 (주기/Neumann/Dirichlet)
│       ├── analytic/     # 해석해 (이동 프로파일, 가우시안 확산, 정상상태 경계층)
│       ├── velocity/     # 2D 속도장 (균일/회전/double-gyre)
│       ├── solvers/      # 시간적분 루프 (1D/2D 이류-확산 결합)
│       └── utils/        # 경로/입출력 보조 함수
│
└── tests/
```

---

## 4. 환경 설정

시리즈 4개 프로젝트는 모두 같은 conda 환경 `numlab` 을 공유합니다. 이미 만들었다면 새로 만들 필요 없이 그대로 쓰면 됩니다.

### 4.1 Conda 환경 생성

```bash
conda env create -f environment/environment.yml
conda activate numlab
```

Jupyter Notebook에서 사용할 수 있도록 kernel을 등록합니다.

```bash
python -m ipykernel install --user --name numlab --display-name "Python (numlab)"
```

### 4.2 pip 기반 설치

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r environment/requirements.txt
pip install -e .
```

---

## 5. import 방식

이 프로젝트는 `src/` 레이아웃을 사용합니다. 두 가지 방법으로 패키지를 import할 수 있습니다.

1. **editable 설치** (`pip install -e .`) 후 어디서나:

   ```python
   from advection_diffusion.grids.grid1d import Grid1D
   from advection_diffusion.schemes.advection import advect_1d
   ```

2. **설치 없이** 노트북 안에서 `src/`를 `sys.path`에 직접 추가 (각 노트북 상단 셀이 자동 처리). 프로젝트 폴더를 옮겨도 경로가 깨지지 않도록 `find_project_root()`로 루트를 찾습니다.

---

## 6. 실습 노트북 (전체 완성)

6단계 노트북이 모두 작성·실행 완료되었습니다. 순서대로 따라가면 됩니다.

```text
notebooks/
├── 01_advection_1d_schemes.ipynb        # 이류 스킴: FTCS/upwind/Lax-Wendroff, CFL
├── 02_diffusion_1d.ipynb                # 확산: 안정조건 d≤1/2, implicit/CN, random-walk 등가
├── 03_advection_diffusion_1d.ipynb      # 결합: Péclet 수, 연산자 분리, 수치확산 오염, 경계층
├── 04_advection_diffusion_2d.ipynb      # 2D: 차원 분리, 회전장, 2D CFL
├── 05_tracer_in_double_gyre.ipynb       # double-gyre: 오일러리안 vs 라그랑지안
└── 06_boundaries_and_conservation.ipynb # 경계조건, 유한체적 보존, TVD/flux limiter
```

첫 번째 노트북(`01`)의 목표는 다음과 같습니다.

1. 1차원 선형 이류방정식과 정확해 $c(x,t)=c_0(x-ut)$ 이해
2. FTCS(불안정) / upwind / Lax-Wendroff 스킴 구현·비교
3. Courant 수와 CFL 안정조건 확인
4. 수치확산과 수치분산을 그림으로 관찰
5. 한 주기 적분 후 정확해와 비교해 스킴별 오차 정량화

```bash
PYTHONPATH=src python -m pytest         # 84 passed
```

이후 단계의 자세한 목표는 [`docs/roadmap.md`](docs/roadmap.md) 를 참고하세요.

---

## 7. 출력물 관리 규칙

실습 중 생성되는 결과물은 `outputs/` 아래에 저장합니다.

```text
outputs/
├── figures/   # 그림 파일
├── fields/    # 농도장 스냅샷
└── logs/      # 실험 로그
```

큰 출력 파일은 Git에 올리지 않습니다. 단, 디렉토리 구조 유지를 위한 `.gitkeep`은 남깁니다.

---

## 8. 개발 원칙

1. 노트북은 개념 설명과 시각화 중심으로 작성합니다.
2. 반복해서 사용하는 함수는 `src/advection_diffusion/` 아래로 옮깁니다.
3. 중요한 수치 계산 함수는 `tests/`에서 검증합니다.
4. 실험 설정값은 가능하면 `configs/` 아래에 저장합니다.
5. 출력물은 `outputs/` 아래에 저장합니다.

---

## 9. 향후 계획

자세한 학습 계획은 다음 문서를 참고합니다.

```text
docs/roadmap.md
```

# Advection-Diffusion Lab 학습 로드맵

이 문서는 Advection-Diffusion Lab 프로젝트의 전체 학습 순서를 정리한 문서입니다.

목표는 격자(grid) 위에서 **이류-확산 방정식**을 유한차분법(FDM)으로 직접 풀며, 오일러리안 수치모델의 핵심 요소 — 이류 스킴, 확산 스킴, 수치 안정성(CFL), 수치확산/수치분산, 경계조건, 보존성 — 을 단계적으로 구현하고 이해하는 것입니다.

다루는 기본 방정식은 1차원 선형 이류-확산 방정식입니다.

$$
\frac{\partial c}{\partial t} + u\,\frac{\partial c}{\partial x} = K\,\frac{\partial^2 c}{\partial x^2}
$$

여기서 $c(x,t)$ 는 농도(또는 트레이서) 장, $u$ 는 이류 속도, $K$ 는 확산계수입니다. 왼쪽 둘째 항이 **이류(advection)**, 오른쪽 항이 **확산(diffusion)** 입니다.

> 이 프로젝트는 [`particle-tracking-lab`](../particle-tracking-lab) 의 **오일러리안 거울상**입니다.
> 입자추적(라그랑지안)이 *입자를 따라다니며* 수송을 보았다면, 여기서는 *격자에 고정된 관점*에서 같은 수송을 봅니다.
> Stage 5에서 두 관점을 같은 속도장(double-gyre)에서 직접 비교합니다.

---

## Stage 1. 1차원 선형 이류와 유한차분 스킴

노트북:

```text
notebooks/01_advection_1d_schemes.ipynb
```

목표:

1. 1차원 선형 이류방정식 $\partial_t c + u\,\partial_x c = 0$ 과 그 정확해 $c(x,t)=c_0(x-ut)$ 이해
2. 셀 중심(cell-centered) 격자와 주기경계, Courant 수 $C = u\,\Delta t/\Delta x$ 정의
3. 세 가지 스킴 구현: 중심차분(FTCS, **불안정**), 1차 풍상차분(upwind), 2차 Lax-Wendroff
4. von Neumann 안정성 분석으로 CFL 조건 $|C|\le 1$ 이해
5. **수치확산(numerical diffusion)** (upwind)과 **수치분산(numerical dispersion)** (Lax-Wendroff) 관찰
6. 한 주기 적분 후 정확해와 비교해 스킴별 오차 정량화

예상 source module:

```text
src/advection_diffusion/grids/grid1d.py
src/advection_diffusion/schemes/advection.py
src/advection_diffusion/analytic/solutions.py
```

핵심 개념:

- 이류방정식과 특성선(characteristics)
- FTCS / upwind / Lax-Wendroff
- Courant–Friedrichs–Lewy (CFL) 조건
- 수정방정식(modified equation): 수치확산 vs 수치분산
- 단조성(monotonicity)과 oscillation

---

## Stage 2. 1차원 확산

노트북:

```text
notebooks/02_diffusion_1d.ipynb
```

목표:

1. 1차원 확산방정식 $\partial_t c = K\,\partial_x^2 c$ 와 explicit FTCS 스킴 구현
2. 확산수 $d = K\,\Delta t/\Delta x^2$ 와 안정조건 $d \le 1/2$ 확인
3. (선택) implicit(BTCS)·Crank–Nicolson 스킴으로 무조건 안정성 비교
4. 점원(point source)의 가우시안 확산 정확해와 비교
5. 분산이 $\sigma^2(t) = \sigma_0^2 + 2Kt$ 로 커지는지 검증 → particle-tracking-lab의 random-walk(MSD $=2Kt$)와 비교

예상 source module:

```text
src/advection_diffusion/schemes/diffusion.py
src/advection_diffusion/boundaries/boundaries.py
src/advection_diffusion/analytic/solutions.py
```

핵심 개념:

- 확산방정식의 fundamental solution(가우시안)
- explicit vs implicit 시간적분, 안정성-비용 trade-off
- 확산수와 안정조건
- 라그랑지안 random-walk ↔ 오일러리안 확산의 등가성

---

## Stage 3. 1차원 이류-확산 결합

노트북:

```text
notebooks/03_advection_diffusion_1d.ipynb
```

목표:

1. 이류와 확산을 결합한 $\partial_t c + u\,\partial_x c = K\,\partial_x^2 c$ 풀기
2. 연산자 분리(operator splitting)와 통합 스킴 비교
3. Péclet 수 $Pe = uL/K$ 로 이류-확산 상대 중요도 이해
4. **물리확산 $K$ 와 수치확산을 분리**해서 보기 (upwind의 수치확산이 물리확산을 가릴 수 있음)
5. 정상상태(steady-state) 해석해와 비교

예상 source module:

```text
src/advection_diffusion/solvers/solver1d.py
```

핵심 개념:

- Péclet 수, 이류-확산 경쟁
- operator splitting (Strang splitting 포함)
- 수치확산이 물리확산을 오염시키는 문제
- 경계층(boundary layer)

---

## Stage 4. 2차원 이류-확산

노트북:

```text
notebooks/04_advection_diffusion_2d.ipynb
```

목표:

1. 2차원 격자에서 이류-확산 구현 (차원 분리, dimensional splitting)
2. 균일 속도장과 회전(solid-body rotation) 속도장에서 가우시안 패치 수송
3. 회전장에서 **수치확산에 의한 패치 번짐** 관찰
4. 2차원 CFL 조건과 안정성

예상 source module:

```text
src/advection_diffusion/grids/grid1d.py  (2D 확장)
src/advection_diffusion/solvers/solver1d.py  (2D 확장)
```

핵심 개념:

- 차원 분리(dimensional/Strang splitting)
- 회전장에서의 이류 정확도
- 2차원 CFL

---

## Stage 5. double-gyre 속도장에서의 트레이서 수송 (라그랑지안 vs 오일러리안)

노트북:

```text
notebooks/05_tracer_in_double_gyre.ipynb
```

목표:

1. `particle-tracking-lab` 의 double-gyre 속도장을 가져와 격자 위 트레이서 수송
2. 같은 초기 농도장을 **오일러리안(격자 PDE)** 과 **라그랑지안(입자)** 으로 각각 수송해 비교
3. 두 방법의 질량 보존, 수치확산, 계산 비용 비교
4. 어느 쪽이 어떤 상황에서 유리한지 토의

예상 source module:

```text
src/advection_diffusion/solvers/solver1d.py
(particle-tracking-lab 의 velocity.double_gyre 재사용)
```

핵심 개념:

- 같은 물리, 두 가지 수치 접근(Eulerian/Lagrangian)
- 격자 PDE의 수치확산 vs 입자법의 통계적 잡음
- 방법 선택의 trade-off

---

## Stage 6. 경계조건과 보존성 (finite-volume, flux limiter)

노트북:

```text
notebooks/06_boundaries_and_conservation.ipynb
```

목표:

1. Dirichlet / Neumann / 주기 경계조건 구현과 물리적 의미
2. 유한체적(finite-volume) flux form으로 **엄밀한 질량 보존** 보기
3. (선택) TVD / flux limiter(minmod, superbee 등)로 단조성 확보
4. 고차 스킴의 진동(oscillation)을 limiter가 어떻게 억제하는지 관찰

예상 source module:

```text
src/advection_diffusion/boundaries/boundaries.py
src/advection_diffusion/schemes/advection.py  (flux-form / limiter)
```

핵심 개념:

- 경계조건의 종류와 보존성
- finite-difference vs finite-volume
- TVD 스킴과 flux limiter
- 정확도-단조성 trade-off (Godunov 정리)

---

## 개발 원칙

이 프로젝트에서는 다음 원칙을 따른다.

1. 노트북은 설명과 시각화 중심으로 작성한다.
2. 반복해서 사용하는 함수는 `src/advection_diffusion/`로 옮긴다.
3. 실험 설정값은 `configs/` 아래에 저장한다.
4. 출력 결과는 `outputs/` 아래에 저장한다.
5. 중요한 수치 계산 함수는 `tests/`에서 검증한다.
6. 처음에는 단순하게 구현하고, 이후 점진적으로 구조화한다.

---

## 진행 현황

```text
Stage 1: 01_advection_1d_schemes.ipynb              (완료)
Stage 2: 02_diffusion_1d.ipynb                       (완료)
Stage 3: 03_advection_diffusion_1d.ipynb             (완료)
Stage 4: 04_advection_diffusion_2d.ipynb             (완료)
Stage 5: 05_tracer_in_double_gyre.ipynb              (완료)
Stage 6: 06_boundaries_and_conservation.ipynb        (완료)
```

**전체 6단계 노트북과 핵심 src 모듈이 모두 완성되었다.** 단계별로 추가된 src:

```text
Stage 2  schemes/diffusion.py        : laplacian_matrix_1d, integrate_diffusion_theta_1d (implicit/CN)
Stage 3  solvers/solver1d.py         : integrate_advection_diffusion_strang_1d (Strang 분리)
         analytic/solutions.py       : steady_advection_diffusion (경계층 해석해)
Stage 4  grids/grid2d.py             : Grid2D (셀 중심 2D 격자)
         velocity/fields.py          : uniform, solid_body_rotation, double_gyre
         solvers/solver2d.py         : integrate_advection_diffusion_2d (차원 분리 donor-cell)
Stage 6  schemes/limiters.py         : minmod, superbee, van_leer, mc (TVD limiter)
         schemes/advection.py        : advect_tvd_1d, advect_inflow_1d (유한체적 flux form)
```

검증: `tests/` 12개 파일 **84개 테스트 전부 통과**. 노트북 실행 그림은
`outputs/figures/` 에 저장된다(총 27장). 실행/테스트 환경은 시리즈 공통
`numlab` 커널(numpy/scipy/matplotlib)을 재사용한다.

---

## 참고 문헌

- LeVeque, R. J. (2002). *Finite Volume Methods for Hyperbolic Problems.* Cambridge University Press. — 이류 스킴과 보존법칙의 표준 교재.
- Durran, D. R. (2010). *Numerical Methods for Fluid Dynamics, 2nd ed.* Springer. — 대기/해양 수치모델의 이류·확산 스킴과 안정성.
- Press, W. H. et al. (2007). *Numerical Recipes, 3rd ed.* — FTCS/Lax-Wendroff/Crank–Nicolson 등 기본 스킴.

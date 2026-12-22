# 2027 동계 URP — 도로 설계와 알고리즘 하이퍼파라미터 튜닝

> **목표:** 팀별로 새로운 도로 구조를 만들고, 제공된 Observation · Action · Unified Reward · 학습 알고리즘을 사용하여
> 하이퍼파라미터 튜닝으로 **사고율 5% 미만**의 정책을 학습

---

## 1. 과제와 평가

### 1.1 과제

세 팀 모두 같은 과제를 수행: 팀별로 새로운 도로 구조를 만들고, 제공된 Observation · Action · Unified Reward · 학습 알고리즘을 사용하여 하이퍼파라미터 튜닝으로 **사고율 5% 미만**의 정책을 학습

```text
새로운 도로 구조 설계 (SUMO)
        ↓
Unified Reward에서 설계한 도로에 필요한 항목만 사용 (나머지 계수 0)
        ↓
알고리즘별 하이퍼파라미터 튜닝
        ↓
충돌률 · 완주율 · 통과 시간 · 승차감 비교
```

| 항목 | 내용 |
|---|---|
| 사용 알고리즘 | 모방학습 (BC, DAgger)<br>생성형 정책 (Flow matching, AWR Flow matching)<br>Online RL (DDPG, PPO, GRPO)<br>Offline RL (IQL, DDPG+BC) |
| 변경 가능한 것 | 도로 구조, Reward 항목의 사용 여부와 계수, 알고리즘별로 정해진 하이퍼파라미터 |
| 변경 불가능한 것 | Observation · Action 정의, 알고리즘 코드, 그 외 하이퍼파라미터 |
| 평가 기준 | 하이퍼파라미터 변경 실험을 통해 **사고율 5% 미만**의 정책 학습 |
| 결과 보고 | 공유 구글 시트에 결정한 하이퍼파라미터와 교통 지표(충돌률, 완주율, 통과 시간, jerk 등) 기록 |


### 1.2 어떤 도로를 만들면 좋은가

신호등이 없고, 차량끼리 서로 양보하며 지나가야 하는 상황이 많이 나오는 도로가 좋음.
앞차를 따라가기만 하는 단순한 상호작용이 아니라, **여러 방향에서 오는 차량과의 상호작용**이 중요함.

예시: 비보호 좌회전. ego(빨간 차량)가 교차로 앞에 정지하여 맞은편과 옆에서 연달아 들어오는 차량을 먼저 보내고, 틈이 생기면 좌회전

<img width="560" alt="비보호 좌회전 예시" src="./images/kcity_unprotected_left.gif" />

도로를 설계할 때 다음을 기준으로 함.

- 모두가 알 만한 유명한 도로를 고름 (예: 광화문 앞, 강남역). 실제 도로를 정확하게 묘사할 필요는 없고, 약간의 변형을 통해 단순화 가능 (ex, 신호등 없애기, 차선 수 줄이기)
- 도로 주변에 나무가 있는 등 디자인적 요소도 고려, 주변 랜드마크를 그림이나 아이콘으로 표시하는 등 보기 좋게 꾸밈
- 원칙은 신호등은 없앰. 교통 흐름이 너무 막히거나 복잡한 경우에는 예외적으로 신호등을 일부 허용함 (미팅 때 교통 흐름을 확인하고 결정)
- 비보호 좌회전, 회전교차로 진입, 합류처럼 **언제 진입할지 판단해야 하는 구간**이 많을수록 좋음

일반 차량 수는 너무 적으면 쉬운 문제가 되고, 너무 많아 도로가 막히면 ego는 앞차만 따라가면 됨.
교통이 원만하게 흘러가면서 교차로마다 **언제 들어갈지 판단해야 하는 장면이 자주 나오는 정도**로 정함.

**K-City 예제 도로**

<img width="380" alt="K-City 예제 경로" src="./images/kcity_route.png" />

- K-City에서 신호등을 모두 없앤 도로망, ego 경로 약 1.0 km
- 비보호 좌회전 5곳, 회전교차로 진입 1곳
- 일반 차량 75 ~ 85대 (승용차 90%, 트럭 10%)
- 일반 차량은 에피소드 시작 전에 도로 곳곳에 배치되고 끝나지 않는 경로로 순환하므로, 주행 중 차량이 갑자기 생기거나 사라지지 않음
- 비보호 좌회전의 맞은편 직진 차량과 ego 경로를 옆에서 가로지르는 차량이 많이 다니도록 경로를 구성함

---

## 2. 미팅

- 주 2회 진행 (월/목 오전 10시-11시)
- 킥오프와 최종 발표를 제외한 미팅은 온라인으로 진행
- 주 2회 진행하는 전체 미팅은 팀별 발표자료 (실험 결과, 질문 관련 내용으로) 10분 분량 준비, 이후 조교에게 질문하는 시간
- 학생 알고리즘 스터디는 정기 전체 미팅과 별도로 조교 없이 전체 학생들끼리 진행함. 학생간 서로 공부한 알고리즘에 대해 발표하고 질의 응답하는 시간임. 1인당 논문 8분 발표와 2분 질의응답, 미팅당 1시간 정도 (목요일 정기 미팅 이후 진행)
- 스터디 날짜와 주제는 미리 정해서 공지. 주제 순서는 유지하고 발표자만 바꾸는 것은 가능
- 최종 발표 날짜: 1월 25일 (월) 오후 3시 (장소 추후 공지)

<table>
  <tr><th>주차</th><th>주제</th><th>인원</th><th>알고리즘</th><th>담당</th></tr>
  <tr><td rowspan="2">2주차</td><td>모방학습</td><td>2명</td><td>BC, <a href="https://arxiv.org/abs/1011.0686">DAgger</a></td><td>팀1 절반</td></tr>
  <tr><td>생성형 정책</td><td>2명</td><td><a href="https://arxiv.org/abs/2210.02747">Flow matching</a></td><td>팀1 절반</td></tr>
  <tr><td>3주차</td><td>온라인 강화학습</td><td>3명</td><td><a href="https://arxiv.org/abs/1509.02971">DDPG</a>, <a href="https://arxiv.org/abs/1707.06347">PPO</a>, <a href="https://arxiv.org/abs/2402.03300">GRPO</a></td><td>팀2</td></tr>
  <tr><td>4주차</td><td>오프라인 강화학습</td><td>2명</td><td><a href="https://arxiv.org/abs/2110.06169">IQL</a>, <a href="https://arxiv.org/abs/2106.06860">TD3+BC</a></td><td>팀3</td></tr>
</table>

---

## 3. 일정

| 주차 | 미팅 | 목표와 내용 |
|---|---|---|
| 1주차 (12/21-12/27) | 킥오프, 전체 미팅 1회 | **도로 구조 제안, 세팅 완료**<br>킥오프: K-City 예제로 POMDP와 Reward 설명, 알고리즘별 코드 수정 위치 안내 (녹화)<br>1번째 미팅(1-hour): 팀별 SUMO 설치 상황 확인과 도로 구조 발표 |
| 2주차 (12/28-1/3) | 알고리즘 스터디, 전체 미팅 2회 | **BC, Flow matching 정책 (12/28~1/4)**<br>스터디(1-hour): 모방학습, 생성형 정책<br>1번째 미팅(1-hour): 도로 구조 2차 발표 (일반 차량 수 결정, 도로 확정)<br>2번째 미팅(1-hour): 확정된 도로 구현 결과 발표 |
| 3주차 (1/4-1/10) | 알고리즘 스터디, 전체 미팅 2회 | **Online RL (1/4~1/15)**<br>스터디(1-hour): 온라인 강화학습<br>1번째 미팅(1-hour): BC, Flow matching 실험 결과 발표<br>2번째 미팅(1-hour): 팀 도로에 맞춘 필요한 Reward 선정 및 계수 조정 발표 (사용할 항목과 뺄 항목) |
| 4주차 (1/11-1/17) | 알고리즘 스터디, 전체 미팅 1회 | **Offline RL (1/15~1/24)**<br>스터디(1-hour): 오프라인 강화학습<br>1번째 미팅(1-hour): Online RL 실험 결과 발표, 하이퍼파라미터가 잘 되지 않은 부분 질문 |
| 5주차 (1/18-1/24) | 전체 미팅 1회 | 1번째 미팅(1-hour): Offline RL 실험 결과 발표 <br>팀 간 노하우 공유(조교 없이 학생들끼리 추가적으로 미팅 진행) |
| 6주차 (1/25) | | **최종 발표** |

---

## 4. 코드

**설치**

Python 3.10 이상에서 다음 명령으로 설치함. SUMO 1.28(`sumo`, `sumo-gui`, `netedit`)도 함께 설치되므로 따로 설치하지 않아도 됨.

```bash
conda create -n urp python=3.10 -y
conda activate urp
pip install -r requirements.txt
sumo --version          # "Eclipse SUMO sumo 1.28.0" 이 나오면 완료
```

다른 버전이 나오면 컴퓨터에 예전 SUMO가 설치되어 있고 `SUMO_HOME`이 그쪽을 가리키는 경우임. 이 환경에서만 새 SUMO를 쓰도록 설정한 뒤 `conda activate urp`를 다시 실행함.

```bash
conda env config vars set SUMO_HOME=$(python -c "import sumo, os; print(os.path.dirname(sumo.__file__))") PYTHONPATH=
```

### 4.1 전체 코드 구조

```text
URP_winter2027/
│
├── env/
│   ├── kcity_config.py         # 도로망·ego 경로·일반 차량·Reward 계수 설정
│   ├── sumo_kcity/             # SUMO 도로망 파일 (.net.xml)
│   ├── kcity_env.py            # Gymnasium 환경, Observation 계산, 충돌·도착 판정
│   ├── kcity_traffic.py        # 일반 차량 경로 생성
│   ├── reward_unified.py       # Unified Reward 계산
│   └── kcity_expert.py         # 규칙 기반 전문가 (BC·DAgger 정답, 데이터셋 수집)
│
├── algorithms/
│   ├── dagger.py               # BC, DAgger
│   ├── flow_matching.py        # Flow matching
│   ├── awr_flow_matching.py    # AWR Flow matching
│   ├── ddpg.py                 # DDPG
│   ├── ppo.py                  # PPO
│   ├── grpo.py                 # GRPO
│   ├── iql.py                  # IQL
│   └── ddpg_bc.py              # DDPG+BC
│
├── utils/
│   ├── networks.py             # 정책·가치 신경망
│   ├── buffer.py               # 학습 경험 저장
│   ├── vec_env.py              # 병렬 환경 (PPO, GRPO에서 SUMO 여러 개를 동시에 실행)
│   ├── kcity_eval.py           # 주행 성능 평가
│   └── logger.py               # CSV·TensorBoard·W&B 로그 기록
│
├── check_kcity_env.py          # 도로 환경 확인 (경로 연결, 교차로 종류, 전문가 주행, Observation 범위)
├── play_kcity.py               # sumo-gui로 주행 화면 보기 (전문가 또는 학습한 모델)
├── render_kcity.py             # 주행 영상을 mp4로 저장 (화면 없이)
├── collect_kcity_data.py       # 모방학습·오프라인 RL 데이터셋 수집
├── train_kcity.py              # 모든 알고리즘의 학습과 평가
│
├── data/kcity/                 # 데이터셋 (expert.npz, mixed.npz)
└── results_kcity/              # 학습 모델과 실험 결과
```

프로젝트를 진행하면서 모든 파일을 수정할 필요는 없음. 팀에서 수정하는 파일은 다음 세 가지임.

| 바꾸는 내용 | 파일 |
|---|---|
| 도로 구조 | `env/sumo_kcity/` 안의 도로망 파일 |
| 도로망 파일 이름, ego 경로, 일반 차량, Reward 계수 | `env/kcity_config.py` |
| 알고리즘별 하이퍼파라미터 | `train_kcity.py` 맨 위 (45 ~ 85줄) |

파일 이름에 `kcity`가 붙어 있지만 K-City 전용 코드는 아님. 도로망 파일과 `kcity_config.py`만 바꾸면 다른 도로에서도 그대로 동작함.

---

### 4.2 설계한 도로로 바꾸기

팀에서 만든 SUMO 도로망(`.net.xml`)을 넣고, 학습 전에 환경이 제대로 동작하는지 확인하는 순서는 다음과 같음.

```text
1. 도로망 파일을 env/sumo_kcity/에 넣기
        ↓
2. kcity_config.py 수정 (도로망 파일, ego 경로, 일반 차량)
        ↓
3. check_kcity_env.py로 경로 확인
        ↓
4. 규칙 기반 전문가로 주행 확인 (완주율, 교통 정체)
        ↓
5. Observation 찍어 보기, 주행 화면 확인
        ↓
6. Reward 항목 정하기 (4.3)
        ↓
7. 데이터셋 수집 → 학습 (4.4)
```

도로와 환경 확인이 끝나기 전에 긴 학습을 시작하지 않음. 환경 오류는 학습 시간을 늘려도 해결되지 않음.

#### Step 1. 도로망 파일 넣기

팀에서 만든 `.net.xml`을 `env/sumo_kcity/`에 넣음. 신호등이 없는 도로망이어야 함 (신호를 일부 허용한 경우는 Step 2의 `ADD_FILES`, `ROUTE_TLS` 참고).

#### Step 2. `env/kcity_config.py` 수정

```python
NET_FILE = "my_road.net.xml"            # env/sumo_kcity/ 안의 도로망 파일 이름
ADD_FILES = []                          # 추가 파일 (신호 프로그램 등). 신호가 없으면 비워 둠

ROUTE = ("e1 e2 e3 e4 e5").split()      # ego가 출발부터 도착까지 지나갈 Edge 목록 (순서대로)
GOAL_EDGE = ROUTE[-1]                   # 이 Edge에 들어서면 도착
ROUTE_TLS = []                          # ego 경로 위의 신호 (신호가 없으면 비워 둠)
OTHER_TLS = []
```

ego 경로의 Edge 목록은 출발 Edge와 도착 Edge만 정하고 SUMO의 최단 경로로 뽑으면 편함.

```python
import sumolib
net = sumolib.net.readNet("env/sumo_kcity/my_road.net.xml")
path, _ = net.getShortestPath(net.getEdge("출발 Edge ID"), net.getEdge("도착 Edge ID"))
print(" ".join(e.getID() for e in path))      # 이 결과를 ROUTE에 붙여 넣음
```

최단 경로가 원하는 교차로를 지나지 않으면, 중간 Edge를 정해 두 번에 나눠 뽑고 이어 붙임.

일반 차량은 `TRAFFIC`에서 설정함. 일반 차량의 경로는 ego 경로를 보고 자동으로 만들어지므로, 경로를 직접 작성할 필요는 없음.

```python
TRAFFIC = {
    "n_veh": 80,             # 일반 차량 수 (중심값)
    "n_range": 5,            # 에피소드마다 n_veh ± n_range 대 중에서 뽑음
    "w_opp": 0.75,           # 비보호 좌회전 지점의 맞은편 직진 차량 비중
    "w_cross": 0.15,         # ego 경로를 옆에서 가로지르는 차량 비중 (나머지는 아무 도로)
    "route_cost": 6.0,       # 클수록 ego와 같은 차선을 따라가는 일반 차량이 줄어듦
    "lane_cap": 0.15,        # 한 도로에 일반 차량이 몰리지 않도록 하는 차선당 통행량 상한 (대/s)
    "no_left_junctions": [], # 일반 차량이 좌회전하지 않을 교차로 ID (일반 차량끼리 교차로에서 겹치는 곳)
    "timegap_minor": 1.0,    # 일반 차량이 양보할 때 받아들이는 최소 간격 (s). 작을수록 덜 양보함
    "impatience": 0.0,       # 오래 기다릴수록 작은 틈에도 진입하는 정도 (0 ~ 1)
    ...
}
```

| 값 | 의미 | 언제 바꾸나 |
|---|---|---|
| `n_veh`, `n_range` | 일반 차량 수 | 교차로에 차량이 너무 적거나 도로 전체가 막힐 때 |
| `w_opp`, `w_cross` | 일반 차량을 어디로 많이 보낼지 | 비보호 좌회전 맞은편이나 옆에서 가로지르는 차량이 부족할 때 |
| `route_cost` | ego 경로를 따라가는 일반 차량을 줄이는 정도 | ego 앞에 같은 차선 차량이 줄지어 막힐 때 |
| `lane_cap` | 도로 한 곳에 차량이 몰리는 것을 막음 | 특정 진입로에 차량이 끊이지 않고 이어질 때 |
| `no_left_junctions` | 일반 차량 좌회전 금지 교차로 | 일반 차량끼리 교차로 안에서 겹쳐 지나갈 때 |
| `timegap_minor`, `impatience` | 일반 차량의 양보 성향 | 일반 차량이 너무 소극적이거나 너무 공격적일 때 |

일반 차량은 에피소드 시작 전에 도로 곳곳에 배치되고 끝나지 않는 경로로 계속 순환함. 따라서 주행 중 차량이 화면에서 갑자기 생기거나 사라지지 않음.

에피소드 길이도 도로에 맞게 정함.

```python
SIMULATION = {
    "max_time": 450.0,        # ego 출발 후 이 시간(s) 안에 도착하지 못하면 시간초과
    "warmup": (80.0, 120.0),  # ego 출발 전 일반 차량이 섞이는 시간 (s)
    ...
}
```

`max_time`은 전문가 통과 시간의 2배 정도로 둠.

#### Step 3. 경로 확인

```bash
python check_kcity_env.py
```

ego 경로가 실제로 이어지는지, 경로 위 교차로마다 회전 방향, 우선권, 비보호 좌회전 여부를 출력함.

```text
도로망: kcity_notls.net.xml   ego 경로 Edge 24개   도착 Edge: 63

  교차로     진입 Edge → 진출 Edge  회전    우선권  신호  비고
     759         54 → 77         좌회전   양보         비보호 좌회전
     169         77 → 0          좌회전   양보         비보호 좌회전
     340          0 → -65        우회전   양보
     ...
     588        -24 → -8         우회전   양보         회전교차로

경로 길이 약 996 m,  비보호 좌회전 5곳
경로 연결 정상
```

`[오류]`가 나오면 학습 전에 반드시 고침. 비보호 좌회전이 생각보다 적으면 도로망의 우선 도로 설정을 다시 확인함.

#### Step 4. 규칙 기반 전문가로 주행 확인

```bash
python check_kcity_env.py --expert 20
```

규칙 기반 전문가로 20개 에피소드를 주행하고 완주율, 충돌률, 통과 시간, 일반 차량이 서 있는 비율을 출력함.

- 전문가도 자주 완주하지 못하면 교통이 너무 막힌 것임. `n_veh`를 줄이거나 막히는 교차로를 확인함
- 일반 차량 대부분이 서 있으면 도로망 어딘가가 정체된 것임
- 반대로 전문가가 교차로에서 거의 기다리지 않고 지나가면 교통량이 너무 적은 것임. `n_veh`나 `w_opp`, `w_cross`를 늘림

전문가가 잘 지나가지 못하는 도로에서는 정책도 학습하기 어려움.

#### Step 5. Observation 확인, 주행 화면 확인

전문가가 주행하는 동안 Observation의 주요 값을 사람이 읽을 수 있는 단위(m, km/h)로 찍어 봄.

```bash
python check_kcity_env.py --obs-trace 10      # 10스텝(5 s)마다 한 줄씩 출력
```

```text
t=  20.0s  속도   36 km/h  진행  17%  차선 유지       신호등 없음  주변 [앞좌 32.2m  -36km/h, 앞우 35.6m  -35km/h, 뒤중  5.0m  -53km/h]
t=  80.0s  속도    0 km/h  진행  78%  차선 유지       신호등 없음  주변 [앞중  9.5m  -19km/h, 앞우 13.8m   -4km/h]
```

`주변`은 6칸(앞좌, 앞중, 앞우, 뒤좌, 뒤중, 뒤우)마다 가장 가까운 차량의 거리와 상대속도임. 다음을 확인함.

- 비보호 좌회전이나 회전교차로 앞에서 기다릴 때 `주변`에 맞은편 · 옆에서 오는 차량이 잡히는가?
- 경로를 따라가려면 차선을 옮겨야 하는 곳에서 `차선`이 왼쪽 또는 오른쪽으로 바뀌는가?
- `진행`이 출발할 때 0%에서 도착 직전 100%까지 늘어나는가?
- 신호등이 있는 도로라면 신호등 100 m 앞에서 `신호등 있음`이 되는가?

Observation 전체의 값 범위는 다음으로 확인함. 모든 값이 [-1, 1] 안에 있어야 함.

```bash
python check_kcity_env.py --obs
```

주행 화면은 sumo-gui로 봄 (빨간 차량이 ego).

```bash
python play_kcity.py --expert --cases 1000 1001
```

- ego가 올바른 위치에서 출발하여 도착 Edge까지 가는가?
- 비보호 좌회전과 회전교차로에서 실제로 상대 차량이 오는가?
- 일반 차량이 특정 교차로에서 멈춰 움직이지 않거나 서로 겹쳐 지나가지 않는가?

`KCITY_GUI_FULL=1`을 앞에 붙이면 ego를 따라가지 않고 경로 전체를 한 화면에 보여 줌.

#### Step 6, 7. Reward 정하기와 학습

Reward 항목은 4.3을 보고 정함. 모방학습을 위해 데이터셋을 먼저 만듦.

```bash
python collect_kcity_data.py --episodes 300
```


#### 자주 발생하는 문제

**Q1. `check_kcity_env.py`에서 연결이 없다는 오류가 나오는 경우**

- `ROUTE`의 Edge 순서가 실제 주행 순서와 같은가?
- 도로망에서 두 Edge 사이에 Connection이 있는가?
- 반대 방향 Edge(예: `12`와 `-12`)를 잘못 넣지 않았는가?


**Q2. 전문가 완주율이 낮거나 일반 차량이 멈춰 있는 경우**

- 차량 수가 교차로 용량보다 지나치게 많지 않은가?
- 한 진입로에 차량이 끊이지 않고 이어지면 `lane_cap`을 낮춤
- 교차로 안에서 일반 차량끼리 엉켜 멈추면 그 교차로를 `no_left_junctions`에 넣음


**Q3. 비보호 좌회전에서 맞은편 차량이 거의 오지 않는 경우**

- `check_kcity_env.py`의 비고에 비보호 좌회전으로 나오는가?
- 맞은편 진입로가 다른 도로와 이어져 있어 일반 차량이 들어올 수 있는가?
- `w_opp`를 늘려 봄

**Q4. 도로를 바꾼 뒤 이전에 학습한 모델이나 데이터셋이 이상한 경우**

모델과 데이터셋은 만들 때의 도로에서만 의미가 있음. 도로나 Reward를 바꾸면 데이터셋을 다시 수집하고 모델을 다시 학습함.

---

### 4.3 POMDP와 Reward

#### POMDP

ego는 SUMO 안의 모든 정보를 보는 것이 아니라, 주변 일정 범위 안의 정보만 보고 판단함 (부분관측, POMDP).
Observation과 Action은 모든 팀이 같은 것을 사용하고, 도로가 바뀌어도 SUMO 도로망에서 자동으로 계산됨.

한 스텝은 다음과 같이 진행됨.

```text
Observation (37차원) 계산
        ↓
정책이 Action 선택 [가속도, 차선변경]
        ↓
Action 수행 (SUMO 진행)
        ↓
Reward 계산, 충돌 · 도착 · 시간초과 확인
```

에피소드는 다음과 같이 시작함.

- 일반 차량을 먼저 80 ~ 120 s 동안 주행시켜 섞음 (ego 출발 전)
- ego는 경로의 첫 Edge에서 2 ~ 6 m/s로 출발함
- 학습할 때는 에피소드마다 교통이 달라지고, 평가 사례 번호가 같으면 항상 같은 교통이 나옴

**Observation (37차원)**

ego 주변의 직사각형 범위(앞뒤 100 m, 좌우 24 m) 안에 들어온 차량만 봄. 범위를 앞/뒤 × 좌/중/우 6칸으로 나누고, 칸마다 가장 가까운 차량 1대를 봄.

| | 왼쪽 칸 (8 ~ 24 m) | 가운데 칸 (좌우 8 m 안) | 오른쪽 칸 (8 ~ 24 m) |
|---|:-:|:-:|:-:|
| **앞 (0 ~ 100 m)** | 앞좌 | 앞중 (ego 앞) | 앞우 |
| **뒤 (0 ~ 100 m)** | 뒤좌 | 뒤중 (ego 뒤) | 뒤우 |

| 번호 | 내용 | 정규화 · 값 |
|---|---|---|
| `[0]` | ego 속도 | 속도 / 30 m/s |
| `[1]` | 경로 진행률 | 출발 후 주행 거리 / 경로 길이 (0 ~ 1) |
| `[2 ~ 3]` | ego 진행 방향 | sin(heading), cos(heading) |
| `[4 ~ 33]` | 6칸 × 칸에서 가장 가까운 차량 1대 (거리, 상대속도 x, 상대속도 y, 방위각 sin, 방위각 cos) | 거리 / 100 m, 상대속도 / 30 m/s<br>차량이 없는 칸은 0 |
| `[34 ~ 35]` | 목표 차선 (옮길 방향, 옮길 차선 수) | 방향: 왼쪽 +1, 오른쪽 -1, 유지 0<br>차선 수 / 3 |
| `[36]` | 신호등 유무 | 경로 위 다음 신호등이 앞 100 m 안에 있으면 1 |

- 거리는 ego와 그 차량 사이의 직선거리임
- 상대속도와 방위각은 ego 기준 좌표(진행 방향이 +x, 왼쪽이 +y)로 계산함
- 목표 차선은 SUMO가 ego 경로를 보고 계산함. 갈림길 전에 경로를 따라갈 수 있는 차선으로 미리 옮기도록 알려 줌
- 신호등은 있는지만 봄

**에피소드 종료**

| 종료 | 조건 |
|---|---|
| 도착 | 경로의 마지막 Edge에 들어섬 |
| 충돌 | ego가 다른 차량과 부딪힘 (차량 몸체가 겹치면 충돌로 판정) |
| 시간초과 | 출발 후 `max_time`(450 s)이 지남 |


**Action (2차원)**

```python
action = [accel_raw, lane_change_raw]
```

| 값 | 범위 | 의미 |
|---|---|---|
| `accel_raw` | `[-1, 1]` | 가속도 = `accel_raw` × 5.4 m/s² (가속과 감속이 같은 크기) |
| `lane_change_raw` | `[-1, 1]` | 0.33 이상이면 왼쪽, -0.33 이하면 오른쪽, 그 사이면 차선 유지 |

- ego는 SUMO의 안전 제어를 끈 상태로 주행함. 앞차나 교차로 상대 차량과 부딪히면 실제로 충돌함
- 바로 옆 차량과 부딪히는 차선변경, 없는 차선으로의 차선변경은 실행되지 않음 (`lc_penalty`로 감점)


#### Unified Reward

여러 도로 유형(교차로, 회전교차로, 합류, 신호)에 필요한 항목을 모두 모아 둔 Reward임. 계수를 0으로 두면 그 항목은 사용하지 않음.
계수는 `env/kcity_config.py`의 `REWARD`에서 정하고, 모든 값은 1스텝당 값임.

| 항목 | 언제 받는가 | K-City 계수 |
|---|---|---|
| `default_reward` | 매 스텝 (음수이므로 오래 걸릴수록 손해, 빠른 완주 유도) | -1 |
| `rl_desired_speed` | 매 스텝, 목표속도에 가까울수록 큼 (규정속도 초과 시 음수) | 1 |
| `leader_uns_penalty` | 앞차와 거리가 안전거리보다 짧을 때 | 0.3 |
| `uns4IDM_penalty` | 차선을 바꿔 뒤차의 안전거리를 침범했을 때 | 0.3 |
| `yield_penalty` | 교차로 진입 순간, 관측 범위 안의 우선권 있는 차량이 ego 때문에 급하게 서야 할 때 | 20 |
| `jerk_penalty` | 가속도가 급하게 바뀔 때 | 0.1 |
| `lc_penalty` | 차선변경 1회 | 1 |
| `idle_penalty` | 이유 없이 서 있을 때 (앞차와 멀리 떨어져 정지 등) | 1 |
| `rampWaiting_penalty` | 합류 차선에서 서 있을 때 | 0 |
| `accident_penalty` | 충돌 (에피소드 종료) | 600 |
| `red_light_penalty` | 빨간불 통과 (에피소드 종료) | 0 |
| `success_reward` | 도착 (에피소드 종료) | 10 |
| `timeout_penalty` | 시간초과 | 20 |

#### 도로 유형별 사용 항목

온라인 강화학습에서는 Reward를 직접 설계해야 함. 위의 Unified Reward를 예시로 삼아, 설계한 도로 구조에 필요한 항목만 켜서 사용하면 됨 (필요 없는 항목은 계수 0).

O: 사용, △: 그 상황이 있으면 사용, -: 사용 안 함 (계수 0)

| 항목 | 무신호 교차로, 비보호 좌회전 (K-City) | 회전교차로 | 합류 (램프, 차선 감소) | 신호 교차로 |
|---|:-:|:-:|:-:|:-:|
| `default_reward`, `rl_desired_speed` | O | O | O | O |
| `leader_uns_penalty`, `jerk_penalty`, `idle_penalty` | O | O | O | O |
| `accident_penalty`, `success_reward`, `timeout_penalty` | O | O | O | O |
| `yield_penalty` | O | O | O | △ |
| `uns4IDM_penalty`, `lc_penalty` | △ | △ | O | △ |
| `rampWaiting_penalty` | - | - | O | - |
| `red_light_penalty` | - | - | - | O |

- 무신호 교차로: 비보호 좌회전에서 우선권 있는 차량 앞으로 밀고 들어가는 것을 `yield_penalty`로 막음
- 회전교차로: 진입할 때 회전 중인 차량에 양보해야 하므로 `yield_penalty`가 핵심임. 1차로 회전교차로라면 차선변경 관련 항목은 0
- 합류: 끼어들기가 핵심이므로 `uns4IDM_penalty`와 `lc_penalty`를 사용하고, 합류 차선 끝에서 멈춰 버리는 것을 `rampWaiting_penalty`로 막음
- 신호 교차로: 빨간불 통과를 `red_light_penalty`로 막음 (예: 100)

계수 시작값은 K-City 값을 기준으로 하고, 회전교차로와 합류는 다음 값부터 시작해 볼 수 있음.

| 항목 | 회전교차로 | 합류 |
|---|---|---|
| `yield_penalty` | 20 | 20 |
| `uns4IDM_penalty` / `lc_penalty` | 0 / 0 (1차로) | 0.3 ~ 1 / 0.5 |
| `rampWaiting_penalty` | 0 | 0.5 ~ 1 |

> **주의:** 항목 사이의 상대 크기를 확인함.
> 충돌 감점이 시간 손해에 비해 너무 작으면, 빨리 가다가 가끔 충돌하는 정책이 안전한 정책보다 Reward가 높아짐.
> 반대로 양보 감점이 너무 크면 교차로 진입 자체를 피해 계속 서 있는 정책이 학습됨.
> 충돌 감점은 최소한 \|`default_reward`\| / (1 - γ)보다 크게 둠 (γ = 0.99이면 100).

---

### 4.4 알고리즘별 하이퍼파라미터

모든 알고리즘에서 바꾸는 값은 `train_kcity.py` 맨 위(45 ~ 85줄)에 모여 있음. 이 부분만 수정하고 학습함.

```bash
python train_kcity.py --algo <알고리즘> --seed 0
# <알고리즘>: bc, dagger, flow_matching, awr_flow_matching, ddpg, ppo, grpo, iql, ddpg_bc
```

학습이 끝나면 학습 중에 보지 않은 사례 100개로 평가한 결과가 `results_kcity/<실험이름>/eval_final.json`에 저장됨 (충돌률, 완주율, 시간초과율, 통과 시간, 승차감 등).
같은 설정이라도 seed에 따라 결과 차이가 크므로, seed 2 ~ 3개의 평균으로 비교함.

학습한 모델의 주행은 다음으로 봄.

```bash
python play_kcity.py --run results_kcity/<실험이름> --cases 1000 1001
```

<details>
<summary>W&B(Weights & Biases)로 학습 기록 보기</summary>

학습 곡선과 평가 결과를 웹에서 보고 팀원과 공유할 수 있음. 각자 자기 계정으로 로그인하면 그 계정에 기록이 올라감.

**1. 가입과 로그인**

- [wandb.ai](https://wandb.ai)에서 가입 (GitHub 또는 Google 계정으로 가입 가능, 학생은 무료)
- 로그인 후 [wandb.ai/authorize](https://wandb.ai/authorize)에서 API key를 복사
- 학습할 컴퓨터의 터미널에서 로그인

```bash
pip install wandb       # 설치되어 있지 않은 경우
wandb login             # 복사한 API key를 붙여 넣음
```

**2. 학습하면서 바로 올리기**

```bash
python train_kcity.py --algo ppo --seed 0 --wandb online
```

`--wandb`의 기본값은 `offline`임. `offline`은 로그인하지 않아도 되고, 기록을 `results_kcity/<실험이름>/wandb/` 안에 저장함. 나중에 다음으로 올릴 수 있음.

```bash
wandb sync results_kcity/<실험이름>/wandb/offline-run-*
```

W&B를 쓰지 않으려면 `--wandb off`로 둠. CSV와 TensorBoard 기록은 W&B와 상관없이 `results_kcity/<실험이름>/`에 남음.

**3. 팀원 기록을 한 곳에 모으기**

팀마다 W&B 팀(Team)을 하나씩 만들어 기록을 모음.

| 팀 | W&B 팀 이름 |
|---|---|
| 1팀 | `urp-kcity-team1` |
| 2팀 | `urp-kcity-team2` |
| 3팀 | `urp-kcity-team3` |

- 팀 대표 1명이 [wandb.ai/create-team](https://wandb.ai/create-team)에서 위 이름으로 팀을 만듦
- Team settings → Members → Invite members에서 팀원 전원을 Member로 초대함. 공지된 운영 계정은 Admin으로 초대함
- 초대는 W&B에 가입한 이메일로만 됨. 초대받은 사람은 메일의 링크를 눌러 수락함
- 무료 계정은 팀 인원이 5명까지임

실행할 때 자기 팀 이름을 붙임.

```bash
WANDB_ENTITY=urp-kcity-team1 python train_kcity.py --algo ppo --seed 0 --wandb online
```

기록은 `https://wandb.ai/<팀 이름>/urp-kcity`에서 봄. 이 페이지는 첫 실험을 올린 뒤에 생김.

**4. 화면에서 보는 것**

- 프로젝트 이름은 `urp-kcity`, 알고리즘별로 묶여서(group) 보임
- `eval/` : 학습 중 평가 (완주율, 충돌률, 시간초과율, 통과 시간 등)
- `episode/` : 학습 중 끝난 에피소드의 Reward와 결과 (`running_` 이 붙은 값은 최근 100개 평균)
- `train/` : 학습 손실 등 알고리즘별 학습 지표
- 각 실험의 Config에 사용한 하이퍼파라미터와 환경 설정이 모두 기록되므로, 어떤 설정으로 학습했는지 다시 찾을 수 있음

</details>

#### BC, DAgger (45 ~ 48줄)

```python
IL_LR = 3e-4                 # 학습률. 크면 빨리 배우지만 요동, 작으면 느림 (예: 1e-4, 3e-4, 1e-3)
IL_HIDDEN = (256, 256)       # 네트워크 크기 (은닉층별 뉴런 수). 예: (128, 128), (256, 256), (512, 512)
DAGGER_BETA0 = 0.5           # (DAgger) 데이터를 모을 때 규칙 기반 전문가를 부르는 비율 (첫 반복)
```

- `DAGGER_BETA0`은 반복마다 0.5배로 줄어듦. 1.0이면 처음에는 전문가가 주행함

#### Flow matching, AWR Flow matching (51줄)

```python
FLOW_STEPS = 10              # 노이즈 → 행동 적분 스텝 수. 많을수록 정확하지만 느림 (예: 1, 5, 10, 20)
```

- 두 알고리즘이 같은 값을 사용하고, 학습률은 모든 팀이 같은 값을 사용함
- Flow matching은 전문가 데이터(`expert.npz`)의 행동 분포를 그대로 학습함
- AWR Flow matching은 섞인 데이터(`mixed.npz`)를 사용하며, 행동마다 얼마나 좋았는지(advantage)를 Q, V로 계산하여 좋은 행동일수록 크게 학습함. 데이터에 섞인 실수 행동은 덜 따라 함

#### DDPG (54 ~ 61줄)

```python
DDPG_GAMMA = 0.99            # 할인율 γ. 0.99 ≈ 50초 앞을, 0.9 ≈ 5초 앞을 봄
DDPG_REWARD = dict(          # Reward 계수 (DDPG 학습에서만 kcity_config.py의 REWARD를 덮어씀)
    default_reward=-1.0,
    rl_desired_speed=1.0,
    yield_penalty=20.0,
    accident_penalty=600.0,
    idle_penalty=1.0,
)
```

#### PPO (62 ~ 70줄)

```python
PPO_LR = 3e-4                # 학습률 (예: 1e-4, 3e-4, 1e-3)
PPO_REWARD = dict(...)       # Reward 계수 (DDPG_REWARD와 같은 방식)
PPO_ENTROPY = 0.0            # 엔트로피 보너스. 크면 오래 탐색
```

- 온라인 강화학습의 critic은 MLP를 사용함
- PPO는 SUMO 8개를 동시에 실행하여 경험을 모음 (`utils/vec_env.py`). CPU 코어가 부족하면 `--set n_envs=4`처럼 실행할 때 줄임

#### GRPO (71 ~ 79줄)

```python
GRPO_LR = 3e-4               # 학습률
GRPO_REWARD = dict(...)      # Reward 계수 (DDPG_REWARD와 같은 방식)
GRPO_GROUP = 8               # 그룹 크기: 같은 교통 상황에서 동시에 주행해 비교할 에피소드 수
```

- GRPO는 critic을 사용하지 않음. 같은 교통 상황(같은 seed)에서 에피소드를 `GRPO_GROUP`개 동시에 주행하고, 그룹 안에서 Reward 합을 비교하여 평균보다 잘한 주행의 행동을 늘림
- `GRPO_GROUP`개의 SUMO를 동시에 실행하므로, 그룹을 키우면 CPU 코어도 그만큼 필요함

#### IQL, DDPG+BC (82 ~ 85줄)

```python
IQL_ACTOR_LR = 3e-4          # (IQL) actor 학습률
IQL_CRITIC_LR = 3e-4         # (IQL) critic 학습률
IQL CRITIC ARCHITECTURE      # (IQL) critic architecture Transformer
DDPGBC_ALPHA = 2.5           # (DDPG+BC) α. 클수록 Q(보상) 쪽, 작을수록 BC(전문가 흉내) 쪽
```

- 오프라인 강화학습은 데이터셋에 기록된 Reward를 사용함. Reward 계수를 바꾸면 데이터셋 수정 필요함

> **주의:** Reward가 높아졌다고 주행이 좋아졌다고 판단하지 않음.
> 충돌률, 완주율, 시간초과율과 SUMO GUI의 실제 주행을 함께 확인함.

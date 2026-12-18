# 편집기

분석 결과를 고치는 곳입니다. 화면 가운데, 트랙 정보 오른쪽에 있습니다.

![편집기](../images/ko-KR/editor_page_0.png)

## 기본 사용법

- 위쪽의 **비트그리드**, **KEY**, **프레이즈**, **CUE**로 페이지를 고릅니다(`F1`~`F4`). 창이 넓으면 페이지가 둘 또는 넷씩 나란히 보입니다. 이때는 고른(`F1`~`F4`) 또는 마지막으로 클릭한 페이지가 현재 페이지로 선택 줄에 표시되고, 여러 페이지에 있는 단축키는 그 페이지에 적용됩니다.
- 도구는 **플레이헤드가 있는 구간**에 적용됩니다. 고칠 곳으로 이동한 뒤 도구를 누릅니다.
- 바뀐 곳은 메인 뷰와 오버뷰에서 한 번 깜빡입니다(**설정 > 보기 > 표시**의 **변경된 부분 강조**로 끌 수 있습니다).
- 오른쪽 끝의 세 버튼은 실행 취소(`Ctrl+Z`), 다시 실행(`Ctrl+Y`), 저장(`Ctrl+S`)입니다. 저장하기 전까지는 라이브러리에 반영되지 않습니다.
- 모든 도구에 단축키가 있습니다. 버튼에 마우스를 올리면 설명과 단축키가 보입니다.

단축키는 수식 키로 성격이 나뉩니다. 수식 키가 없으면 데이터를 바꾸지 않고, `Ctrl`은 편집, `Ctrl+Shift`는 삭제입니다.

## 비트그리드

곡은 하나 이상의 **구간**으로 나뉘고, 구간마다 BPM(또는 시작 BPM에서 끝 BPM까지 이어지는 램프), 박자, 다운비트가 있습니다. 템포나 박자가 바뀌는 곳에서 구간이 나뉩니다. 페이지 아래 줄에 지금 구간의 번호, 구간 안에서의 경과 시간, 남은 시간이 표시됩니다.

![비트그리드 페이지](../images/ko-KR/editor_page_0.png)

**편집 범위**

| 버튼 | 동작 |
|---|---|
| ![](../images/ko-KR/ctl/editor0_001.png) | 전체: 이동과 BPM x2 / x1/2를 모든 구간에 적용합니다 |
| ![](../images/ko-KR/ctl/editor0_002.png) | 현재 구간: 이동과 BPM x2 / x1/2를 이 구간에만 적용합니다 |

**위치 맞추기**

| 버튼 | 동작 |
|---|---|
| ![](../images/ko-KR/ctl/editor0_003.png) ![](../images/ko-KR/ctl/editor0_008.png) | 반 박 앞당기기 / 늦추기 |
| ![](../images/ko-KR/ctl/editor0_004.png) ![](../images/ko-KR/ctl/editor0_007.png) | 10 ms 앞당기기 / 늦추기 |
| ![](../images/ko-KR/ctl/editor0_005.png) ![](../images/ko-KR/ctl/editor0_006.png) | 1 ms 앞당기기 / 늦추기 |
| ![](../images/ko-KR/ctl/editor0_019.png) | 플레이헤드에 가장 가까운 박을 다운비트로 합니다 |

**BPM**

| 버튼 | 동작 |
|---|---|
| ![](../images/ko-KR/ctl/editor0_010.png) | 박에 맞춰 눌러 기준 BPM을 정합니다(탭). 2초 넘게 쉬면 탭을 새로 시작합니다. 템포가 100 %가 아닐 때는 노란색이 되고, 탭한 BPM을 곡 본래의 BPM으로 환산합니다 |
| ![](../images/ko-KR/ctl/editor0_011.png) | 기준 BPM. 직접 입력할 수도 있습니다 |
| ![](../images/ko-KR/ctl/editor0_009.png) | 기준 BPM과 탭 기록을 지웁니다 |
| ![](../images/ko-KR/ctl/editor0_012.png) | 기준 BPM을 현재 구간에 지정합니다(다운비트는 구간 시작) |
| ![](../images/ko-KR/ctl/editor0_013.png) | 기준 BPM을 현재 구간의 시작 템포로 합니다(끝 템포까지 이어지는 램프) |
| ![](../images/ko-KR/ctl/editor0_014.png) | 기준 BPM을 현재 구간의 끝 템포로 합니다(시작 템포에서 이어지는 램프) |
| ![](../images/ko-KR/ctl/editor0_020.png) ![](../images/ko-KR/ctl/editor0_021.png) | BPM을 절반 / 두 배로 합니다. 다운비트는 유지됩니다 |
| ![](../images/ko-KR/ctl/editor0_015.png) | 현재 구간의 비트그리드를 오디오에서 다시 분석합니다. 기준 BPM이 있으면 그 BPM으로 분석합니다 |

**구간**

| 버튼 | 동작 |
|---|---|
| ![](../images/ko-KR/ctl/editor0_016.png) | 현재 구간을 플레이헤드에서 나눕니다 |
| ![](../images/ko-KR/ctl/editor0_017.png) ![](../images/ko-KR/ctl/editor0_018.png) | 이전 / 다음 구간을 현재 구간에 합칩니다(현재 템포와 위상 유지) |
| ![](../images/ko-KR/ctl/editor0_022.png) ![](../images/ko-KR/ctl/editor0_023.png) ![](../images/ko-KR/ctl/editor0_024.png) ![](../images/ko-KR/ctl/editor0_025.png) | 현재 구간의 박자를 3/4, 4/4, 5/4, 7/4로 정합니다 |
| ![](../images/ko-KR/ctl/editor0_027.png) | 다른 박자(1/4~8/4)로 정합니다 |
| ![](../images/ko-KR/ctl/editor0_026.png) | 메트로놈을 켜고 끕니다(`M`) |

### 비트그리드 고치는 순서

1. 메트로놈을 켜고 곡의 앞부분을 들어 봅니다.
2. 박이 전체적으로 밀려 있으면 **전체** 범위에서 1 ms / 10 ms 이동으로 맞춥니다.
3. 마디의 첫 박이 틀렸으면 실제 첫 박으로 이동해 다운비트 버튼을 누릅니다.
4. 중간에 템포가 바뀌는데 그리드가 따라가지 못하면, 바뀌는 곳에서 구간을 나누고 그 구간을 다시 분석하거나 TAP으로 BPM을 정합니다.
5. BPM이 두 배나 절반으로 읽혔으면 x2 / x1/2를 누릅니다.

## KEY

키가 바뀌는 곡은 키 구간으로 나뉩니다. 키는 Alphanumeric과 일반 조성 표기로 함께 보여 줍니다(예: `8B / C`).

![KEY 페이지](../images/ko-KR/editor_page_1.png)

| 버튼 | 동작 |
|---|---|
| ![](../images/ko-KR/ctl/editor1_001.png) ![](../images/ko-KR/ctl/editor1_002.png) | 키를 바꾸는 도구를 트랙 전체 / 현재 구간에 적용합니다 |
| ![](../images/ko-KR/ctl/editor1_003.png) ![](../images/ko-KR/ctl/editor1_004.png) | 경계를 한 박씩 / 한 마디씩 옮깁니다 |
| ![](../images/ko-KR/ctl/editor1_005.png) ![](../images/ko-KR/ctl/editor1_006.png) | 현재 키 구간의 시작을 앞당기기 / 늦추기 |
| ![](../images/ko-KR/ctl/editor1_007.png) ![](../images/ko-KR/ctl/editor1_008.png) | 현재 키 구간의 끝을 앞당기기 / 늦추기 |
| ![](../images/ko-KR/ctl/editor1_009.png) | 트랙 전체의 키를 다시 분석합니다 |
| ![](../images/ko-KR/ctl/editor1_010.png) | 현재 키 구간의 키를 다시 분석합니다 |
| ![](../images/ko-KR/ctl/editor1_019.png) | 키를 Alphanumeric 휠에서 고릅니다. 트랙 전체 범위에서는 곡 전체가 그 키의 한 구간이 됩니다 |
| ![](../images/ko-KR/ctl/editor1_011.png) ![](../images/ko-KR/ctl/editor1_012.png) | 반음 내림 / 올림 |
| ![](../images/ko-KR/ctl/editor1_013.png) ![](../images/ko-KR/ctl/editor1_014.png) | 5도권에서 한 칸 내림 / 올림(Alphanumeric -1 / +1) |
| ![](../images/ko-KR/ctl/editor1_020.png) | 나란한조로 바꿉니다(C ↔ Am) |
| ![](../images/ko-KR/ctl/editor1_015.png) | 현재 키 구간을 플레이헤드에 가장 가까운 박에서 나눕니다 |
| ![](../images/ko-KR/ctl/editor1_016.png) ![](../images/ko-KR/ctl/editor1_017.png) | 이전 / 다음 키 구간을 현재 구간에 합칩니다(현재 키 유지) |
| ![](../images/ko-KR/ctl/editor1_018.png) | 키가 같은 이웃 구간을 모두 합칩니다 |

들리는 키가 곡의 키와 다를 때(덱의 KEY 시프트, 또는 MT를 끄고 템포를 바꿨을 때)는 키를 바꾸는 도구가 노란색이 됩니다. 이 도구가 바꾸는 것은 여전히 곡 본래의 키입니다.

### 귀로 키 확인하기

오른쪽의 세 버튼은 다시 누를 때까지 현재 키의 소리를 음악 아래에 깔아 줍니다. 플레이헤드 위치의 키를 따라가고, 정지 중에도 울립니다.

| 버튼 | 소리 | 확인하는 것 |
|---|---|---|
| ![](../images/ko-KR/ctl/editor1_021.png) | 근음 | 음악이 머무는 음처럼 느껴지면 으뜸음이 맞습니다 |
| ![](../images/ko-KR/ctl/editor1_022.png) | 근음과 5도 | 처음부터 끝까지 자연스러우면 맞는 키입니다. 계속 부딪히면 반음이나 5도 이동을 시도하거나, 키가 바뀐 곳을 찾습니다 |
| ![](../images/ko-KR/ctl/editor1_023.png) | 으뜸화음 | 근음은 맞는데 화음이 부딪히면 장조 / 단조를 바꿔 보고, 멜로디가 계속 다른 곳으로 해결되면 나란한조를 시도합니다 |

## 프레이즈

곡의 구성(인트로, 벌스, 코러스 등)입니다. 프레이즈는 메인 뷰와 오버뷰에 색 띠로 표시되고, 같은 라벨이 여러 번 나오면 번호가 붙습니다(Verse1, Verse2 …).

![프레이즈 페이지](../images/ko-KR/editor_page_2.png)

| 버튼 | 동작 |
|---|---|
| ![](../images/ko-KR/ctl/editor2_001.png) ![](../images/ko-KR/ctl/editor2_002.png) | 경계를 한 박씩 / 한 마디씩 옮깁니다 |
| ![](../images/ko-KR/ctl/editor2_003.png) ![](../images/ko-KR/ctl/editor2_004.png) | 현재 프레이즈의 시작을 앞당기기 / 늦추기 |
| ![](../images/ko-KR/ctl/editor2_005.png) ![](../images/ko-KR/ctl/editor2_006.png) | 현재 프레이즈의 끝을 앞당기기 / 늦추기 |
| ![](../images/ko-KR/ctl/editor2_007.png) | 지금 비트그리드로 트랙 전체의 프레이즈를 다시 분석합니다 |
| ![](../images/ko-KR/ctl/editor2_008.png) | 현재 프레이즈를 플레이헤드에 가장 가까운 박에서 나눕니다 |
| ![](../images/ko-KR/ctl/editor2_009.png) ![](../images/ko-KR/ctl/editor2_010.png) | 이전 / 다음 프레이즈를 현재 프레이즈에 합칩니다(현재 라벨 유지) |
| ![](../images/ko-KR/ctl/editor2_011.png) | CUE 포인트를 모두, 지금 프레이즈에 CUE 규칙(**설정 > 분석 > CUE**)을 적용한 것으로 바꿉니다 |
| ![](../images/ko-KR/ctl/editor2_012.png) | 현재 프레이즈의 라벨을 지웁니다(UNASSIGNED) |
| ![](../images/ko-KR/ctl/editor2_022.png) | 누르고 있는 동안 지나가는 박을 셉니다. 옆 칸에 센 박 수와 지금 위치의 마디.박이 표시됩니다 |

**라벨**: 오른쪽 버튼으로 현재 프레이즈의 라벨을 정합니다.

| 라벨 | 뜻 |
|---|---|
| LEAD_IN | 곡 맨 앞의 짧은 도입부 |
| INTRO | 인트로 |
| VERSE | 벌스(A멜로, B멜로) |
| CHORUS | 코러스(후렴, 사비) |
| BREAK_CHORUS | 악기가 빠지고 조용해지는 후렴(오치사비) |
| BRIDGE | 브리지(C멜로) |
| OUTRO | 아웃트로 |
| INTERLUDE | 간주 |
| SILENCE | 무음 |

INTRO, INTERLUDE, OUTRO는 다른 곡과 섞기 좋은 구간입니다. 믹스 지점이 되므로 이 세 라벨의 경계를 특히 정확하게 맞추는 것이 좋습니다. 곡이 후렴으로 끝나면 끝까지 CHORUS로 두고, 후렴과 다른 마무리가 있을 때만 OUTRO를 씁니다.

라벨 이름과 오버뷰의 약자는 **설정 > 보기 > 프레이즈 라벨**에서 바꿀 수 있습니다.

## CUE

JumpCUE와 CUE 포인트를 편집합니다.

- **JumpCUE**: 곡 안에서 서로 자연스럽게 이어지는 지점입니다. 같은 색의 JumpCUE끼리 점프할 수 있습니다. 슬롯은 A~Z 26개이고, 단축키는 A~H에 쓸 수 있습니다.
- **CUE 포인트**: 곡의 주요 지점(프레이즈의 시작 등)에 찍는 표시입니다. 개수 제한이 없습니다.

![CUE 페이지](../images/ko-KR/editor_page_3.png)

왼쪽 위 두 버튼으로 JumpCUE 목록과 CUE 포인트 목록을 바꿉니다. 그 아래 화살표로 목록의 페이지를 넘깁니다(한 페이지에 슬롯 여덟 개).

### JumpCUE

| 조작 | 동작 |
|---|---|
| **SET** (`Ctrl+1`~`Ctrl+8`) | 빈 슬롯에 JumpCUE를 둡니다(가장 가까운 박) |
| **JUMP** (`1`~`8`) | 다음 박에서 그 JumpCUE로 점프합니다. 정지 중이면 플레이헤드만 옮깁니다 |
| 이름 더블클릭 | 이름을 바꿉니다 |
| 색 사각형 클릭 | JumpCUE 편집 창을 엽니다 |
| 슬롯을 다른 슬롯으로 끌기 | 슬롯을 옮깁니다(그 자리의 JumpCUE와 바뀝니다). 페이지 화살표 위에 끌고 있으면 페이지가 넘어갑니다 |
| ![](../images/ko-KR/ctl/editor3_003.png) | 지금 비트그리드로 JumpCUE를 다시 분석합니다 |

JumpCUE 편집 창에서는 코멘트를 쓰고, 색(그룹)을 바꾸고, 같은 색 JumpCUE를 한 박이나 한 마디씩 함께 옮기고(`Ctrl+G` / `Ctrl+J` / `Ctrl+K` / `Ctrl+L`: 한 마디 앞, 한 박 앞, 한 박 뒤, 한 마디 뒤), 그 JumpCUE를 삭제합니다(`Ctrl+Shift+1`~`Ctrl+Shift+8`도 삭제). 닫기 버튼이나 색 사각형을 다시 누르면 닫힙니다.

![JumpCUE 편집 창](../images/ko-KR/jc_editor.png)

### CUE 포인트

![CUE 포인트 목록](../images/ko-KR/editor_cuepoints.png)

| 조작 | 동작 |
|---|---|
| **MEMORY** (`Ctrl+T`) | 플레이헤드에 가장 가까운 박(또는 곡의 처음이나 끝)에 CUE 포인트를 둡니다 |
| **CALL** | 그 CUE 포인트로 이동합니다(재생 중이 아닐 때). `R` / `T`는 이전 / 다음 CUE 포인트입니다 |
| 색 사각형 클릭 | 색을 바꾸거나 삭제합니다. `Ctrl+Shift+R`은 플레이헤드가 있는 CUE 포인트를 삭제합니다 |
| 이름 더블클릭 | 이름을 바꿉니다 |

분석은 프레이즈를 바탕으로 CUE 포인트를 자동으로 찍습니다. **설정 > 분석 > CUE**에서 라벨마다 프레이즈의 시작, 끝, 같은 라벨의 프레이즈가 이어질 때 그 사이에 찍을지 정하고, 제한(최소 간격, 최대 개수, 먼저 남길 라벨)을 둡니다.

## 재분석과 편집

- 페이지의 재분석 버튼은 그 부분만 다시 분석합니다. 다른 부분의 편집은 그대로 남습니다.
- 재분석이 진행되는 동안에는 편집할 수 없습니다. 재생, 메트로놈, TAP, 박 세기, 키 확인 버튼, CUE 이동은 계속 쓸 수 있습니다.
- 곡 전체를 다시 분석하려면 트랙 목록에서 오른쪽 클릭 > **트랙 재분석**을 고릅니다.

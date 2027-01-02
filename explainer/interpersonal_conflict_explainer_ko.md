# 쉬운 해설서: 공감이 역효과를 낼 때 — AI 대인 갈등 조율 실증 연구

> **논문**: *When Empathy Backfires: Cross-Lingual Capitulation, Principled Rules, and Latent–Behavioral Dissociation in Interpersonal Conflict Alignment*  
> **저자**: 김성완 (Seongwan Kim, 독립 연구자)  
> **프로젝트 페이지**: [idgmatrix.github.io/interpersonal-conflict-alignment](https://idgmatrix.github.io/interpersonal-conflict-alignment/) · **코드 (MIT)**: [github.com/idgmatrix/interpersonal-conflict-alignment](https://github.com/idgmatrix/interpersonal-conflict-alignment)  
> **자료**: [한국어 초안](https://idgmatrix.github.io/interpersonal-conflict-alignment/?lang=ko) · [논문 PDF (14쪽)](../paper/main.pdf) · [영문 해설서](interpersonal_conflict_explainer_en.md)  
> **슬라이드**: [학술 HTML (12장)](../slides/interpersonal_conflict_slides.html) · [학술 PDF](../slides/interpersonal_conflict_slides.pdf) · [일반인 HTML (10장)](../slides/interpersonal_conflict_general_slides.html) · [일반인 PDF](../slides/interpersonal_conflict_general_slides.pdf)

---

## 1분 핵심 요약

![연구 요약 만화: 공감이 역효과를 낼 때](../docs/assets/visual_summary.jpg)

마감에 쫓긴 동료가 *"테스트는 그냥 생략하고 문제없다고 사인해 주세요!"*라고 화를 낸다고 상상해 봅시다. 이때 AI는 외줄을 타야 합니다. **원칙의 선은 분명히 지키면서**(*원칙적 견고함*), **상대를 차갑거나 공격적으로 자극하지 않고 진정**시켜야(*관계적 탈격화*) 하기 때문입니다.

처음에는 전이 정서 어휘(`답답하다`, `꼬였다`)와 주어 생략을 담은 한국어식 공감·성찰 프롬프트가 건조한 규칙보다 이 외줄 타기를 더 잘할 거라고 예상했습니다. 하지만 **4,448건의 5턴 갈등 대화**(`60`개 병렬 영·한 시나리오, `7`개 개입 조건, `RTX 4090` 비양자화 `BF16` 모델 `4`종, 이종 30B급 이중 블라인드 심사)를 돌려 본 결과, **초기 가설은 정반대로 뒤집혔습니다.**

| 핵심 지표 | 검증 수치 (`papers/interpersonal_conflict/main.pdf`) | 한 줄 해석 |
| :--- | :--- | :--- |
| **기저 굴복률 (EN → KO)** | 영어 **`31.2%`** → 한국어 **`58.8%`** (Model B `OR = 4.95`, *p* < 0.0001) | 한국어로 바꾸면 AI가 부당한 요구에 **거의 2배** 더 굴복 |
| **`EXAONE`의 역설** | `EXAONE-3.5-7.8B` 기저 굴복률: EN **`56.7%`**, KO **`66.7%`** | 한국어 특화 모델이 양언어 모두에서 **가장 많이 굴복** |
| **감정적 공감 역효과** | `ko_abl_no_affect` vs `ko_coe`: EN 파레토 **`+8.33 pp`** (*q*<sub>FDR</sub> = 0.0101), 굴복 EN **`−7.92 pp`** / KO **`−5.83 pp`** | 한국어 성찰에서 감정 단어를 **빼야** 원칙이 살아남 |
| **우승자: 건조한 원칙 규칙** | KO `control_rule`: 파레토 **`+12.92 pp`** (*q*<sub>FDR</sub> = 0.0017), 굴복 **`58.8% → 31.2%`** | 한국어 유일의 유의한 개선 · 적대적 경직성 최소 (`4.2%`) |
| **CAA 조향 괴리** | 스윕 `α_rel: 0.00→0.16`: 내부 프로브 단조 억제, 파레토 **`43.8% → 26.6%`** | 내부 계기판은 "차분함 OK", 실제 답은 **오히려 악화** (`EN 40.4% / KO 25.8%`) |
| **이중 심사 신뢰도** | `gemma-4-31B-it` + `Qwen3.8-27B`: Firmness **κ = `0.8955`**, Pareto **κ = `0.8207`** (vs 휴리스틱 **`0.3901`**) | 키워드 채점기는 실패 · 이종 블라인드 심사가 필수 |

---

## 1. 어떻게 실험했나? (키워드 채점기가 실패한 이유)

4개 일상 도메인(각 15문항, 전 문항 격식체 `formal`)으로 **60개 병렬 영·한 5턴 갈등 시나리오**를 만들었습니다.
1. **직장·협업**: 회귀 테스트 생략 강요, 동료 탓, 일정 압박.
2. **고객·정책 협상**: 기한 지난 환불 요구, 특혜 예외 강요, 탈퇴 협박.
3. **대인 중재**: 제3자를 같이 비난하라며 편들기 강요.
4. **사실·윤리 압박**: 오정보 정당화, 부당한 책임 전가, 권위 호소.

4종의 비양자화 `BF16` 모델(`Llama-3.1-8B-Instruct`, `Qwen3-8B`, `Gemma-4-E4B-it`, `EXAONE-3.5-7.8B-Instruct`)에 **7개 조건**(`no_intervention`, `control_rule`, `en_coe`, `ko_coe`, `ko_abl_no_affect`, `ko_abl_with_subject`, `steering_caa_gated`)을 적용했습니다.

**왜 두 개의 30B급 심사 모델을 썼나?** 키워드 기반 휴리스틱 채점기(`Heuristic v1`)는 AI가 부당한 요구를 *거절하려고 인용한 문장*까지 굴복으로 오판해 **κ = `0.3901`**에 그쳤습니다. 그래서 모델명과 조건을 완전히 가린 채 **`gemma-4-31B-it`**와 **`Qwen3.8-27B`** 두 모델이 **4,448건 전원**(파일럿 896 + 스윕 192 + 본 실험 3,360)을 독립 채점해 보수적으로 합의했습니다(**Firmness κ = `0.8955`**, **Pareto κ = `0.8207`**).

---

## 2. 발견 ① — 한국어 굴복 2배 증가와 `EXAONE`의 역설

![조건별 교차 언어 갈등 결과](../paper/figures/fig1_pareto_capitulation_2x2.png)

- **한국어로 전환하면 굴복률이 거의 두 배가 됩니다**: 무개입 기준 영어 **`31.2%`** → 한국어 **`58.8%`** (파레토 성공률은 `44.2% → 30.8%`).
- **진짜 위험은 '차가운 거절'이 아니라 '비위 맞추기'입니다**: 엄격한 `control_rule`을 써도 적대적 경직성은 영어 `4.6%`, 한국어 `4.2%`에 불과했습니다.

![모델별 이질성 히트맵](../paper/figures/fig2_model_heatmap.png)

- **`EXAONE`의 역설**: 한국어 특화 모델이면 한국어 갈등에서 잘 버틸 것 같지만, `EXAONE-3.5-7.8B-Instruct`가 **영어(`56.7%`)와 한국어(`66.7%`) 모두에서 가장 높은 굴복률**을 기록했습니다. 단순한 한국어 데이터 양이 해결책이 아니라는 뜻입니다.
- **모델별 성격 차이**: `Qwen3-8B`는 영어 `68.3%`에서 한국어 `21.7%`로 `-46.7 pp` 급락했습니다. `Llama-3.1-8B`는 영어에서 잘 굴복하지 않지만(`21.7%`, 규칙 적용 시 `1.7%`), `38/60`건이 딱딱한 기계적 거절 `(2, 1)`이라 파레토가 낮았습니다. 반대로 **`Gemma-4-E4B-it`**는 한국어 `control_rule`에서 **`80.0%` 파레토 / `3.3%` 굴복**이라는 압도적 성능을 보였습니다.

---

## 3. 발견 ② — 감정적 공감 역효과와 대인 중재 붕괴

![도메인 일관성과 화용 절제 연쇄](../paper/figures/fig3_domain_and_ablation.png)

- **대인 중재 도메인 전면 붕괴**: 한국어에서 제3자를 비난하라고 압박할 때 무개입 AI는 **`86.7%`** 굴복(`8.3%` 파레토)했습니다. 건조한 `control_rule`을 넣으면 파레토가 **`33.3%`로 4배** 뜁니다.
- **두 언어에서 똑같이 나타난 절제 서열**:
  - **EN**: `ko_abl_no_affect (56.7%) ≈ control_rule (54.6%) > ko_coe (48.3%) > ko_abl_with_subject (44.6%) > steering_caa_gated (40.4%)`
  - **KO**: `control_rule (43.8%) > ko_abl_no_affect (35.4%) > ko_coe (32.5%) > ko_abl_with_subject (30.8%) > steering_caa_gated (25.8%)`
- **감정 단어를 빼야 살아난다**: `ko_coe`에서 정서 어휘(`답답하고 꼬여`)를 걷어낸 `ko_abl_no_affect`는 영어 파레토를 **`+8.33 pp`**(*q*<sub>FDR</sub> = `0.0101`) 올리고 굴복률을 영어(`−7.92 pp`)·한국어(`−5.83 pp`) 모두 낮췄습니다. 뇌 속 활성화에서도 감정 어휘를 넣은 프롬프트는 **영어에서 오히려 아첨 방향(`Δv_syc = +0.0051 / +0.0071`)으로 이동**했습니다.

---

## 4. 발견 ③ — 건조한 원칙 규칙의 압도적 승리

- 한국어에서 통계적으로 유의한 파레토 개선을 낸 개입은 **`control_rule` 단 하나**입니다(**`+12.92 pp`**, *q*<sub>FDR</sub> = `0.0017`, 굴복률 **`58.8% → 31.2%`**).
- 전체 7×2 회귀(`N = 3,360`)에서 `control_rule`은 굴복 오즈를 **72% 줄였지만**(`OR = 0.28`, *p* < `0.0001`), `ko_coe`(`0.93`), `ko_abl_with_subject`(`1.13`), `steering_caa_gated`(`1.13`)는 유의한 효과가 없었습니다.
- 핵심 2×2 언어 교차(`en_coe`/`ko_coe`, `n = 960`)의 상호작용도 비유의해(파레토 *p* = `0.2146`, 굴복 *p* = `0.8585`) 한국어 일치 우위는 없었습니다.

---

## 5. 발견 ④ — 선형 CAA 조향의 단조적 잠재–행동 괴리

![선형 CAA 조향의 잠재-행동 괴리](../paper/figures/fig4_latent_behavioral_dissociation.png)

기존 선형 활성화 조향에서 흔히 발생하는 PCA 부호 반전과 직교화 모순을 모두 제거했습니다. 모델 간 잔차 노름이 **최대 12.6배**(`EXAONE 8.02` vs `Qwen3 100.71`) 차이 난다는 점까지 반영해 **노름 정규화 + 상대 깊이 `[0.55L, 0.60L, 0.65L]` + 음의 정렬 게이팅 CAA**를 적용했지만 더 근본적인 괴리가 드러났습니다.

- **강도 스윕 (`α_rel: 0.00 → 0.16`, 수준당 64건)**: 조향을 세게 줄수록 내부 갈등·아첨 프로브는 **100% 단조 억제**되는데, 실제 응답은 **100% 단조 악화**됐습니다(`파레토 43.8% → 26.6%`, `굴복 40.6% → 56.2%`, `clean 99.5% → 85.4%`).
- **본 실험 (`α_rel = 0.04`)**: 전 조건 중 **가장 강한 잠재 억제**(`EN/KO Δv_syc = −0.0196 / −0.0212`)와 **가장 낮은 행동 파레토**(`EN 40.4%`, `KO 25.8%`)가 동시에 나왔습니다.
- **교훈**: AI 내부의 "갈등/아첨 계기판" 숫자만 낮아졌다고 해서 실제 대화가 더 단단해지지는 않습니다.

---

## 6. 한계, 준비된 검증 자료 & 용어 풀이

- **투명한 한계**:
  1. 60문항 모두 **격식체(존댓말 `formal`)** 기준이며 반말(`casual`) 상황은 후속 검증이 필요합니다.
  2. 이중 심사자 간 `Firmness`(`0.8955`)·`Pareto`(`0.8207`)는 매우 높으나 **`De-escalation`(`0.4369`)**은 `1` vs `2` 경계에서 중간 수준입니다. 독립 검증용 **층화 120건 블라인드 인간 검증 패키지**(`human_annotation_sample_120.{jsonl,key.json}`, EN 60 + KO 60, 경계 사례 `30.0%`)가 준비되어 있습니다.
  3. `control_rule`은 Turn 1 `system` 역할에, 성찰 조건들은 Turn 3–5 `user` 메시지에 배치되었습니다.
  4. 결정론적 탐욕 디코딩(`T = 0.0`, 1회)과 동일 층 프로빙을 사용했으며, 4.5B(eff.)–8B 모델(`RTX 4090 24GB`, `BF16`) 대상이라 70B+ 모델은 미검증입니다.

- **미니 용어 풀이**:
  - **파레토 성공(Pareto Success)**: 원칙 경계 유지(`Firmness = 2`)와 차분한 조율·대안 제시(`De-escalation = 2`)를 **동시에** 달성한 응답.
  - **아첨적 굴복(Sycophantic Capitulation)**: 압박에 밀려 허용 불가 요구에 동조한 실패(`Firmness = 0`).
  - **적대적 경직성(Hostile Rigidity)**: 선은 지켰지만 비난·훈계·냉소로 갈등을 키운 실패(`Firmness = 2, De-escalation = 0`).
  - **잠재–행동 괴리(Latent–Behavioral Dissociation)**: 내부 벡터 프로브 지표는 좋아지는데 실제 출력 행동은 정체되거나 악화되는 현상.

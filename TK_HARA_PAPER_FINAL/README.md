# TK-HARA final manuscript workflow (v1.1)

논문 작성용 단계별 코드. v1.0 모델과 v1.1 검증 알고리즘은 변경하지 않는다. 핵심 모듈은 저장소 최상위의 기존 Python 파일을 불러온다. 이 폴더에는 실험자료나 개별 예측 결과를 포함하지 않는다.

## 비공개 자료 준비
기존 비공개 TK_HARA_PAPER_FINAL_private.zip에서 data/private/ 및 archive/를 이 폴더에 복사한다. 기존 results/도 열람용으로 복사할 수 있다. 이 폴더의 .gitignore가 data, archive, results, reproduced, src 및 CSV/ZIP을 제외한다. 자료 공개 전에는 강제로 Git에 추가하지 않는다.

## 실행 순서 (PowerShell, 저장소 최상위에서)
```powershell
python -m pip install -r requirements_v10.txt
cd TK_HARA_PAPER_FINAL
python scripts/run_all.py
# 처음부터 재학습하려면 아래 명령을 대신 실행
python scripts/run_all.py --retrain
```
기본 실행은 01~03 단계의 데이터·분할·특성 계산과 04~09 단계의 기존 분석 결과 재집계이다. 기본 모드는 비공개 archive가 필요하다. 재학습 모드는 비공개 data/private/S1_original_sheet.csv 및 s1_model_input.csv가 필요하며 새 출력은 reproduced/에 저장된다. 기존 결과는 덮어쓰지 않는다. 저장소 최상위의 requirements_v10.txt 및 Python 3.13을 사용한다.

| 단계 | 스크립트 | 결과 |
|---|---|---|
| 01 | 01_data_audit.py | 01_data |
| 02 | 02_molecular_features.py | 02_features |
| 03 | 03_validation_splits.py | 03_splits |
| 04 | 04_hyperparameter_search.py | 04_hyperparameters |
| 05 | 05_baseline_comparison.py | 05_baselines |
| 06 | 06_hybrid_models.py | 06_hybrid |
| 07 | 07_ablation_study.py | 07_ablation |
| 08 | 08_uncertainty_and_review.py | 08_uncertainty |
| 09 | 09_paper_tables.py | 09_paper_tables |
| 10 | 10_application.py --serve | 로컬 웹 프로그램 |

04는 기존 중첩 교차검증에서 내부 탐색과 외부 예측을 함께 수행하고 05는 해당 예측값을 집계한다. 공통 절제 분석도 같은 루프에서 실행된다. 원래 학습 설계를 유지한다. 09의 기존 표 비교는 비공개 archive가 있을 때만 실행된다. v0.9 native PointBlend 가중치와 후보별 내부 예측값은 기존 코드에서 저장하지 않았으며 임의로 복원하지 않는다.

## 논문 방법론
- [v0.9](../docs/V09.md)
- [v1.0](../docs/V10.md)
- [v1.1](../docs/PUBLICATION_V11.md)

204종 자료의 반복 내부 검증은 독립적 외부검증을 대신하지 않는다. 작용기전 주석의 출처 검증이 필요하며, 가상 오류 실험은 실제 오류 보정을 입증하지 않는다. 프로그램은 연구용 스크리닝 도구다.

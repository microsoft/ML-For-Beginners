# 저장소 상태 검토

검토 날짜: **2026년 12월 9일**. 원래 기준선: `7b31226f1764ee012cdfccd352ddad8de8dc23d9`. 이후 수정 및 후보 검증에는 아래에 개별적으로 명시한 브랜치를 사용했습니다. 이는 <strong>아닙니다</strong> 모든 튜토리얼에 대한 단일한 수정 후 인증이 아닙니다.

검토는 다음을 따랐습니다 `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`, 그리고 `TROUBLESHOOTING.md`. 부분 체크아웃에서는 생성된 `translations/` 및 `translated_images/`을 제외했습니다. 수정은 영어 원본에만 적용됩니다. 생성된 교육 과정 번역은 Co-op Translator를 통해 다시 동기화해야 합니다. 기존 작성자, 감사의 말, 라이선스 및 학습자 연습용 자리표시자는 보존했습니다.

## 1. 요약

**전반적인 상태: 5/10점 만점, 잠정적.** 이는 통계적 품질 점수가 아니라 유지 관리자의 판단입니다. 실행, 기술적 정확성, 링크, 보안 검증 및 유지 관리 자동화는 각각 1/~2점입니다. 상당한 개선 사항은 검증되었지만, 이 영역 중 완전히 해결된 것은 없습니다. 이 점수를 릴리스 승인으로 해석해서는 안 됩니다.

초기 실행 기록에는 다음이 포함됩니다 **노트북 51개: 통과 20개, 실패 22개, R을 사용할 수 없어 차단 9개**. Python 노트북 42개 중 20개가 처음에 완료되었습니다. 비어 있는 연습 문제도 이 원시 집계에 포함됩니다. 이후 집중 재실행을 통해 수정된 솔루션, 복원된 시작 구조, 실제 Flask 예측, ONNX 추론, 퀴즈 애플리케이션 및 Docsify 탐색을 검증했습니다. 빈 시작 파일의 통과는 파서/실행 스모크 테스트일 뿐, 해당 강의의 완료를 의미하지 않습니다.

집중 수정 PR 9개를 열었습니다. 이후 GitHub에서 모두 병합되었다고 보고했습니다. 해당 병합은 이번 세션의 병합 명령 외부에서 이루어졌습니다. 기존에 열려 있던 PR 25개 모두에 헤드 가드 검토를 수행했습니다. 장시간 실행이 끝난 뒤 런타임 검토 2개를 업데이트했습니다. 기존 이슈 7개는 아래의 처리 방안 및 초안 댓글과 함께 계속 열려 있습니다.

### 남아 있는 주요 위험 및 결정 10가지

1. **평가 데이터 누수:** 원본 소스에서 분류 데이터를 학습/테스트 분할 전에 리샘플링합니다. #1069가 실질적인 수정 사항입니다. 다음과 결합한 Python 검증은 #1070을 통과했지만, 여전히 유지 관리자 검토가 필요합니다.
2. **언어 간 검증 미완료:** R 노트북 9개와 Rmd 소스 9개를 실행/및 렌더링하지 않았습니다. Python 실행만으로는 R 패키지 호환성 및 R에서 생성된 HTML을 인증할 수 없습니다.
3. **레거시 강화 학습 API:** #1087의 Gymnasium 솔루션은 실행되지만, 마이그레이션은 검토가 필요한 기존 기능 PR입니다. 한 번의 확률적 실행에서 평균 보상은 190.17이었으나, 이것만으로 CartPole-v1을 해결했다고 볼 수는 없습니다.
4. **미해결 보안 백로그:** 기준선에는 Dependabot 경고 26건과 코드 스캐닝 경고 60건이 있었습니다. 선택된 환경을 로컬에서 감사해 문제가 없었다고 해서 이 경고들이 해소되거나 저장소 전체의 안전성이 입증되는 것은 아닙니다.
5. **생성된 R HTML:** 코드 스캐닝 경고 57건은 생성된 R HTML의/벤더 콘텐츠와 관련이 있습니다. 지원되는 R 도구 체인으로 다시 생성하고 재검사하세요. 번들된/축소 라이브러리를 직접 수정하지 마세요.
6. **외부 데이터 사전 요건:** 호텔 리뷰 솔루션에는 별도로 확보한 Kaggle 데이터셋 및 파생 파일이 필요합니다. 인증, 라이선스 또는 데이터셋 다운로드 사전 요건을 우회하지 않았습니다.
7. **ARIMA 의미:** 시간별/텐서 호환성은 수정되었지만, README의 예측 구간/축 수정은 #1072에서 별도의 검토 결정 사항으로 남아 있습니다. 추가 대상 표는 #1065.
8. **외부 링크 부채가 남아 있음:** 초기에 고유 외부 대상 29개가 404를 반환했고/410을 반환했으며, 32개는 확인할 수 없었습니다. 폐기된 R 퀴즈 엔드포인트 11개를 교체했지만, 최종 통합 리비전 하나를 대상으로 전체 링크 점검을 다시 실행하지는 않았습니다.
9. **자동화된 게이트 미완성:** 현재 빌드 워크플로는 모든 PR에서 모든 Python/및 R 솔루션, 데이터셋 사전 요건과 링크를 검증하지 않습니다. 저장소의 자동 병합은 비활성화되어 있으며, 이를 우회하지 않았습니다.
10. **릴리스 출처 정보는 여전히 템플릿 산출물을 사용:** SLSA 출력 연결은 수정되었지만, 워크플로는 여전히 자리표시자 산출물을 만듭니다. 유지 관리자는 실제 릴리스 대상을 선택하거나 사용하지 않는 템플릿을 폐기해야 합니다.

### 환경 및 범위

| 영역 | 측정 결과 |
|---|---|
| Python | 격리된 Python 3.11.14 환경에서 임시 복사본의 소스 실행 |
| 핵심 테스트 스택 | NumPy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1, seaborn 0.13.2, statsmodels 0.15.0 |
| 기타 테스트 런타임 | Flask 3.1.3, Werkzeug 3.1.9, TextBlob 0.20.1, NLTK 3.10.4, PyTorch 2.15.0, ONNX Runtime 1.32.0 |
| Node | Node 22.23.5 / npm 10.9.9 |
| R / 컨테이너 | `Rscript` 사용할 수 없음. Docker의 Linux 엔진도 사용할 수 없습니다. R 4.x 또는 devcontainer 빌드를 검증했다는 주장은 하지 않습니다. |
| 퀴즈 무결성 | 영어 퀴즈 ID 52개, 질문 156개, 질문마다 정답 키는 정확히 하나 |
| 링크 목록 | 추출된 링크 항목 1,409개, 고유 외부 URL 570개: 성공 509개, HTTP 404/410, 차단 32개/미검증, 실제로 누락된 내부 대상 4개 |
| Docsify | 버전 4.13.1 렌더링 완료. 루트 사이드바에 링크 19개가 있었으며, regression-tools 강의 탐색에는 사이드바 링크 15개와 퀴즈 ID 9개가 렌더링됨/10 |
| 콘텐츠 검토 | 실패, API, 평가 순서, 예측 의미 및 퀴즈를 집중적으로 기술 검토했습니다. 모든 산문 진술, 차트 또는 작성자 표기를 빠짐없이 독립적으로 검증한 것은 아닙니다. |

의존성/가져오기 목록에는 Python 도우미와 노트북 셀, Python 요구 사항 매니페스트, npm 매니페스트 2개,/잠금 파일 및 R 라이브러리 선언이 포함됩니다. 아래의 개수와 더 이상 사용되지 않는 API 정보는 선언된 모든 의존성이 각각 고정되거나 테스트되었다고 가정하는 것보다 신뢰할 만합니다.

## 2. 강의별 결과

표에서는 실행된 솔루션과 연습 문제가 포함된 시작 파일을 구분합니다. **R 차단** 은 R 노트북과 해당 Rmd 모두 검증되지 않았다는 뜻입니다. **N/A** 는 해당 강의에 대응하는 노트북이 없다는 의미이지, 산문을 독립적으로 인증했다는 뜻은 아닙니다.

깨진 링크 열은 해당 강의 트리의 원본 스냅샷에서 404/410을 반환한 고유 외부 대상의 수를 셉니다. 0이라고 해서 차단된 요청, 소프트 404 콘텐츠, 일반 퀴즈 홈 링크 또는 누락된 내부 대상이 없다는 뜻은 아닙니다. 평가 대상인 영어 강의 README와 퀴즈의 쌍 26개 모두 수정했으며, 다음의 실제 제목과 대조해 확인했습니다 #1097.

| 강의 | 실행 (Python/R) | 정확성 문제 / 제한 사항 | 오래된 API | 깨진 링크, 기준선 | 조치 |
|---|---|---|---|---:|---|
| 1. ML 소개 | N/A / N/A | 퀴즈 개념 세 가지에는 더 정확한 표현이 필요했습니다. 모든 ML이 뇌를 모방한다는 주장은 하지 않았습니다. | 집중 검토한 산문에서 확인된 사항 없음 | 0 | #1104에서 영어 퀴즈 문자열 4개 변경 |
| 2. ML의 역사 | N/A / N/A | 집중 검토에서 기술적 결함은 확인되지 않았습니다. 역사적 주장을 모두 출처와 대조해 확인한 것은 아닙니다. | N/A | 0 | 퀴즈 링크 수정 완료. 콘텐츠 검토 후속 조치 유지 |
| 3. 공정성 | N/A / N/A | 책임 있는 AI 자료의 대체 링크를 독립적으로 확인해 해결 | 폐기된 자료 대상 | 0 | #1046 검토 완료. 저장소 정책에 따라 자동 병합 거부됨 |
| 4. ML 기법 | N/A / N/A | 집중 검토에서 결함은 확인되지 않았습니다. 완전한 정확성 인증은 아닙니다. | N/A | 0 | 퀴즈 링크 수정 완료 |
| 5. 회귀 도구 | 솔루션 통과, 복원된 시작 파일의 스모크 테스트 통과 / R 차단 | 빈 시작 파일은 복사된 솔루션이 아니라 연습 문제로 유지해야 합니다. | Python 솔루션을 차단하는 문제 없음 | 1 | #1096 병합 완료. R 검증은 여전히 필요 |
| 6. 회귀 데이터 | Python 시작 파일/솔루션 통과 / R 차단 | 새로운 실행 결함은 확인되지 않음 | 차단 요인이 되는 Python API는 발견되지 않음 | 0 | 솔루션 출력과 초급자 연습 문제의 구분 유지 |
| 7. 선형 / 다항 회귀 | Python 통과 / R 차단 | 대체안은 #1057에서 로그 변환 섹션을 가리킵니다 | 모델 API가 아닌 리소스 링크 | 3 | 인라인 다항식 앵커 제안 댓글 작성 완료; #1048에서 여러 R 링크를 다룸/이미지 |
| 8. 로지스틱 회귀 | Python 통과 / R 차단 | 새로운 실행 결함은 확인되지 않음 | 삭제된 pandas 문서 대상은 적절히 대응되는 대체 링크가 필요합니다 | 1 | 모델 의미를 보존하고 R/링크 검증을 마무리해야 합니다 |
| 9. UFO 웹 앱 | 솔루션 통과, 시작 파일 스모크 테스트 통과 / N/A | 실제 예측/검증 후 특성 순서 테스트 통과/설정 수정. 정확도 주장은 하지 않음 | 수정되지 않은 학습 노트북에 경고가 남아 있음 | 0 | #1096 및 #1100 병합 완료 |
| 10. 분류 소개 | 솔루션 통과. 후보 수정 사항을 적용해 재실행도 완료 / R 차단 | 원본 데이터 분할 후 SMOTE를 적용해야 합니다. 이전의 균형 조정 CSV를 다시 생성해야 합니다. | 단순한 구문 수정이 아닌 평가 순서 수정 | 2 | #1069 검토 완료. 결합된 Python 솔루션 실행 4회 통과 |
| 11. 첫 번째 분류기 | 기준선 실패, 후보 솔루션 통과 / R 차단 | 더 이상 사용되지 않는 인수를 제거하면서 명시적인 OvR 의도 보존 | 제거됨 `multi_class` | 3 | #1070 + #1069 결합 실행 통과. 독립적인 PR 헤드 CI는 아님 |
| 12. 추가 분류기 | 솔루션 통과, 후보 재실행 통과 / R 차단 | 분류 데이터의/평가 순서 문제를 그대로 물려받음 | 별도로 차단하는 API는 확인되지 않음 | 2 | #1069 적용. R 및 소스 링크 검증은 여전히 필요 |
| 13. 분류 적용 | 솔루션 통과, 기본 및 브라우저 ONNX 추론 통과 / N/A | 동일한 데이터 누수 우려가 있습니다. 추론 스모크 테스트는 정확도 검증이 아닙니다. | 기존 브라우저 CDN 런타임에서도 모델을 로드함 | 0 | #1069 검토 완료. 간장 벡터가 `japanese` 두 런타임 모두에서 생성됨 |
| 14. 클러스터링 시각화 | 기준선 실패, 수정된 전체 솔루션 통과 / R 차단 | 상관관계 분석은 숫자형 특성으로 제한 | `corr` 혼합 유형, seaborn `FacetGrid(size=...)` | 3 | #1098 병합 완료. 수치/플롯 불변 조건 통과 |
| 15. K-means | 기준선 실패, 수정된 전체 솔루션 통과 / R 차단 | 테스터 노트북에서 연속형 타깃을 잘못 분류합니다. 의도적으로 재설계하지 않았습니다. | 위치 기반 seaborn `lineplot`. 산문 셀에 Python이라고 표시됨 | 2 | #1098 병합 완료. 엘보/클러스터 검사는 통과했으며, 테스터에는 모델링 관련 결정이 필요 |
| 16. NLP 소개 | N/A / N/A | Python 패키지뿐 아니라 NLTK 리소스도 설치해야 합니다 | 코퍼스/리소스 사전 요건 | 0 | 패키지 설치를 코퍼스 설치로 간주하지 마세요 |
| 17. NLP 작업 | N/A / N/A | 산문만으로 된 예시에 대해 집중 실행을 했다고 주장하지 않음 | 폐기된 외부 코퍼스/리소스 대상 | 1 | 리소스 대체안 선별 |
| 18. 번역 / 감성 분석 | 기준선에는 로컬 텍스트가 없었습니다. 사전 요건을 갖춘 뒤 솔루션 셀 6개가 모두 통과했습니다. / N/A | 퍼블릭 도메인 도서 + `punkt_tab` 필요함. 대체 번역 서비스는 요청 제한을 반환함 | 제거됨 `TextBlob.translate()` 산문에서 | 0 | #1071/#1062 검토 완료. 의존성 승인 문제는 비공개로 미해결 |
| 19. 호텔 리뷰 1 | 시작 파일 스모크 테스트 통과, 솔루션은 사전 요건으로 차단 / N/A | Kaggle 데이터셋 필요. 전체 솔루션은 검증되지 않음 | 데이터 차단 요인 외에 API 관련 결론 없음 | 0 | #1096 병합 완료. 허가된 데이터 확보 후 재실행 |
| 20. 호텔 리뷰 2 | 시작 파일 스모크 테스트 통과, 솔루션 3개는 사전 요건으로 차단 / N/A | 원본/필터링된 호텔 데이터가 필요합니다. 출력 정확도는 검증되지 않았습니다. | 데이터 차단 요인 외에 API 관련 결론 없음 | 0 | #1096 병합 완료. 허가된 데이터 준비 후 모든 단계를 실행 |
| 21. 시계열 소개 | 기준선 실패, 수정된 전체 솔루션을 46.25초 만에 통과 / N/A | 정확히 26,304개 행으로 입력이 보존되는 것을 확인 | 대문자 시간별 빈도 | 0 | #1101 병합 완료. 모든 도우미 복사본에 적용 |
| 22. ARIMA | 기준선 실패, 전체 호환성 솔루션을 581.67초 만에 통과 / N/A | 예측 구간/산문/축 문제는 별도 사안으로 남아 있습니다. 보고된 MAPE는 실행별 결과입니다. | `H` 빈도, 제거됨 `as_matrix` | 0 | #1101 병합 완료; #1072 검토 완료, #1065에서 변경 요청 |
| 23. SVR | 기준선 실패, 솔루션을 45.81초 만에 통과 / N/A | 작동하는 노트북은 의도적으로 `x_train, y_train = None`에서 멈춥니다. 완료된 솔루션의 결함은 아닙니다. | 제거됨 `as_matrix`, 시간별 기본값 | 0 | #1101 병합 완료. 특성 이름 경고는 여전히 남아 있음 |
| 24. Q-learning | 기준선 실패, 후보 솔루션 2개 모두 통과 / N/A | 기본 78.5초, 과제 156.9초. 확률적 실행 시간과 출력은 결정론적 보장이 아닙니다. | 제거됨 `np.float`. README 들여쓰기 | 0 | #1088 검토 완료. 최종 전체 실행 증거 포함 |
| 25. Gym | 기준선 실패, 전체 후보 솔루션을 1,207.9초 만에 통과 / N/A | 학습 에피소드 100,000회, 평가 평균 보상 190.17/평가 100회. 과제 해결을 주장하는 것은 아님 | Gym에서 Gymnasium으로 변경. reset/step/render API | 1 | #1087 검토 완료. 통합 #1082. 데스크톱 UI는 확인하지 않음 |
| 26. 실제 적용 사례 | N/A / N/A | 집중 검토에서 기술적 결함은 확인되지 않음 | 폐기된 배포/분할 리소스 | 2 | 퀴즈 링크 수정 완료. 리소스 선별은 여전히 필요 |
| 추가 디버깅 후기 | N/A / N/A | 정의된 영어 퀴즈 쌍이 없습니다. 관련 없는 평가 ID를 새로 만들거나 재사용하지 마세요. | N/A | 0 | 교육 과정 담당자가 평가 대상 강의와 평가하지 않는 후기를 구분해 결정해야 합니다. |
| 보충 자료: PyTorch 기초 | 전체 노트북 실행 통과, 18.6초 / 아니요/해당 없음 | 실행 통과가 교육적 콘텐츠의/인증을 의미하지는 않음 | 테스트한 PyTorch에서 차단 API 없음 | 루트 인벤토리 참조 | 기존 ML 평가 26개와 별도로 유지 |

27개 모든 강의의/부록 README 파일에 과제/챌린지/검토 또는 지식 점검 표시가 있었습니다. 이 구조 검사는 각 연습문제의 품질이나 완전성을 입증하지 않습니다. 루트 탐색에는 번호가 붙은 강의 25개와 부록 2개가 나열되어 있지만, 저장소는 평가 대상 강의가 26개라고 설명합니다. 작성자 표기를 변경하거나 평가를 지어내지 말고 표시 방식을 명확히 하세요.

### 애플리케이션 점검

Flask 수정본에는 임시 데이터 트리에서 실제 솔루션 노트북으로 학습한 모델을 사용하는 집중 테스트 10개가 있습니다. 이 테스트는 유효한/순서가 바뀐/소수점 특성, 정확한 개수, 누락된/추가된/중복된/숫자가 아닌/유한하지 않은/범위를 벗어난 입력, 경계값 포함 여부, 다른 작업 디렉터리에서의 모델 위치, 모델 누락 안내, 디버그 모드를 사용하지 않은 직접 시작을 다룹니다. 기존에 추적 중이던 pickle은 교체하거나 이식 가능한 모델인 것처럼 제시하지 않았습니다.

적용된 분류 ONNX 모델은 ONNX Runtime 1.32.0에서 로드되었고, 다음 형태의 float32 영벡터 스모크 입력에 대해 `thai` 형태가 `(1, 380)`의 결과를 반환했습니다. 실제 브라우저 애플리케이션도 CDN 런타임을 로드했고/모델: 간장을 선택했을 때 `japanese`를 반환하여 특성 327을 설정한 네이티브 추론 결과와 일치했습니다. 항목을 선택하지 않았을 때 예상된 유효성 검사 메시지가 표시되었으며, 추론 오류는 기록되지 않았습니다. 이는 로드/입력/출력 및 UI 스모크 테스트이지, 정확도나 모든 입력 조합을 검증한 것은 아닙니다.

## 3. 이슈 분류

열려 있는 이슈 7개 모두를 `gh issue list --state open --limit 500` 및 구조화된 필드와 함께 가져왔습니다. 모두 관련 원래 기준에서 유효합니다. 후보 PR이 있다는 이유만으로 오래된 이슈로 간주해 조용히 닫거나 수정 완료로 표시하지 않았습니다.

다음 댓글은 초안이며 이슈에 게시된 댓글이 아닙니다. 라벨은 권장 사항이지, 실제로 적용된 라벨이라는 주장이 아닙니다. 공개 이슈 댓글에 취약점 정보는 포함하지 않습니다.

| # | 제목 | 분류 | 재현 / 상태 | 권장 조치 |
|---|---|---|---|---|
| #1084 | 과제 데이터셋 링크가 작동하지 않음 (시적 라이선스 / Emily Dickinson) | 깨진 링크 / 데이터 사전 조건 | 유효함; PoetryDB 대체 엔드포인트에서 시 446편이 반환되었으며 로컬 감성 분석 스모크 테스트 통과 | 링크 #1085; 관리자 검토 후 병합되면 닫기/확인됨 |
| #1081 | 8-강화학습/2-Gym 구버전 | 버그 / 의존성 | 유효한 레거시 API 오류; #1087 후보는 완전히 실행됨 | 통합 #1087/#1082; 마이그레이션을 자동으로 병합하지 않음 |
| #1063 | 7-시계열/2-ARIMA 버그 | 콘텐츠 / 예측 정확성 | 유효한 기간/수정된 pandas 호환성과 별개인 플롯 문제 | 검토 #1072를 우선하고 #의미상 수정이 검증될 때까지 열어 둠 |
| #1061 | textblob에서 translate 함수를 찾을 수 없음 | 버그 / 제거된 API | 현재 TextBlob에서 유효함; 제안된 대체 방식은 요청 제한에 걸림 | 통합 #1071/#1062; 의존성 결정은 비공개로 유지 |
| #1059 | multi_class 튜토리얼에서 사용된 항목은 sklearn 1.5에서 사용 중단됨 | 버그 / 제거된 API | 현재 솔루션은 실패했고 명시적 OvR 후보는 통과함 | 검토 #1070과 #1069 중 우선 #1060 |
| #1056 | 다항 회귀 예제 링크가 오래됨 | 깨진 링크 | 유효함; 제안된 새 페이지는 문제를 해결하지만 해당 하위 섹션은 잘못됨 | 다음에 인라인 제안 적용 #1057; 이미 활성 PR이 있는 적합한 소규모 문서 작업 |
| #1055 | 앞에 SMOTE를 적용하면 train_test_split 평가 데이터가 오염됨 | 콘텐츠 / 평가 정확성 | 유효함; 합성 샘플이 테스트 분포에 포함되어서는 안 됨 | 검토 #1069, 데이터를 다시 생성하고 지표를 검토; 모델링 변경 작업은 good-first-issue에 적합하지 않음 |

**초안: #1084:** "신고해 주셔서 감사합니다. 과제의 데이터 모음 링크를 교체해야 합니다. 에서 제안한 PoetryDB 엔드포인트를 확인했습니다. #1085: JSON에는 제목과 시 구절이 포함되어 있으며, 저장된 파일을 사용하는/TextBlob 감성 분석 예제가 실행됩니다. 이 범위가 제한된 교체안을 검토해 주세요. 과제 업데이트가 병합되고 확인될 때까지 이 이슈는 열어 두어야 합니다."

**초안: #1081:** "현재 의존성 기준으로 확인했습니다. 전체 #1087 솔루션은 100,000회의 학습 에피소드와 헤드리스 환경에서의 GIF 출력을 포함해 Gymnasium에서 실행됩니다. 이는 실행 여부를 검증한 것이지, 과제 해결 점수나 데스크톱 렌더링을 검증한 것은 아닙니다. 겹치는 #1082 변경 사항을 통합하고 마이그레이션을 검토한 뒤 병합된 경우에만 이 이슈를 닫아 주세요."

**초안: #1063:** "확인했습니다. 의 호환성 수정만으로는 README의 예측 대상 및 플로팅 의미 문제가 해결되지 않습니다. #1101은 그 문제를 자체적으로 해결하지 않습니다. #1072가 해당 문제를 다룹니다. #1065는 대신 3단계 예측 구간에 대해 추가 대상을 더합니다. 이 이슈를 닫기 전에 예측 구간 1과 3을 확인하고 README와 솔루션이 일치하도록 해 주세요."

**초안: #1061:** "확인했습니다. 현재 TextBlob은 더 이상 translate를 제공하지 않습니다.(). #1071은 별도의 번역 의존성을 제공하지만, #1062는 기존 호출이 실행되지 않도록 합니다. 검토 중 실시간 대체 서비스 요청이 제한되었으므로, 완전히 검증되었다고 보고하지 않습니다. 이 이슈를 닫기 전에 지원되는 선택적 서비스 방식을 결정해 주세요."

**초안: #1059:** "현재 scikit-learn 환경에서 확인했습니다. 와 #1070 및 별도의 평가 순서 수정인 #1069를 함께 적용하면 Python 분류 솔루션 4개가 모두 실행됩니다. 이는 통합 패치에 대한 증거이지, 각 PR 헤드의 독립적인 CI 결과는 아닙니다. 더 이상 사용되지 않는 기본 호출을 유지하지 말고 명시적 OneVsRestClassifier 변경을 검토해 주세요."

**초안: #1056:** "확인했습니다. 에 제안된 대체 페이지는 존재하지만, 해당 부분 링크는 다항식 예제가 아니라 로그 변환을 가리킵니다. #1057의 인라인 제안은 현재 다항 회귀 예제 섹션을 가리킵니다. 이 부분의 수정 사항을 적용하고 생성된 번역이 영어 원문과 다시 동기화되도록 해 주세요."

**초안: #1055:** "재표본 추출 후 데이터를 분할하면 평가 분포가 손상됩니다. #1069는 재표본 추출을 학습 데이터로 옮깁니다. 이 변경과 #1070을 함께 적용하면 Python 솔루션 노트북 4개가 모두 실행됩니다. 이전에 균형 조정된 결과물을 재사용하지 말고 원래의 불균형 정제 CSV를 다시 생성한 후, 이 이슈를 닫기 전에 홀드아웃 지표를 검토해 주세요."

## 4. 풀 리퀘스트 검토

원래 인벤토리는 `gh pr list --state open --limit 200`을 사용했습니다. 기존 PR 25개 모두의 범위, 헤드 리비전, 검사, CLA, 충돌, 병합 상태, 생성된 번역 및 경과 기간을 검토했습니다. 검토는 확인한 헤드에서 PR이 여전히 열려 있는 것을 확인한 뒤에만 게시했습니다. 잘못된 다항식 앵커에는 실제 GitHub 인라인 제안을 남겼습니다./병합 상태

아래 CI 열에는 캡처된 스냅샷에서 GitHub가 보고한 검사가 포함되어 있습니다. CLA 또는 CodeQL 검사가 통과했다고 해서 노트북이 실행된 것은 아닙니다. 원래 병합 메타데이터에는 병합 가능하지만 검토 승인이 필요하다고 표시되어 있었고, 이후 목록 응답에서 때때로/가 반환되었지만 `UNKNOWN`이는 충돌이나 검토 단계가 사라졌다는 증거가 아닙니다.

비활성 기간은 생성/및 업데이트 시간을 기준으로 2026년 12월 9일까지의 UTC 달력 날짜 차이이며, 검토 게시 전에 캡처한 값입니다. 이는 경과 시간을 시간 단위로 측정한 값이 아니며, 그 자체로 유효한 수정 PR을 자동으로 닫을 이유가 되지 않습니다.

<!-- PR_TABLE -->

| # | 제목 | 경과 일수 / 비활성 일수 | CI 스냅샷 | 위험 | 결정 / 실제 검토 |
|---|---|---|---|---|---|
| #1088 | [Reinforcement] 1-QLearning에서 np.float 및 들여쓰기 오류 수정 | 8 / 8 | 라이선스/cla: 성공 | 강의의 기능 변경 | 전체 후보 통과; 사람 검토; [댓글](https://github.com/microsoft/ML-For-Beginners/pull/1088#pullrequestreview-6264787477) |
| #1087 | [Reinforcement] 2-Gym 강의를 레거시 Gym에서 Gymnasium으로 마이그레이션 | 8 / 8 | 라이선스/cla: 성공 | 기능 마이그레이션; 학습은 비결정적 | 전체 후보 통과; 통합 #1082; 사람 검토; [댓글](https://github.com/microsoft/ML-For-Beginners/pull/1087#pullrequestreview-6264788217) |
| #1086 | [TimeSeries] pandas 3에서 시간별 데이터 로드 수정 | 8 / 8 | 라이선스/cla: 성공 | 부분적인 호환성 검사 범위 | 닫기를 권장; 병합된 것으로 대체됨 #1101; [댓글](https://github.com/microsoft/ML-For-Beginners/pull/1086#pullrequestreview-6264788944) |
| #1085 | NLP 감성 분석 과제에서 다운로드 가능한 시 데이터 모음을 복구 | 13 / 13 | 라이선스/cla: 성공 | 소규모 데이터 리소스 문서 변경 | 엔드포인트/로컬 감성 분석 확인; 관리자 결정; [댓글](https://github.com/microsoft/ML-For-Beginners/pull/1085#pullrequestreview-6264789745) |
| #1083 | [clustering] 클러스터링 README 코드 업데이트 | 19 / 19 | 라이선스/cla: 성공 | 워크플로 범위 혼합; 잘못된 노트북 | 변경 요청; 분리/대체된 변경 사항 제거; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1083#pullrequestreview-6264790639) |
| #1082 | Gym 예제를 Gymnasium으로 마이그레이션 | 31 / 18 | 라이선스/cla: 대기열에 추가됨 | 중복되는 기능 마이그레이션 | 와 통합 #1087; 별도 헤드는 실행되지 않음; [댓글](https://github.com/microsoft/ML-For-Beginners/pull/1082#pullrequestreview-6264791375) |
| #1080 | 정리(i18n): 최신 소스 변경 사항과 번역 동기화 | 33 / 32 | 분석 (작업): 성공; 분석 (javascript-typescript): 성공; 분석 (python): 성공; 라이선스/cla: 대기열에 추가됨; CodeQL: 성공 | 생성된 번역; 편집 범위 밖 | 번역 관리자 검토; 자동 병합 안 함; [댓글](https://github.com/microsoft/ML-For-Beginners/pull/1080#pullrequestreview-6264792131) |
| #1072 | [TimeSeries] ARIMA 예측 대상 및 플롯 축 수정 | 33 / 0 | 분석 (작업): 성공; 분석 (javascript-typescript): 성공; 분석 (python): 성공; CodeQL: 성공; 라이선스/cla: 성공 | 예측 정확성 | 제안된 예측 구간/플롯 검증; 사람 검토; [댓글](https://github.com/microsoft/ML-For-Beginners/pull/1072#pullrequestreview-6264792676) |
| #1071 | [NLP] 제거된 TextBlob 번역 API 교체 | 33 / 0 | 분석 (작업): 성공; 분석 (javascript-typescript): 성공; 분석 (python): 성공; CodeQL: 성공; 라이선스/cla: 성공 | 새 서비스/의존성; 런타임 요청 제한 | 변경 제안; 비공개 의존성 결정 대기 중; [댓글](https://github.com/microsoft/ML-For-Beginners/pull/1071#pullrequestreview-6264793366) |
| #1070 | [Classification] 사용 중단된 LogisticRegression 매개변수 교체 multi_class 매개변수 | 33 / 0 | 분석 (작업): 성공; 분석 (javascript-typescript): 성공; 분석 (python): 성공; CodeQL: 성공; 라이선스/cla: 성공 | 제거된 API; OvR 의미 유지 | 통합 Python 실행 통과; 사람 검토; [댓글](https://github.com/microsoft/ML-For-Beginners/pull/1070#pullrequestreview-6264794072) |
| #1069 | [Classification] SMOTE는 학습 데이터와 테스트 데이터를 분할한 뒤에만 적용 | 33 / 0 | 분석 (작업): 성공; 분석 (javascript-typescript): 성공; 분석 (python): 성공; CodeQL: 성공; 라이선스/cla: 성공 | 평가 데이터 누출 / 지표 | 통합 Python 실행 통과; 사람/R 검토; [댓글](https://github.com/microsoft/ML-For-Beginners/pull/1069#pullrequestreview-6264794792) |
| #1065 | ARIMA 강의 출력 표 및 플로팅 수정 | 33 / 33 | 라이선스/cla: 성공 | 잘못된 네 번째 대상 | 변경 요청; 우선 적용 #1072; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1065#pullrequestreview-6264795524) |
| #1062 | [NLP] 3-Translation-Sentiment의 TextBlob translate 예제 수정 | 35 / 33 | 라이선스/cla: 성공 | 연습문제가 여전히 실행되지 않음 | 지원되는 방식을 와 통합 #1071; [댓글](https://github.com/microsoft/ML-For-Beginners/pull/1062#pullrequestreview-6264796355) |
| #1060 | 수정: multi_class 매개변수 사용 중단 버그 | 38 / 32 | 라이선스/cla: 성공 | 더 이상 사용되지 않는 기본 호출이 유지됨 | 변경 요청; 우선 적용 #1070; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1060#pullrequestreview-6264797164) |
| #1057 | 다항 회귀 예제 링크 수정 (#1056) | 41 / 33 | 라이선스/cla: 성공 | 잘못된 하위 섹션 대상 | 변경 요청; 인라인 대체안 게시; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1057#pullrequestreview-6264798046) |
| #1050 | WEBAPP | 57 / 33 | 라이선스/대기열에 추가됨 | 통합되지 않은 무관한 루트 프로젝트 | 닫거나 범위를 분리한 제안을 권장; [댓글](https://github.com/microsoft/ML-For-Beginners/pull/1050#pullrequestreview-6264799046) |
| #1049 | 유효한 JSON 구조를 복원하여 빈 노트북 수정 (#1010) | 62 / 33 | 라이선스/대기열에 추가됨 | 완성된 솔루션이 학습자 연습문제를 대체함 | 닫기를 권장; 다음으로 대체됨 #1096; [댓글](https://github.com/microsoft/ML-For-Beginners/pull/1049#pullrequestreview-6264799841) |
| #1048 | [R lessons] R 솔루션 노트북의 깨진 이미지 경로 및 링크 수정 | 63 / 33 | 라이선스/cla: 성공 | R 소스의 문서 링크 | 리베이스 제안; R 렌더링 불가; [댓글](https://github.com/microsoft/ML-For-Beginners/pull/1048#pullrequestreview-6264800536) |
| #1047 | STAT 501 다항 회귀 예제 링크를 현재 페이지로 연결 | 72 / 33 | 라이선스/cla: 성공 | 생성된 번역; 잘못된 하위 섹션 | 변경 요청; 영어 수정 사항 통합; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1047#pullrequestreview-6264801325) |
| #1046 | [Fairness] 폐기된 Microsoft Responsible AI 링크 교체 | 72 / 26 | 라이선스/cla: 성공 | 간단한 리소스 링크 변경 | 조건부 자동 병합 거부됨; 관리자 결정; [댓글](https://github.com/microsoft/ML-For-Beginners/pull/1046#pullrequestreview-6264802028) |
| #1035 | 사용 중단된 pandas as_matrix 사용법 수정 | 88 / 33 | 라이선스/cla: 성공 | 부분적/중복된 헬퍼 변경 | 닫기를 권장; 다음으로 대체됨 #1101; [댓글](https://github.com/microsoft/ML-For-Beginners/pull/1035#pullrequestreview-6264802804) |
| #1034 | [Docs] README에 GitHub Codespaces 빠른 시작 및 커리큘럼 트랙 로드맵 추가 | 88 / 33 | 라이선스/CLA: 성공 | 상당한 설정/로드맵 추가 | 분할 제안/요구사항 명확화; 담당자 검토; [댓글](https://github.com/microsoft/ML-For-Beginners/pull/1034#pullrequestreview-6264803598) |
| #1032 | 수정(문서): 2-Regression 도구 노트북의 텍스트 형식 업데이트 | 90 / 33 | 라이선스/CLA: 대기열에 추가됨 | 시작 예제를 실제 예제로 교체 | 종결 권장; 다음으로 대체됨 #1096; [댓글](https://github.com/microsoft/ML-For-Beginners/pull/1032#pullrequestreview-6264804306) |
| #1017 | 배열의 as_matrix() 을 to_numpy() 대신 사용 | 121 / 33 | 라이선스/CLA: 성공 | 중앙 공통 헬퍼 변경과 중복 | 종결 권장; 다음으로 대체됨 #1101; [댓글](https://github.com/microsoft/ML-For-Beginners/pull/1017#pullrequestreview-6264804989) |
| #1016 | 배열의 as_matrix() 을 to_numpy() 호환성을 위해 사용 | 121 / 33 | 라이선스/CLA: 성공 | 로컬 헬퍼 하나만 변경 | 종결 권장; 다음으로 대체됨 #1101; [댓글](https://github.com/microsoft/ML-For-Beginners/pull/1016#pullrequestreview-6264805722) |

### 병합 작업

유일한 병합 시도는 범위를 좁히고 대체 목적지를 확인한 뒤 `gh pr merge 1046 --squash --auto --match-head-commit <inspected-head>`진행하도록 제한되었습니다. 이 저장소에서 자동 병합이 활성화되어 있지 않아 GitHub가 거부했습니다. 이후 즉시 병합, 대체 병합 API 사용, 강제 푸시 또는 보호 우회는 없었습니다.

이 세션에서는 메이저 버전 마이그레이션, 워크플로 변경, 생성된 번역 PR 또는 실질적인 모델링 변경을 자동으로 병합하지 않았습니다. 이후 GitHub는 새로 열린 수정 PR이 병합되었다고 보고했습니다. 외부에서 이루어진 병합 작업을 이 검토의 결과로 돌리지 않고, 현재 상태를 아래에 나열했습니다.

## 5. 보안 조사 결과와 한계

민감한 스캐너 기록과 적용 가능성 조사는 비공개 세션 산출물에 보관했습니다. 취약점 세부 정보는 공개 이슈에 등록하지 않았습니다. MSRC 중심의 비공개 분류 초안은 <strong>제출된</strong> 권고문이 아니며 스캐너 조사 결과가 악용 가능한 취약점으로 검증되었다고 주장하지 않습니다.

기준 시점에는 **열려 있는 Dependabot 경고 26건** (심각 3건, 높음 8건, 중간 13건, 낮음 2건), **열려 있는 코드 스캔 경고 60건** (높음 43건, 중간 17건)이 있었으며, 캡처된 API 응답에는 비밀 정보 스캔 경고 기록이 없었습니다. 서로 다른 스캐너의 집계에는 중복이 있으므로 악용 가능한 고유 취약점 수로 합산해서는 안 됩니다. 비밀 정보 스캔 응답이 비어 있어도 기록에 비밀 정보가 없다는 뜻은 아닙니다.

| 심각도 | 영역 | 조사 결과 / 증거 상태 | 수정 또는 다음 조치 | PR |
|---|---|---|---|---|
| 심각 / 높음 / 중간 / 낮음, 스캐너 지정 | 종속성 경고 | 기준 시점 경고 26건; 저장소 전체에 대한 영향 여부와 해결 여부는 확인되지 않음 | 병합된 종속성 그래프를 다시 스캔하고, 남은 매니페스트별 경고를 비공개로 분류 | #1102는 퀴즈 그래프를 대체하지만 저장소의 모든 종속성을 대체하지는 않음 |
| 높음 / 중간, 스캐너 지정 | 코드 스캔 | 기준 시점 경고 60건; 이 중 57건은 생성된 R HTML/벤더 콘텐츠에 관한 것 | 지원되는 R 툴체인으로 다시 생성하고 재스캔; 남은 자사 코드 기록은 비공개로 평가 | 일괄 무시 또는 축소된 라이브러리 수동 패치 없음 |
| 악용 주장 아닌 종속성 감사 결과 | 퀴즈 npm 그래프 | 최초 감사: 조사 결과 41건; 새 잠금 그래프: 보고된 항목 없음 | 클린 설치, 빌드, 린트, 집중 테스트 및 전체 브라우저 점검 통과 | #1102 |
| 낮은 심각도의 보안 강화 | 기존 워크플로 토큰 범위 | 잠금/SLSA 빌드에 명시적 최소 범위가 없었음 | 이슈 잠금 작업은 이슈 쓰기로 제한; 빌드 기본 권한은 읽기 전용으로 설정; 기존 출처 증명 범위는 유지 | #1103 |
| 낮은 심각도의 정확성 문제 / 무결성 | 출처 증명 워크플로 출력 | 해시 단계가 작업 출력 소비자가 기대하는 것과 다른 키를 내보냄 | 출력된 `digests` 키를 연결하고 실제 파일 해시를 검증 | #1103; 실제 릴리스 대상은 여전히 결정 필요 |
| 보안 강화 조치; 원격 악용은 확인되지 않음 | 로컬 Flask 튜토리얼 | 입력/설정/디버그 동작이 불안정했음; 신뢰할 수 있는 로컬 모델 로딩만 관찰됨 | 명시적 유한/범위 검사를 거친 특성, 명시적 오류, 결정적인 모델 경로 및 디버그 비활성 시작 | #1100 |
| 적용 가능성 미확인 | 선택적 검증 전용 종속성 | 과거 권고문의 범위가 끝없이 열려 있어 추가 플래그가 발생함; 이후 버전의 악의성은 확인되지 않음 | 권고문을 억제하지 않고 해당 추가 항목 제거; 복원된 환경 감사에서 결과 0건; 비공개 후속 조치 유지 | 이 검토에서는 해당 실험으로 새 종속성을 추가하지 않음 |
| 검증되지 않음 | 루트 PDF 도구 | 설정된 레지스트리와 직접 레지스트리 모두에서 루트 npm 감사가 "must provide string spec" 오류로 실패 | 수정/감사를 별도로 재현/도구 그래프; 성공한 결과로 볼 수 없음 | 유지관리자 후속 조치 |

검토한 현재 워크플로 5개 모두 커밋 SHA로 고정된 액션 참조를 이미 사용했습니다. 제한된 소스 검토에서는 `pull_request_target` 확인된 사용이나 신뢰할 수 없는 이벤트 표현식을 셸 명령에 직접 삽입하는 경우가 없었습니다. 이는 향후 워크플로 변경이나 서드파티 액션 내부까지 포괄적으로 보증하는 것은 아닙니다.

최종 격리 환경의 `pip-audit` 보고 결과는 알려진 취약점 0건 **이며, 선택적 검증 전용 종속성을 제거한 뒤의 결과입니다**. 이 결과는 이전 실행이 안전했음을 입증하거나, 산출물 출처를 확인하거나, 가능한 모든 학습자 설치 환경을 감사하거나, GitHub 경고 분류를 대체하지 않습니다. 신뢰할 수 없는 종속성을 추가로 다루기 전에 폐기 가능한 검증 환경을 다시 만드세요.

### 보안 검토 요약 형식

아래에서 확인된 보안 강화 관찰은 심각도가 낮으며, 새롭게 입증된 악용 가능 취약점이 아닙니다. 스캐너만 보고한 기록은 이 소스 수준 관찰과 별도로 취급합니다.

| # | 심각도 | 파일 | 줄 | 취약점 | 신뢰도 |
|---|----------|------|-------|---------------|------------|
| 1 | ⚪ 낮음 | `.github/workflows/lock.yml` | 10-11, 범위 수정 | 최소 토큰 범위가 명시되지 않음; 수정 완료 | 10/구성 관찰에 대해 10 |

유지관리자는 검토 중 "모든 문제 수정"을 선택했습니다. 위에 기재한 범위가 한정된 수정은 구현했습니다. 해결되지 않은 스캐너 적용 가능성, R 재생성 및 환경 적격성 확인은 취약점이 수정된 것처럼 표현하지 않고 명시적으로 미해결 상태로 남겨 두었습니다.

## 6. 수정 PR 개설

각 수정은 별도의 브랜치를 사용하고/저장소의 전체 번역 PR 템플릿과 N/A 컨텍스트를 유지합니다. 아래 `quiz-app/src/assets/translations/en.json` 의 영어 퀴즈 소스는 생성된 루트 번역이 아닙니다. 비영어 퀴즈 소스 파일은 수정하지 않았습니다.

아래 상태는 현재 시점의 스냅샷이지 향후 상태를 약속하는 것이 아닙니다. 전체 증거와 남은 한계는 각 PR 본문에 있습니다. 이후의 모든 저장소 변경이 이 검토의 일부인 것처럼 조용히 취급하지 말고 보고서를 업데이트해야 합니다.

<!-- FIX_PR_TABLE -->

| PR | 주제 | 현재 상태 | 검증 |
|---|---|---|---|
| [#1096](https://github.com/microsoft/ML-For-Beginners/pull/1096) | 유효한 빈 시작 노트북 4개 복원 | 병합됨 | nbformat 4개/링크/nbconvert 스모크 테스트 |
| [#1097](https://github.com/microsoft/ML-For-Beginners/pull/1097) | 영어 README 퀴즈 쌍 26개 연결 | 병합됨 | 실제 제목 52개/ID; 콘텐츠만 허용하는 정확한 허용 목록 |
| [#1098](https://github.com/microsoft/ML-For-Beginners/pull/1098) | 클러스터링 pandas/seaborn 호환성 | 병합됨 | 전체 풀이 2개와 플롯/클러스터 불변 조건 |
| [#1099](https://github.com/microsoft/ML-For-Beginners/pull/1099) | 영어 R 소스의 레거시 퀴즈 링크 수정 | 병합됨 | 파일 14개 / 치환 22건; 실제 엔드포인트 제목 11개 |
| [#1100](https://github.com/microsoft/ML-For-Beginners/pull/1100) | Flask 예측 입력 및 로컬 설정 | 병합됨 | 실제 모델 회귀 테스트 10개 |
| [#1101](https://github.com/microsoft/ML-For-Beginners/pull/1101) | 시계열 헬퍼/로더 호환성 | 병합됨 | 헬퍼 5개, 집중 테스트 3개, 전체 풀이 3개 |
| [#1102](https://github.com/microsoft/ML-For-Beginners/pull/1102) | 퀴즈 Vue/런타임/빌드 정렬 | 병합됨 | 클린 설치, 감사, 테스트/린트/빌드 및 전체 DOM 점검 |
| [#1103](https://github.com/microsoft/ML-For-Beginners/pull/1103) | 워크플로 범위 및 출처 증명 출력 | 병합됨 | 실제 Bash 해시 파이프라인 및 YAML/고정 불변 조건 |
| [#1104](https://github.com/microsoft/ML-For-Beginners/pull/1104) | 영어 입문 퀴즈 정확성 | 병합됨 | 문자열 4개만 변경; 퀴즈 무결성/린트/빌드 |

주요 결과 확인:

- 0바이트 시작 파일 4개를 유효한 빈 형식 4 노트북으로 만들었습니다. 네 파일 모두 nbformat 및 nbconvert 스모크 테스트를 통과했으며, 완성된 풀이 또는 외부 데이터 세트는 연습문제에 복사하지 않았습니다.
- 평가한 영어 README 퀴즈 엔드포인트 52개 모두 HTTP 200을 반환했고 **예상한 퀴즈 H1도 확인했습니다**, 단순한 SPA 대체 페이지가 아니었습니다. R 소스 후속 작업에서는 파일 14개에 걸쳐 치환 22건을 수정하고 서로 다른 엔드포인트 제목 11개를 확인했습니다. R 실행을 주장한 것은 아닙니다.
- 숫자형 상관관계, 최신 seaborn 및 셀 유형을 수정한 뒤 클러스터링 풀이 두 개를 실행했습니다. 감소하지 않는 엘보 값 10개와 완전한 3개 클러스터 할당을 확인했습니다.
- 시계열 로더 헬퍼 5개 모두/여러 예측 구간을 포함해 시간별 값을 정확히 유지하고 텐서 불변 조건을 충족했습니다. 전체 풀이 3개를 통과시켰으며, 기존 특성 이름/공분산/경고 필터의 한계는 #1101.
- 최종 퀴즈 프로덕션 DOM 점검에서 영어 퀴즈 52개, 정답 클릭 156회, 오답 피드백 확인 52회, 7개 로캘별 퀴즈 1개씩, 경로 재설정, 프랑스어 로캘 직접 초기화, 상속된 키의 로캘 대체 및 알 수 없는 경로 렌더링을 완료했습니다. 하위 디렉터리 배포에서도 올바른 라우터를 사용해 프랑스어 콘텐츠가 렌더링되었습니다/자산 기본 경로.
- 이후 퀴즈 정확성을 위해 수정한 문자열 4개는 무결성 테스트, 린트 및 빌드를 통과했습니다. 앞서 수행한 퀴즈 52개 브라우저 점검이 그 후속 문구 수정 이후에 실행된 것처럼 표현해서는 안 됩니다.

## 7. 유지관리자의 판단 및 후속 조치

이 검토에서는 이슈를 조용히 종결하거나, 다른 기여자의 브랜치를 삭제하거나, 저자 표시/라이선스를 변경하거나, 생성된 번역을 수동으로 수정하지 않았습니다. 남은 항목은 검증과/담당 범위의 실제 한계이지, 선행 조건 누락이 반드시 코드 결함이라는 주장이 아닙니다.

다음 적격성 검증은 검토를 거친 수정 사항이 반영된 단일 리비전을 사용해야 합니다. 서로 다른 브랜치, 환경, 데이터 세트 및 실행 정책에서 얻은 결과를 합산해 새로운 전체 통과 결과를 계산하지 마세요.

| 판단 / 작업 | 필수 결과 |
|---|---|
| 분류 모델링 | 검토 #1069/#1070을 함께 검토하고, 불균형 원본 CSV를 다시 생성하며, Python과 R을 재실행하고, 보류 데이터 지표를 평가 |
| ARIMA 의미 | 검토 #1072를 검토한 뒤 #1101; 예측 구간 1/및 3과 플롯을 테스트; 합의 후에만 잘못된 추가 타깃 대안을 종결 |
| 강화 학습 마이그레이션 | 통합 #1087/#1082, 데스크톱 렌더링을 검사하고 비결정적인 학습 성능을 문서화; #1088은 별도로 고려 |
| 번역 연습 | 지원되는 선택적 서비스/비공개 종속성 검토와 요청 제한 처리를 거쳐 종속성을 선택; 통합 #1071/#1062 |
| R 툴체인 | R 4.x, CRAN 패키지 및 R Jupyter 커널을 제공하고 R 노트북 9개를 실행하며 Rmd 소스 9개를 렌더링 |
| 생성된 R HTML | 다시 생성하고 재스캔; 스캐너 적용 가능성 증거는 비공개로 보관 |
| 호텔 데이터 세트 | 사용 조건에 맞는 데이터를 확보하고, 필수 필터링 파일을 생성한 다음 호텔 리뷰의 모든 단계를 실행 |
| 내부 리소스 링크 누락/내부 리소스 링크 누락 | 검토 #1048, #1057의 인라인 수정 적용, 부록에 남은 외부 리소스 정리 |
| 평가 구조 | 디버깅을 평가할지 결정; 번호가 붙은 강의 25개와 후기 글을 평가 26개로 표시한 구성 조정; 현지화된 퀴즈 소스를 의도적으로 동기화 |
| 릴리스/PDF 도구 | SLSA 자리표시자 대상을 실제 아티팩트로 교체하거나 사용하지 않는 템플릿 제거; 루트 PDF 빌드/감사를 재현한 뒤 지원 여부를 주장 |
| 병합 정책 | 현재의 금지 정책을 유지하거나 저장소의 일반 정책에 따라 자동 병합을 명시적으로 활성화; 절대 우회하지 않음 |
| 콘텐츠 완성도 | 독립적인 차트/문장/작성자/Python-R 지원 여부 검토 완료; 구조 표식 검사와 실행만으로 모든 설명을 검증할 수는 없음 |

### 제안된 CI, 구현 또는 병합되지 않음

별도의 PR 제안/주간 적격성 검증 워크플로 `pull_request` 및 주간 일정, 읽기 전용 기본 권한, SHA로 고정된 액션, 제한된 동시성/시간 초과 및 업로드된 실패 증거를 포함합니다. 퀴즈 클린 설치/테스트/린트/빌드 및 생성된 자산 검사, 링크 검사, nbconvert를 이용한 완성된 Python 풀이, 그리고 R 노트북/구성된 R 4.x 작업의 Rmd를 실행해야 합니다.

시작용 자리표시자는 완성된 풀이와 별도로 분류합니다. 외부 데이터 세트 요구사항을 명시하고 허용된 캐시 데이터나 전용 데이터 사용 작업을 활용해야 합니다. 실패한 코드 셀을 건너뛰거나, 경고를 전역적으로 억제하거나, 다른 데이터 세트를 조용히 사용해 성공처럼 보이는 결과를 만들어서는 안 됩니다. 자격 증명과 접근 제한 데이터 세트는 포크 PR 실행에 포함하지 마세요. 이 통합 워크플로는 제안일 뿐이며, #1103은 기존 워크플로 두 개를 수정하며 이 제안된 새 검증 절차는 수정하지 않습니다.

## 증거 및 종속성 부록

기계 판독 가능한 증거는 비공개 세션 산출물에 보관되어 있습니다. 기준 인벤토리, 노트북 결과 51건/실행 시간/로그, 추출한 링크 결과, 최종 브라우저 결과, 후보 PR 실행 결과, 워크플로 해시 검사, 종속성 버전/오래된 결과 및 게시된 검토 ID. 원시 보안 경고 JSON, 비공개 권고문 메모 및 다운로드한 말뭉치는 **보고서와 함께** 커밋되지 않습니다.

아래 생성된 섹션에는 민감하지 않은 실행/종속성/링크 증거만 공개됩니다. 차단되거나 실패한 검사는 성공처럼 보이는 요약으로 대체하지 않고 그대로 남겨 둡니다.

<!-- GENERATED_EVIDENCE -->

### A. 종속성 인벤토리 및 버전 결정

아래 Python 가져오기는 해당하는 경우 배포 패키지에 연결했습니다. 표준 라이브러리와 저장소 내부 모듈은 분리했습니다. 어휘 기반 가져오기 인벤토리로는 동적으로 불러올 수 있는 모든 종속성을 찾을 수 없습니다. 설치 버전은 격리된 검토 환경의 버전이며, 커밋된 보편적 잠금 파일을 나타내지 않습니다.

기계 판독 가능한 [종속성 인벤토리](../../REVIEW_DEPENDENCIES.json) 에는 소스별 가져오기/R 패키지 매핑, 두 npm 잠금 파일의 모든 항목이 포함되며 (레지스트리 자격 증명 없이/URL)직접 매니페스트, 요구사항 및 격리된 검증 환경도 포함됩니다. 잠금 파일의 SHA-256 값은 인벤토리와 검사한 파일을 연결합니다.

| 가져온 루트 | 배포 패키지 / 설치 버전 | 소스 파일 |
|---|---|---|
| `IPython` | ipython 9.19.1 | 4 |
| `PIL` | Pillow 13.0.0 | 2 |
| `ast` | 파이썬 표준 라이브러리 | 1 |
| `collections` | 파이썬 표준 라이브러리 | 5 |
| `common` | 저장소 내부 모듈 | 4 |
| `cv2` | opencv-python 5.1.0.95 | 2 |
| `datetime` | 파이썬 표준 라이브러리 | 5 |
| `flask` | Flask 3.1.3 | 1 |
| `gym` | gym 0.26.2 | 1 |
| `imblearn` | imbalanced-learn 0.14.2 | 1 |
| `math` | 파이썬 표준 라이브러리 | 8 |
| `matplotlib` | matplotlib 3.11.2 | 21 |
| `nltk` | nltk 3.10.4 | 1 |
| `numpy` | numpy 2.4.6 | 26 |
| `os` | 파이썬 표준 라이브러리 | 13 |
| `pandas` | pandas 3.1.2 | 32 |
| `pickle` | 파이썬 표준 라이브러리 | 2 |
| `random` | 파이썬 표준 라이브러리 | 8 |
| `rlboard` | 저장소 내부 모듈 | 2 |
| `seaborn` | seaborn 0.13.2 | 6 |
| `skl2onnx` | skl2onnx 1.20.0 | 1 |
| `sklearn` | scikit-learn 1.9.1 | 12 |
| `statsmodels` | statsmodels 0.15.0 | 1 |
| `sys` | 파이썬 표준 라이브러리 | 7 |
| `textblob` | textblob 0.20.1 | 2 |
| `time` | 파이썬 표준 라이브러리 | 3 |
| `torch` | torch 2.15.0 | 1 |
| `warnings` | 파이썬 표준 라이브러리 | 4 |
| `zipfile` | 파이썬 표준 라이브러리 | 4 |

범위 내에서 확인된 추적 대상 Python requirements 파일은 `3-Web-App/1-Web-App/solution/web-app/requirements.txt`: `scikit-learn`, `pandas`, `numpy`, `flask`하나뿐이며, 모두 버전이 고정되지 않았습니다. 다른 레슨은 지침과/가져오기(import)에 의존하며, 완전한 공용 잠금 파일은 없습니다.

**R 직접 패키지 인벤토리:** `cluster`, `corrplot`, `factoextra`, `here`, `lubridate`, `pacman`, `patchwork`, `rmd2jupyter`, `themis`, `tidymodels`, `tidyverse`버전/및 구버전 여부는 R 없이 확인하지 않았습니다. 이러한 메타 패키지가 설치하는 전이 패키지는 여기서 개별적으로 버전을 고정하지 않았습니다.

| npm 매니페스트 | 직접 의존성 | 선언된 범위 |
|---|---|---|
| `package.json` (개발 의존성) | `docsify-to-pdf` | `0.0.5` |
| `quiz-app/package.json` (의존성) | `vue` | `^3.5.45` |
| `quiz-app/package.json` (의존성) | `vue-i18n` | `^11.4.25` |
| `quiz-app/package.json` (의존성) | `vue-router` | `^4.6.5` |
| `quiz-app/package.json` (개발 의존성) | `@eslint/js` | `^9.39.0` |
| `quiz-app/package.json` (개발 의존성) | `@vitejs/plugin-vue` | `^6.1.1` |
| `quiz-app/package.json` (개발 의존성) | `@vue/compiler-sfc` | `^3.5.45` |
| `quiz-app/package.json` (개발 의존성) | `eslint` | `^9.39.0` |
| `quiz-app/package.json` (개발 의존성) | `eslint-plugin-vue` | `^10.4.0` |
| `quiz-app/package.json` (개발 의존성) | `vite` | `^8.4.1` |
| `quiz-app/package.json` (개발 의존성) | `vue-eslint-parser` | `^10.0.0` |

루트 및 퀴즈 잠금 파일을 모두 조사했습니다. 루트 PDF 매니페스트는 docsify-to-pdf 0.0.5를 선언하며, 레지스트리에서도 0.0.5가 최신 버전으로 보고되었습니다. 이는 해당 패키지의 전이 의존성 그래프나 PDF 실행이 안전하다는 뜻은 아닙니다. 감사 실패는 여전히 해결되지 않았습니다.

| npm outdated에서 보고된 퀴즈 의존성 | 현재 | 희망 버전 | 레지스트리 최신 버전 |
|---|---|---|---|
| `@eslint/js` | 9.39.5 | 9.39.5 | 10.0.1 |
| `@vue/compiler-sfc` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `eslint` | 9.39.5 | 9.39.5 | 10.16.0 |
| `vue` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `vue-i18n` | 11.4.25 | 11.4.25 | 12.0.0-alpha.16 |
| `vue-router` | 4.6.5 | 4.6.5 | 5.6.1 |

Vue/compiler 3.6 RC와 Vue I18n 12 alpha는 채택하지 않았습니다. Router 5와 ESLint 10은 추가적인 메이저 버전 후보이며, Router 4 / 및 ESLint 9 검증을 거친 것으로 표시하거나 묵시적으로 업그레이드하지 않았습니다. 기존에 선언된 모든 버전 범위는 충족되었습니다. 구버전으로 보고된 설치된 Python 패키지는 mpmath 1.3.0뿐이며, 1.4.1과 비교되었습니다. 설치된 SymPy는 `mpmath>=1.1.0,<1.4`을 요구하므로, 무작정 업그레이드하면 해당 제약 조건을 위반하게 됩니다.

**사용 중단된/삭제된 인터페이스를 재현했습니다.:** sklearn `multi_class`; pandas의 시간 단위 `H` 및 `as_matrix`; NumPy의 `np.float`; 혼합 유형 `corr`; seaborn의 `FacetGrid(size=...)` 및 위치 기반 `lineplot`; TextBlob의 `translate`; 기존 Gym의 reset/step/render 규약입니다. 검토한 영어 시계열 소스에는 `mean_squared_error(squared=...)` 호출이 없어 추측에 따른 대체는 하지 않았습니다.

**브라우저/CDN 의존성:** 런타임에서 Docsify 4.13.1을 확인했습니다. cuisine HTML은 ONNX Runtime Web 1.9.0을 참조합니다. 실제 브라우저 애플리케이션은 해당 런타임/모델을 불러왔고, 빈 선택을 거부했으며, 네이티브 ONNX 추론과 일치하는 japanese를 반환했습니다. 이러한 스모크 테스트만으로 모든 조합, 정확도, CDN 무결성 또는 향후 브라우저 버전 지원이 입증되는 것은 아닙니다.

### B. 원본 노트북 실행 기록

이 결과는 개별 수정 후 다시 계산한 합계가 아니라 원본 기준 실행 결과입니다. 실행 시간은 노트북별 프로세스 측정값이며, 합산한 벽시계 시간이 아닙니다.

| 노트북 | 기준 실행 결과 | 초 |
|---|---|---|
| `2-Regression/1-Tools/notebook.ipynb` | 실패 | 4.4 |
| `2-Regression/1-Tools/solution/R/lesson_1-R.ipynb` | R 사용 불가로 차단됨 | - |
| `2-Regression/1-Tools/solution/notebook.ipynb` | 통과 | 22.9 |
| `2-Regression/2-Data/notebook.ipynb` | 통과 | 5.0 |
| `2-Regression/2-Data/solution/R/lesson_2-R.ipynb` | R 사용 불가로 차단됨 | - |
| `2-Regression/2-Data/solution/notebook.ipynb` | 통과 | 13.7 |
| `2-Regression/3-Linear/notebook.ipynb` | 통과 | 7.4 |
| `2-Regression/3-Linear/solution/R/lesson_3-R.ipynb` | R 사용 불가로 차단됨 | - |
| `2-Regression/3-Linear/solution/notebook.ipynb` | 통과 | 10.5 |
| `2-Regression/4-Logistic/notebook.ipynb` | 통과 | 5.5 |
| `2-Regression/4-Logistic/solution/R/lesson_4-R.ipynb` | R 사용 불가로 차단됨 | - |
| `2-Regression/4-Logistic/solution/notebook.ipynb` | 통과 | 33.1 |
| `3-Web-App/1-Web-App/notebook.ipynb` | 실패 | 2.8 |
| `3-Web-App/1-Web-App/solution/notebook.ipynb` | 통과 | 9.9 |
| `4-Classification/1-Introduction/notebook.ipynb` | 통과 | 4.5 |
| `4-Classification/1-Introduction/solution/R/lesson_10-R.ipynb` | R 사용 불가로 차단됨 | - |
| `4-Classification/1-Introduction/solution/notebook.ipynb` | 통과 | 27.8 |
| `4-Classification/2-Classifiers-1/notebook.ipynb` | 통과 | 4.6 |
| `4-Classification/2-Classifiers-1/solution/R/lesson_11-R.ipynb` | R 사용 불가로 차단됨 | - |
| `4-Classification/2-Classifiers-1/solution/notebook.ipynb` | 실패 | 9.5 |
| `4-Classification/3-Classifiers-2/notebook.ipynb` | 통과 | 5.3 |
| `4-Classification/3-Classifiers-2/solution/R/lesson_12-R.ipynb` | R 사용 불가로 차단됨 | - |
| `4-Classification/3-Classifiers-2/solution/notebook.ipynb` | 통과 | 17.5 |
| `4-Classification/4-Applied/notebook.ipynb` | 통과 | 4.9 |
| `4-Classification/4-Applied/solution/notebook.ipynb` | 통과 | 17.0 |
| `5-Clustering/1-Visualize/notebook.ipynb` | 통과 | 4.7 |
| `5-Clustering/1-Visualize/solution/R/lesson_14-R.ipynb` | R 사용 불가로 차단됨 | - |
| `5-Clustering/1-Visualize/solution/notebook.ipynb` | 실패 | 11.9 |
| `5-Clustering/2-K-Means/notebook.ipynb` | 통과 | 15.7 |
| `5-Clustering/2-K-Means/solution/R/lesson_15-R.ipynb` | R 사용 불가로 차단됨 | - |
| `5-Clustering/2-K-Means/solution/notebook.ipynb` | 실패 | 32.1 |
| `5-Clustering/2-K-Means/solution/tester.ipynb` | 실패 | 30.9 |
| `6-NLP/3-Translation-Sentiment/solution/notebook.ipynb` | 실패 | 28.7 |
| `6-NLP/4-Hotel-Reviews-1/notebook.ipynb` | 실패 | 8.0 |
| `6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb` | 실패 | 17.6 |
| `6-NLP/5-Hotel-Reviews-2/notebook.ipynb` | 실패 | 6.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb` | 실패 | 9.4 |
| `6-NLP/5-Hotel-Reviews-2/solution/2-notebook.ipynb` | 실패 | 7.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb` | 실패 | 10.5 |
| `7-TimeSeries/1-Introduction/solution/notebook.ipynb` | 실패 | 7.0 |
| `7-TimeSeries/1-Introduction/working/notebook.ipynb` | 통과 | 4.6 |
| `7-TimeSeries/2-ARIMA/solution/notebook.ipynb` | 실패 | 12.3 |
| `7-TimeSeries/2-ARIMA/working/notebook.ipynb` | 통과 | 6.2 |
| `7-TimeSeries/3-SVR/solution/notebook.ipynb` | 실패 | 9.6 |
| `7-TimeSeries/3-SVR/working/notebook.ipynb` | 실패 | 10.1 |
| `8-Reinforcement/1-QLearning/notebook.ipynb` | 실패 | 7.7 |
| `8-Reinforcement/1-QLearning/solution/assignment-solution.ipynb` | 실패 | 7.5 |
| `8-Reinforcement/1-QLearning/solution/notebook.ipynb` | 실패 | 6.6 |
| `8-Reinforcement/2-Gym/notebook.ipynb` | 실패 | 5.1 |
| `8-Reinforcement/2-Gym/solution/notebook.ipynb` | 실패 | 41.7 |
| `PyTorch_Fundamentals.ipynb` | 통과 | 18.6 |

Rmd 소스 9개도 조사했지만 렌더링하지 않았습니다. 원시 오류, 경고 및 실행된 사본은 비공개로 유지됩니다. 일부 원본 노트북은 내부적으로 경고를 억제하므로 경고 수집은 완전하지 않습니다. Windows/Jupyter 이벤트 루프 알림과 치명적이지 않은 모델 경고를 사용 중단 문제 해결 성공으로 잘못 분류하지 않았습니다.

### C. 404를 반환하는 외부 링크/기준 시점의 410

HTTP 상태는 특정 시점의 스냅샷이며 영구적으로 폐기되었다는 증거는 아닙니다. 이 증거 부록에서 문제가 확인된 주소를 학습 링크로 권장하지 않도록 URL을 코드로 표시했습니다. 폐기된 R 퀴즈 대상 링크 11개는 #1099에서 교체했습니다. 나머지 기준 대상 링크는 여전히 선별 및/재검증이 필요합니다.

| 상태 | 원본 대상 |
|---|---|
| 404 | `https://GitHub.com/microsoft/ML-For-Beginners/stargazers/` |
| 404 | `https://GitHub.com/microsoft/ML-For-Beginners/watchers/` |
| 404 | `https://ai.inqline.com/machine-learning-for-marketing-customer-segmentation/` |
| 404 | `https://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.680.1195&rep=rep1&type=pdf` |
| 404 | `https://code.visualstudio.com/learn/educators/installers?WT.mc_id=academic-77952-leestott` |
| 404 | `https://github.com/abhinavsagar/machine-learning-deployment` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/2-Data/solution/lesson_2-R.ipynb` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/2-Data/solution/lesson_2.html` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/4-Classification/1-Introduction/solution/lesson_10-R.ipynb` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/14/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/15/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/19/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/20/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/21/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/23/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/24/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/27/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/28/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/29/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/30/` |
| 404 | `https://link.springer.com/referenceworkentry/10.1007%2F978-0-387-30164-8_124` |
| 404 | `https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.Series.ravel.html` |
| 404 | `https://skirmer.github.io/presentations/functions_with_r.html` |
| 404 | `https://towardsdatascience.com/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421` |
| 404 | `https://towardsdatascience.com/rendering-openai-gym-envs-on-binder-and-google-colab-536f99391cc7` |
| 404 | `https://www.clips.uantwerpen.be/conll2000/chunking/` |
| 404 | `https://www.kaggle.com/NUFORC/ufo-sightings` |
| 404 | `https://www.kaggle.com/ankandash/pca-k-means-clustering-hierarchical-clustering` |
| 404 | `https://www.twitter.com/cassiebreviu` |

누락된 내부 참조 네 개는 회귀 테스트용 R 노트북의 이미지 경로 두 개 (`../images/slope.png`, `../images/calculation.png`) 와 누락된 `https://` janitor URL의 R 노트북 및 Rmd 항목이었다. #1048은 이 항목들과 이전 강의의 관련 경로를 다루며, 이미 병합된 것으로 간주하지 않았다.

### D. 재현 가능한 명령어 유형과 한계

보존된 세션 스크립트에는 정확한 인수와 임시 복사본 준비 과정이 기록되어 있다. 다음은 명령어 유형을 나타내며, 모든 선택적 호출이 통과했다는 뜻은 아니다.

```powershell
# In quiz-app, Node >=22.12
npm ci --no-fund --no-audit --fetch-retries=0 --fetch-timeout=20000
npm test
npm run lint
npm run build
npm audit --json
$env:BUILD_KIND='html'; $env:BUILD_ENTRY='dist/index.html'
node --test ..\.github\tests\build-output.test.mjs
# In a disposable lesson copy with the review Python/kernel and required data:
python -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=120 notebook.ipynb
# Larger RL budgets were 1200 seconds per cell / 1800 seconds per notebook.
```

위 퀴즈 명령은 새 그래프에서 통과했고, 프로덕션 에셋 테스트는 두 번 통과했다. 문서화된 `/ml-test/` base-path 빌드와 브라우저 경로 테스트도 통과했다. 기존의 동결된 PR-1089 프록시 하네스는 Vite를 일반적으로 테스트하는 용도가 아니며, 새 애플리케이션에서 통과했다고 제시하지 않았다.

후보 분류/강화 학습 실행에는 임시 복사본을 사용했다. 공유 검증 환경을 변경하지 않도록 설치 명령은 제외했으며, 설치와 혼합된/가져오기 셀에는 가져오기 구문을 그대로 유지했다. 학습 루프는 단축하지 않았다. 초기에 발생한 가져오기 생략으로 인한 Gym 오류와 짧은 예산으로 인한 Q-learning 시간 초과는 하네스/예산 문제였으며, 최종 전체 실행 결과는 별도로 기록해 두었고 삭제하지 않았다.

감성 분석 솔루션은 나중에 공개 도메인인 Project Gutenberg 도서 1342의 로컬 사본을 준비하고 NLTK `punkt_tab` 리소스를 설치한 뒤 여섯 개 셀 모두 통과했다. 이 로컬 픽스처는 커밋되지 않았으며, 요청 제한에 걸린 외부 번역 서비스 요청의 성공과는 별개다.

루트 npm audit은 실패했고, R 렌더링/커널 실행, 컨테이너 빌드, 호텔 리뷰 솔루션 전체 실행 및 수정 후 모든 콘텐츠를 한 번에 다시 실행하는 작업은 아직 완료되지 않았다. 이러한 공백이 있으므로 전반적으로 모두 정상이라거나 모든 보안 문제가 해결되었다고 단정할 수 없다.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**면책 조항**:
이 문서는 AI 번역 서비스 [Co-op Translator](https://github.com/Azure/co-op-translator)를 사용하여 번역되었습니다. 정확성을 기하기 위해 노력하고 있으나, 자동 번역은 오류나 부정확한 부분이 있을 수 있음을 유의하시기 바랍니다. 원본 문서의 원어본이 권위 있는 자료로 간주되어야 합니다. 중요한 정보의 경우, 전문가의 인간 번역을 권장합니다. 이 번역 사용으로 인해 발생하는 오해나 잘못된 해석에 대해 당사는 책임을 지지 않습니다.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->
# 한국 차량 번호판 인식 · YOLOv8 + Tesseract

업로드한 이미지에서 번호판 후보를 검출하고 Tesseract로 문자를 읽는 독립형 FastAPI 서비스입니다. 실제 인식 흐름은 [모델 구현](app/model.py), 요청과 응답 형식은 [스키마](app/schemas.py)에서 확인할 수 있습니다.

## 1. 필요한 외부 리소스

| 항목 | 준비 방법 |
| --- | --- |
| YOLO 가중치 | 학습한 `best.pt`의 위치를 `MODEL_PATH`에 지정합니다. |
| OCR | 시스템에 Tesseract를 설치하고 `tesseract --version`을 확인합니다. |
| 언어 데이터 | `kor.traineddata`, `eng.traineddata`, `osd.traineddata`가 들어 있는 디렉터리를 `TESSDATA_DIR`에 지정합니다. |

이 저장소에는 모델 가중치와 언어 데이터가 포함되지 않습니다. [모델과 샘플이 포함된 통합 예제](https://github.com/skku970412/EE_final_proj_inf_backend)도 참고할 수 있습니다.

## 2. 서버 준비와 실행

저장소 루트에 `models/best.pt`와 `tessdata/`를 준비한 경우의 예시입니다.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export MODEL_BASE_DIR="$PWD"
export MODEL_PATH="models/best.pt"
export TESSDATA_DIR="tessdata"
python -m uvicorn app.main:app --port 8000
```

[의존성 목록](requirements.txt)에 OpenCV와 NumPy 버전이 함께 고정돼 있습니다. 설치 중 버전 충돌이 발생하면 가상환경의 Python 버전과 두 패키지의 호환 범위를 먼저 확인하세요.

## 3. 이미지 한 장 보내기

별도 터미널에서 `test.jpg`를 테스트 이미지 경로로 바꿉니다.

```sh
curl http://127.0.0.1:8000/healthz
curl -F "image=@test.jpg" http://127.0.0.1:8000/v1/recognize
```

| 확인 순서 | 응답 필드 | 해석 |
| --- | --- | --- |
| 1. 검출 | `bbox`, `confidence` | 검출한 영역의 좌표와 YOLO 신뢰도 |
| 2. 문자 후보 | `raw_text`, `candidates` | OCR 원문과 전처리별 후보 |
| 3. 최종 선택 | `plate`, `score` | 선택한 문자열과 후보 평가 점수 |
| 4. 지연 분석 | `timing` | 단계별 처리 시간 |

`confidence`는 검출 위치에 대한 모델 점수입니다. 문자 판독의 정확성은 최종 문자열을 정답과 별도로 비교해야 확인할 수 있습니다.

## 4. 문제 진단

| 증상 | 먼저 점검할 항목 |
| --- | --- |
| HTTP 415 또는 400 | 업로드가 이미지 형식인지, 파일이 비어 있는지 확인합니다. |
| HTTP 422 | 요청 필드 이름이 `image`인지, 응답의 `detail`에 어떤 입력 오류가 기록됐는지 봅니다. |
| 검출은 성공했지만 문자가 다름 | 경계 상자 안에 번호판 전체가 들어갔는지와 OCR 후보를 비교합니다. |

한글만 인식되지 않으면 `tesseract --list-langs`에서 `kor`와 `eng`를 확인하고 서버가 읽는 `TESSDATA_DIR`도 비교하세요. `/docs`에서 요청 규격과 응답 예시를 볼 수 있습니다.

[Dockerfile](Dockerfile)의 시작 명령은 Gunicorn을 사용하지만 [의존성 목록](requirements.txt)에는 Gunicorn이 없습니다. 컨테이너로 실행할 때는 이를 추가로 설치하고 모델과 언어 데이터도 마운트해야 합니다.

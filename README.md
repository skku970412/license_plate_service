# 한국 차량 번호판 인식 · YOLOv8 + Tesseract

업로드한 이미지에서 번호판 후보를 검출하고 Tesseract로 문자를 읽는 독립형 FastAPI 서비스입니다. 실제 인식 흐름은 [모델 구현](app/model.py), 요청과 응답 형식은 [스키마](app/schemas.py)에서 확인할 수 있습니다.

## 실행 전에 준비할 파일

| 항목 | 준비 방법 |
| --- | --- |
| YOLO 가중치 | 학습한 `best.pt`의 위치를 `MODEL_PATH`에 지정합니다. |
| OCR | 시스템에 Tesseract를 설치하고 `tesseract --version`을 확인합니다. |
| 언어 데이터 | `kor.traineddata`, `eng.traineddata`, `osd.traineddata`가 들어 있는 디렉터리를 `TESSDATA_DIR`에 지정합니다. |

이 저장소에는 모델 가중치와 언어 데이터가 포함되지 않습니다. [모델과 샘플이 포함된 통합 예제](https://github.com/skku970412/EE_final_proj_inf_backend)도 참고할 수 있습니다.

## 서버 실행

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

## 요청 예시

별도 터미널에서 `test.jpg`를 테스트 이미지 경로로 바꿉니다.

```sh
curl http://127.0.0.1:8000/healthz
curl -F "image=@test.jpg" http://127.0.0.1:8000/v1/recognize
```

`/docs`에서 API 명세를 볼 수 있습니다. [Dockerfile](Dockerfile)의 시작 명령은 Gunicorn을 사용합니다. 컨테이너를 빌드할 때 Gunicorn 설치와 모델·언어 데이터 마운트 경로를 함께 확인하세요.

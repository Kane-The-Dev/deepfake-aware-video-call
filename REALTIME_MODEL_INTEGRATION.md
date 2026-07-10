# Realtime Model Integration Notes

## Tong Quan Thay Doi

Repo da duoc tach them mot tang realtime rieng de khop voi teacher model trong
`../vcf-teacher-effb0-bilstm-6seq-gpudecode.ipynb`.

Contract mac dinh hien tai:

- Model: `EfficientNet-B0 + BiLSTM`
- Framework: PyTorch
- Checkpoint: `.pth` co key `model_state_dict`
- Env checkpoint: `DEEPFAKE_MODEL_PATH`
- Input: face sequence tensor `[1, 24, 3, 300, 300]`
- Face crop: RGB, resize `300x300`
- Normalize: ImageNet mean/std
- Output: sigmoid fake score, label `fake` neu `score >= threshold`

Neu khong set `DEEPFAKE_MODEL_PATH`, demo van chay preprocess realtime va tra:

- `modelLoaded=false`
- `modelStatus=missing_checkpoint`
- `deepfakeScore=null`

## File Moi

- `realtime/schemas.py`
  - Chua dataclass contract: `ModelProfile`, `FramePreprocessResult`, `PredictionResult`.
- `realtime/profiles.py`
  - Khai bao profile mac dinh `vcf_teacher_effb0_bilstm_6seq`.
  - Doc cac env nhu `DEEPFAKE_MODEL_PATH`, `DEEPFAKE_THRESHOLD`, `DEEPFAKE_SEQ_LEN`.
- `realtime/preprocess.py`
  - Decode raw OpenCV frame thanh face crop RGB.
  - Crop logic tuong thich `vcf-dataset-pipeline/src/face_processor.py`.
  - Tinh quality/motion neu import duoc tu `external/vcf-dataset-pipeline/src`.
  - Co the override bang env `VCF_PIPELINE_PATH`.
  - Gom ring buffer 24 frame va tao tensor normalized.
- `realtime/models.py`
  - Chua model class `EfficientNetB0BiLSTM` lay tu notebook, viet lai dang module.
  - Chua `TorchSequenceAdapter` load `.pth`.
  - Chua fallback adapter khi thieu checkpoint.
- `tests/test_realtime_contract.py`
  - Test contract profile/model adapter.
  - Preprocess test se skip neu OpenCV local bi loi import.

## File Da Sua

- `server.py`
  - Thay `InferencePreprocessor` cu bang `RealtimePreprocessor`.
  - Them `model_profile` va `model_adapter`.
  - WebSocket `frame-sample` tra them cac field moi:
    - `sequenceReady`
    - `sequenceAccepted`
    - `sequenceLength`
    - `sequenceTarget`
    - `qualityScore`
    - `motionScore`
    - `deepfakeScore`
    - `label`
    - `threshold`
    - `modelName`
    - `modelLoaded`
    - `modelStatus`
    - `modelError`
    - `detectorStatus`
- `requirements.txt`
  - Them `torchvision` cho EfficientNet-B0.
  - Them `scikit-image` cho SSIM motion score.
- `README.md`
  - Them huong dan chay demo voi `DEEPFAKE_MODEL_PATH`.
  - Them huong dan init submodule `external/vcf-dataset-pipeline`.

## Cach Chay Demo

Khong co checkpoint:

```bash
python -m uvicorn server:app --host 127.0.0.1 --port 8000
```

Co checkpoint teacher:

```bash
DEEPFAKE_MODEL_PATH=/path/to/gpudecode_b0_bilstm_6seq_best.pth \
python -m uvicorn server:app --host 127.0.0.1 --port 8000
```

Mo:

- `http://127.0.0.1:8000/host/`
- `http://127.0.0.1:8000/client/`

## Nhung Diem De Conflict Khi Merge Code Model

### 1. Contract input cua model

Profile mac dinh dang match teacher notebook:

- `seq_len=24`
- `input_size=300`
- layout `[B,T,C,H,W]`
- RGB
- ImageNet normalize

Neu code model cua ban dung `224`, single-frame, `[B,C,H,W]`, TensorFlow `[B,T,H,W,C]`, hoac preprocess khac thi khong sua truc tiep trong `server.py`.
Nen them profile/adapter moi trong `realtime/profiles.py` va `realtime/models.py`.

### 2. Model class `EfficientNetB0BiLSTM`

`realtime/models.py` dang dinh nghia class de load checkpoint `.pth`.
Neu ban kia cung them model class rieng, conflict de xay ra o:

- ten class
- hidden dim/dropout
- cach load `model_state_dict`
- co/khong co pretrained weights

Giai phap tot nhat: giu `TorchSequenceAdapter` la adapter chung, moi model class nam rieng hoac duoc chon theo `profile.name`.

### 3. `server.py` WebSocket `frame-sample`

Day la hotspot lon nhat. Code moi da doi response payload cua `frame-result`.
Neu ban kia cung sua realtime inference trong `server.py`, can giu cac field public sau de UI khong vo:

- `deepfakeScore`
- `label`
- `modelLoaded`
- `modelStatus`
- `sequenceReady`
- `sequenceLength`
- `sequenceTarget`
- `qualityScore`
- `motionScore`

Neu can them field moi thi them, dung rename field cu.

### 4. UI Host metrics

De giam conflict voi teammate, integration hien tai KHONG sua UI host.
Frontend hien tai co the tiep tuc doc `deepfakeScore` nhu cu. Neu teammate muon
hien thi sequence/model status thi chi can dung cac field server da tra ve, khong
can sua preprocess/model layer.

### 5. Dependencies

`requirements.txt` da them:

- `torchvision`
- `scikit-image`

Neu model code moi can `onnxruntime`, `tensorflow`, `timm`, hoac package khac, nen them co dieu kien ro rang va tranh goi import nang o startup neu model khong dung.

### 6. OpenCV / MediaPipe

Preprocess dung OpenCV bat buoc va MediaPipe optional.
Neu MediaPipe khong co, fallback sang Haar cascade.

Luu y hien tai `venv` local dang co loi import OpenCV recursion khi chay test preprocess.
Can fix env truoc khi demo camera that.

### 7. `vcf-dataset-pipeline`

Code realtime reuse logic tu submodule pinned:

`external/vcf-dataset-pipeline/src`

Mac dinh submodule phai o commit `e695f14` de khop teacher model 24 frame / 300px.
Neu can dung checkout khac trong luc dev, set:

```bash
VCF_PIPELINE_PATH=/path/to/vcf-dataset-pipeline
```

Khong nen pull submodule len latest neu chua verify lai model contract.

## Khuyen Nghi Khi Merge

Thu tu merge an toan:

1. Giu nguyen `realtime/schemas.py` lam contract chung.
2. Merge model class cua ban kia vao `realtime/models.py` hoac file rieng.
3. Them profile moi trong `realtime/profiles.py`.
4. Chay server voi `DEEPFAKE_MODEL_PATH` va profile tuong ung.
5. Chi sua `server.py` neu payload contract thieu field that su can.

Nguyen tac: `server.py` chi dieu phoi WebSocket, khong nen chua model-specific preprocess hay architecture.

import cv2
import numpy as np
import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2

try:
    import mediapipe as mp
    # mediapipe 0.10+ removed mp.solutions — guard against it explicitly
    if not hasattr(mp, 'solutions') or not hasattr(mp.solutions, 'face_detection'):
        raise AttributeError("mediapipe.solutions.face_detection not available (mediapipe>=0.10)")
    HAS_MEDIAPIPE = True
except (ImportError, AttributeError):
    HAS_MEDIAPIPE = False
    import os

class InferencePreprocessor:
    """
    Khối tiền xử lý đóng gói (Packaged Preprocessing Block) dành cho Inference.
    Đảm nhiệm: Nhận raw frame -> Trích xuất khuôn mặt -> Chuẩn hóa (Normalize) -> Trả về PyTorch Tensor.
    Sẵn sàng để nạp trực tiếp vào Model Deepfake.
    """
    def __init__(self, face_size=224, margin_ratio=0.30):
        self.face_size = face_size
        self.margin_ratio = margin_ratio
        
        # 1. Khởi tạo thuật toán nhận diện khuôn mặt
        if HAS_MEDIAPIPE:
            self.mp_face_detection = mp.solutions.face_detection
            self.face_detection = self.mp_face_detection.FaceDetection(
                model_selection=1, 
                min_detection_confidence=0.5
            )
        else:
            face_cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
            self.face_cascade = cv2.CascadeClassifier(face_cascade_path)

        # 2. Khởi tạo Pipeline Chuẩn hóa (Giống tập Training)
        # Lấy giá trị mean/std chuẩn của ImageNet
        self.transform = A.Compose([
            A.Resize(self.face_size, self.face_size),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ])

    def process(self, frame_bgr: np.ndarray) -> torch.Tensor:
        """
        Input: frame_bgr (np.ndarray) - Khung hình thô đọc từ Camera (BGR format)
        Output: torch.Tensor - Tensor kích thước [1, 3, 224, 224] đã chuẩn hóa, hoặc None nếu không có mặt.
        """
        # Bước 1: Trích xuất khuôn mặt
        face_crop_bgr = self._extract_face(frame_bgr)
        
        if face_crop_bgr is None:
            return None
            
        # Bước 2: Chuyển sang RGB theo chuẩn PyTorch Vision
        face_crop_rgb = cv2.cvtColor(face_crop_bgr, cv2.COLOR_BGR2RGB)
        
        # Bước 3: Áp dụng Resize, Normalize và chuyển thành Tensor (C, H, W)
        transformed = self.transform(image=face_crop_rgb)
        tensor_img = transformed['image']
        
        # Bước 4: Thêm Batch dimension (1, C, H, W) để nạp vào model
        batch_tensor = tensor_img.unsqueeze(0)
        
        return batch_tensor

    def _extract_face(self, frame: np.ndarray) -> np.ndarray:
        if HAS_MEDIAPIPE:
            return self._process_mediapipe(frame)
        else:
            return self._process_haarcascade(frame)

    def _process_mediapipe(self, frame: np.ndarray) -> np.ndarray:
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_detection.process(image_rgb)
        
        if not results.detections:
            return None
            
        largest_face = None
        max_area = 0
        for detection in results.detections:
            bbox = detection.location_data.relative_bounding_box
            area = bbox.width * bbox.height
            if area > max_area:
                max_area = area
                largest_face = bbox
                
        if not largest_face:
            return None
            
        h, w, _ = frame.shape
        box_x = int(largest_face.xmin * w)
        box_y = int(largest_face.ymin * h)
        box_w = int(largest_face.width * w)
        box_h = int(largest_face.height * h)
        
        return self._crop(frame, box_x, box_y, box_w, box_h)

    def _process_haarcascade(self, frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )
        
        if len(faces) == 0:
            return None
            
        largest_face = max(faces, key=lambda rect: rect[2] * rect[3])
        x, y, w, h = largest_face
        
        return self._crop(frame, x, y, w, h)

    def _crop(self, frame, x, y, w, h):
        frame_h, frame_w, _ = frame.shape
        
        margin_x = int(w * self.margin_ratio)
        margin_y = int(h * self.margin_ratio)
        
        x1 = max(0, x - margin_x)
        y1 = max(0, y - margin_y)
        x2 = min(frame_w, x + w + margin_x)
        y2 = min(frame_h, y + h + margin_y)
        
        face_crop = frame[y1:y2, x1:x2]
        if face_crop.size == 0:
            return None
            
        return face_crop

# ========================================================
# HƯỚNG DẪN SỬ DỤNG (Dành cho người gọi Model)
# ========================================================
if __name__ == "__main__":
    # 1. Khởi tạo Preprocessor
    preprocessor = InferencePreprocessor()
    
    # 2. Đọc thử 1 frame thô (ví dụ từ Webcam hoặc cv2.VideoCapture)
    # Giả lập 1 frame ngẫu nhiên (1080p BGR image)
    dummy_frame = np.random.randint(0, 255, (1080, 1920, 3), dtype=np.uint8)
    
    # 3. Quăng frame vào khối xử lý
    model_input_tensor = preprocessor.process(dummy_frame)
    
    if model_input_tensor is not None:
        print("Trích xuất khuôn mặt thành công!")
        print(f"Kích thước Tensor đầu ra: {model_input_tensor.shape}") # Output: [1, 3, 224, 224]
        print(f"Kiểu dữ liệu: {model_input_tensor.dtype}") # Output: torch.float32
        
        # 4. Quăng tensor trực tiếp vào model Pytorch
        # with torch.no_grad():
        #     prediction = deepfake_model(model_input_tensor)
    else:
        print("Không tìm thấy khuôn mặt trong khung hình này.")

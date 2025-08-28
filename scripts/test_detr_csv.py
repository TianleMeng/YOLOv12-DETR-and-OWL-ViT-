import os
import json
import torch
import pandas as pd
from PIL import Image
from tqdm import tqdm
from transformers import DetrImageProcessor, DetrForObjectDetection

# --- 配置路径 ---
PROJECT_ROOT = "/lfs1i3/home/u35f/tianlemeng.u35f/object_detection/object_detection"
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "detr_outputs")
BEST_MODEL_PATH = os.path.join(OUTPUT_DIR, "checkpoints", "best.pt")
TEST_JSON = os.path.join(PROJECT_ROOT, "data", "coco_dataset", "annotations", "test_annotations.json")
TEST_IMAGE_DIR = os.path.join(PROJECT_ROOT, "data", "coco_dataset", "test")
MODEL_NAME = os.path.join(PROJECT_ROOT, "models", "detr-resnet-50")
CSV_OUTPUT_PATH = os.path.join(OUTPUT_DIR, "test_detr.csv")
TARGET_CATEGORY = "flower"

# --- 加载测试图像映射 ---
def load_image_mapping(json_file):
    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data['images'], {img['id']: img['file_name'] for img in data['images']}

# --- 推理并提取结果 ---
def run_inference_and_save_csv():
    print("🚀 开始加载模型和处理器")
    processor = DetrImageProcessor.from_pretrained(MODEL_NAME, local_files_only=True)
    # 1. 设置类别信息（你训练时是 num_labels = 1，实际含 "no object" 是 2）
    id2label = {0: "flower"}
    label2id = {"flower": 0}
    num_labels = 1  # 只有一个真实类别

# 2. 初始化模型结构
    model = DetrForObjectDetection.from_pretrained(
    MODEL_NAME,
    num_labels=num_labels,
    id2label=id2label,
    label2id=label2id,
    ignore_mismatched_sizes=True,  # 允许大小不匹配
    local_files_only=True
)

# 3. 加载你保存的权重（结构必须一致）
    model.load_state_dict(torch.load(BEST_MODEL_PATH))
    model.eval()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    print(f"✅ 使用设备: {device}")

    print("📂 加载测试图像列表...")
    test_images, id_to_filename = load_image_mapping(TEST_JSON)

    print("🔍 开始对测试图像进行推理...")
    all_predictions = []

    for img_info in tqdm(test_images, desc="推理中"):
        image_id = img_info['id']
        file_name = img_info['file_name']
        image_path = os.path.join(TEST_IMAGE_DIR, file_name)

        if not os.path.exists(image_path):
            print(f"⚠️ 找不到图像: {image_path}")
            continue

        try:
            image = Image.open(image_path).convert("RGB")
            inputs = processor(images=image, return_tensors="pt").to(device)

            with torch.no_grad():
                outputs = model(**inputs)

            target_size = torch.tensor([[image.height, image.width]]).to(device)
            results = processor.post_process_object_detection(outputs, target_sizes=target_size, threshold=0.01)[0]

            for box, score, label in zip(results["boxes"], results["scores"], results["labels"]):
                x1, y1, x2, y2 = box.cpu().numpy()
                x = float(x1)
                y = float(y1)
                w = float(x2 - x1)
                h = float(y2 - y1)

                all_predictions.append({
                    "image_id": image_id,
                    "file_name": file_name,
                    "category": TARGET_CATEGORY,
                    "bbox_x": x,
                    "bbox_y": y,
                    "bbox_w": w,
                    "bbox_h": h,
                    "score": float(score.cpu().item())
                })

        except Exception as e:
            print(f"❌ 推理图像 {file_name} 出错: {e}")
            continue

    # --- 保存 CSV ---
    print(f"💾 保存结果到 {CSV_OUTPUT_PATH} ...")
    df = pd.DataFrame(all_predictions)
    df.to_csv(CSV_OUTPUT_PATH, index=False)
    print("✅ 已成功保存 test_detr.csv")

if __name__ == "__main__":
    run_inference_and_save_csv()
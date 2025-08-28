import os
import glob
import pandas as pd

# === 配置参数 ===

# 测试结果路径（修改为你的实际路径）
PREDICTION_LABEL_DIR = "/lfs1i3/home/u35f/tianlemeng.u35f/outputs/yolo_outputs/run_20250813_023417/predictions/test_results/labels"

# 输出 CSV 文件路径
CSV_OUTPUT_PATH = "/lfs1i3/home/u35f/tianlemeng.u35f/outputs/yolo_outputs/run_20250813_023417/test_yolo.csv"

# 图片输入尺寸（YOLO 预测时的 imgsz）
IMG_SIZE = 640

# 类别名称（单类情况）
CATEGORY_NAME = "flower"

def generate_yolo_csv(pred_folder, output_csv_path, category_name="flower", img_size=640):
    """解析 YOLO 的 txt 预测文件并生成 CSV"""
    txt_files = glob.glob(os.path.join(pred_folder, "*.txt"))
    rows = []

    if not txt_files:
        print(f"❌ 没有找到预测标签文件: {pred_folder}")
        return

    for txt_path in txt_files:
        file_name = os.path.basename(txt_path).replace(".txt", ".jpg")
        image_id = os.path.splitext(file_name)[0]

        with open(txt_path, 'r') as f:
            lines = f.readlines()

        for line in lines:
            parts = line.strip().split()
            if len(parts) < 6:
                continue  # 不合法行

            class_id, x_center, y_center, width, height, score = map(float, parts)

            # 把中心点坐标转换为左上角坐标
            x = (x_center - width / 2) * img_size
            y = (y_center - height / 2) * img_size
            w = width * img_size
            h = height * img_size

            rows.append({
                "image_id": image_id,
                "file_name": file_name,
                "category": category_name,
                "bbox_x": x,
                "bbox_y": y,
                "bbox_w": w,
                "bbox_h": h,
                "score": score
            })

    df = pd.DataFrame(rows)
    df.to_csv(output_csv_path, index=False)
    print(f"✅ YOLO 预测结果已保存为 CSV: {output_csv_path}")

if __name__ == "__main__":
    generate_yolo_csv(PREDICTION_LABEL_DIR, CSV_OUTPUT_PATH, CATEGORY_NAME, IMG_SIZE)
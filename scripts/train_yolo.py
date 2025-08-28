import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from ultralytics import YOLO
import torch
import shutil
import datetime

# --- 1. 配置参数 ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_YAML_PATH = '/lfs1i3/home/u35f/tianlemeng.u35f/object_detection/object_detection/data/yolo_dataset/data.yaml'

# 模型选择
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_NAME = os.path.join(SCRIPT_DIR, 'yolov12n.pt')
ROOT_OUTPUT_DIR = '/home/u35f/tianlemeng.u35f/outputs/yolo_outputs'

# 生成时间戳唯一文件夹
timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
OUTPUT_DIR = os.path.join(ROOT_OUTPUT_DIR, f'run_{timestamp}')
# 训练参数
EPOCHS = 200
IMG_SIZE = 640
BATCH_SIZE = 4  # 根据你的GPU显存调整
PROJECT_NAME = 'yolo_training'  # ultralytics内部项目名


def setup_directories():
    """创建所有必要的输出文件夹"""
    os.makedirs(os.path.join(OUTPUT_DIR, 'checkpoints'), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, 'plots'), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, 'predictions'), exist_ok=True)
    print("输出文件夹创建完毕。")


def plot_metrics(results_csv_path, plots_dir):
    """从results.csv读取数据并绘制指定的指标图"""
    print(f"正在从 {results_csv_path} 读取指标...")
    df = pd.read_csv(results_csv_path)

    # 清理列名，去除前后空格
    df.columns = df.columns.str.strip()

    # 需要绘制的指标列
    plot_columns = [
        'train/box_loss', 'train/cls_loss', 'train/dfl_loss',
        'metrics/precision(B)', 'metrics/recall(B)', 'metrics/mAP50(B)', 'metrics/mAP50-95(B)',
        'val/box_loss', 'val/cls_loss', 'val/dfl_loss'
    ]

    plt.style.use('seaborn-v0_8-whitegrid')

    for col in plot_columns:
        if col in df.columns:
            plt.figure(figsize=(12, 8))
            plt.plot(df['epoch'], df[col], marker='o', linestyle='-')
            plt.title(f'{col} vs. Epoch', fontsize=16)
            plt.xlabel('Epoch', fontsize=12)
            plt.ylabel(col.split('/')[-1], fontsize=12)
            plt.tight_layout()

            # 保存高分辨率图片
            plot_path = os.path.join(plots_dir, f"{col.replace('/', '_')}.png")
            plt.savefig(plot_path, dpi=1000)
            plt.close()
            print(f"已保存图表: {plot_path}")
        else:
            print(f"警告: 在CSV文件中未找到列 '{col}'")


def main():
    """主训练和评估流程"""
    setup_directories()

    # --- 2. 加载模型 ---
    # 检查是否有可用的GPU
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}")

    model = YOLO(MODEL_NAME)
    model.to(device)

    # --- 3. 开始训练 ---
    # save_period=5: 每5个epoch保存一个模型
    # project/name: 控制输出路径结构
    # 'best' 模型会根据 'metrics/mAP50-95(B)' 自动保存
    print("开始训练...")
    model.train(
        data=DATA_YAML_PATH,
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        project=OUTPUT_DIR,
        name=PROJECT_NAME,
        exist_ok=True,
        save_period=5,
        val=True,  # 确保在每个epoch后进行验证
        patience=100  # 如果50个epoch内mAP没有提升，则提前停止
    )

    # --- 4. 训练后处理 ---
    # ultralytics的输出路径
    run_dir = os.path.join(OUTPUT_DIR, PROJECT_NAME)

    # 复制最终的 best.pt 和 results.csv 到我们指定的目录
    best_model_path = os.path.join(run_dir, 'weights', 'best.pt')
    results_csv_path = os.path.join(run_dir, 'results.csv')

    if os.path.exists(best_model_path):
        shutil.copy(best_model_path, os.path.join(OUTPUT_DIR, 'checkpoints', 'best.pt'))
        print(f"最优模型已复制到: {os.path.join(OUTPUT_DIR, 'checkpoints', 'best.pt')}")

    # 将所有 epoch_{n}.pt 移动到 checkpoints 文件夹
    weights_dir = os.path.join(run_dir, 'weights')
    for f in os.listdir(weights_dir):
        if f.startswith('epoch_') and f.endswith('.pt'):
            shutil.move(os.path.join(weights_dir, f), os.path.join(OUTPUT_DIR, 'checkpoints', f))
    print("周期性保存的模型已移动。")

    if os.path.exists(results_csv_path):
        final_csv_path = os.path.join(OUTPUT_DIR, 'results.csv')
        shutil.copy(results_csv_path, final_csv_path)
        print(f"训练指标CSV已复制到: {final_csv_path}")

        # --- 5. 绘制指标图 ---
        plot_metrics(final_csv_path, os.path.join(OUTPUT_DIR, 'plots'))
    else:
        print("错误: 未找到 results.csv 文件，无法绘制图表。")
        return

    # --- 6. 使用 best.pt 进行测试集评估 ---
    print("\n开始在测试集上评估最优模型...")
    best_model = YOLO(os.path.join(OUTPUT_DIR, 'checkpoints', 'best.pt'))

    # 'save_json=True' 可以得到COCO格式的评估结果
    # 'save_hybrid=True' 会保存带有标签的图片
    metrics = best_model.val(
        data=DATA_YAML_PATH,
        split='test',
        imgsz=IMG_SIZE,
        save_json=True,
        save_txt=True,  # 保存yolo格式的预测结果
        save_conf=True,  # 保存置信度
    )

    # 打印最终的mAP
    print("\n--- 测试集评估结果 ---")
    map50_95 = metrics.box.map
    print(f"AP@[IoU=0.5:0.95] (mAP50-95): {map50_95:.4f}")

    # --- 7. 在测试集上进行预测并将结果可视化 ---
    print("\n在测试集上进行预测并保存可视化结果...")
    best_model.predict(
        source='/lfs1i3/home/u35f/tianlemeng.u35f/object_detection/object_detection/data/yolo_dataset/images/test',
        save=True,
        project=os.path.join(OUTPUT_DIR, 'predictions'),
        name='test_results',
        exist_ok=True,
        save_txt=True,
        save_conf=True
)



    print(f"预测结果图已保存至: {os.path.join(OUTPUT_DIR, 'predictions', 'test_results')}")
    # ultralytics库会自动将预测图片保存到其运行目录中，这里我们已经指定了输出目录


if __name__ == '__main__':
    main()


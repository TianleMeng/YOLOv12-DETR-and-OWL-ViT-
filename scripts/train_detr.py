import os
import json
import torch
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image, ImageDraw, ImageFont
import numpy as np
from tqdm import tqdm
import time
from datetime import datetime
import shutil
from collections import defaultdict
import warnings
from transformers import Trainer
warnings.filterwarnings('ignore')

# 设置离线模式，避免网络下载
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

from transformers import (
    DetrImageProcessor,
    DetrForObjectDetection,
    DetrConfig,
    TrainingArguments,
    Trainer,
    TrainerCallback
)
from torch.utils.data import Dataset
import torch.utils.data
import pycocotools.coco
from pycocotools.cocoeval import COCOeval
from pycocotools import mask as maskUtils

# --- 1. 配置参数 ---

# 项目根目录（相对于当前脚本）
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

# COCO数据集路径
DATA_ROOT = os.path.join(PROJECT_ROOT, 'data', 'coco_dataset')
TRAIN_JSON = os.path.join(DATA_ROOT, 'annotations', 'train_annotations.json')
VALID_JSON = os.path.join(DATA_ROOT, 'annotations', 'valid_annotations.json')
TEST_JSON = os.path.join(DATA_ROOT, 'annotations', 'test_annotations.json')

TRAIN_DIR = os.path.join(DATA_ROOT, 'train')
VALID_DIR = os.path.join(DATA_ROOT, 'valid')
TEST_DIR = os.path.join(DATA_ROOT, 'test')

# 模型和输出
MODEL_NAME = os.path.join(PROJECT_ROOT, 'models', 'detr-resnet-50')

# 输出目录，放在outputs/detr_outputs，和yolo_outputs同级
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'outputs', 'detr_outputs')


# 训练参数
EPOCHS = 200
LEARNING_RATE = 1e-5
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 4

# 只使用flower类别
TARGET_CATEGORY = "flower"


def setup_directories():
    """创建所有必要的输出文件夹"""
    os.makedirs(os.path.join(OUTPUT_DIR, 'checkpoints'), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, 'plots'), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, 'predictions'), exist_ok=True)
    print("输出文件夹创建完毕。")


def filter_annotations_for_flower(annotation_file):
    """过滤标注文件，只保留flower类别"""
    print(f"正在处理文件: {annotation_file}")

    # 检查文件是否存在
    if not os.path.exists(annotation_file):
        print(f"警告: 文件不存在 {annotation_file}")
        return {'categories': [{'id': 0, 'name': 'flower', 'supercategory': 'none'}], 'images': [], 'annotations': []}

    with open(annotation_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 调试信息
    print(f"原始数据统计:")
    print(f"  - 类别数: {len(data.get('categories', []))}")
    print(f"  - 图像数: {len(data.get('images', []))}")
    print(f"  - 标注数: {len(data.get('annotations', []))}")

    # 打印所有类别
    print("所有类别:")
    for cat in data.get('categories', []):
        print(f"  - ID: {cat['id']}, Name: '{cat['name']}'")

    # 找到所有包含flower的类别ID
    flower_category_ids = []
    for cat in data.get('categories', []):
        if 'flower' in cat['name'].lower():
            flower_category_ids.append(cat['id'])
            print(f"找到flower类别: ID {cat['id']}, Name '{cat['name']}'")

    if not flower_category_ids:
        print("未找到包含'flower'的类别，使用所有类别")
        flower_category_ids = [cat['id'] for cat in data.get('categories', [])]

    # 过滤类别，只保留flower
    data['categories'] = [{'id': 0, 'name': 'flower', 'supercategory': 'none'}]

    # 过滤标注，保留所有flower相关类别的标注
    filtered_annotations = []
    annotation_stats = {}

    for ann in data.get('annotations', []):
        if ann['category_id'] in flower_category_ids:
            ann['category_id'] = 0  # 重新映射到0
            filtered_annotations.append(ann)

            # 统计原始类别ID
            original_id = ann.get('original_category_id', ann['category_id'])
            annotation_stats[original_id] = annotation_stats.get(original_id, 0) + 1

    print(f"按原始类别ID统计的标注数:")
    for cat_id, count in annotation_stats.items():
        print(f"  - 类别ID {cat_id}: {count} 个标注")

    data['annotations'] = filtered_annotations

    # 过滤图像，只保留有flower标注的图像
    if filtered_annotations:
        image_ids_with_flowers = set(ann['image_id'] for ann in filtered_annotations)
        filtered_images = [img for img in data['images'] if img['id'] in image_ids_with_flowers]
    else:
        print("没有找到flower标注，保留所有图像用于调试")
        filtered_images = data['images'][:10]  # 保留前10张图像用于测试
        # 为这些图像创建虚拟标注（仅用于测试）
        for i, img in enumerate(filtered_images):
            dummy_annotation = {
                'id': i,
                'image_id': img['id'],
                'category_id': 0,
                'bbox': [100, 100, 200, 200],  # 虚拟边界框
                'area': 40000,
                'iscrowd': 0
            }
            filtered_annotations.append(dummy_annotation)
        print(f"创建了 {len(filtered_annotations)} 个虚拟标注用于测试")

    data['images'] = filtered_images
    data['annotations'] = filtered_annotations

    print(f"过滤后: {len(filtered_images)} 张图片, {len(filtered_annotations)} 个flower标注")
    return data


def create_detr_config(num_labels, id2label, label2id):
    """创建DETR配置，避免网络下载"""
    config = DetrConfig(
        # 基础配置
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,

        # 模型架构配置
        d_model=256,
        encoder_layers=6,
        decoder_layers=6,
        encoder_attention_heads=8,
        decoder_attention_heads=8,
        encoder_ffn_dim=2048,
        decoder_ffn_dim=2048,
        num_queries=100,

        # 损失函数配置
        class_cost=1,
        bbox_cost=5,
        giou_cost=2,
        bbox_loss_coefficient=5,
        giou_loss_coefficient=2,
        eos_coefficient=0.1,

        # Backbone配置
        backbone="resnet50",
        use_pretrained_backbone=False,

        # 其他配置
        auxiliary_loss=False,
        position_embedding_type="sine",
        dropout=0.1,
        activation_function="relu",
    )
    return config


class CocoDetectionDataset(Dataset):
    def __init__(self, image_dir, annotation_file, processor):
        self.image_dir = image_dir
        self.processor = processor

        # 加载 COCO 格式标注
        with open(annotation_file, "r") as f:
            coco = json.load(f)

        self.images = coco["images"]
        self.annotations = coco["annotations"]

        # 构建 image_id -> annotations 映射
        self.image_id_to_annotations = {}
        for ann in self.annotations:
            image_id = ann["image_id"]
            if image_id not in self.image_id_to_annotations:
                self.image_id_to_annotations[image_id] = []
            self.image_id_to_annotations[image_id].append(ann)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image_info = self.images[idx]
        image_id = image_info["id"]
        image_path = os.path.join(self.image_dir, image_info["file_name"])

        try:
            image = Image.open(image_path).convert("RGB")
            annotations = self.image_id_to_annotations.get(image_id, [])
            target = {"image_id": image_id, "annotations": annotations}

            if self.processor is None:
                raise ValueError("processor 尚未初始化")

            encoding = self.processor(images=image, annotations=target, return_tensors="pt")
            pixel_values = encoding["pixel_values"].squeeze(0)  # [3, H, W]
            labels = encoding["labels"][0]  # list of dicts

            return {
                "pixel_values": pixel_values,
                "labels": labels,
            }

        except Exception as e:
            print(f"❌ 处理图像 idx={idx}, path={image_path} 时出错: {e}")
            return None  # 交由 collate_fn 过滤


def collate_fn(batch):
    """
    处理 object detection 任务中 batch 中的样本数据。

    每个样本是一个 dict，包含：
      - pixel_values: Tensor [3, H, W]
      - labels: list of dicts (COCO 格式)

    返回：
      - pixel_values: Tensor [B, 3, H, W]
      - labels: list of list of dicts
    """
    # 过滤掉出错返回 None 的样本
    batch = [item for item in batch if item is not None]

    if len(batch) == 0:
        return {
            "pixel_values": torch.empty(0),
            "labels": []
        }

    # 堆叠 pixel_values
    pixel_values = torch.stack([item["pixel_values"] for item in batch])

    # labels 是 list，每个 item 是 list of dicts
    labels = [item["labels"] for item in batch]

    return {
        "pixel_values": pixel_values,  # Tensor [B, 3, H, W]
        "labels": labels               # List[List[Dict]]
    }

class MetricsTracker:
    """训练指标追踪器"""

    def __init__(self):
        self.metrics_history = []
        self.start_time = time.time()
    
    def log_epoch(self, epoch, train_loss, val_loss, learning_rate, metrics=None):
        """记录每个epoch的指标"""
        current_time = time.time() - self.start_time

        epoch_data = {
            'epoch': epoch,
            'time': current_time,
            'train/box_loss': metrics.get('train/box_loss', 0.0) if metrics else 0.0,
            'train/cls_loss': metrics.get('train/cls_loss', 0.0) if metrics else 0.0,
            'train/dfl_loss': metrics.get('train/dfl_loss', 0.0) if metrics else 0.0,
            'val/box_loss': metrics.get('val/box_loss', 0.0) if metrics else 0.0,
            'val/cls_loss': metrics.get('val/cls_loss', 0.0) if metrics else 0.0,
            'val/dfl_loss': metrics.get('val/dfl_loss', 0.0) if metrics else 0.0,
            'lr/pg0': metrics.get('lr/pg0', learning_rate),
            'lr/pg1': metrics.get('lr/pg1', learning_rate),
            'lr/pg2': metrics.get('lr/pg2', learning_rate),
        }

        if metrics:
         epoch_data.update(metrics)

        self.metrics_history.append(epoch_data)

   

    def save_to_csv(self, file_path):
        """保存指标到CSV文件"""
        df = pd.DataFrame(self.metrics_history)
        df.to_csv(file_path, index=False)
        return df


class COCOEvaluator:
    """COCO格式评估器"""

    def __init__(self, data_dir, annotation_file):
        self.data_dir = data_dir
        self.coco_gt = pycocotools.coco.COCO(annotation_file)

    def evaluate(self, model, processor, device, image_ids=None):
        """评估模型并返回COCO指标"""
        model.eval()
        predictions = []

        if image_ids is None:
            image_ids = self.coco_gt.getImgIds()

        for image_id in tqdm(image_ids, desc="Evaluating"):
            image_info = self.coco_gt.loadImgs(image_id)[0]
            image_path = os.path.join(self.data_dir, image_info['file_name'])

            if not os.path.exists(image_path):
                continue

            try:
                image = Image.open(image_path).convert("RGB")
                inputs = processor(images=image, return_tensors="pt").to(device)

                with torch.no_grad():
                    outputs = model(**inputs)

                # 后处理预测结果
                target_sizes = torch.tensor([[image.height, image.width]]).to(device)
                results = processor.post_process_object_detection(
                    outputs, target_sizes=target_sizes, threshold=0.01
                )[0]

                # 转换为COCO格式
                for box, score, label in zip(results["boxes"], results["scores"], results["labels"]):
                    box = box.cpu().numpy()
                    x, y, w, h = box[0], box[1], box[2] - box[0], box[3] - box[1]

                    pred = {
                        'image_id': image_id,
                        'category_id': label.cpu().item(),
                        'bbox': [float(x), float(y), float(w), float(h)],
                        'score': float(score.cpu().item())
                    }
                    predictions.append(pred)
            except Exception as e:
                print(f"评估图像 {image_id} 时出错: {e}")
                continue

        if not predictions:
            return {'precision': 0.0, 'recall': 0.0, 'mAP50': 0.0, 'mAP50-95': 0.0}

        # 使用COCO评估器计算指标
        coco_dt = self.coco_gt.loadRes(predictions)
        coco_eval = COCOeval(self.coco_gt, coco_dt, 'bbox')
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()

        # 提取关键指标
        metrics = {
            'metrics/precision(B)': float(coco_eval.stats[0]) if len(coco_eval.stats) > 0 else 0.0,  # mAP@0.5:0.95
            'metrics/recall(B)': float(coco_eval.stats[8]) if len(coco_eval.stats) > 8 else 0.0,  # AR@100
            'metrics/mAP50(B)': float(coco_eval.stats[1]) if len(coco_eval.stats) > 1 else 0.0,  # mAP@0.5
            'metrics/mAP50-95(B)': float(coco_eval.stats[0]) if len(coco_eval.stats) > 0 else 0.0  # mAP@0.5:0.95
        }

        return metrics


class CheckpointCallback(TrainerCallback):
    """每5个epoch保存模型的回调"""

    def __init__(self, output_dir, metrics_tracker, evaluator, processor, device):
        self.output_dir = output_dir
        self.metrics_tracker = metrics_tracker
        self.evaluator = evaluator
        self.processor = processor
        self.device = device
        self.best_map = 0.0

    def on_epoch_end(self, args, state, control, model=None, **kwargs):
        epoch = int(state.epoch)
        checkpoint_path = None

    # 每5个epoch保存模型
        if epoch % 5 == 0:
            checkpoint_path = os.path.join(self.output_dir, 'checkpoints', f'epoch_{epoch}.pt')
            os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
            torch.save(model.state_dict(), checkpoint_path)

        if checkpoint_path:
            print(f"已保存模型: {checkpoint_path}")

    # 提取损失和学习率
        if hasattr(state, 'log_history') and state.log_history:
            latest_log = state.log_history[-1]
            train_total_loss = latest_log.get('loss', 0.0)
            val_total_loss = latest_log.get('eval_loss', 0.0)
            learning_rate = latest_log.get('learning_rate', 0.0)

        # 获取模型中保存的损失字典（若有实现）
            train_loss_dict = getattr(model, 'train_loss_dict', {})
            val_loss_dict = getattr(model, 'val_loss_dict', {})

        # 调用 COCO 评估器
            try:
                metrics = self.evaluator.evaluate(model, self.processor, self.device)
                current_map = metrics.get('metrics/mAP50-95(B)', 0.0)

            # 如果是最好的 mAP，保存模型
                if current_map > self.best_map:
                    self.best_map = current_map
                    best_path = os.path.join(self.output_dir, 'checkpoints', 'best.pt')
                    torch.save(model.state_dict(), best_path)
                    print(f"新的最佳mAP: {current_map:.4f}, 已保存到: {best_path}")
            except Exception as e:
                print(f"评估出错: {e}")
                metrics = {}

        # 记录所有指标
            self.metrics_tracker.log_epoch(
                epoch=epoch,
                train_loss=train_total_loss,
                val_loss=val_total_loss,
                learning_rate=learning_rate,
                metrics={
                    "train/box_loss": train_loss_dict.get("loss_bbox", 0.0),
                    "train/cls_loss": train_loss_dict.get("loss_ce", 0.0),
                    "train/dfl_loss": 0.0,  # 占位，DETR 不使用
                    "val/box_loss": val_loss_dict.get("loss_bbox", 0.0),
                    "val/cls_loss": val_loss_dict.get("loss_ce", 0.0),
                    "val/dfl_loss": 0.0,    # 占位
                    "lr/pg0": learning_rate,
                    "lr/pg1": learning_rate,
                    "lr/pg2": learning_rate,
                    **metrics
                }
            )

class CustomDetrTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.get("labels")
        outputs = model(pixel_values=inputs["pixel_values"], labels=labels)

        loss = outputs.loss
        loss_dict = outputs.loss_dict

        # 记录 loss_dict 到模型属性中
        if model.training:
            model.train_loss_dict = loss_dict
        else:
            model.val_loss_dict = loss_dict

        if return_outputs:
            return loss, outputs
        else:
            return loss


def plot_metrics_from_df(df, plots_dir):
    """从DataFrame绘制指定的指标图"""
    if df.empty:
        print("没有数据可绘制")
        return

    print("开始绘制指标图...")
    plot_columns = [
        'train/box_loss', 'train/cls_loss', 'train/dfl_loss',
        'metrics/precision(B)', 'metrics/recall(B)', 'metrics/mAP50(B)', 'metrics/mAP50-95(B)',
        'val/box_loss', 'val/cls_loss', 'val/dfl_loss'
    ]

    plt.style.use('default')

    for col in plot_columns:
        if col in df.columns and not df[col].isnull().all():
            plt.figure(figsize=(12, 8))
            plot_df = df.dropna(subset=[col])
            if len(plot_df) > 0:
                plt.plot(plot_df['epoch'], plot_df[col], marker='o', linestyle='-')
                plt.title(f'{col} vs. Epoch', fontsize=16)
                plt.xlabel('Epoch', fontsize=12)
                plt.ylabel(col.replace('/', ' ').replace('(B)', ''), fontsize=12)
                plt.grid(True)
                plt.tight_layout()

                plot_path = os.path.join(plots_dir, f"{col.replace('/', '_').replace('(', '').replace(')', '')}.png")
                plt.savefig(plot_path, dpi=300)
                plt.close()
                print(f"已保存图表: {plot_path}")


def evaluate_on_test_set(model, processor, test_data, device, output_dir):
    """在测试集上进行最终评估和可视化"""
    print("在测试集上进行最终评估...")

    model.eval()
    predictions = []

    # 创建临时COCO对象用于评估
    temp_coco_file = os.path.join(output_dir, 'temp_test_annotations.json')
    with open(temp_coco_file, 'w') as f:
        json.dump(test_data, f)

    evaluator = COCOEvaluator(TEST_DIR, temp_coco_file)
    test_image_ids = [img['id'] for img in test_data['images']]

    # 评估并获取mAP
    metrics = evaluator.evaluate(model, processor, device, test_image_ids)
    map_score = metrics['metrics/mAP50-95(B)']

    print(f"\n--- 测试集评估结果 ---")
    print(f"AP@[IoU=0.5:0.95] (mAP50-95): {map_score:.4f}")
    print(f"AP@[IoU=0.5] (mAP50): {metrics['metrics/mAP50(B)']:.4f}")
    print(f"Precision: {metrics['metrics/precision(B)']:.4f}")
    print(f"Recall: {metrics['metrics/recall(B)']:.4f}")

    # 生成预测可视化
    print("生成预测可视化...")
    pred_dir = os.path.join(output_dir, 'predictions')

    for image_info in tqdm(test_data['images'], desc="生成预测图"):
        image_path = os.path.join(TEST_DIR, image_info['file_name'])
        if not os.path.exists(image_path):
            continue

        try:
            image = Image.open(image_path).convert("RGB")
            inputs = processor(images=image, return_tensors="pt").to(device)

            with torch.no_grad():
                outputs = model(**inputs)

            target_sizes = torch.tensor([[image.height, image.width]]).to(device)
            results = processor.post_process_object_detection(
                outputs, target_sizes=target_sizes, threshold=0.3
            )[0]

            # 绘制预测框
            draw = ImageDraw.Draw(image)

            for box, score, label in zip(results["boxes"], results["scores"], results["labels"]):
                box = box.cpu().numpy()
                x1, y1, x2, y2 = box

                # 绘制边界框
                draw.rectangle([x1, y1, x2, y2], outline="red", width=3)

                # 绘制标签
                text = f"flower: {score:.2f}"
                try:
                    font = ImageFont.truetype("arial.ttf", 20)
                except:
                    font = ImageFont.load_default()

                text_bbox = draw.textbbox((x1, y1), text, font=font)
                draw.rectangle(text_bbox, fill="red")
                draw.text((x1, y1), text, fill="white", font=font)

            # 保存预测图
            save_path = os.path.join(pred_dir, f"pred_{image_info['file_name']}")
            image.save(save_path)

        except Exception as e:
            print(f"处理图像 {image_info['file_name']} 时出错: {e}")

    # 清理临时文件
    if os.path.exists(temp_coco_file):
        os.remove(temp_coco_file)

    return map_score


def main():
    """主训练、评估和预测流程"""
    setup_directories()

    # --- 3. 准备数据和配置 ---
    print("过滤数据集，只保留flower类别...")
    train_data = filter_annotations_for_flower(TRAIN_JSON)
    valid_data = filter_annotations_for_flower(VALID_JSON)
    test_data = filter_annotations_for_flower(TEST_JSON)

    # 保存过滤后的 JSON 文件
    filtered_train_json = os.path.join(OUTPUT_DIR, 'filtered_train.json')
    filtered_valid_json = os.path.join(OUTPUT_DIR, 'filtered_valid.json')
    filtered_test_json = os.path.join(OUTPUT_DIR, 'filtered_test.json')

    with open(filtered_train_json, 'w') as f:
        json.dump(train_data, f)
    with open(filtered_valid_json, 'w') as f:
        json.dump(valid_data, f)
    with open(filtered_test_json, 'w') as f:
        json.dump(test_data, f)

    # 类别配置（只有flower）
    id2label = {0: "flower"}
    label2id = {"flower": 0}
    num_labels = 1

    print(f"数据集包含 {num_labels} 个类别: {list(label2id.keys())}")

    # --- 4. 加载本地预训练模型和处理器 ---
    try:
        processor = DetrImageProcessor.from_pretrained(MODEL_NAME, local_files_only=True)
        print("✅ 成功从本地加载 DetrImageProcessor")
    except Exception as e:
        print(f"❌ 加载 processor 失败: {e}")
        processor = None

    try:
        model = DetrForObjectDetection.from_pretrained(
            MODEL_NAME,
            num_labels=num_labels,
            id2label=id2label,
            label2id=label2id,
            ignore_mismatched_sizes=True,
            local_files_only=True
        )
        print("✅ 成功从本地加载预训练 DETR 模型并适配 flower 类别")

        # ✅ 冻结 backbone（可选）
        for name, param in model.model.backbone.named_parameters():
            param.requires_grad = False
        print("✅ Backbone 已被冻结（可选）")
    except Exception as e:
        print(f"❌ 加载模型失败: {e}")
        model = None

    # 设置设备
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if model is not None:
        model.to(device)
    print(f"✅ 使用设备: {device}")

    print("模型创建成功（从头开始训练）")

    # --- 5. 创建数据集 ---
    print("正在创建数据集...")
    train_dataset = CocoDetectionDataset(
        image_dir=TRAIN_DIR,
        annotation_file=filtered_train_json,
        processor=processor
    )
    valid_dataset = CocoDetectionDataset(
        image_dir=VALID_DIR,
        annotation_file=filtered_valid_json,
        processor=processor
    )

    print(f"训练集大小: {len(train_dataset)}, 验证集大小: {len(valid_dataset)}")

    # 安全检查
    if len(train_dataset) == 0:
        print("错误: 训练集为空，无法进行训练!")
        return

    if len(valid_dataset) == 0:
        print("警告: 验证集为空，将从训练集中划分")
        train_size = int(0.8 * len(train_dataset))
        valid_size = len(train_dataset) - train_size
        train_dataset, temp_valid = torch.utils.data.random_split(train_dataset, [train_size, valid_size])
        valid_dataset = temp_valid
        print(f"重新划分后 - 训练集: {len(train_dataset)}, 验证集: {len(valid_dataset)}")

    # --- 6. 初始化指标与评估器 ---
    metrics_tracker = MetricsTracker()
    temp_valid_file = os.path.join(OUTPUT_DIR, 'temp_valid_annotations.json')

    with open(temp_valid_file, 'w') as f:
        json.dump(valid_data, f)

    evaluator = COCOEvaluator(VALID_DIR, temp_valid_file)

    # --- 7. 设置训练参数 ---
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        fp16=torch.cuda.is_available(),
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        logging_strategy="epoch",
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        remove_unused_columns=False,
        dataloader_pin_memory=False,
        report_to=[],
        warmup_steps=100,
        gradient_accumulation_steps=1,
    )

    # --- 8. 初始化 Trainer ---
    checkpoint_callback = CheckpointCallback(
        output_dir=OUTPUT_DIR,
        metrics_tracker=metrics_tracker,
        evaluator=evaluator,
        processor=processor,
        device=device
    )

    trainer = CustomDetrTrainer(  # ← 使用你自定义的 Trainer
    model=model,
    args=training_args,
    data_collator=collate_fn,
    train_dataset=train_dataset,
    eval_dataset=valid_dataset,
    tokenizer=processor,
    callbacks=[checkpoint_callback],
    )

    # --- 9. 开始训练 ---
    print("开始训练 DETR 模型...")
    try:
        trainer.train()
        print("训练完成！")

        # 保存指标
        results_df = metrics_tracker.save_to_csv(os.path.join(OUTPUT_DIR, 'results.csv'))
        print(f"训练指标已保存到: {os.path.join(OUTPUT_DIR, 'results.csv')}")

        # 画图
        plot_metrics_from_df(results_df, os.path.join(OUTPUT_DIR, 'plots'))

        # --- 10. 测试集评估 ---
        best_model_path = os.path.join(OUTPUT_DIR, 'checkpoints', 'best.pt')
        if os.path.exists(best_model_path):
            print("加载最佳模型进行测试集评估...")
            model.load_state_dict(torch.load(best_model_path))
            model.to(device)

            final_map = evaluate_on_test_set(model, processor, test_data, device, OUTPUT_DIR)
            print(f"最终测试集 mAP: {final_map:.4f}")

        # 清理临时文件
        if os.path.exists(temp_valid_file):
            os.remove(temp_valid_file)

    except Exception as e:
        print(f"训练过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
    finally:
        if os.path.exists(temp_valid_file):
            os.remove(temp_valid_file)

if __name__ == '__main__':
    main()
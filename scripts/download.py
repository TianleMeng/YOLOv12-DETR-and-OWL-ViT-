from transformers import DetrForObjectDetection, DetrImageProcessor

# 下载模型和预处理器
model = DetrForObjectDetection.from_pretrained("facebook/detr-resnet-50")
processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50")

# 保存到本地离线目录
save_path = "/lfs1i3/home/u35f/tianlemeng.u35f/object_detection/object_detection/models/detr-resnet-50"
model.save_pretrained(save_path)
processor.save_pretrained(save_path)
print("✅ 完整模型和处理器已保存到：", save_path)
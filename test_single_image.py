import torch
from PIL import Image, ImageDraw
import torchvision.transforms as T


# 测试图片路径
image_path = r"D:\学校事务\Paper\detr-main\test1.jpg"

# 官方预训练权重路径
checkpoint_path = r"D:\学校事务\Paper\detr-main\detr_weights\detr-r50-e632da11.pth"

# 输出结果图片路径
output_path = r"D:\学校事务\Paper\detr-main\detr_result1.jpg"


CLASSES = [
    "N/A", "person", "bicycle", "car", "motorcycle", "airplane", "bus",
    "train", "truck", "boat", "traffic light", "fire hydrant", "N/A",
    "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse",
    "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "N/A",
    "backpack", "umbrella", "N/A", "N/A", "handbag", "tie", "suitcase",
    "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
    "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "N/A", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana",
    "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza",
    "donut", "cake", "chair", "couch", "potted plant", "bed", "N/A",
    "dining table", "N/A", "N/A", "toilet", "N/A", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster",
    "sink", "refrigerator", "N/A", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush"
]


def box_cxcywh_to_xyxy(x):
    x_c, y_c, w, h = x.unbind(1)
    return torch.stack([
        x_c - 0.5 * w,
        y_c - 0.5 * h,
        x_c + 0.5 * w,
        y_c + 0.5 * h
    ], dim=1)


def rescale_bboxes(out_bbox, size):
    img_w, img_h = size
    b = box_cxcywh_to_xyxy(out_bbox)
    b = b * torch.tensor([img_w, img_h, img_w, img_h], dtype=torch.float32)
    return b


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# 从当前 detr-main 代码目录加载模型结构
model = torch.hub.load(".", "detr_resnet50", pretrained=False, source="local")

# 加载官方预训练权重
checkpoint = torch.load(checkpoint_path, map_location="cpu")
model.load_state_dict(checkpoint["model"])

model.to(device)
model.eval()


# 读取图片
img = Image.open(image_path).convert("RGB")

# 预处理图片
transform = T.Compose([
    T.Resize(800),
    T.ToTensor(),
    T.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

img_tensor = transform(img).unsqueeze(0).to(device)


# 推理
with torch.no_grad():
    outputs = model(img_tensor)


# 解析预测结果
probas = outputs["pred_logits"].softmax(-1)[0, :, :-1]
keep = probas.max(-1).values > 0.7

boxes = rescale_bboxes(outputs["pred_boxes"][0, keep].cpu(), img.size)
scores = probas[keep].max(-1).values.cpu()
labels = probas[keep].argmax(-1).cpu()


# 画框
draw = ImageDraw.Draw(img)

for box, score, label in zip(boxes, scores, labels):
    x0, y0, x1, y1 = box.tolist()
    class_name = CLASSES[label]
    text = f"{class_name}: {score:.2f}"

    draw.rectangle([x0, y0, x1, y1], outline="red", width=3)
    draw.text((x0, y0), text, fill="red")

    print(text, [round(v, 1) for v in [x0, y0, x1, y1]])

img.save(output_path)
print("Result saved to:", output_path)
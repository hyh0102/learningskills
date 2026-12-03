"""对单张图片运行预训练 ViT 分类模型和 DETR 目标检测模型。"""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoImageProcessor, DetrForObjectDetection, ViTForImageClassification


VIT_MODEL = "google/vit-base-patch16-224"
DETR_MODEL = "facebook/detr-resnet-50"
# 默认图片与脚本放在同一目录，避免从其他工作目录运行时找不到文件。
SAMPLE_IMAGE = Path(__file__).with_name("cats.png")


def classify(image: Image.Image, device: torch.device, top_k: int) -> list[dict]:
    """返回单张图片概率最高的 top_k 个 ImageNet 分类结果。

    image 是 RGB 图片；device 指定模型运行设备。返回的每项包含
    label（类别名称）和 score（0 到 1 之间的预测概率）。
    """
    # 本地缓存缺失时，from_pretrained 会下载并缓存预处理配置与模型权重。
    processor = AutoImageProcessor.from_pretrained(VIT_MODEL)
    model = ViTForImageClassification.from_pretrained(VIT_MODEL).to(device).eval()
    # 预处理器负责缩放、裁剪和归一化；随后将输入张量移到模型所在设备。
    inputs = processor(images=image, return_tensors="pt").to(device)
    # 只做推理，无需构建梯度图；softmax 将每个类别的 logits 转为概率。
    with torch.inference_mode():
        probabilities = model(**inputs).logits.softmax(dim=-1)[0]

    # topk 的 k 不能超过类别总数；结果转回 CPU 后再转换为 Python 数值。
    scores, class_ids = probabilities.topk(min(top_k, probabilities.numel()))
    return [
        {"label": model.config.id2label[int(class_id)], "score": round(float(score), 4)}
        for score, class_id in zip(scores.cpu(), class_ids.cpu())
    ]


def detect(image: Image.Image, device: torch.device, threshold: float) -> list[dict]:
    """检测图片中的物体，并根据 threshold 筛选预测结果。

    每项包含 label、score 和 box；box 是原图像素坐标，顺序为
    [左, 上, 右, 下]，不是归一化坐标。
    """
    processor = AutoImageProcessor.from_pretrained(DETR_MODEL)
    model = DetrForObjectDetection.from_pretrained(DETR_MODEL).to(device).eval()
    # DETR 的预处理器会调整图片尺寸并构造模型需要的输入张量。
    inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.inference_mode():
        outputs = model(**inputs)

    # 后处理需要原图尺寸，且参数顺序是 (高, 宽)，用于还原像素坐标。
    height, width = image.height, image.width
    target_sizes = torch.tensor([(height, width)], device=device)
    # 后处理按置信度阈值筛选预测，并将检测框缩放回原图尺寸。
    results = processor.post_process_object_detection(
        outputs, threshold=threshold, target_sizes=target_sizes
    )[0]
    # 输出转为可直接写入 JSON 的 Python 字典；分数和坐标仅在输出时取整。
    return [
        {
            "label": model.config.id2label[int(class_id)],
            "score": round(float(score), 4),
            "box": [round(float(value), 1) for value in box],
        }
        for score, class_id, box in zip(
            results["scores"].cpu(), results["labels"].cpu(), results["boxes"].cpu()
        )
    ]


def draw_detections(image: Image.Image, detections: list[dict], path: Path) -> None:
    """在图片副本上绘制检测框与分数，并保存到 path。"""
    # 不直接修改传入的原图，后续仍可继续使用它。
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    font = ImageFont.load_default()
    for detection in detections:
        left, top, right, bottom = detection["box"]
        # 模型输出可能略微越界，绘制前将四条边限制在图片范围内。
        box = (
            max(0, min(left, image.width - 1)),
            max(0, min(top, image.height - 1)),
            max(0, min(right, image.width - 1)),
            max(0, min(bottom, image.height - 1)),
        )
        draw.rectangle(box, outline="#e53935", width=3)
        label = f'{detection["label"]} {detection["score"]:.2f}'
        # 先测量文字高度，再决定标签背景的位置。
        text_box = draw.textbbox((box[0], box[1]), label, font=font)
        text_height = text_box[3] - text_box[1]
        # 优先放在检测框上方；靠近图片顶端时将标签贴到顶边。
        label_y = max(0, box[1] - text_height - 6)
        background = draw.textbbox((box[0], label_y), label, font=font)
        draw.rectangle(background, fill="#e53935")
        draw.text((box[0], label_y), label, fill="white", font=font)
    annotated.save(path)


def main() -> None:
    """解析命令行参数，运行所选模型并保存结构化结果。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=SAMPLE_IMAGE)
    parser.add_argument("--task", choices=("both", "vit", "detr"), default="both")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).with_name("outputs"))
    args = parser.parse_args()

    # 在加载大模型之前检查参数，避免因输入无效而耗费时间和显存。
    if args.top_k < 1:
        parser.error("--top-k must be at least 1")
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is not available; use --device cpu or auto")
    if not args.image.is_file():
        parser.error(f"image does not exist: {args.image}")

    # auto 优先选择可用的 CUDA；显式指定 cpu 时始终在 CPU 上运行。
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    # 统一转为 RGB，确保灰度图或带透明通道的图片也符合模型输入要求。
    image = Image.open(args.image).convert("RGB")
    result = {"image": str(args.image.resolve()), "device": str(device)}
    print(f"Image: {args.image} ({image.width}x{image.height}) | device: {device}", flush=True)

    if args.task in ("both", "vit"):
        print(f"Loading ViT: {VIT_MODEL}", flush=True)
        result["classification"] = classify(image, device, args.top_k)
        for item in result["classification"]:
            print(f'  {item["score"]:.4f}  {item["label"]}', flush=True)

    if args.task in ("both", "detr"):
        print(f"Loading DETR: {DETR_MODEL}", flush=True)
        result["detections"] = detect(image, device, args.threshold)
        for item in result["detections"]:
            print(f'  {item["score"]:.4f}  {item["label"]}  {item["box"]}', flush=True)

    # 分类和检测结果共用一个 JSON 文件；只有运行 DETR 时才生成标注图。
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "results.json"
    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Results: {json_path}", flush=True)
    if "detections" in result:
        image_path = args.output_dir / "detections.jpg"
        draw_detections(image, result["detections"], image_path)
        print(f"Annotated image: {image_path}", flush=True)


if __name__ == "__main__":
    main()

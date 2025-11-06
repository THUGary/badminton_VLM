import argparse
import os
import sys
import torch
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor

def resolve_model_dir(model_arg: str) -> str:
    # 如果传入的是具体的 .safetensors 文件，则使用其所在目录
    if os.path.isfile(model_arg) and model_arg.endswith(".safetensors"):
        return os.path.dirname(os.path.abspath(model_arg)) or "."
    return os.path.abspath(model_arg)

def ensure_local_assets(model_dir: str, image_path: str, local_only: bool):
    # 基本文件检查（离线场景）
    if local_only:
        cfg = os.path.join(model_dir, "config.json")
        if not os.path.exists(cfg):
            raise FileNotFoundError(
                f"未找到配置文件: {cfg}\n"
                "请确保本地目录包含完整的 Hugging Face 权重与配置（如 config.json、model.safetensors、"
                "tokenizer/processor 相关文件）。或去掉 --allow_downloads 仅本地运行。"
            )
    if not (image_path.startswith("http://") or image_path.startswith("https://")):
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"未找到图片文件: {image_path}")

def build_messages(image, text):
    return [{
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": text},
        ],
    }]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=".", help="模型目录或 .safetensors 文件；默认当前目录")
    parser.add_argument("--image", default="test.png", help="本地图片路径或 URL")
    parser.add_argument("--text", default="Describe the motion of the boy in the picture.", help="用户问题")
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--cpu", action="store_true", help="强制用 CPU")
    parser.add_argument("--attn", choices=["auto", "flash_attention_2", "eager"], default="auto",
                        help="注意力实现；GPU 建议 flash_attention_2（需已安装）")
    parser.add_argument("--allow_downloads", action="store_true",
                        help="允许从网络下载缺失的权重/处理器文件")
    args = parser.parse_args()

    model_dir = resolve_model_dir(args.model)
    local_only = not args.allow_downloads
    ensure_local_assets(model_dir, args.image, local_only)

    # 设备与精度
    if args.cpu:
        device_map = {"": "cpu"}
        dtype = torch.float32
        attn_impl = "eager"
    else:
        device_map = "auto"
        dtype = "auto"
        attn_impl = None if args.attn == "auto" else args.attn

    # 加载模型
    model_kwargs = dict(dtype=dtype, device_map=device_map, local_files_only=local_only)
    if attn_impl is not None:
        model_kwargs["attn_implementation"] = attn_impl

    model = Qwen3VLForConditionalGeneration.from_pretrained(model_dir, **model_kwargs)
    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=local_only)

    # 构造输入并推理
    messages = build_messages(args.image, args.text)
    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt"
    )
    # 将张量移动到模型设备
    inputs = {k: (v.to(model.device) if torch.is_tensor(v) else v) for k, v in inputs.items()}

    generated_ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens)
    trimmed = [out[len(inp):] for inp, out in zip(inputs["input_ids"], generated_ids)]
    output_text = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    print("\n--- Model Output ---")
    print(output_text[0])

if __name__ == "__main__":
    try:
        main()
    except ImportError as e:
        # 兼容旧版 transformers 的提示
        print("导入失败：请升级 transformers 至包含 Qwen3VL 的版本。", file=sys.stderr)
        print("建议：pip install -U 'git+https://github.com/huggingface/transformers' accelerate safetensors pillow", file=sys.stderr)
        raise
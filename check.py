try:
    from safetensors.torch import load_file as load_safetensors
except Exception:
    from safetensors.numpy import load_file as load_safetensors

try:
    tensors = load_safetensors("model.safetensors")  # 替换为你的文件路径
    print("✅ 下载成功！文件可正常加载，包含张量数量：", len(tensors))
except Exception as e:
    print("❌ 下载失败！文件损坏或不完整")
    print("错误：", e)
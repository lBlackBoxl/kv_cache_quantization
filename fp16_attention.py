
import os
import numpy as np

# =========================
# 基本参数
# =========================
HEAD_DIM = 64
SEQ_LEN = 256
DTYPE = np.float32
CACHE_DTYPE = np.float16
SAVE_DIR = "fp16_results"


# =========================
# Softmax计算
# =========================
def softmax_fp16(x):
    """
    使用FP32进行数值稳定的Softmax计算。
    """
    x = np.asarray(x, dtype=np.float32)

    x_max = np.max(x, axis=-1, keepdims=True)
    exp_x = np.exp(x - x_max)

    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


# =========================
# FP16 KV Cache单头注意力
# =========================
def single_head_attention_fp16(Q, K, V):
    """
    64维单头因果注意力模型。

    Q: FP32查询矩阵
    K: FP32原始Key矩阵
    V: FP32原始Value矩阵

    KV Cache以FP16格式存储。
    读取缓存后转换为FP32进行注意力计算。

    返回：
    attention_output: FP32注意力输出
    attention_weights: FP32注意力权重
    K_cache: FP16 Key缓存
    V_cache: FP16 Value缓存
    """

    Q = np.asarray(Q, dtype=np.float32)
    K = np.asarray(K, dtype=np.float32)
    V = np.asarray(V, dtype=np.float32)

    # 检查输入维度
    if Q.shape != K.shape or Q.shape != V.shape:
        raise ValueError("Q、K、V的形状必须一致")

    if Q.ndim != 2 or Q.shape[1] != HEAD_DIM:
        raise ValueError("输入必须为二维矩阵，特征维度为64")

    seq_len = Q.shape[0]

    # -------------------------
    # 1. FP16格式存储KV Cache
    # -------------------------
    K_cache = K.astype(np.float16)
    V_cache = V.astype(np.float16)

    # -------------------------
    # 2. 读取缓存并转换为FP32
    # -------------------------
    K_read = K_cache.astype(np.float32)
    V_read = V_cache.astype(np.float32)

    # -------------------------
    # 3. 计算注意力分数
    # -------------------------
    scores = np.matmul(Q, K_read.T)
    scores = scores / np.sqrt(np.float32(HEAD_DIM))

    # -------------------------
    # 4. 因果掩码
    # -------------------------
    causal_mask = np.triu(
        np.ones((seq_len, seq_len), dtype=bool),
        k=1
    )

    scores[causal_mask] = -np.inf

    # -------------------------
    # 5. Softmax
    # -------------------------
    attention_weights = softmax_fp16(scores)

    # -------------------------
    # 6. 计算注意力输出
    # -------------------------
    attention_output = np.matmul(
        attention_weights,
        V_read
    )

    return (
        attention_output.astype(np.float32),
        attention_weights.astype(np.float32),
        K_cache,
        V_cache
    )


# =========================
# FP16 KV Cache存储统计
# =========================
def calculate_kv_memory_fp16(K_cache, V_cache):
    """
    统计FP16 KV Cache实际存储容量。
    """

    k_bytes = K_cache.nbytes
    v_bytes = V_cache.nbytes
    total_bytes = k_bytes + v_bytes

    # 每个Token对应的KV缓存容量
    bytes_per_token = (
        2 * HEAD_DIM * np.dtype(np.float16).itemsize
    )

    # 对应FP32缓存容量
    fp32_bytes_per_token = (
        2 * HEAD_DIM * np.dtype(np.float32).itemsize
    )

    return {
        "K_cache_bytes": k_bytes,
        "V_cache_bytes": v_bytes,
        "KV_total_bytes": total_bytes,
        "bytes_per_token": bytes_per_token,
        "KV_total_KB": total_bytes / 1024,
        "KV_total_MB": total_bytes / (1024 * 1024),
        "FP32_bytes_per_token": fp32_bytes_per_token,
        "compression_ratio_vs_FP32": (
            fp32_bytes_per_token / bytes_per_token
        )
    }


# =========================
# 理论KV Cache读取量统计
# =========================
def calculate_kv_read_traffic_fp16(seq_len):
    """
    统计因果注意力下KV Cache的理论读取量。

    假设：
    每个Token读取此前所有可见Token的K和V，
    不考虑缓存复用、硬件缓存命中和对齐开销。
    """

    bytes_per_token = (
        2 * HEAD_DIM * np.dtype(np.float16).itemsize
    )

    # 第i个Token读取i+1个Token的K和V
    total_read_bytes = (
        seq_len * (seq_len + 1) // 2
    ) * bytes_per_token

    # 每个Token平均读取量
    average_read_bytes = total_read_bytes / seq_len

    return {
        "total_read_bytes": total_read_bytes,
        "total_read_KB": total_read_bytes / 1024,
        "total_read_MB": total_read_bytes / (1024 * 1024),
        "average_read_bytes_per_token": average_read_bytes
    }


# =========================
# 保存实验结果
# =========================
def save_fp16_results(
    Q, K, V,
    attention_output,
    attention_weights,
    K_cache,
    V_cache,
    memory_info,
    traffic_info
):
    os.makedirs(SAVE_DIR, exist_ok=True)

    # 保存模型数据
    np.savez_compressed(
        os.path.join(SAVE_DIR, "fp16_attention_data.npz"),
        Q=Q,
        K=K,
        V=V,
        K_cache=K_cache,
        V_cache=V_cache,
        attention_weights=attention_weights,
        attention_output=attention_output
    )

    # 保存注意力权重
    np.savetxt(
        os.path.join(
            SAVE_DIR,
            "fp16_attention_weights.csv"
        ),
        attention_weights,
        delimiter=",",
        fmt="%.8f"
    )

    # 保存注意力输出
    np.savetxt(
        os.path.join(
            SAVE_DIR,
            "fp16_attention_output.csv"
        ),
        attention_output,
        delimiter=",",
        fmt="%.8f"
    )

    # 保存KV Cache
    np.save(
        os.path.join(SAVE_DIR, "K_cache_fp16.npy"),
        K_cache
    )

    np.save(
        os.path.join(SAVE_DIR, "V_cache_fp16.npy"),
        V_cache
    )

    # 保存内存统计
    with open(
        os.path.join(SAVE_DIR, "fp16_memory_info.txt"),
        "w",
        encoding="utf-8"
    ) as f:

        f.write("FP16 KV Cache存储统计\n")
        f.write("====================\n")

        for key, value in memory_info.items():
            f.write(f"{key}: {value}\n")

        f.write("\n理论访存统计\n")
        f.write("====================\n")

        for key, value in traffic_info.items():
            f.write(f"{key}: {value}\n")


# =========================
# 主程序
# =========================
if __name__ == "__main__":

    np.random.seed(42)

    # 生成FP32输入数据
    Q = np.random.randn(
        SEQ_LEN, HEAD_DIM
    ).astype(np.float32)

    K = np.random.randn(
        SEQ_LEN, HEAD_DIM
    ).astype(np.float32)

    V = np.random.randn(
        SEQ_LEN, HEAD_DIM
    ).astype(np.float32)

    # 执行FP16缓存注意力计算
    (
        attention_output,
        attention_weights,
        K_cache,
        V_cache
    ) = single_head_attention_fp16(Q, K, V)

    # 统计缓存容量
    memory_info = calculate_kv_memory_fp16(
        K_cache, V_cache
    )

    # 统计理论访存量
    traffic_info = calculate_kv_read_traffic_fp16(
        SEQ_LEN
    )

    # 保存实验结果
    save_fp16_results(
        Q, K, V,
        attention_output,
        attention_weights,
        K_cache,
        V_cache,
        memory_info,
        traffic_info
    )

    # 输出结果
    print("========== FP16注意力模型 ==========")

    print("Q shape:", Q.shape)
    print("K Cache shape:", K_cache.shape)
    print("V Cache shape:", V_cache.shape)

    print("K Cache dtype:", K_cache.dtype)
    print("V Cache dtype:", V_cache.dtype)

    print("\n========== KV Cache存储统计 ==========")

    for key, value in memory_info.items():
        print(f"{key}: {value}")

    print("\n========== 理论访存统计 ==========")

    for key, value in traffic_info.items():
        print(f"{key}: {value}")

    print("\n========== 注意力结果 ==========")

    print("Attention weights shape:",
          attention_weights.shape)

    print("Attention output shape:",
          attention_output.shape)

    print("\n前5个Token的注意力权重：")
    print(attention_weights[:5, :5])

    print("\n前5个Token的注意力输出：")
    print(attention_output[:5])

    print("\n结果已保存至:", SAVE_DIR)

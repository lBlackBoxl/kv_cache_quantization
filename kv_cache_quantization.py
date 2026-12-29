
import numpy as np
import os


# ==================================================
# 1. 基本参数配置
# ==================================================

HEAD_DIM = 64
DTYPE = np.float32

SEQ_LEN = 256

# 实验结果保存目录
SAVE_DIR = "fp32_results"


# ==================================================
# 2. Softmax 函数
# ==================================================

def softmax_fp32(x):
    """
    FP32 数值稳定 Softmax

    参数:
        x: 输入矩阵

    返回:
        FP32 Softmax 结果
    """

    x = np.asarray(x, dtype=np.float32)

    # 减去最大值，提高数值稳定性
    x_max = np.max(x, axis=-1, keepdims=True)

    exp_x = np.exp(x - x_max).astype(np.float32)

    exp_sum = np.sum(
        exp_x,
        axis=-1,
        keepdims=True,
        dtype=np.float32
    )

    result = exp_x / exp_sum

    return result.astype(np.float32)


# ==================================================
# 3. FP32 单头因果注意力计算
# ==================================================

def single_head_attention_fp32(Q, K, V):
    """
    64维单头 FP32 因果注意力计算

    参数:
        Q: Query矩阵 [seq_len, 64]
        K: Key矩阵   [seq_len, 64]
        V: Value矩阵 [seq_len, 64]

    返回:
        attention_output:
            每个Token的注意力输出 [seq_len, 64]

        attention_weights:
            每个Token的注意力权重 [seq_len, seq_len]
    """

    # 1. 确保输入为FP32
    Q = np.asarray(Q, dtype=np.float32)
    K = np.asarray(K, dtype=np.float32)
    V = np.asarray(V, dtype=np.float32)

    # 2. 获取序列长度
    seq_len = Q.shape[0]

    # 3. 检查输入维度
    if Q.shape != (seq_len, HEAD_DIM):
        raise ValueError("Q矩阵维度错误")

    if K.shape != (seq_len, HEAD_DIM):
        raise ValueError("K矩阵维度错误")

    if V.shape != (seq_len, HEAD_DIM):
        raise ValueError("V矩阵维度错误")

    if seq_len == 0:
        raise ValueError("序列长度不能为0")

    # 4. 计算 QK^T
    scores = np.matmul(Q, K.T).astype(np.float32)

    # 5. 缩放点积
    scale = np.sqrt(np.float32(HEAD_DIM))

    scores = (scores / scale).astype(np.float32)

    # 6. 构建因果注意力掩码
    # 当前位置只能访问自己及之前的Token
    mask = np.triu(
        np.ones((seq_len, seq_len), dtype=bool),
        k=1
    )

    scores = np.where(
        mask,
        -np.inf,
        scores
    ).astype(np.float32)

    # 7. 计算注意力权重
    attention_weights = softmax_fp32(scores)

    # 8. 计算注意力输出
    attention_output = np.matmul(
        attention_weights,
        V
    ).astype(np.float32)

    return attention_output, attention_weights


# ==================================================
# 4. KV Cache 内存统计
# ==================================================

def calculate_kv_memory_fp32(K, V):
    """
    计算FP32 KV Cache实际数组占用的内存

    参数:
        K: Key矩阵
        V: Value矩阵

    返回:
        KV Cache内存统计信息
    """

    # 分别统计K和V的内存
    k_memory = K.nbytes
    v_memory = V.nbytes

    # KV Cache总内存
    total_memory = k_memory + v_memory

    # 每个Token的KV存储开销
    per_token_memory = (
        2 * HEAD_DIM * np.dtype(np.float32).itemsize
    )

    # 计算KiB和MiB
    total_kib = total_memory / 1024
    total_mib = total_memory / (1024 * 1024)

    memory_info = {
        "K_memory_bytes": k_memory,
        "V_memory_bytes": v_memory,
        "KV_total_bytes": total_memory,
        "KV_per_token_bytes": per_token_memory,
        "KV_total_KiB": total_kib,
        "KV_total_MiB": total_mib
    }

    return memory_info


# ==================================================
# 5. 保存实验数据
# ==================================================

def save_fp32_results(
    Q,
    K,
    V,
    attention_output,
    attention_weights,
    memory_info
):
    """
    保存FP32模型实验结果

    保存内容:
        Q、K、V
        KV Cache
        注意力权重
        注意力输出
        KV Cache内存统计
    """

    os.makedirs(SAVE_DIR, exist_ok=True)

    # 1. 保存全部数组
    np.savez_compressed(
        os.path.join(SAVE_DIR, "fp32_attention_data.npz"),

        Q=Q,
        K=K,
        V=V,

        KV_cache=np.stack([K, V], axis=0),

        attention_weights=attention_weights,

        attention_output=attention_output
    )

    # 2. 保存逐Token注意力权重CSV
    np.savetxt(
        os.path.join(
            SAVE_DIR,
            "fp32_attention_weights.csv"
        ),
        attention_weights,
        delimiter=",",
        fmt="%.8f"
    )

    # 3. 保存逐Token注意力输出CSV
    np.savetxt(
        os.path.join(
            SAVE_DIR,
            "fp32_attention_output.csv"
        ),
        attention_output,
        delimiter=",",
        fmt="%.8f"
    )

    # 4. 保存内存统计信息
    with open(
        os.path.join(SAVE_DIR, "fp32_memory_info.txt"),
        "w",
        encoding="utf-8"
    ) as f:

        f.write("FP32 KV Cache Memory Statistics\n")
        f.write("================================\n")

        for key, value in memory_info.items():
            f.write(f"{key}: {value}\n")

    print("\n实验数据保存完成！")
    print("保存目录:", SAVE_DIR)


# ==================================================
# 6. 主程序
# ==================================================

if __name__ == "__main__":

    # 固定随机种子，保证实验可复现
    np.random.seed(42)

    # 设置序列长度
    seq_len = SEQ_LEN

    # 生成FP32随机输入
    Q = np.random.randn(
        seq_len, HEAD_DIM
    ).astype(DTYPE)

    K = np.random.randn(
        seq_len, HEAD_DIM
    ).astype(DTYPE)

    V = np.random.randn(
        seq_len, HEAD_DIM
    ).astype(DTYPE)

    # ------------------------------------------------
    # 执行FP32单头注意力计算
    # ------------------------------------------------

    attention_output, attention_weights = (
        single_head_attention_fp32(Q, K, V)
    )

    # ------------------------------------------------
    # 统计KV Cache内存
    # ------------------------------------------------

    memory_info = calculate_kv_memory_fp32(K, V)

    # ------------------------------------------------
    # 输出模型参数
    # ------------------------------------------------

    print("\n========== FP32 Attention Model ==========")

    print("\n【模型参数】")

    print("Sequence Length:", seq_len)
    print("Head Dimension:", HEAD_DIM)
    print("Compute Precision: FP32")

    # ------------------------------------------------
    # 输出KV Cache内存
    # ------------------------------------------------

    print("\n【KV Cache Memory Statistics】")

    print("K Memory:",
          memory_info["K_memory_bytes"], "Bytes")

    print("V Memory:",
          memory_info["V_memory_bytes"], "Bytes")

    print("KV Total Memory:",
          memory_info["KV_total_bytes"], "Bytes")

    print("KV Per Token:",
          memory_info["KV_per_token_bytes"], "Bytes")

    print("KV Total Memory:",
          memory_info["KV_total_KiB"], "KiB")

    print("KV Total Memory:",
          memory_info["KV_total_MiB"], "MiB")

    # ------------------------------------------------
    # 输出注意力数据
    # ------------------------------------------------

    print("\n【Attention Results】")

    print("Attention Weights Shape:",
          attention_weights.shape)

    print("Attention Output Shape:",
          attention_output.shape)

    print("Attention Weights Dtype:",
          attention_weights.dtype)

    print("Attention Output Dtype:",
          attention_output.dtype)

    # 注意力矩阵本身的内存，不计入KV Cache
    print(
        "Attention Weights Memory:",
        attention_weights.nbytes,
        "Bytes"
    )

    # ------------------------------------------------
    # 逐Token注意力检查
    # ------------------------------------------------

    print("\n【Per-Token Attention】")

    # 展示前5个Token的注意力权重
    for token_idx in range(min(5, seq_len)):

        print(
            f"Token {token_idx} Attention Weights:",
            attention_weights[token_idx, :token_idx + 1]
        )

        print(
            f"Token {token_idx} Output:",
            attention_output[token_idx]
        )

    # ------------------------------------------------
    # 正确性验证
    # ------------------------------------------------

    print("\n【Correctness Verification】")

    # 验证每一行权重和是否为1
    row_sums = np.sum(
        attention_weights,
        axis=-1
    )

    print(
        "Attention Weight Sum Error:",
        np.max(np.abs(row_sums - 1.0))
    )

    # 验证未来Token权重是否为0
    future_weights = np.triu(
        attention_weights,
        k=1
    )

    print(
        "Future Attention Maximum:",
        np.max(future_weights)
    )

    print(
        "Output Contains NaN:",
        np.isnan(attention_output).any()
    )

    print(
        "Output Contains Inf:",
        np.isinf(attention_output).any()
    )

    print(
        "Output Is FP32:",
        attention_output.dtype == np.float32
    )

    # ------------------------------------------------
    # 保存所有实验数据
    # ------------------------------------------------

    save_fp32_results(
        Q,
        K,
        V,
        attention_output,
        attention_weights,
        memory_info
    )

    print("\n========== Test Completed ==========\n")

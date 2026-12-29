
import os
import csv
import numpy as np

# =====================================
# 1. 实验参数
# =====================================

HEAD_DIM = 64
SEQ_LEN = 256
RANDOM_SEED = 42

SAVE_DIR = "precision_comparison"

PRECISIONS = [
    "fp32",
    "fp16",
    "int16",
    "int8",
    "int4",
    "int2"
]


# =====================================
# 2. FP32参考注意力计算
# =====================================

def softmax_fp32(x):
    x = np.asarray(x, dtype=np.float32)

    x_max = np.max(x, axis=-1, keepdims=True)
    exp_x = np.exp(x - x_max)

    return exp_x / np.sum(
        exp_x, axis=-1, keepdims=True
    )


def single_head_attention_fp32(Q, K, V):
    Q = np.asarray(Q, dtype=np.float32)
    K = np.asarray(K, dtype=np.float32)
    V = np.asarray(V, dtype=np.float32)

    scores = np.matmul(Q, K.T)
    scores /= np.sqrt(np.float32(HEAD_DIM))

    seq_len = Q.shape[0]

    # 因果掩码：屏蔽未来Token
    mask = np.triu(
        np.ones((seq_len, seq_len), dtype=bool),
        k=1
    )

    scores[mask] = -np.inf

    attention_weights = softmax_fp32(scores)

    attention_output = np.matmul(
        attention_weights, V
    )

    return attention_weights, attention_output


# =====================================
# 3. 对称量化与反量化
# =====================================

def quantize_symmetric(x, bits):
    """
    对称线性量化。

    scale = max(abs(x)) / qmax
    q = round(x / scale)

    返回整数数组和缩放因子。
    """

    x = np.asarray(x, dtype=np.float32)

    qmax = 2 ** (bits - 1) - 1

    max_abs = np.max(np.abs(x))

    if max_abs == 0:
        scale = np.float32(1.0)
    else:
        scale = np.float32(max_abs / qmax)

    q = np.round(x / scale)
    q = np.clip(q, -qmax, qmax)

    if bits <= 8:
        q = q.astype(np.int8)
    else:
        q = q.astype(np.int16)

    return q, scale


def dequantize_symmetric(q, scale):
    return (
        q.astype(np.float32) * np.float32(scale)
    ).astype(np.float32)


# =====================================
# 4. 不同精度KV缓存
# =====================================

def build_kv_cache(K, V, precision):

    if precision == "fp32":

        K_cache = K.astype(np.float32)
        V_cache = V.astype(np.float32)

        K_read = K_cache.copy()
        V_read = V_cache.copy()

    elif precision == "fp16":

        K_cache = K.astype(np.float16)
        V_cache = V.astype(np.float16)

        K_read = K_cache.astype(np.float32)
        V_read = V_cache.astype(np.float32)

    else:

        bits = int(precision.replace("int", ""))

        K_cache, K_scale = quantize_symmetric(
            K, bits
        )

        V_cache, V_scale = quantize_symmetric(
            V, bits
        )

        K_read = dequantize_symmetric(
            K_cache, K_scale
        )

        V_read = dequantize_symmetric(
            V_cache, V_scale
        )

    return K_cache, V_cache, K_read, V_read


# =====================================
# 5. 测试精度注意力计算
# =====================================

def single_head_attention_test(
    Q, K_read, V_read
):
    """
    Q始终使用FP32。
    KV读取后统一转换为FP32计算。
    """

    Q = Q.astype(np.float32)
    K_read = K_read.astype(np.float32)
    V_read = V_read.astype(np.float32)

    scores = np.matmul(Q, K_read.T)
    scores /= np.sqrt(np.float32(HEAD_DIM))

    seq_len = Q.shape[0]

    mask = np.triu(
        np.ones((seq_len, seq_len), dtype=bool),
        k=1
    )

    scores[mask] = -np.inf

    attention_weights = softmax_fp32(scores)

    attention_output = np.matmul(
        attention_weights, V_read
    )

    return attention_weights, attention_output


# =====================================
# 6. 存储容量统计
# =====================================

def calculate_storage_size(
    precision, K_cache, V_cache
):
    """
    返回KV Cache的理论数据存储字节数。

    INT4、INT2按位宽计算理论打包容量，
    不直接采用NumPy容器的nbytes。
    """

    num_elements = K_cache.size + V_cache.size

    if precision == "fp32":
        bits_per_element = 32

    elif precision == "fp16":
        bits_per_element = 16

    else:
        bits_per_element = int(
            precision.replace("int", "")
        )

    total_bits = num_elements * bits_per_element

    # 向上取整到完整字节
    total_bytes = (total_bits + 7) // 8

    return total_bytes


# =====================================
# 7. 精度误差统计
# =====================================

def calculate_mse(test, reference, valid_mask=None):
    """
    计算两个矩阵的均方误差。
    如果提供mask，只统计有效位置。
    """

    test = np.asarray(test, dtype=np.float64)
    reference = np.asarray(
        reference, dtype=np.float64
    )

    diff = test - reference

    if valid_mask is not None:
        diff = diff[valid_mask]

    return float(np.mean(diff ** 2))


# =====================================
# 8. 单精度实验
# =====================================

def run_precision_experiment(
    Q, K, V,
    attention_weights_fp32,
    attention_output_fp32,
    precision
):

    # 构建指定精度的KV缓存
    (
        K_cache,
        V_cache,
        K_read,
        V_read
    ) = build_kv_cache(K, V, precision)

    # 执行注意力计算
    (
        attention_weights,
        attention_output
    ) = single_head_attention_test(
        Q, K_read, V_read
    )

    # 计算KV Cache存储容量
    data_size = calculate_storage_size(
        precision, K_cache, V_cache
    )

    # 注意力权重有效区域：下三角（含对角）
    valid_mask = np.tril(
        np.ones(
            attention_weights.shape,
            dtype=bool
        )
    )

    # 注意力权重MSE
    attention_mse = calculate_mse(
        attention_weights,
        attention_weights_fp32,
        valid_mask
    )

    # 注意力输出MSE
    output_mse = calculate_mse(
        attention_output,
        attention_output_fp32
    )

    return {
        "precision": precision,
        "data_size_bytes": data_size,
        "attention_mse": attention_mse,
        "output_mse": output_mse,
        "attention_weights": attention_weights,
        "attention_output": attention_output,
        "K_cache": K_cache,
        "V_cache": V_cache
    }


# =====================================
# 9. 主实验程序
# =====================================

if __name__ == "__main__":

    np.random.seed(RANDOM_SEED)

    os.makedirs(SAVE_DIR, exist_ok=True)

    # 生成统一FP32输入
    Q = np.random.randn(
        SEQ_LEN, HEAD_DIM
    ).astype(np.float32)

    K = np.random.randn(
        SEQ_LEN, HEAD_DIM
    ).astype(np.float32)

    V = np.random.randn(
        SEQ_LEN, HEAD_DIM
    ).astype(np.float32)

    # FP32参考结果
    (
        attention_weights_fp32,
        attention_output_fp32
    ) = single_head_attention_fp32(Q, K, V)

    # FP32参考存储容量
    data_size_fp32 = (
        K.nbytes + V.nbytes
    )

    # FP16存储容量
    data_size_fp16 = (
        K.astype(np.float16).nbytes
        + V.astype(np.float16).nbytes
    )

    results = []

    # 逐种精度开展实验
    for precision in PRECISIONS:

        result = run_precision_experiment(
            Q,
            K,
            V,
            attention_weights_fp32,
            attention_output_fp32,
            precision
        )

        data_size = result["data_size_bytes"]

        # 相对FP32的存储压缩倍数
        compression_vs_fp32 = (
            data_size_fp32 / data_size
        )

        # 相对FP16的存储压缩倍数
        compression_vs_fp16 = (
            data_size_fp16 / data_size
        )

        result["compression_vs_fp32"] = (
            compression_vs_fp32
        )

        result["compression_vs_fp16"] = (
            compression_vs_fp16
        )

        results.append(result)

        print("\n==========", precision, "==========")

        print(
            "KV Cache容量:",
            data_size,
            "Bytes"
        )

        print(
            "相对FP32压缩倍数:",
            compression_vs_fp32
        )

        print(
            "相对FP16压缩倍数:",
            compression_vs_fp16
        )

        print(
            "注意力权重MSE:",
            result["attention_mse"]
        )

        print(
            "注意力输出MSE:",
            result["output_mse"]
        )

        # 保存每种精度的结果
        np.savez_compressed(
            os.path.join(
                SAVE_DIR,
                f"{precision}_results.npz"
            ),
            attention_weights=result[
                "attention_weights"
            ],
            attention_output=result[
                "attention_output"
            ],
            K_cache=result["K_cache"],
            V_cache=result["V_cache"]
        )

    # =================================
    # 10. 保存汇总CSV
    # =================================

    csv_path = os.path.join(
        SAVE_DIR,
        "precision_comparison.csv"
    )

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "precision",
            "data_size_bytes",
            "compression_vs_fp32",
            "compression_vs_fp16",
            "attention_weights_MSE",
            "attention_output_MSE"
        ])

        for result in results:

            writer.writerow([
                result["precision"],
                result["data_size_bytes"],
                result["compression_vs_fp32"],
                result["compression_vs_fp16"],
                result["attention_mse"],
                result["output_mse"]
            ])

    print("\n实验完成！")
    print("结果目录:", SAVE_DIR)
    print("汇总文件:", csv_path)


import os
import csv
import numpy as np

# ==========================================
# 1. 实验参数
# ==========================================

HEAD_DIM = 64
SEQ_LEN = 256

QUANT_BITS = 8
BLOCK_SIZE = 8

SCALE_DTYPE = np.float32
SCALE_BYTES = np.dtype(SCALE_DTYPE).itemsize

RANDOM_SEED = 42
SAVE_DIR = "granularity_comparison"

GRANULARITIES = [
    "tensor",
    "token",
    "channel",
    "channel_block",
    "token_block"
]


# ==========================================
# 2. FP32参考注意力计算
# ==========================================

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

    mask = np.triu(
        np.ones((Q.shape[0], Q.shape[0]), dtype=bool),
        k=1
    )

    scores[mask] = -np.inf

    weights = softmax_fp32(scores)
    output = np.matmul(weights, V)

    return weights, output


# ==========================================
# 3. 生成量化分组编号
# ==========================================

def build_group_map(
    seq_len,
    head_dim,
    granularity,
    block_size
):
    """
    为矩阵中的每个元素分配量化分组编号。

    tensor:
        整个矩阵共享一个scale

    token:
        每一行共享一个scale

    channel:
        每一列共享一个scale

    channel_block:
        每个通道块共享一个scale，
        一个通道块覆盖所有Token

    token_block:
        每个Token块共享一个scale，
        一个Token块覆盖所有通道
    """

    group_map = np.zeros(
        (seq_len, head_dim),
        dtype=np.int32
    )

    if granularity == "tensor":
        return group_map

    elif granularity == "token":
        group_map[:] = np.arange(
            seq_len
        )[:, None]

    elif granularity == "channel":
        group_map[:] = np.arange(
            head_dim
        )[None, :]

    elif granularity == "channel_block":
        channel_groups = (
            np.arange(head_dim) // block_size
        )

        group_map[:] = channel_groups[None, :]

    elif granularity == "token_block":
        token_groups = (
            np.arange(seq_len) // block_size
        )

        group_map[:] = token_groups[:, None]

    else:
        raise ValueError("未知量化粒度")

    return group_map


# ==========================================
# 4. 按分组进行对称量化
# ==========================================

def quantize_by_granularity(
    x,
    bits,
    granularity,
    block_size
):

    x = np.asarray(x, dtype=np.float32)

    qmax = 2 ** (bits - 1) - 1

    group_map = build_group_map(
        x.shape[0],
        x.shape[1],
        granularity,
        block_size
    )

    group_count = int(group_map.max()) + 1

    quantized = np.zeros(
        x.shape,
        dtype=np.int8
    )

    scales = np.ones(
        group_count,
        dtype=np.float32
    )

    # 每个分组独立计算scale
    for group_id in range(group_count):

        mask = group_map == group_id
        group_values = x[mask]

        max_abs = np.max(
            np.abs(group_values)
        )

        if max_abs == 0:
            scale = np.float32(1.0)
        else:
            scale = np.float32(
                max_abs / qmax
            )

        q_values = np.round(
            group_values / scale
        )

        q_values = np.clip(
            q_values,
            -qmax,
            qmax
        )

        quantized[mask] = q_values.astype(
            np.int8
        )

        scales[group_id] = scale

    return quantized, scales, group_map


# ==========================================
# 5. 反量化
# ==========================================

def dequantize_by_granularity(
    quantized,
    scales,
    group_map
):

    dequantized = (
        quantized.astype(np.float32)
        * scales[group_map]
    )

    return dequantized.astype(np.float32)


# ==========================================
# 6. 构建KV Cache
# ==========================================

def build_quantized_kv(
    K,
    V,
    bits,
    granularity,
    block_size
):

    K_q, K_scales, K_group_map = (
        quantize_by_granularity(
            K,
            bits,
            granularity,
            block_size
        )
    )

    V_q, V_scales, V_group_map = (
        quantize_by_granularity(
            V,
            bits,
            granularity,
            block_size
        )
    )

    K_read = dequantize_by_granularity(
        K_q,
        K_scales,
        K_group_map
    )

    V_read = dequantize_by_granularity(
        V_q,
        V_scales,
        V_group_map
    )

    return {
        "K_q": K_q,
        "V_q": V_q,
        "K_scales": K_scales,
        "V_scales": V_scales,
        "K_group_map": K_group_map,
        "V_group_map": V_group_map,
        "K_read": K_read,
        "V_read": V_read
    }


# ==========================================
# 7. 注意力计算
# ==========================================

def single_head_attention_quantized(
    Q,
    K_read,
    V_read
):

    scores = np.matmul(
        Q.astype(np.float32),
        K_read.T
    )

    scores /= np.sqrt(np.float32(HEAD_DIM))

    mask = np.triu(
        np.ones(
            (Q.shape[0], Q.shape[0]),
            dtype=bool
        ),
        k=1
    )

    scores[mask] = -np.inf

    weights = softmax_fp32(scores)

    output = np.matmul(weights, V_read)

    return weights, output


# ==========================================
# 8. 存储开销统计
# ==========================================

def calculate_storage_overhead(
    K_q,
    V_q,
    K_scales,
    V_scales,
    bits
):
    """
    数据部分按实际位宽打包计算。
    缩放因子按FP32存储。
    """

    element_count = K_q.size + V_q.size

    data_bits = element_count * bits

    data_bytes = (
        data_bits + 7
    ) // 8

    scale_count = (
        K_scales.size + V_scales.size
    )

    scale_bytes = (
        scale_count * SCALE_BYTES
    )

    total_bytes = data_bytes + scale_bytes

    return {
        "data_bytes": int(data_bytes),
        "scale_count": int(scale_count),
        "scale_bytes": int(scale_bytes),
        "total_bytes": int(total_bytes)
    }


# ==========================================
# 9. 理论访存量统计
# ==========================================

def calculate_read_traffic(
    K_group_map,
    V_group_map,
    bits,
    scale_bytes
):
    """
    因果注意力下，每个Token读取此前所有Token的K和V。

    统计：
    1. KV量化数据读取量
    2. 对应scale读取量

    不考虑硬件缓存命中、数据复用和总线对齐。
    """

    seq_len, head_dim = K_group_map.shape

    total_data_bytes = 0
    total_scale_bytes = 0

    for token_index in range(seq_len):

        visible_tokens = token_index + 1

        # 当前Query读取可见KV数据
        data_bits = (
            visible_tokens
            * head_dim
            * 2
            * bits
        )

        total_data_bytes += (
            data_bits + 7
        ) // 8

        # 当前Query涉及的K、V量化分组
        K_groups = np.unique(
            K_group_map[:visible_tokens, :]
        )

        V_groups = np.unique(
            V_group_map[:visible_tokens, :]
        )

        total_scale_bytes += (
            len(K_groups) + len(V_groups)
        ) * scale_bytes

    return {
        "data_read_bytes": int(total_data_bytes),
        "scale_read_bytes": int(total_scale_bytes),
        "total_read_bytes": int(
            total_data_bytes + total_scale_bytes
        )
    }


# ==========================================
# 10. MSE统计
# ==========================================

def calculate_mse(
    test,
    reference,
    valid_mask=None
):

    diff = (
        test.astype(np.float64)
        - reference.astype(np.float64)
    )

    if valid_mask is not None:
        diff = diff[valid_mask]

    return float(
        np.mean(diff ** 2)
    )


# ==========================================
# 11. 单次粒度实验
# ==========================================

def run_granularity_experiment(
    Q,
    K,
    V,
    weights_fp32,
    output_fp32,
    granularity
):

    cache = build_quantized_kv(
        K,
        V,
        QUANT_BITS,
        granularity,
        BLOCK_SIZE
    )

    weights, output = (
        single_head_attention_quantized(
            Q,
            cache["K_read"],
            cache["V_read"]
        )
    )

    # 存储容量
    storage = calculate_storage_overhead(
        cache["K_q"],
        cache["V_q"],
        cache["K_scales"],
        cache["V_scales"],
        QUANT_BITS
    )

    # FP32和FP16容量
    data_size_fp32 = K.nbytes + V.nbytes

    data_size_fp16 = (
        K.astype(np.float16).nbytes
        + V.astype(np.float16).nbytes
    )

    # 存储压缩倍数
    compression_fp32 = (
        data_size_fp32 / storage["total_bytes"]
    )

    compression_fp16 = (
        data_size_fp16 / storage["total_bytes"]
    )

    # 注意力权重误差只统计有效下三角
    valid_mask = np.tril(
        np.ones(
            weights.shape,
            dtype=bool
        )
    )

    weight_mse = calculate_mse(
        weights,
        weights_fp32,
        valid_mask
    )

    output_mse = calculate_mse(
        output,
        output_fp32
    )

    # 理论访存量
    traffic = calculate_read_traffic(
        cache["K_group_map"],
        cache["V_group_map"],
        QUANT_BITS,
        SCALE_BYTES
    )

    return {
        "granularity": granularity,
        "data_bytes": storage["data_bytes"],
        "scale_count": storage["scale_count"],
        "scale_bytes": storage["scale_bytes"],
        "total_bytes": storage["total_bytes"],
        "compression_fp32": compression_fp32,
        "compression_fp16": compression_fp16,
        "weight_mse": weight_mse,
        "output_mse": output_mse,
        "data_read_bytes": traffic["data_read_bytes"],
        "scale_read_bytes": traffic["scale_read_bytes"],
        "total_read_bytes": traffic["total_read_bytes"],
        "weights": weights,
        "output": output,
        "cache": cache
    }


# ==========================================
# 12. 主程序
# ==========================================

if __name__ == "__main__":

    np.random.seed(RANDOM_SEED)

    os.makedirs(
        SAVE_DIR,
        exist_ok=True
    )

    # 生成统一FP32输入
    Q = np.random.randn(
        SEQ_LEN,
        HEAD_DIM
    ).astype(np.float32)

    K = np.random.randn(
        SEQ_LEN,
        HEAD_DIM
    ).astype(np.float32)

    V = np.random.randn(
        SEQ_LEN,
        HEAD_DIM
    ).astype(np.float32)

    # FP32精度基准
    weights_fp32, output_fp32 = (
        single_head_attention_fp32(
            Q, K, V
        )
    )

    # FP16存储基准
    data_size_fp16 = (
        K.astype(np.float16).nbytes
        + V.astype(np.float16).nbytes
    )

    results = []

    # 五种量化粒度
    for granularity in GRANULARITIES:

        result = run_granularity_experiment(
            Q,
            K,
            V,
            weights_fp32,
            output_fp32,
            granularity
        )

        results.append(result)

        print("\n==========", granularity, "==========")

        print(
            "量化数据容量:",
            result["data_bytes"],
            "Bytes"
        )

        print(
            "Scale数量:",
            result["scale_count"]
        )

        print(
            "Scale额外开销:",
            result["scale_bytes"],
            "Bytes"
        )

        print(
            "总存储容量:",
            result["total_bytes"],
            "Bytes"
        )

        print(
            "相对FP32压缩倍数:",
            result["compression_fp32"]
        )

        print(
            "相对FP16存储比例:",
            result["compression_fp16"]
        )

        print(
            "注意力权重MSE:",
            result["weight_mse"]
        )

        print(
            "注意力输出MSE:",
            result["output_mse"]
        )

        print(
            "理论KV读取量:",
            result["total_read_bytes"],
            "Bytes"
        )

        # 保存当前粒度结果
        np.savez_compressed(
            os.path.join(
                SAVE_DIR,
                f"{granularity}_results.npz"
            ),
            attention_weights=result["weights"],
            attention_output=result["output"],
            K_q=result["cache"]["K_q"],
            V_q=result["cache"]["V_q"],
            K_scales=result["cache"]["K_scales"],
            V_scales=result["cache"]["V_scales"]
        )

    # ======================================
    # 保存汇总CSV
    # ======================================

    csv_path = os.path.join(
        SAVE_DIR,
        "granularity_comparison.csv"
    )

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "granularity",
            "data_bytes",
            "scale_count",
            "scale_bytes",
            "total_bytes",
            "compression_vs_fp32",
            "compression_vs_fp16",
            "attention_weights_MSE",
            "attention_output_MSE",
            "data_read_bytes",
            "scale_read_bytes",
            "total_read_bytes"
        ])

        for r in results:

            writer.writerow([
                r["granularity"],
                r["data_bytes"],
                r["scale_count"],
                r["scale_bytes"],
                r["total_bytes"],
                r["compression_fp32"],
                r["compression_fp16"],
                r["weight_mse"],
                r["output_mse"],
                r["data_read_bytes"],
                r["scale_read_bytes"],
                r["total_read_bytes"]
            ])

    print("\n实验完成！")
    print("结果目录:", SAVE_DIR)
    print("汇总文件:", csv_path)

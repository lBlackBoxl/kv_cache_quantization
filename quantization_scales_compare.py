
import os
import csv
import numpy as np

# ==========================================
# 1. 实验参数
# ==========================================

HEAD_DIM = 64
SEQ_LEN = 256

QUANT_BITS = 8
ALPHA = 0.5

RANDOM_SEED = 42
SAVE_DIR = "smoothquant_comparison"

SCALE_BYTES = 4  # FP32 scale


# ==========================================
# 2. Softmax与FP32注意力基准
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
        np.ones(
            (Q.shape[0], Q.shape[0]),
            dtype=bool
        ),
        k=1
    )

    scores[mask] = -np.inf

    weights = softmax_fp32(scores)
    output = np.matmul(weights, V)

    return weights, output


# ==========================================
# 3. INT8对称量化
# ==========================================

def quantize_int8_symmetric(x):

    x = np.asarray(x, dtype=np.float32)

    qmax = 127

    max_abs = np.max(np.abs(x))

    if max_abs == 0:
        scale = np.float32(1.0)
    else:
        scale = np.float32(max_abs / qmax)

    q = np.round(x / scale)
    q = np.clip(q, -127, 127)

    q = q.astype(np.int8)

    return q, scale


def dequantize_int8(q, scale):

    return (
        q.astype(np.float32)
        * np.float32(scale)
    )


# ==========================================
# 4. 对称量化方法
# ==========================================

def symmetric_quantization(K, V):

    K_q, K_scale = quantize_int8_symmetric(K)
    V_q, V_scale = quantize_int8_symmetric(V)

    K_read = dequantize_int8(
        K_q, K_scale
    )

    V_read = dequantize_int8(
        V_q, V_scale
    )

    return {
        "K_q": K_q,
        "V_q": V_q,
        "K_scale": K_scale,
        "V_scale": V_scale,
        "K_read": K_read,
        "V_read": V_read
    }


# ==========================================
# 5. SmoothQuant通道缩放因子
# ==========================================

def calculate_smooth_scales(Q, K, V, alpha=0.5):
    """
    K与Q采用配对通道缩放：
        K' = K / S_K
        Q' = Q * S_K

    V采用可逆通道范围平滑：
        V' = V / S_V
        O  = (A V') * S_V

    所有scale均为FP32。
    """

    eps = np.float32(1e-8)

    # 每个通道的最大绝对值
    q_max = np.max(
        np.abs(Q), axis=0
    )

    k_max = np.max(
        np.abs(K), axis=0
    )

    v_max = np.max(
        np.abs(V), axis=0
    )

    # 避免零值导致除零
    q_max = np.maximum(q_max, eps)
    k_max = np.maximum(k_max, eps)
    v_max = np.maximum(v_max, eps)

    # SmoothQuant形式的K通道缩放
    s_k = (
        np.power(k_max, alpha)
        / np.power(q_max, 1.0 - alpha)
    )

    # 归一化，避免缩放向量整体过大或过小
    s_k = s_k / np.exp(
        np.mean(np.log(s_k))
    )

    # V没有对应的配对投影权重，
    # 因此采用可逆的通道范围平滑
    v_reference = np.exp(
        np.mean(np.log(v_max))
    )

    s_v = np.power(
        v_max / v_reference,
        alpha
    )

    s_k = s_k.astype(np.float32)
    s_v = s_v.astype(np.float32)

    return s_k, s_v


# ==========================================
# 6. SmoothQuant + INT8量化
# ==========================================

def smoothquant_int8(Q, K, V, alpha=0.5):

    # 计算通道缩放因子
    s_k, s_v = calculate_smooth_scales(
        Q, K, V, alpha
    )

    # K和Q进行配对缩放
    Q_scaled = Q * s_k[None, :]
    K_scaled = K / s_k[None, :]

    # V进行通道平滑
    V_scaled = V / s_v[None, :]

    # 对变换后的K和V进行INT8量化
    K_q, K_scale = quantize_int8_symmetric(
        K_scaled
    )

    V_q, V_scale = quantize_int8_symmetric(
        V_scaled
    )

    # 反量化
    K_dequant = dequantize_int8(
        K_q, K_scale
    )

    V_dequant = dequantize_int8(
        V_q, V_scale
    )

    return {
        "Q_scaled": Q_scaled,
        "K_q": K_q,
        "V_q": V_q,
        "K_scale": K_scale,
        "V_scale": V_scale,
        "s_k": s_k,
        "s_v": s_v,
        "K_read": K_dequant,
        "V_read": V_dequant
    }


# ==========================================
# 7. 量化注意力计算
# ==========================================

def single_head_attention_quantized(
    Q, K_read, V_read
):

    scores = np.matmul(
        Q.astype(np.float32),
        K_read.T.astype(np.float32)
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

    output = np.matmul(
        weights, V_read
    )

    return weights, output


# ==========================================
# 8. MSE计算
# ==========================================

def calculate_mse(test, reference, valid_mask=None):

    diff = (
        test.astype(np.float64)
        - reference.astype(np.float64)
    )

    if valid_mask is not None:
        diff = diff[valid_mask]

    return float(np.mean(diff ** 2))


# ==========================================
# 9. 存储开销统计
# ==========================================

def calculate_storage(
    K_q,
    V_q,
    smooth_scales=None
):
    """
    INT8数据容量：
        K和V各256*64字节

    量化scale：
        K和V各一个FP32

    SmoothQuant额外通道scale：
        s_k和s_v各64个FP32
    """

    data_bytes = (
        K_q.nbytes + V_q.nbytes
    )

    quant_scale_bytes = 2 * SCALE_BYTES

    if smooth_scales is None:
        smooth_scale_bytes = 0
        smooth_scale_count = 0
    else:
        s_k, s_v = smooth_scales

        smooth_scale_bytes = (
            s_k.nbytes + s_v.nbytes
        )

        smooth_scale_count = (
            s_k.size + s_v.size
        )

    total_bytes = (
        data_bytes
        + quant_scale_bytes
        + smooth_scale_bytes
    )

    return {
        "data_bytes": data_bytes,
        "quant_scale_bytes": quant_scale_bytes,
        "smooth_scale_count": smooth_scale_count,
        "smooth_scale_bytes": smooth_scale_bytes,
        "total_bytes": total_bytes
    }


# ==========================================
# 10. 理论访存量统计
# ==========================================

def calculate_read_traffic(
    data_bytes,
    metadata_bytes
):
    """
    因果注意力：
    第i个Token读取此前i+1个Token的K和V。

    元数据在整个序列计算开始时读取一次，
    并假设保留在片上或寄存器中复用。

    不考虑缓存行对齐、预取及硬件缓存命中。
    """

    token_reads = (
        SEQ_LEN * (SEQ_LEN + 1) // 2
    )

    data_bytes_per_token = (
        2 * HEAD_DIM * (QUANT_BITS // 8)
    )

    total_data_read = (
        token_reads * data_bytes_per_token
    )

    total_read = (
        total_data_read + metadata_bytes
    )

    return {
        "data_read_bytes": int(total_data_read),
        "metadata_read_bytes": int(metadata_bytes),
        "total_read_bytes": int(total_read)
    }


# ==========================================
# 11. 实验结果评价
# ==========================================

def evaluate_method(
    method_name,
    Q,
    K,
    V,
    weights_fp32,
    output_fp32
):

    if method_name == "symmetric":

        result = symmetric_quantization(K, V)

        weights, output = (
            single_head_attention_quantized(
                Q,
                result["K_read"],
                result["V_read"]
            )
        )

        storage = calculate_storage(
            result["K_q"],
            result["V_q"]
        )

        saved_data = result

    elif method_name == "smoothquant":

        result = smoothquant_int8(
            Q, K, V, ALPHA
        )

        # 使用经过缩放的Q参与计算
        weights, output_scaled = (
            single_head_attention_quantized(
                result["Q_scaled"],
                result["K_read"],
                result["V_read"]
            )
        )

        # 恢复V的通道尺度
        output = (
            output_scaled
            * result["s_v"][None, :]
        )

        storage = calculate_storage(
            result["K_q"],
            result["V_q"],
            smooth_scales=(
                result["s_k"],
                result["s_v"]
            )
        )

        saved_data = result

    else:
        raise ValueError("未知量化方法")

    # 只统计有效下三角注意力权重
    valid_mask = np.tril(
        np.ones(
            (SEQ_LEN, SEQ_LEN),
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

    # FP32和FP16存储基准
    data_size_fp32 = K.nbytes + V.nbytes

    data_size_fp16 = (
        K.astype(np.float16).nbytes
        + V.astype(np.float16).nbytes
    )

    compression_fp32 = (
        data_size_fp32 / storage["total_bytes"]
    )

    compression_fp16 = (
        data_size_fp16 / storage["total_bytes"]
    )

    # 访存量
    traffic = calculate_read_traffic(
        storage["data_bytes"],
        storage["quant_scale_bytes"]
        + storage["smooth_scale_bytes"]
    )

    return {
        "method": method_name,
        "data_size_fp32": data_size_fp32,
        "data_size_fp16": data_size_fp16,
        "data_bytes": storage["data_bytes"],
        "quant_scale_bytes": storage["quant_scale_bytes"],
        "smooth_scale_count": storage["smooth_scale_count"],
        "smooth_scale_bytes": storage["smooth_scale_bytes"],
        "total_bytes": storage["total_bytes"],
        "compression_fp32": compression_fp32,
        "compression_fp16": compression_fp16,
        "weight_mse": weight_mse,
        "output_mse": output_mse,
        "data_read_bytes": traffic["data_read_bytes"],
        "metadata_read_bytes": traffic["metadata_read_bytes"],
        "total_read_bytes": traffic["total_read_bytes"],
        "cache": saved_data,
        "weights": weights,
        "output": output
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
        SEQ_LEN, HEAD_DIM
    ).astype(np.float32)

    K = np.random.randn(
        SEQ_LEN, HEAD_DIM
    ).astype(np.float32)

    V = np.random.randn(
        SEQ_LEN, HEAD_DIM
    ).astype(np.float32)

    # FP32参考结果
    weights_fp32, output_fp32 = (
        single_head_attention_fp32(
            Q, K, V
        )
    )

    # FP16理论访存基准
    token_reads = (
        SEQ_LEN * (SEQ_LEN + 1) // 2
    )

    fp16_read_bytes = (
        token_reads
        * 2 * HEAD_DIM
        * np.dtype(np.float16).itemsize
    )

    methods = [
        "symmetric",
        "smoothquant"
    ]

    results = []

    for method in methods:

        result = evaluate_method(
            method,
            Q,
            K,
            V,
            weights_fp32,
            output_fp32
        )

        result["fp16_read_bytes"] = (
            fp16_read_bytes
        )

        result["traffic_compression_vs_fp16"] = (
            fp16_read_bytes
            / result["total_read_bytes"]
        )

        results.append(result)

        print("\n==========", method, "==========")

        print(
            "INT8数据容量:",
            result["data_bytes"],
            "Bytes"
        )

        print(
            "量化scale开销:",
            result["quant_scale_bytes"],
            "Bytes"
        )

        print(
            "SmoothQuant通道scale数量:",
            result["smooth_scale_count"]
        )

        print(
            "SmoothQuant额外开销:",
            result["smooth_scale_bytes"],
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
            "相对FP16容量压缩倍数:",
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
            "理论总访存量:",
            result["total_read_bytes"],
            "Bytes"
        )

        print(
            "相对FP16访存压缩倍数:",
            result["traffic_compression_vs_fp16"]
        )

        # 保存每种方法的数据
        save_dict = {
            "attention_weights": result["weights"],
            "attention_output": result["output"],
            "K_q": result["cache"]["K_q"],
            "V_q": result["cache"]["V_q"],
            "K_scale": np.array(
                result["cache"]["K_scale"]
            ),
            "V_scale": np.array(
                result["cache"]["V_scale"]
            )
        }

        if method == "smoothquant":
            save_dict["s_k"] = result["cache"]["s_k"]
            save_dict["s_v"] = result["cache"]["s_v"]

        np.savez_compressed(
            os.path.join(
                SAVE_DIR,
                f"{method}_results.npz"
            ),
            **save_dict
        )

    # ======================================
    # 保存汇总CSV
    # ======================================

    csv_path = os.path.join(
        SAVE_DIR,
        "smoothquant_comparison.csv"
    )

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "method",
            "data_bytes",
            "quant_scale_bytes",
            "smooth_scale_count",
            "smooth_scale_bytes",
            "total_bytes",
            "compression_vs_fp32",
            "compression_vs_fp16",
            "attention_weights_MSE",
            "attention_output_MSE",
            "data_read_bytes",
            "metadata_read_bytes",
            "total_read_bytes",
            "fp16_read_bytes",
            "traffic_compression_vs_fp16"
        ])

        for r in results:

            writer.writerow([
                r["method"],
                r["data_bytes"],
                r["quant_scale_bytes"],
                r["smooth_scale_count"],
                r["smooth_scale_bytes"],
                r["total_bytes"],
                r["compression_fp32"],
                r["compression_fp16"],
                r["weight_mse"],
                r["output_mse"],
                r["data_read_bytes"],
                r["metadata_read_bytes"],
                r["total_read_bytes"],
                r["fp16_read_bytes"],
                r["traffic_compression_vs_fp16"]
            ])

    print("\n实验完成！")
    print("结果目录:", SAVE_DIR)
    print("汇总文件:", csv_path)

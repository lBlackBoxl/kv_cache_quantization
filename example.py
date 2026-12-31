import torch
import torch.nn as nn
import torch.nn.functional as F


# ==================================================
# 1. 定义原始浮点模型
# ==================================================

class OriginalModel(nn.Module):

    def __init__(self):

        super().__init__()

        # 定义一个输入维度为4，输出维度为2的线性层
        self.linear = nn.Linear(4, 2, bias=False)

        # 假设这是已经训练完成的模型权重
        with torch.no_grad():

            self.linear.weight.copy_(
                torch.tensor([
                    [0.12,  0.70, -0.32, 1.40],
                    [0.21, -0.70,  0.53, 0.70]
                ])
            )

    def forward(self, x):

        # 原始模型正常执行矩阵乘法
        output = self.linear(x)

        return output


# ==================================================
# 2. 定义INT4量化函数
# ==================================================

def quantize(weight, group_size=2):

    print("\n开始执行量化")

    # 保存权重形状
    original_shape = weight.shape

    # 每两个权重划分为一组
    groups = weight.reshape(-1, group_size)

    # 计算每组的缩放因子
    scale = groups.abs().amax(
        dim=1,
        keepdim=True
    ) / 7

    # 防止除零
    scale = scale.clamp_min(1e-8)

    # 执行量化
    q_weight = torch.round(groups / scale)

    # 限制整数范围
    q_weight = torch.clamp(q_weight, -7, 7)

    # 转换为整数并恢复形状
    q_weight = q_weight.to(torch.int8)

    q_weight = q_weight.reshape(original_shape)

    print("量化后的权重：")
    print(q_weight)

    print("缩放因子：")
    print(scale)

    return q_weight, scale


# ==================================================
# 3. INT4权重打包
# ==================================================

def pack_int4(q_weight):

    # 将有符号整数转换为非负编码
    q = (q_weight + 8).to(torch.uint8)

    # 每两个INT4权重合并为一个UINT8
    low = q[:, 0::2]

    high = q[:, 1::2]

    packed = low | (high << 4)

    print("\n打包后的权重：")
    print(packed)

    return packed


# ==================================================
# 4. INT4权重解包
# ==================================================

def unpack_int4(packed):

    # 读取低4位
    low = packed & 0x0F

    # 读取高4位
    high = (packed >> 4) & 0x0F

    # 恢复权重顺序
    q = torch.stack([low, high], dim=-1)

    q = q.reshape(packed.shape[0], -1)

    # 恢复有符号整数
    q = q.to(torch.int8) - 8

    print("\n解包后的权重：")
    print(q)

    return q


# ==================================================
# 5. 定义反量化函数
# ==================================================

def dequantize(q_weight, scale, group_size=2):

    print("\n开始执行反量化")

    original_shape = q_weight.shape

    # 重新划分分组
    groups = q_weight.reshape(-1, group_size)

    # 反量化
    weight = groups.float() * scale

    # 恢复原始矩阵形状
    weight = weight.reshape(original_shape)

    print("反量化后的权重：")
    print(weight)

    return weight


# ==================================================
# 6. 定义自己的INT4量化线性层
# ==================================================

class QuantLinear(nn.Module):

    def __init__(self, original_layer):

        super().__init__()

        print("\n初始化量化线性层")

        # 获取原始模型权重
        weight = original_layer.weight.detach()

        # 执行量化
        q_weight, scale = quantize(weight)

        # 执行INT4打包
        packed_weight = pack_int4(q_weight)

        # 保存量化权重
        self.register_buffer(
            "packed_weight",
            packed_weight
        )

        # 保存缩放因子
        self.register_buffer(
            "scale",
            scale
        )

    def forward(self, x):

        print("\n进入量化线性层的forward函数")

        # 第一步：解包INT4权重
        q_weight = unpack_int4(
            self.packed_weight
        )

        # 第二步：反量化
        weight = dequantize(
            q_weight,
            self.scale
        )

        # 第三步：执行矩阵乘法
        output = F.linear(x, weight)

        return output


# ==================================================
# 7. 主程序
# ==================================================

if __name__ == "__main__":

    # ----------------------------------------------
    # 加载原始模型
    # ----------------------------------------------

    model = OriginalModel()

    model.eval()

    # 假设这是模型的输入数据
    x = torch.tensor([
        [1.0, 2.0, 3.0, 4.0]
    ])

    print("输入数据：")
    print(x)

    print("\n原始模型权重：")
    print(model.linear.weight)

    # 保存原始权重用于误差计算
    original_weight = model.linear.weight.detach().clone()

    # ----------------------------------------------
    # 运行原始模型
    # ----------------------------------------------

    with torch.no_grad():

        original_output = model(x)

    print("\n原始模型输出：")
    print(original_output)

    # ----------------------------------------------
    # 将原始模型转换为INT4量化模型
    # ----------------------------------------------

    model.linear = QuantLinear(model.linear)

    model.eval()

    print("\n量化后的模型结构：")
    print(model)

    # ----------------------------------------------
    # 运行量化模型
    # ----------------------------------------------

    with torch.no_grad():

        quantized_output = model(x)

    print("\n量化模型输出：")
    print(quantized_output)

    # ----------------------------------------------
    # 计算模型输出误差
    # ----------------------------------------------

    output_error = original_output - quantized_output

    relative_error = (
        torch.norm(output_error)
        / torch.norm(original_output).clamp_min(1e-12)
    )

    print("\n输出误差：")
    print(output_error)

    print("矩阵计算相对误差：")
    print(relative_error.item() * 100, "%")

    # ----------------------------------------------
    # 计算权重误差
    # ----------------------------------------------

    restored_weight = dequantize(
        unpack_int4(model.linear.packed_weight),
        model.linear.scale
    )

    mse = torch.mean(
        (original_weight - restored_weight) ** 2
    )

    nmse = (
        torch.sum((original_weight - restored_weight) ** 2)
        / torch.sum(original_weight ** 2).clamp_min(1e-12)
    )

    print("\n权重MSE：", mse.item())

    print("权重NMSE：", nmse.item())
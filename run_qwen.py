import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# 本地模型路径
model_path = r"C:\Cheng_Memory\Database\毕业设计\modle\Qwen3-4B-Instruct-2507"

print("正在加载分词器...")

tokenizer = AutoTokenizer.from_pretrained(
    model_path,
    local_files_only=True
)

print("正在加载模型...")

model = AutoModelForCausalLM.from_pretrained(
    model_path,
    dtype=torch.bfloat16,
    use_kernels=False,       # 新增这一行
    device_map="auto",
    max_memory={
        0: "5GiB",
        "cpu": "8GiB"
    },
    local_files_only=True
)

model.eval()

print("模型加载完成！")
print("模型精度：", model.dtype)
print("模型参数量：", model.num_parameters())
print("输入 exit 退出程序")

while True:
    question = input("\n用户：")

    if question.strip().lower() == "exit":
        break

    messages = [
        {"role": "user", "content": question}
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        text,
        return_tensors="pt",
        add_special_tokens=False
    ).to(model.device)

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False
        )

    response = tokenizer.decode(
        outputs[0][inputs.input_ids.shape[1]:],
        skip_special_tokens=True
    )

    print("\n千问：", response)
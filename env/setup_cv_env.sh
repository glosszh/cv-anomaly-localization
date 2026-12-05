#!/bin/bash
# CV 阶段一环境一键恢复脚本 —— 明天周六（2026-12-05）做 CV 时用
#
# 为什么需要它（2026-12-04 今天实测踩过的坑）：
# - ModelArts Notebook 实例停机后，只有 /home/ma-user/work 里的东西保留，
#   pip 装到 conda 环境里的 mindnlp 会被清掉，补丁也跟着丢。
# - 今天 16:40 回宿舍后重装 mindnlp==0.4.1 + 打了两个补丁才跑起来，
#   补丁 1：patch.py 的 _stub_tensor（import 就崩）；补丁 2：creation.py 的
#   pyboost_empty 只传 1 个参数、MindSpore 2.7.1 要 2 个（建模型时崩）。
# - 实例自动停止默认 1 小时，所以每次开机都要先跑一遍这个脚本。
#
# 用法（在 Notebook 终端里，实例启动、运行中之后）：
#   1. 先把这个文件放到 /home/ma-user/work 里（只放一次，停机不丢）：
#        —— 第一次：把本文件内容粘贴存为 /home/ma-user/work/setup_cv_env.sh
#   2. 每次开机后跑：  bash /home/ma-user/work/setup_cv_env.sh
#   3. 看到 "SETUP OK" 后再挂冒烟测试：
#        HF_ENDPOINT=https://hf-mirror.com nohup python smoke_clip.py > smoke_clip.log 2>&1 &
#        再过一两分钟： cat smoke_clip.log ，看到 SMOKE OK 就是过了。
#   4. 冒烟一过立刻保存自定义镜像（今天的教训：pip 装的东西停机就丢，
#      镜像存好以后就不用再重装了）。
#
# 安全说明：本脚本只装 mindnlp、只改 mindnlp 自己的两个文件，
# 不动 MindSpore 本体；两个补丁都是幂等的，重复跑不会重复改、不会报错。
set -e
SITE=/home/ma-user/anaconda3/envs/MindSpore/lib/python3.11/site-packages

echo "== 1/3 重装 mindnlp 0.4.1（停机后会被清掉，每次开机都要装） =="
pip install mindnlp==0.4.1

echo "== 2/3 打补丁（已打过会自动跳过） =="
python - << 'EOF'
import pathlib

# 补丁 1：patch.py —— MindSpore 2.7.1 已删 _stub_tensor，import 时直接崩
p1 = pathlib.Path("/home/ma-user/anaconda3/envs/MindSpore/lib/python3.11/site-packages/mindnlp/patch.py")
t = p1.read_text()
old1 = "mindspore.common._stub_tensor.StubTensor.data_ptr = data_ptr"
new1 = ("try:\n"
        "    mindspore.common._stub_tensor.StubTensor.data_ptr = data_ptr\n"
        "except AttributeError:\n"
        "    pass  # MindSpore 2.7 removed _stub_tensor")
if "MindSpore 2.7 removed _stub_tensor" in t:
    print("patch1: already patched, skip")
elif old1 in t:
    p1.write_text(t.replace(old1, new1, 1))
    print("patch1: patched ok")
else:
    print("patch1: WARNING pattern not found, mindnlp 版本可能变了，先别往下跑")

# 补丁 2：creation.py —— pyboost_empty 在 2.7.1 里要 2 个参数，改走公开的 mint.empty
p2 = pathlib.Path("/home/ma-user/anaconda3/envs/MindSpore/lib/python3.11/site-packages/mindnlp/core/ops/creation.py")
t = p2.read_text()
old2 = "        out = mindspore._c_expression.pyboost_empty([size, dtype, device])"
new2 = "        out = mindspore.mint.empty(size, dtype=dtype, device=device)"
if "mindspore.mint.empty(size, dtype=dtype, device=device)" in t:
    print("patch2: already patched, skip")
elif old2 in t:
    p2.write_text(t.replace(old2, new2, 1))
    print("patch2: patched empty ok")
else:
    print("patch2: WARNING pattern not found, mindnlp 版本可能变了，先别往下跑")
EOF

echo "== 3/3 验一下 mint.empty 能用（要在 Ascend 卡上跑） =="
python -c "import mindspore; mindspore.set_context(mode=mindspore.PYNATIVE_MODE, device_target='Ascend'); t = mindspore.mint.empty((2, 3), dtype=mindspore.float32, device='Ascend'); print('mint.empty ok', t.shape, t.dtype)"

echo "SETUP OK —— 可以挂冒烟测试了，见文件头第 3 步。"

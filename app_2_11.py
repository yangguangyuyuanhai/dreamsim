import streamlit as st
import subprocess
import os
import re
import time
from PIL import Image

# ==========================================
# 0. 页面基础配置
# ==========================================
st.set_page_config(
    layout="wide",
    page_title="多核违建检测平台 v3.7",
    page_icon="🚁"
)

st.title("🚁 多核无人机违建检测平台 v3.7")
st.caption("集成内核: DreamSim (切片版) | DINOv2 | SAM3 (Blackwell Optimized)")

# ==========================================
# 1. 侧边栏：算法核心选择
# ==========================================
st.sidebar.header("🧠 算法内核 (Core)")

algo_type = st.sidebar.radio(
    "选择检测模式",
    (
        "DreamSim (语义/感知) 🔥",
        # "DINOv2 Giant (切片/精度)",
        "SAM3 + Zero-DCE (暗光抠像) 🌑"
    ),
    index=0, # 默认选中 DreamSim
    help="DreamSim: 对比两图差异。\nSAM3+DCE: 调用独立计算节点执行暗光分割。"
)

st.sidebar.markdown("---")
st.sidebar.header("🛠️ 参数配置")

# --- 初始化全局变量 ---
script_name = ""
is_comparison_mode = True
sam_prompt = ""
use_dce = False
conf_thresh = 0.25

# 用于存储切片参数的变量 (给 DreamSim 用)
ds_crop = 224
ds_step = 0
ds_batch = 16
thresh = 0.3

# ==========================================
# 2. 根据选择配置参数
# ==========================================

if "SAM3" in algo_type:
    # === SAM3 跨容器模式 ===
    is_comparison_mode = False
    st.sidebar.info("🌑 模式: 跨容器调用 (sam3_fixed)")
    st.sidebar.markdown("---")

    # 核心参数
    sam_prompt = st.sidebar.text_input("提示词 (Text Prompt)", value="building", help="输入你想检测的物体")
    conf_thresh = st.sidebar.slider("置信度 (Conf)", 0.0, 1.0, 0.25, 0.05)

    # 增强参数
    st.sidebar.markdown("#### 图像增强")
    use_dce = st.sidebar.checkbox("开启 Zero-DCE (暗光增强)", value=True)

    # 后处理参数
    st.sidebar.markdown("#### 形态学处理")
    dilate_size = st.sidebar.slider("边缘膨胀 (Dilate)", 0, 10, 2)
    fill_holes = st.sidebar.checkbox("填充孔洞 (Fill Holes)", value=True)
    rect_fill = st.sidebar.checkbox("矩形修复 (Rect Fill)", value=False)
    bbox_pad = st.sidebar.number_input("框外扩 (Padding)", 0, 100, 0)

elif "DINOv2" in algo_type:
    # === DINOv2 模式 (保留原有逻辑) ===
    is_comparison_mode = True
    script_name = "main_dinov2_sliced.py" if "切片" in algo_type else "main_dinov2.py"
    thresh = st.sidebar.slider("敏感度阈值", 0.0, 1.0, 0.30, 0.01)

else:
    # === DreamSim 模式 (新增切片控制) ===
    is_comparison_mode = True
    script_name = "main_dreamsim.py"
    
    st.sidebar.info("🔥 当前内核: DreamSim (感知对比)")
    
    # 1. 阈值 (后端参数: --thresh)
    thresh = st.sidebar.slider("敏感度阈值 (Thresh)", 0.0, 1.0, 0.30, 0.01, help="越小越敏感，越大只看显著变化")
    
    # 2. 切片策略 (后端参数: --crop, --step, --batch)
    st.sidebar.markdown("#### 🚀 扫描策略 (Slicing)")
    ds_crop = st.sidebar.number_input("切片大小 (Crop)", value=224, step=32, help="切片窗口大小，对应参数 -c")
    ds_step = st.sidebar.number_input("步长 (Step, 0=自动)", value=0, step=32, help="滑动步长，对应参数 -s (0表示自动50%重叠)")
    ds_batch = st.sidebar.number_input("批次大小 (Batch)", value=16, step=4, help="显存越大可以开越大，对应参数 -b")

# ==========================================
# 3. 主界面：图片上传
# ==========================================
os.makedirs("temp_uploads", exist_ok=True)
t1_path = os.path.join("temp_uploads", "t1.jpg")
t2_path = os.path.join("temp_uploads", "t2.jpg")

col1, col2 = st.columns(2)

if is_comparison_mode:
    # --- 双图上传 (对比模式) ---
    with col1:
        f1 = st.file_uploader("基准图 (Reference)", key="t1")
        if f1:
            with open(t1_path, "wb") as f: f.write(f1.getbuffer())
            st.image(f1, use_column_width=True)
    with col2:
        f2 = st.file_uploader("现状图 (Current)", key="t2")
        if f2:
            with open(t2_path, "wb") as f: f.write(f2.getbuffer())
            st.image(f2, use_column_width=True)
    ready = f1 and f2

else:
    # --- 单图上传 (SAM3模式) ---
    with col1:
        f1 = st.file_uploader("待处理图片 (Input)", type=['jpg','jpeg','png','bmp'], key="sam_t1")
        if f1:
            with open(t1_path, "wb") as f: f.write(f1.getbuffer())
            st.image(f1, caption="原始输入", use_column_width=True)

    with col2:
        st.info("👈 上传图片后点击下方启动")
        if f1:
            st.success("✅ 图片已就绪")
            if use_dce: st.warning("✨ 将启用 Zero-DCE 暗光增强")
    ready = f1 and sam_prompt

st.markdown("---")

# ==========================================
# 4. 执行逻辑 (核心)
# ==========================================
if st.button("🚀 启动内核运算", type="primary", use_container_width=True):
    if not ready:
        st.error("❌ 请先上传图片并填写必要参数！")
    else:
        # -------------------------------------------------------
        # 分支 A: 本地对比模式 (DreamSim / DINO)
        # -------------------------------------------------------
        if is_comparison_mode:
            st.info(f"⏳ 调用本地内核: `{script_name}` ...")
            local_res_path = os.path.join("temp_uploads", "result.jpg")

            # 1. 基础命令
            cmd = [
                "python3", script_name,
                t1_path, t2_path, local_res_path,
                "--thresh", str(thresh)
            ]

            # 2. 如果是 DreamSim，注入前端设置的切片参数
            if "DreamSim" in algo_type:
                cmd.extend([
                    "--crop", str(int(ds_crop)),
                    "--step", str(int(ds_step)),
                    "--batch", str(int(ds_batch))
                ])
                # 调试用：打印生成的命令
                print(f"Executing: {' '.join(cmd)}") 

            with st.spinner('AI 正在计算差异 (如果是首次运行可能会下载模型)...'):
                res = subprocess.run(cmd, capture_output=True, text=True)

            # 3. 结果显示
            if res.returncode == 0 and os.path.exists(local_res_path):
                st.success("✅ 计算完成")
                
                # 结果展示区
                r_col1, r_col2 = st.columns(2)
                with r_col1:
                    # 如果后端生成了调试热力图，显示它
                    if os.path.exists("debug_raw_heatmap.png"):
                        # 强制重新加载，防止缓存
                        d_img = Image.open("debug_raw_heatmap.png")
                        st.image(d_img, caption="🔍 原始热力图 (Debug)", use_column_width=True)
                with r_col2:
                    res_img = Image.open(local_res_path)
                    st.image(res_img, caption="🎯 最终检测结果", use_column_width=True)
            else:
                st.error("❌ 运行出错")
                with st.expander("错误日志"): st.code(res.stderr)
                if res.stdout:
                    with st.expander("标准输出"): st.code(res.stdout)

        # -------------------------------------------------------
        # 分支 B: 跨容器 SAM3 模式 (Remote Docker Exec)
        # -------------------------------------------------------
        else:
            status_box = st.empty()
            status_box.info("⏳ [1/4] 正在初始化跨容器传输通道...")

            # --- 配置 ---
            target_container = "sam3_fixed"           # 目标容器名
            local_img_name = os.path.basename(t1_path)
            remote_input_dir = "/app/data"
            remote_output_dir = "/app/outputs"
            remote_input_path = f"{remote_input_dir}/{local_img_name}"

            try:
                # 1. 传输图片
                subprocess.run(["docker", "exec", target_container, "mkdir", "-p", remote_input_dir], check=False)
                subprocess.run(["docker", "exec", target_container, "mkdir", "-p", remote_output_dir], check=False)

                cp_cmd = ["docker", "cp", t1_path, f"{target_container}:{remote_input_path}"]
                subprocess.run(cp_cmd, check=True)

                status_box.info(f"⏳ [2/4] 正在 {target_container} 中执行推理 (Prompt: {sam_prompt})...")

                # 2. 组装命令
                exec_cmd = [
                    "docker", "exec",
                    "-w", "/app",             
                    target_container,
                    "python3", "inference.py",
                    "--input", remote_input_path,
                    "--output", remote_output_dir,
                    "--model", "/app/checkpoints/sam3.pt",
                    "--text", sam_prompt,
                    "--conf", str(conf_thresh),
                    "--dce-weights", "/app/checkpoints/Zero-DCE.pth",
                    "--dilate", str(dilate_size),
                    "--bbox-pad", str(bbox_pad)
                ]

                if not use_dce: exec_cmd.append("--skip-dce")
                if fill_holes: exec_cmd.append("--fill-holes")
                if rect_fill: exec_cmd.append("--rect-fill")

                # 3. 执行推理
                t0 = time.time()
                res = subprocess.run(exec_cmd, capture_output=True, text=True)
                duration = time.time() - t0

                with st.expander(f"📄 查看内核日志 (耗时 {duration:.2f}s)", expanded=(res.returncode!=0)):
                    if res.stdout: st.code(res.stdout, language="bash")
                    if res.stderr: st.error(res.stderr)

                if res.returncode == 0:
                    status_box.info("⏳ [3/4] 正在解析并取回结果...")

                    # 4. 解析与取回
                    match = re.search(r"结果已保存至:\s+(.+jpg)", res.stdout)

                    if match:
                        remote_result_path = match.group(1).strip()
                        local_result_name = f"result_{os.path.basename(remote_result_path)}"
                        local_result_path = os.path.join("temp_uploads", local_result_name)

                        cp_back_cmd = ["docker", "cp", f"{target_container}:{remote_result_path}", local_result_path]
                        subprocess.run(cp_back_cmd, check=True)

                        if os.path.exists(local_result_path):
                            status_box.success("✅ 处理完成！")
                            st.image(Image.open(local_result_path), caption=f"SAM3 识别结果 ({sam_prompt})", use_column_width=True)
                        else:
                            status_box.error("❌ 结果文件传输失败")
                    else:
                        status_box.error("❌ 无法解析结果路径")
                else:
                    status_box.error(f"❌ 推理核心执行失败 (Code: {res.returncode})")

            except subprocess.CalledProcessError as e:
                st.error(f"Docker 通信失败: {str(e)}")
            except Exception as e:
                st.error(f"系统未知错误: {str(e)}")

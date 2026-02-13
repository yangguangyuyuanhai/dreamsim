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
    page_title="多核违建检测平台 v3.8",
    page_icon="🚁"
)

st.title("🚁 多核无人机违建检测平台 v3.8")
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
    help="DreamSim: 对比两图差异。\nSAM3+DCE: 调用独立计算节点执行暗光分割（支持双图并集）。"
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
    # 💡 修改点 1: 开启双图模式，支持上传两张图进行并集处理
    is_comparison_mode = True
    st.sidebar.info("🌑 模式: 跨容器调用 (SAM3 Union)")
    st.sidebar.caption("提示：上传两张图可生成并集掩码，上传一张则单图处理。")
    st.sidebar.markdown("---")

    # 核心参数
    sam_prompt = st.sidebar.text_input("提示词 (Text Prompt)", value="building", help="输入你想检测的物体")
    conf_thresh = st.sidebar.slider("置信度 (Conf)", 0.0, 1.0, 0.25, 0.05)

    # 增强参数
    st.sidebar.markdown("#### 图像增强")
    use_dce = st.sidebar.checkbox("开启 Zero-DCE (暗光增强)", value=True)

    # 后处理参数
    st.sidebar.markdown("#### 形态学处理")
    # 💡 修改点 2: 将 Dilate (矩形核) 和 Padding 的最大值提升至 200
    dilate_size = st.sidebar.number_input("边缘膨胀 (Rect Kernel)", 0, 200, 2, help="形态学矩形核大小")
    fill_holes = st.sidebar.checkbox("填充孔洞 (Fill Holes)", value=True)
    rect_fill = st.sidebar.checkbox("矩形修复 (Rect Fill)", value=False)
    bbox_pad = st.sidebar.number_input("框外扩 (Padding)", 0, 200, 0, help="检测框向外扩张像素数")

elif "DINOv2" in algo_type:
    # === DINOv2 模式 (保留原有逻辑) ===
    is_comparison_mode = True
    script_name = "main_dinov2_sliced.py" if "切片" in algo_type else "main_dinov2.py"
    thresh = st.sidebar.slider("敏感度阈值", 0.0, 1.0, 0.30, 0.01)

else:
    # === DreamSim 模式 (切片控制) ===
    is_comparison_mode = True
    script_name = "main_dreamsim.py"

    st.sidebar.info("🔥 当前内核: DreamSim (感知对比)")
    thresh = st.sidebar.slider("敏感度阈值 (Thresh)", 0.0, 1.0, 0.30, 0.01)

    st.sidebar.markdown("#### 🚀 扫描策略 (Slicing)")
    ds_crop = st.sidebar.number_input("切片大小 (Crop)", value=224, step=32)
    ds_step = st.sidebar.number_input("步长 (Step, 0=自动)", value=0, step=32)
    ds_batch = st.sidebar.number_input("批次大小 (Batch)", value=16, step=4)

# ==========================================
# 3. 主界面：图片上传
# ==========================================
os.makedirs("temp_uploads", exist_ok=True)
t1_path = os.path.join("temp_uploads", "t1.jpg")
t2_path = os.path.join("temp_uploads", "t2.jpg")

col1, col2 = st.columns(2)

if is_comparison_mode:
    # --- 双图上传 ---
    with col1:
        f1 = st.file_uploader("图片 A (Ref/Input)", key="t1")
        if f1:
            with open(t1_path, "wb") as f: f.write(f1.getbuffer())
            st.image(f1, use_column_width=True)
    with col2:
        f2 = st.file_uploader("图片 B (Curr/Input)", key="t2")
        if f2:
            with open(t2_path, "wb") as f: f.write(f2.getbuffer())
            st.image(f2, use_column_width=True)

    # SAM3 模式下允许只传一张图，DreamSim 必须两张
    if "SAM3" in algo_type:
        ready = f1 is not None and sam_prompt
    else:
        ready = f1 and f2
else:
    # (此分支逻辑已部分合并到上方，但在非SAM3且非对比模式下保留作为兜底)
    ready = False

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
        if is_comparison_mode and "SAM3" not in algo_type:
            st.info(f"⏳ 调用本地内核: `{script_name}` ...")
            local_res_path = os.path.join("temp_uploads", "result.jpg")

            cmd = [
                "python3", script_name,
                t1_path, t2_path, local_res_path,
                "--thresh", str(thresh)
            ]

            if "DreamSim" in algo_type:
                cmd.extend([
                    "--crop", str(int(ds_crop)),
                    "--step", str(int(ds_step)),
                    "--batch", str(int(ds_batch))
                ])

            with st.spinner('AI 正在计算差异...'):
                res = subprocess.run(cmd, capture_output=True, text=True)

            if res.returncode == 0 and os.path.exists(local_res_path):
                st.success("✅ 计算完成")
                r_col1, r_col2 = st.columns(2)
                
                # ==========================================================
                # 🔥 [前端展示逻辑更新] 适配后端新生成的 _clean.jpg
                # ==========================================================
                
                # 1. 构造“纯净版”结果的文件名 (temp_uploads/result_clean.jpg)
                dir_name = os.path.dirname(local_res_path)
                base_name = os.path.basename(local_res_path)
                name_part, ext_part = os.path.splitext(base_name)
                clean_filename = f"{name_part}_clean{ext_part}"
                clean_res_path = os.path.join(dir_name, clean_filename)

                # 2. 左侧展示：纯净版 (原图+红框)
                with r_col1:
                    if os.path.exists(clean_res_path):
                        d_img = Image.open(clean_res_path)
                        st.image(d_img, caption="🟥 检测详情 (纯净版: 原图+红框)", use_column_width=True)
                    else:
                        st.warning("⚠️ 未检测到纯净结果图 (result_clean.jpg)")
                
                # 3. 右侧展示：分析版 (热力图+红框)
                with r_col2:
                    res_img = Image.open(local_res_path)
                    st.image(res_img, caption="🎯 最终检测结果 (分析版: 热力图+红框)", use_column_width=True)
                
                # ==========================================================
                
            else:
                st.error("❌ 运行出错")
                with st.expander("错误日志"): st.code(res.stderr)

        # -------------------------------------------------------
        # 分支 B: 跨容器 SAM3 模式 (Remote Docker Exec)
        # -------------------------------------------------------
        else:
            status_box = st.empty()
            status_box.info("⏳ [1/4] 正在初始化跨容器传输通道...")

            # --- 配置 ---
            target_container = "sam3_fixed"
            remote_input_dir = "/app/data"
            remote_output_dir = "/app/outputs"

            # 💡 修改点 3: 收集所有有效输入的图片路径
            input_files = []
            if f1: input_files.append(t1_path)
            if f2: input_files.append(t2_path)

            try:
                # 1. 批量传输图片
                subprocess.run(["docker", "exec", target_container, "mkdir", "-p", remote_input_dir], check=False)
                subprocess.run(["docker", "exec", target_container, "mkdir", "-p", remote_output_dir], check=False)

                remote_paths = []
                for loc_path in input_files:
                    fname = os.path.basename(loc_path)
                    rem_path = f"{remote_input_dir}/{fname}"
                    remote_paths.append(rem_path)

                    cp_cmd = ["docker", "cp", loc_path, f"{target_container}:{rem_path}"]
                    subprocess.run(cp_cmd, check=True)

                status_box.info(f"⏳ [2/4] 正在 {target_container} 中执行推理 (Prompt: {sam_prompt})...")

                # 2. 组装命令 (支持多图输入)
                exec_cmd = [
                    "docker", "exec",
                    "-w", "/app",
                    target_container,
                    "python3", "inference.py",
                    "--input" # 紧跟多个路径
                ] + remote_paths + [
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

                    # 💡 修改点 4: 批量取回结果
                    # 后端保存格式为 result_{filename}.jpg
                    results_found = False
                    res_col1, res_col2 = st.columns(2)

                    for idx, loc_path in enumerate(input_files):
                        fname = os.path.basename(loc_path) # t1.jpg
                        # 后端生成 result_t1.jpg
                        res_fname = f"result_{os.path.splitext(fname)[0]}.jpg"
                        remote_res_path = f"{remote_output_dir}/{res_fname}"
                        local_res_path = os.path.join("temp_uploads", res_fname)

                        # 取回
                        try:
                            cp_back = ["docker", "cp", f"{target_container}:{remote_res_path}", local_res_path]
                            subprocess.run(cp_back, check=True)

                            if os.path.exists(local_res_path):
                                results_found = True
                                # 动态显示在对应的列中
                                target_col = res_col1 if idx == 0 else res_col2
                                with target_col:
                                    st.image(Image.open(local_res_path), caption=f"结果 {idx+1} (Union Mask)", use_column_width=True)
                        except:
                            pass

                    if results_found:
                        status_box.success("✅ 处理完成！")
                    else:
                        status_box.error("❌ 未能取回结果文件，请检查日志。")
                else:
                    status_box.error(f"❌ 推理核心执行失败 (Code: {res.returncode})")

            except subprocess.CalledProcessError as e:
                st.error(f"Docker 通信失败: {str(e)}")
            except Exception as e:
                st.error(f"系统未知错误: {str(e)}")

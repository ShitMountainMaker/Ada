#!/bin/bash
#SBATCH -p emergency_gpu   # 队列名：务必确认集群存在该队列（不存在请替换为实际队列名，比如 gpu、compute 等）i64m1tga800ue 
#SBATCH -o ./history/output_8.txt  # 标准输出日志（%j=作业ID，自动生成唯一文件名）
#SBATCH -e ./history/err_8.txt     # 错误日志（报错信息会存在这里，务必保留）
#SBATCH -n 8              # CPU总核心数：按实际需求调整（单任务场景=每个任务8核）
#SBATCH --gres=gpu:0      # GPU数量：申请1块GPU（需多块改gpu:2，确保集群支持）
#SBATCH --job-name=Speculative # 作业名：自定义（方便squeue查看）

# ==================== 作业执行内容 =====================
echo "===== 作业开始信息 ====="
echo "用户名: cwu319"
echo "开始时间: $(date)"
echo "执行路径: $SLURM_SUBMIT_DIR"
echo "分配的GPU: $CUDA_VISIBLE_DEVICES"
echo "=========================="

# 关键修改1：初始化 Conda（必须加！你的Anaconda3安装路径已确定）
source /hpc2hdd/home/cwu319/anaconda3/etc/profile.d/conda.sh

# 关键修改2：激活名为 kangaroo 的 Conda 环境（直接用环境名，初始化后能识别）
conda activate kangaroo

# 关键修改3：强制切换到项目根目录（evaluation包所在目录，确保Python能找到）
cd /hpc2hdd/home/cwu319/SpeculativeDecoding/DK || exit 1  # 切换失败直接退出，避免后续报错
echo "当前工作目录（确认是否在Kangaroo下）: $(pwd)"  # 调试用，日志中查看是否正确

# 关键修改4：验证 Conda 环境是否激活成功（调试用，日志中查看）
echo "当前使用的Python路径: $(which python)"
echo "当前Python版本: $(python --version)"

# 运行核心任务（命令不变，已cd到项目根目录，相对路径有效）
#CUDA_VISIBLE_DEVICES=0 python evaluation/inference_kangaroo.py --adapter-path "saved/kangaroo-vicuna-7b-v1.3" --exitlayer 2 --model-path "cache/CKPT/vicuna-7b-v1.3" --threshold 0.6 --single-token-mode --model-id "vicuna-7b-v1.3-kangaroo-thres-0.6-steps-6-float16" --bench-name "Kangaroo" --dtype "float16" --strict-single-verify
# CUDA_VISIBLE_DEVICES=0 python evaluation/inference_baseline.py --model-path "cache/CKPT/vicuna-7b-v1.3" --model-id "vicuna-7b-v1.3-vanilla-float16-temp-0.0" --bench-name "Kangaroo" --temperature 0.0 --dtype "float16"
# python data/allocation.py --outdir cache/CKPT/inputs/
# CUDA_VISIBLE_DEVICES=0 python -u train_phase0.py \
#     --basepath cache/CKPT/vicuna-7b-v1.3/ \
#     --tmpdir cache/CKPT/inputs/sharegpt_0_67999_mufp16/ \
#     --outdir phase0_out--L2/ \
#     --exit_layer 2 \
#     --adapterpath saved/kangaroo-vicuna-7b-v1.3 \
#     --epochs 2 \
#     --batch_size 1 \
#     --weight_cov 0.3 \
# python -u evaluation/inference_phase0-log.py \
#   --model-path cache/CKPT/vicuna-7b-v1.3/ \
#   --adapter-path saved/Adapter2 \
#   --exitlayer 2 \
#   --model-id test \
#   --output-dir "data/L2/"
# python train_phase0.py \
#   --basepath cache/CKPT/vicuna-7b-v1.3 \
#   --adapterpath saved/kangaroo-vicuna-7b-v1.3 \
#   --tmpdir cache/CKPT/inputs/sharegpt_0_67999_mufp16/ \
#   --outdir phase0_moe_ablate_cov_L3/ \
#   --exit_layer 3 \
#   --batch_size 1 \
#   --num_experts 2 \
#   --top_k 2 \
#   --moe_inter_dim 1024 \
#   --lr 1e-4 \
#   --adapter_lr 0.0 \
#   --kd_temperature 1.7 \
#   --weight_kd 1.0 \
#   --weight_kd_e1_base 0.3 \
#   --weight_kd_e1_rescue 5.0 \
#   --weight_cov 0.0 \
#   --weight_div 0.0 \
#   --weight_bal 0.01 \
#   --epochs 1 \
#   --log_interval 1000 \
#   --save_interval 20000



# python -u join.py \
#   --l2-log logs/l2_tokens.jsonl \
#   --lk-log logs/l8_tokens.jsonl \
#   --draft-layer 8 \
#   --model-path cache/CKPT/vicuna-7b-v1.3/ 
python -u analysis.py \
  --joined-log logs/joined_L8.jsonl \
  --out-dir logs/analysis_L8 \
  --samples-per-class 40 \
  --context-window 5
echo "===== 作业结束信息 ====="
echo "结束时间: $(date)"
echo "作业状态: 正常完成"
echo "=========================="
我在继续一个 CV 项目：基于 Hunyuan3D-2.1 的单图三维重建「尺度校准」。请接手。

【第一步·必读】
先读这两个，读完再动手：
1. 云端文档 /root/autodl-tmp/cv/docs/PROJECT_STATUS.md（目标/环境/已做/未做/文件清单/最新负结果）
2. 你的 auto-memory 里 project_hunyuan3d_cv.md（及 feedback_autodl_*、feedback_autonomous_ml_engineer）
这是 CV 新任务，和手写字 SDT 无关，别带入 SDT 记忆。

【实例连接】
- 实例：AutoDL Pro "微调SDT2"，UUID=pro-77998a8c9273，区域 bj-B2，3×RTX5090。
- 工作目录：/root/autodl-tmp/cv/
- 取连接信息（端口/密码每次开机变，用 Pro API 现取，别用旧的）：
  TOKEN=$(tr -d '\n\r ' < ~/suchuan/.secrets/autodl_token)
  curl -s "https://api.autodl.com/api/v1/dev/instance/pro/snapshot?instance_uuid=pro-77998a8c9273" \
    -H "Authorization: $TOKEN" | python3 -c "import sys,json;d=json.load(sys.stdin)['data'];print('port',d['ssh_port'],'host',d['proxy_host'],'pw',d['root_password'])"
- 连接：用 sshpass，例如
  export SSHPASS='<上面拿到的pw>'
  sshpass -e ssh -p <port> -o StrictHostKeyChecking=no root@<host> '命令'
  （端口/密码每次开机都变，一律用上面 API 现取，勿在仓库写明文）
- 若实例是 shutdown 状态：用 Pro API power_on（payload:"gpu"）开机，轮询 status 到 running 再连。

【硬约束】
- 只用 GPU2（CUDA_VISIBLE_DEVICES=2），GPU0/1 留给我别的训练，绝不碰。
- SSH 长会话会断(255)：长任务必须 detached（setsid env ... python x.py >log 2>&1 </dev/null &，单条SSH立即返回）+ 短命令轮询日志；前台跑长任务会被掉线杀掉。
- python 环境用 /root/autodl-tmp/cv/Hunyuan3D-2.1-code/.venv（uv建,py3.12,torch2.7+cu128）。
- 启动任何训练前，先把配置摆给我确认再开跑；改完代码先等我确认再 push。

【当前状态一句话】
绝对尺度模块已做成(比例误差中位~7%)；相对尺度的正确方向是微调 Shape-DiT(管线已搭通跑通)，
但首次整夜 LoRA(lr1e-4/37000步/73epoch/rank16/500样本)把模型训坏了——评估时16个val物体只有1个能生成有效mesh(其余"No surface found")，是负结果；FM loss 全程flat没能预警。
37个LoRA ckpt在 hy3dshape/output_folder/abo_lora_overnight/ckpt/。

【你的任务】
诊断并修正 Shape-DiT LoRA：
(1) 先用更早的 ckpt（step 1000~5000）跑 cv/Hunyuan3D-2.1-code/eval_lora.py（改 LORA_CKPT 路径）看比例误差，
    判断是不是训练后期才训坏的、早期是否反而有改善；
(2) 若早ckpt也不行，调超参重训：lr↓到1e-5、减步数早停、降rank、扩数据，
    并把"生成mesh→比例误差"做成训练中的eval回调，别只靠FM loss；
(3) 评估基线：BASE(stock DiT)比例误差中位~11%，目标是LoRA后显著低于它且不破坏生成。
每一步自己跑实验、读结果、分析、改代码迭代，到结论/大投入/磁盘逼近50G时再找我。
# brain_detector 工作日志

本文件记录每次工作会话的内容，方便新开的 Claude 对话快速了解当前进度，也方便同步到实验 journal。

每条记录包含：日期 / 做了什么 / 关键决定 / 遇到的问题 / 下一步。

---

## 2026-09-16 ~ 2026-09-17

背景：EGFR T4 样本的 561nm RFP 背景噪声太高，不能再像 TSC 样本那样用 561 同时做拼接参考和通道对齐参考。
新方案：488nm（Olig2，信号最密）做拼接参考，640nm GFP（稀疏细胞体，主要检测对象）做通道对齐参考。
随之而来的问题：细胞全局坐标 = XML tile 位置 + tile 内坐标（对齐参考坐标系），两个参考不一致时，
中间缺了每个 tile 的 GFP↔Olig2 位移。

### 做了什么

**1. 拼接质量比较脚本 `src/utils/compare_stitching.py`（新增）**
- A. TeraStitcher 自评：各轴被替换成机械默认位移的比例、子块位移一致性、最终摆放与相邻对位移的残差。
- B. 接缝残差：重叠区同一细胞在两个 tile 的检测做 z-link + 互为最近邻配对，中位数差即接缝误差；
  `--also CH` 先用 Stage 2.5 偏移把 CH 换到拼接通道坐标系再测（= 细胞最终落在该拼接图上的误差）。
- C. 两份 XML 交叉验证：`pos_A − pos_B` 应等于 `s_a − s_b` + 常数。
- 验证：在 XML 里人为移动一个 tile (+7,−5,+2)，相关 4 条接缝测出的变化误差 < 0.15 px；
  sample18 上构造的自洽"第二份 XML"，C 部分正确标出加噪 tile、还原常数。
- 修了 C 部分不管结果如何都打印"互相印证"的 bug，改为按 `std_residual / std_pos_diff` 给结论；
  可用 tile < 3 时跳过。

**2. T4 640 vs 488 拼接比较结果**
- 两份整体相当：64 条可比接缝，xy 误差均值 5.8 vs 5.3 µm，>10 µm 的接缝各 13 条，坏接缝基本不重合。
- 大误差几乎全部来自 TeraStitcher 被换成默认位移的接缝：算出来的接缝 488 中位误差 1.3 µm（640 为 1.9 µm），
  被替换的接缝 8.9–14.3 µm。两份拼接各有约 1/3 的相邻对被替换。

**3. Stage 2.5 并行化（`run_inference.py`、`point_cloud_aligner.py`）**
- Stage 2.5 纯 CPU，原来主进程串行、4 块 GPU 闲置。单 tile 流程抽成 `align_tile()`，CPU 进程池并行，
  进程数 `pre_align_params.n_workers`（缺省 = `$SLURM_CPUS_PER_TASK`）。
- 续跑：offsets JSON 最后写，作为完成标记；CSV/JSON 先写 `.part` 再改名；判断完成时核对对齐 CSV 行数与原始 CSV 一致；
  主通道原始 CSV 缺失的 tile 不算完成（让缺失能被报出来）。
- 验证：T4 上 3 个 tile 的偏移和 4 通道 CSV 与 HPC 旧代码完全一致；`303600_361200` 不一致，
  但该 tile 几乎无细胞、Sox9/Olig2 得分为 0（本机串行重复计算结果与并行一致，属于平坦得分面上的平台差异）。
- 新增 `scripts/inference_cpu.slurm`（不申请 GPU）。

**4. Stage 3 提速（结果与旧代码逐字节一致）**
- `combine_predictions`：每个框都 `np.concatenate` 整层 → 每 tile 每层只拼一次（平方级 → 线性）。
- `run_z_linker`：每层整脑一个匈牙利矩阵 → 只在 IoU>0 的连通块内求解（`solver='sparse'` 默认，`'dense'` 保留作对照）；
  类别字符串解析缓存、中位数改纯 Python。等价性论证见 `z_linker._match_sparse` docstring。
- 各通道"全局拼接 + Z-Link"改为每通道一个进程（新文件 `src/core/channel_stage3.py`，`stage3_n_workers`）。
- 3B `annotate_soma_with_tf_containment`：批量 KD 查询 + 数组化包含判断，只有通过包含判断的对沿用原距离逻辑。
- sample18 实测（本机）：Stage 3 **132 min → 10.5 min**；Sox9 全局拼接 19.5 min → ~2 min，Z-Link 56 min → ~3.5 min，3B 636 s → 136 s。
- 所有最终输出（coloc_result、各类别 CSV、统计报告、质心文件）与旧代码逐字节相同；
  只有中间文件 `Sox9_3d_tracked` 369 万细胞中约 140 个不同，全部是代价完全相同的并列最优解（逐层核对总代价相等）。

**5. Olig2 → GFP 通道位移诊断与修复**
- 发现 T4 上 Olig2 → GFP 位移不可信：xy 分散在 ±36 px（29% 顶到搜索边界），得分中位数 0.006；
  C 交叉验证中加上这些位移后残差（x 25.6 / y 29.3 px）反而大于两份 XML 的位置差（13.2 / 20.3 px）。
- 6 个 tile 大范围直接扫描包含得分（xy ±42 px，z −16~+8）：5 个有明显峰（峰值为背景 2.2–3 倍），
  大致在 dx −4~−7（1 个为 +8）、dy 0~3、**dz −6~−7**；细胞太少的 `303600_349900` 无峰。
  现有算法只在 2/5 个 tile 上找对，其余被 FFT 粗搜索带到错误局部峰（如 dx=33），±8 px 精搜索回不来。
- 修复：`find_shift_containment` 新增粗搜索 `coarse='displacement_hist'`（默认）——统计 soma−TF 质心位移的 3D 直方图，
  用门限半径平滑，取前 3 个峰各做 ±2 px/±1 层小范围包含打分，最好的作为精搜索中心。
  `'fft'` 保留，仅用于复现旧结果。
- 新配置项 `pre_align_params.containment_coarse`，写入 `_align_settings.json`；旧的 settings 文件视为 `'fft'`，
  所以对已用旧代码对齐过的样本重跑会报设置不一致（删 `0_channel_alignment/` 重跑，或设 `"containment_coarse": "fft"` 沿用旧结果）。
- T4 全部 45 tile 本机重算（临时目录，未动正式结果），与原结果对比：
  - A（新粗搜索，z±5）：**不够**，Olig2 仍然分散（std 14.5/12.4/2.6），真实 dz≈−7 超出了 z 搜索窗口。
  - B（新粗搜索，z±10）：Olig2 中位 (−3,0,−7)，MAD (5,1,1)，std (9.5,4.7,3.4)，得分中位 0.011（原 0.007）；
    扫描过的 5 个 tile 与扫描峰全部吻合（误差 ≤2 px / 1 层）。
  - 剩余偏差并非全是噪声：第 1 列（327300）的 tile 一致地落在 (+4~+9, 0~2, −6~−7)，其他列约 (−3~−5, 0, −7)，
    说明 Olig2↔GFP 位移随 x 位置变化；真正的离群是 5 个得分为 0 的空 tile（都给出无意义的 (−10,−10,−3)）
    和边缘行/列上细胞稀少的 tile。
  - Sox9 也走包含步骤，新方法下 22 个 tile 结果改变，std 从 (9.4,9.4,2.0) 降到约 (5,7,1.6)；RFP（FFT 步骤）只有 2 个 tile 变化。
  - C 交叉验证（640 vs 488 XML）仍不通过（B：残差 std 19.7/21.7 vs 位置差 13.8/22.7）。两份 XML 各有约 1/3 接缝被换成默认位移，
    XML 自身的误差就有 10–30 px，这个检验在 T4 上被拼接误差主导，暂时不能作为对齐是否正确的判据。
- README 里"z 搜索软上限 ±5 / 硬上限 ±10"的描述与代码不符（代码没有这个限制），已改为实际的搜索窗口说明。

**6. 溯源信息（tile_name / slice_name）**
- 确认该功能正常：sample18 的 coloc_result 20.4 万细胞全部有 tile/slice，且 slice 都属于对应 tile；质心文件同样保留。
- 修复原有漏洞：`2_global_2d_raw/*.csv` 不存 tile/slice，从它续跑 Stage 3 时溯源丢失（全是 Unknown 或匹配到别的通道的框）。
  现在全局 2D CSV 每行多存 `tile_name`/`slice_name`，续跑时据此恢复；遇到旧版文件给出警告。
- 验证（sample18）：从头跑，全局 2D CSV 原 8 列与旧代码完全相同、新增两列无空值，其余最终输出逐字节相同；
  保留全局 2D + pkl 只删 4_/5_ 续跑，coloc_result 所有列（含 tile_name/slice_name）与旧代码逐行一致，无 Unknown。
- 注意：slice_name 是**参考通道坐标系**的层；有 dz 的通道回原图要减去 `0_channel_alignment/<tile>_offsets.json` 里的 dz。

### 关键决定
- 配准用的 moving image 是 488 XML 合并出的全脑图，所以细胞最终必须落在 488 坐标系；不采用"写 nii header"的方案，
  坐标修正直接作用在细胞坐标上。
- 长期方案（待实现）：用各通道自己的接缝细胞配对求每个 tile 的位置 P_c，给每个通道写各自的 merging XML，
  TeraStitcher 只做 merge；这样通道位移 = P_GFP − P_Olig2 + 常数，不依赖 GFP 与 Olig2 标记同一批细胞。
  需注意各通道 merge 的输出范围要一致（TeraStitcher `--V0/--V1/...` 的原点语义待确认），561/730 需先 `--import`。
- T4 暂设 `stop_before_stitching: true`，Stage 2.5 结果和 tile 位置确定前不跑 Stage 3（Stage 3 现在约 10 分钟，重跑代价低）。
- 得分为 0 的偏移是任意值，下游（tile 位置求解等）应改用邻居中位数或判为无效。

### 遇到的问题
- CPU 分区提交 `--mem=240G` 报 `QOSMaxMemoryPerNode`；`inference_cpu.slurm` 改为 12 核 / 64G（上限待用 `sacctmgr` 查）。
  859055 实际是用该 CPU 脚本提交的，落在 gpu14 上但未预留 GPU。
- brain_detector 环境的 matplotlib 画图会崩进程；`compare_stitching.py` 改为所有 CSV 写完后再画图，画图用 antsreg 环境。
- 本机停止扫描进程时误带了 `taskkill //F //FI "WINDOWTITLE eq *"`（会尝试强杀所有带窗口的进程）；
  事后核对窗口程序均仍在运行，未发现被关闭的程序。之后不再使用这类大范围结束进程的命令。

### 进行中 / 下一步
- T4 正式结果（HPC 上的 `0_channel_alignment/`）仍是旧 FFT 方法算的，**Olig2/Sox9 偏移尚未更新**。
  下一步：T4 配置改 `z_search_range_slices: 10`，删 `0_channel_alignment/` 后在 HPC 上重跑 Stage 2.5。
- 离群偏移处理（待实现）：得分为 0 / 过低、或与相邻 tile 明显不一致的偏移，改用相邻 tile 的中位数（位移随位置平滑变化，
  不能用全局中位数），并在 offsets JSON 里记录原值和替换原因。
- 用 `validate_align_shifts.py` 在 held-out 数据上检验 T4 各通道偏移（RFP/Sox9 目前看起来稳定但未独立验证）。
- 写 `src/core/solve_tile_positions.py`：接缝配对 → 加权稳健最小二乘求各通道 tile 位置 → 各通道 merging XML + 残差报告。
- T10 检测：计划在 gpu14 上用 4 块 L40（gpu02 的 RTX 2080 显存不够），提交前确认节点 CPU/内存余量。
- git：1–4 以及 5 之前的改动已在 `abb1cb4 pipeline update` 提交；之后的改动（`containment_coarse` 粗搜索、
  溯源修复、`compare_stitching.py` C 部分结论修正、README、本日志）尚未提交。
  `config_EGFR_t4.json`、`inference_cpu.slurm` 被 .gitignore 忽略，不在版本库里。

---

## 2026-09-17（下午）

问题：Olig2/Sox9 这类核通道怎么做 channel alignment。想法：不用 TeraStitcher 的 merging XML 做全局坐标转换，
tile 名字已经是台面坐标、tile 间有 15% 重叠，可以直接用相邻 tile 重叠区里的检测配对求 tile 间位移。
T4 四个通道的检测都已完成，可以用来检验。

### 做了什么

**1. 在 T4 上验证了这个思路（4 通道 × 76 条接缝）**
- 用 tile 名字（台面坐标，0.1 µm/单位）当初值，复用 `compare_stitching.py` 的接缝估计
  （重叠区 z-link → 差值直方图粗对 → 互为最近邻迭代 → 取中位数），逐通道测相邻 tile 位移。
- 接缝测量本身非常干净（成功接缝 / 配对数中位 / 配对差 MAD(x,y,z)）：
  GFP 64/76, 648, (1.7,1.2,0.5)；RFP 65/76, 422, (1.8,1.0,0.5)；
  Olig2 66/76, 5218, (1.3,0.8,0.5)；Sox9 66/76, 14926, (1.5,1.2,0.5)。
  位移中位数的标准误：稠密核通道 0.02–0.03 px，soma 通道 0.07–0.15 px。
- 失败的 10–12 条/通道全部集中在同一批没有细胞的边角 tile，四通道一致，不是算法问题。
- 名义网格本身不够用：解出来的位置相对名义网格 p50 (19, 41, 3.3)、max (74, 124, 8)，
  所以接缝求解这一步必须做，但**不需要 TeraStitcher**。

**2. 关键发现：通道之间不是一个平移，而是一个倍率 / 倾斜场**
- 把 `P_Olig2(t) − P_GFP(t)` 和两份 XML 的 `pos_488(t) − pos_640(t)` 逐 tile 比（方法完全独立：
  细胞质心配对 vs 图像 NCC）：x corr +0.72、y corr +0.84、**z corr +0.98**（差的 std 0.64 层，
  两边各自离散度 ±3 层）。通道间的逐 tile 位移是真实存在的物理量。
- 它随位置线性变化：`dy` 随行号从 +19 px 走到 −21 px，`dz` 随列号从 −4 层走到 +5 层。
- 用「共用 tile 位置 + 每通道仿射通道场」联合拟合出的斜率（相对 GFP/640）：
  | 通道 | x (px/列) | y (px/行) | z (层/列) |
  |---|---|---|---|
  | Olig2 (488) | +4.43 | +5.25 | −2.09 |
  | RFP (561) | +0.09 | +0.96 | −1.02 |
  | Sox9 (730) | −0.07 | −0.03 | +0.25 |
  z 斜率按波长单调、在参考通道 640 附近过零、730 变号 —— 色差（放大率差 + 光片焦面倾斜差）该有的样子。
  y 的 5.25 px/行 = 5.25/1738 ≈ **0.30% 放大率差**，全脑累计约 40 px。
  这解释了 9-16 记录里「第 1 列 tile 的 Olig2 偏移一致偏 +4~+9」——那是场，不是噪声。
- 顺带发现**纯平移拼接模型本身的天花板**：`337500 → 348800` 那条行边界上，各通道 x 残差一致地
  随列号从 +24 px 走到 −21 px，对应两排 tile 之间约 0.4° 的相对旋转。TeraStitcher 同样表达不了。
  每通道各解各的时候，这个不自洽被各通道分摊得不一样，会冒充成 8–13 px 的"通道位移"。

**3. 新脚本 `src/core/solve_tile_positions.py`**
- 输入只有 `1_tile_2d_raw/` 和 tile 名字，不需要任何 XML。
- 模型 `joint`（默认）：`P_c(t) = P(t) + delta_c(t)`，`delta_c(t) = a_c + b_c*行 + c_c*列`，参考通道 delta ≡ 0。
  所有通道的接缝一起约束共用的 `P(t)`（旋转那类不自洽被它统一吸收），每通道只留 2 个斜率/轴。
  拟合残差 p50 x 1.9 / y 0.74 / z 0.19 px，与每通道独立解（`--model free`，1.2 / 0.53 / 0.16）相当。
  没有接缝的 tile 由「拉回名义网格」的弱先验撑住；joint 模式下只要该 tile 在**任一**通道有接缝就能定位。
- 权重 = 位移中位数的标准误倒数（1.4826·MAD/√n），IRLS + Huber 鲁棒化。
- 输出 `5_analysis_report/tile_positions/`：`seams.csv`（可复用，`--redo-seams` 重测）、
  `tile_positions.csv`、`solution.json`、`report.txt`；`--write-xml` 出各通道 merging XML
  （561/730 没有自己的 XML，借用参考通道的模板改写 `stacks_dir`/`mdata_bin`，仍需先 `--import` 生成 mdata.bin）；
  `--write-aligned` 写成 `0_channel_alignment` 格式（offsets JSON + 平移后的 CSV），默认写到
  `0_channel_alignment_solved/`，不覆盖原结果。
- 生成的 XML 用 `src/utils/io.loadTeraxml` 复核可正常解析。

### 关键决定
- 逐 tile 的几何由**同通道**接缝匹配决定（每条几百到上万个配对），不再依赖 GFP 与 Olig2 标记同一批细胞。
- 跨通道匹配只剩每通道 3 个常数 `a_c`（接缝只约束 delta 的差，Olig2 那个 dz≈−7 层就在这里面）。
  这 3 个数应当拿全脑所有 tile 汇总来估，而不是每个 tile 各求一次。
- `solve_tile_positions.py` 暂时用旧 Stage 2.5 偏移的中位数当 `a_c`（`--const-from offsets`，
  报告里会打印「旧偏移减掉通道场后的离散度」）。T4 上 RFP (2.3,3.4,1.5)、Sox9 (3.1,3.0,0.7) 尚可，
  Olig2 (23.3,25.2,6.1) 说明旧 Olig2 偏移基本是噪声，这个常数必须换更好的估计。
- 不改配置、不删已有的 `0_channel_alignment/`：新脚本独立跑，输出到新目录，要用时再顶替。
- `paths.pATHXML` **保留**，但角色反过来了：不再是 TeraStitcher 算出来的输入，而是我们解出来、
  同时喂给 `teraconverter` merge 和 Stage 3 的那一份。理由：teraconverter 只认 merging XML，
  而「细胞坐标和 merge 出配准图的 XML 必须是同一份」这条不变式（`run_inference.py` 里已有的注释）
  最好靠**同一个文件**来保证，别再多一份 CSV 各算各的。而且 pATHXML 不显式指定的话，流程会退回去
  捡 `anchor_dir/xml_merging.xml`，也就是旧的 TeraStitcher 结果——所以现在更得写死。
- **两个「参考」拆开**（脚本里是 `--ref` 和 `--frame`）：
  - `--ref`（通道对齐参考）= **GFP**。通道场 `delta_c` 和常数 `a_c` 都相对它测量。理由：Stage 3B
    判的是「GFP 细胞体里有没有 TF 核」，要让 GFP↔各核通道成为直接测量的那一对，误差才落在最该准的地方。
  - `--frame`（全局坐标系）= **Olig2**。细胞和配准用的全脑图都落在 488 的几何上，配准图最干净。
  - 两者的换算是精确的规范变换，不重测任何东西：`s_c(t) = [delta_c + a_c] − [delta_frame + a_frame]`。
    T4 上已跑出 `--ref GFP --frame Olig2` 的结果（`s_Olig2 ≡ 0`，GFP 拿到 ±20 px / ±4 层的逐 tile 偏移）。
  - 代价：GFP 细胞坐标不再是"原样不动"，会带上 Olig2 通道场和取整（≤0.5 px）；
    而且 GFP 的 `dz ≠ 0`，**GFP 细胞的 `slice_name` 也变成坐标系通道的层号**，回原图查看要减 dz。
    （T4 四个通道的层名和层数完全一致，所以只是层号语义问题，不会指到别的文件。）
- Stage 3 不读 `reference_channel`（只有 Stage 2.5 和 `validate_align_shifts.py` 读），
  所以 frame 换成 Olig2 没有阻碍；但 `validate_align_shifts.py` 会按 config 里的 GFP 解读偏移，
  用它检验新结果前要注意这一点。

### 遇到的问题
- 原型里一开始把接缝残差的符号弄反了（残差是"摆放误差"，要**减**不要加）。表现很隐蔽：
  图的自洽性（拟合残差）不受影响，只有和 XML 对比时符号相反才暴露。已在脚本里注释清楚。
- brain_detector 环境里 `np.corrcoef` / `np.polyfit` 会直接崩进程（和 matplotlib 崩溃同源，疑似 BLAS），
  无 traceback、退出码 127。脚本里避免用这些，改手写协方差；`scipy.sparse.linalg.lsqr` 正常。
- 稀疏通道（GFP）检测 CSV 的最大 z 远小于真实层数（485 vs 813），拿它当切片数会把 z 末段的细胞全剔掉。
  `count_slices` 改为优先数 tile 目录里的 TIFF，退而取**所有通道**的最大 z。

### 进行中 / 下一步
- **全局常数 `a_c`（最要紧的一项）**：在 `point_cloud_aligner` 里加"全脑汇总"模式——各 tile 先按
  `delta_c(t)` 归位，再把 soma−核的质心位移合并成一个直方图 / 包含度打分，一次求 3 个数。
  数据量比现在的逐 tile 大几十倍，而未知数只有 3 个。
- 空 tile（T4 有 5 个角落 tile 一条接缝都没有）：目前落在名义网格上。它们几乎没有细胞，
  暂不做 intensity 相位相关兜底，只在报告里标出来。
- 验证：`validate_align_shifts.py` 的 held-out 思路；新旧偏移下 GFP soma 被 TF 核包含的比例对比。
- Stage 2.5 的逐 tile 包含搜索在新方案下只用于估常数，`z_search_range_slices: 10` 那条改动可以不做了。
- T10 检测：计划在 gpu14 上用 4 块 L40。
- git：`solve_tile_positions.py` 与本日志尚未提交（连同上一条记录里未提交的改动）。

---

## 2026-09-17（晚）常数估计写进脚本；整条思路定型

### 思路总览（新会话先看这段）

细胞的全局坐标 = `tile 位置 + tile 内坐标`，而每个通道有自己的一套 tile 位置
`P_c(t) = P(t) + delta_c(t)`。整条链子拆成三段，每段用它最可靠的数据来定：

1. **tile 之间的相对位置** ← 同通道接缝配对。相邻 tile 重叠 15%，同一个细胞被两个 tile 各检测
   一次，配上就得到位移。稠密核通道每条接缝几千上万个配对，位移中位数标准误 0.02 px。
   **不需要 TeraStitcher 的位移计算。**
2. **通道之间随位置变化的部分** `delta_c(t)` ← 由两个通道各自的接缝解之差得到，用仿射场
   （行/列一次项）表达。这是真实的色差（倍率差 + 光片倾斜差），T4 上全脑累计约 40 px / 9 层。
3. **每通道一个整体平移** `a_c`（3 个数）← 只能靠跨通道匹配。接缝对它完全无约束：把某通道所有
   tile 一起平移，每条接缝依然精确自洽。所以把**全脑所有 tile 的细胞按解出来的位置摆进同一套
   坐标，一次估这 3 个数**，而不是像旧 Stage 2.5 那样每个 tile 各估一次。

两个「参考」分开：`--ref GFP`（通道对齐的测量基准，MADM 细胞是主角，Stage 3B 判的也是
「GFP 细胞体里有没有 TF 核」）、`--frame Olig2`（全局坐标系，配准图用 488 最干净）。
两者之间是精确的规范变换：`s_c(t) = [delta_c + a_c] − [delta_frame + a_frame]`。

TeraStitcher 从此只做 merge，XML 从**输入**变成**输出**（`paths.pATHXML` 指向我们生成的那份）。

### 本次代码改动

**1. `src/core/point_cloud_aligner.py` 重构（不改变 Stage 2.5 行为）**
- 从 `find_shift_containment` 里抽出三个函数：`_coarse_from_peaks`（位移直方图粗搜索）、
  `_fine_containment`（包含度精搜索）、`containment_shift_from_arrays`（数组版入口，
  给 solve_tile_positions.py 用汇总点云调用）。
- `_fine_containment` 顺带优化：候选 (soma, TF) 对**只从 KD 树取一次**，半径放大到覆盖整个精搜索窗，
  之后每个候选位移只做纯 numpy 判断。这是精确等价而非近似——包含关系本身就要求两个质心的距离
  不超过 soma 的半对角线（≤ max_radius），所以放大半径只会多出必然判不过的对。
  取候选对（每个 TF 细胞一个 Python list）原本占了绝大部分时间：单 tile 405 个候选位移
  **73 s → 12 s**；汇总点云（8 万核）上这一步是能不能跑的分界线。

**2. `src/core/solve_tile_positions.py`**
- `--const-from pooled`（默认）：并行把每个 tile 每个通道的中心 z 窗 z-link 成紧凑数组、
  加上该通道解出的 tile 位置，拼成全脑点云，然后
  soma↔TF 用包含度打分（与 Stage 3B 同一判据）、同类型通道用质心位移直方图 + 互为最近邻。
  另有 `--const`（直接给死）和 `--const-from offsets`（取旧结果中位数）两条路。
- `--ref` / `--frame` 分离（见上）。`s_*` 列是搬到 frame 的量，`field_*`/常数仍相对 ref。
- 报告里同时打印旧 Stage 2.5 的中位数与逐 tile 离散度作对照，`solution.json` 存常数来源、
  包含率/配对数、抽样参数，可追溯。
- 抽样参数：`--const-max-cells`（精搜索，默认 8 万）、`--const-coarse-cells`（粗搜索，默认 2.5 万）、
  `--const-z-window`（默认 `sample_z_center_count`）、`--const-win-xy/z`、`--const-fine-xy/z`。

**3. T4 上的汇总规模**（中心 ±25 层，45 个 tile）
GFP 48165 soma / RFP 32081 / Olig2 494716 核 / Sox9 1144307 核。
旧 Stage 2.5 每个 tile 只有约 1–3 千 GFP soma 可用——这就是 45 倍的差别。

**3b. held-out 对照（新方法 vs 旧 Stage 2.5，唯一公平的"哪个更好"）**
- 求解完成后，脚本另取每个 tile 中心窗**外**、隔开半个窗（`--holdout-gap`，默认 1.5 个窗厚）的
  同样厚度 z 段，在这段没参与任何估计的数据上，用**同一批细胞、同一判据**（Stage 3B 的包含度）
  给两套摆放各打一次分：新方法（通道场 + 3 个常数）vs 旧的逐 tile 偏移。
- 为什么必须 held-out：旧方法是逐 tile 直接最大化这个分数的（45×3 = 135 个自由参数），
  在它自己用过的 z 窗上必然占便宜。新方法每通道只有 3 个常数 + 2 个斜率/轴，
  要在没见过的数据上赢才算真赢。
- 抽样对两套摆放抽**同一批行**（行序来自同一个 parts 字典），`--holdout-max-cells` 默认 30 万。
- 记住：结论对常数的估计质量极其敏感。抽样太小时常数本身是噪声，这个对照只反映那一点。

**4. HPC 上跑的两个入口（本机太慢，正式计算搬过去）**
- `src/utils/check_containment_equivalence.py`（新增）：重构等价性检验，做两件事——
  A 穷举精搜索（逐候选调用 `_containment_score`）vs 新的 `_fine_containment`；
  B 重构前的整个 `find_shift_containment` 函数体（原样抄在脚本里作参照）vs 现在的实现，
  `displacement_hist` / `fft` 两种粗搜索都测。有不一致就非零退出。
  参数从 `runtime_config.json` 解析，与 Stage 2.5 同源；默认按 CSV 大小自动挑细胞多的 tile。
- `scripts/solve_tile_positions.slurm`（新增）：纯 CPU 作业，16 核 / 120G / 8 小时。
  `CHECK=1` 先跑等价性检验（不通过就直接退出，不出求解结果）；
  `WRITE_ALIGNED=1` 才写 `0_channel_alignment_solved/`；`REDO_SEAMS=1` 重测接缝。
  `SAMPLE/REF/FRAME/WORKERS` 都可用 `--export` 覆盖。

### 验证状态
- ✅ 新 `_fine_containment` 与穷举调用 `_containment_score`：合成数据上 argmax 与计数完全一致。
- ✅ 真实数据（T4）上也一致，本机已过的样本点：
  - `303600_327300` Olig2（soma 392 / 核 6046）：A 两者都给 (2, 10, −2)、33 个包含，新版快 26×；
    B `displacement_hist` 旧 = 新 = (2, 10, −2, 0.00546)。
  - `326200_338600` Olig2（soma 2695 / 核 20967）：B `displacement_hist` 旧 = 新 =
    (2, −7, 2, 0.00692)；A 精搜索 405 个候选位移 73 s → 12 s。
- ⏳ 完整的一轮（多 tile × Sox9/Olig2 × 含 `fft` 粗搜索）改在 HPC 上跑：`CHECK=1`。
- ⏳ T4 的三个常数改在 HPC 上跑（本机 Y: 盘 I/O 被其他任务占满，进程 CPU 时间远小于墙钟）。
- 本机用**故意调小的抽样**（每边 4000 个细胞、精搜索 ±1 px）跑通了汇总 + held-out 全流程：
  汇总 33 s、held-out 汇总 33 s。这一轮的数值**不能用来判方法**——包含率只有 0.002
  （匹配到的核只有个位数），常数本身就是噪声，held-out 对照因此显示"旧方法更好"
  （Sox9 12851 vs 2852、Olig2 3577 vs 1579）。**正式跑（默认抽样）之后才看这两行。**
  唯一一个这轮就可信的数是 RFP 的常数：(+2.6, −1.9, −2.4)，9914 个配对、MAD (1.8, 2.0, 0.7)，
  与旧 Stage 2.5 的中位数 (+2.4, −3.5, −2.4) 只差 (0.2, 1.6, 0.0)——soma↔soma 的质心配对
  这条路本来就好定，两种方法互相印证。

### 遇到的问题
- 本机同时有别的 python 任务在跑（4 个进程各 25 CPU-小时），CPU 占 ~26/56 核、Y: 盘 I/O 饱和，
  本会话的脚本因此明显变慢（进程 CPU 时间远小于墙钟时间，是 I/O 等待）。跑正式的求解建议在 HPC 上，
  或等本机空下来。

### 下一步（按顺序，都在 HPC 上）
0. **等价性检验 + 求解一次跑完**（`cd .../brain_detector/scripts`）：
   `sbatch --export=ALL,CHECK=1 solve_tile_positions.slurm`
   检验不通过会直接退出、不产出求解结果。以后重跑不用再带 `CHECK=1`。
1. **看报告**：`5_analysis_report/tile_positions/report.txt`——三个常数的包含率/配对数、
   与旧 Stage 2.5 中位数的差、接缝拟合残差、通道场斜率。
2. **写对齐结果**：`sbatch --export=ALL,WRITE_ALIGNED=1 solve_tile_positions.slurm`
   （接缝会复用已有的 `seams.csv`，只重算常数和输出），写到 `0_channel_alignment_solved/`。
3. **顶替**：`0_channel_alignment` 改名备份 → `0_channel_alignment_solved` 改名顶上 →
   删 `1_tile_2d_filtered/`（它是按旧偏移生成的；`1_tile_2d_fused`、`2_global_2d_raw`、
   `3_channel_3d`、`4_colocalization` 现在都是空的）。
4. **merge 配准用的全脑图**：用 `tile_positions/xml_merging_Olig2.xml` 跑 teraconverter merge。
5. **config**：`paths.pATHXML` 指到同一份 XML，`stop_before_stitching` 改 `false`，跑 Stage 3+。
6. **评估**（我来做，需要 1–5 的产物）：
   - 接缝拟合残差、通道场斜率是否仍符合色差的物理预期；
   - 三个常数的包含率 vs 旧偏移下的包含率（同一判据，可直接比）；
   - `compare_stitching.py` 的 B 部分用新 XML 测接缝残差，应显著优于原 640/488 XML
     （原来算出来的接缝中位误差 1.3–1.9 µm，被替换成机械默认的 8.9–14.3 µm）；
   - Stage 3 之后：coloc_result 里 GFP soma 带 TF 核的比例、各类别计数，与 sample18 对比；
   - `validate_align_shifts.py` 的 held-out 检验（注意它按 config 的 `reference_channel` 解读偏移，
     frame=Olig2 时会误判，用前要么改 config 要么给它加参数）。

---

## 2026-09-18 全局模型被证伪；加逐 tile 局部精修

### 结论先说

**「仿射通道场 + 每通道一个常数」不够用。** T4 上它在**自己的拟合数据**上就输给旧 Stage 2.5
的逐 tile 偏移 1.6–2.1×，held-out 上比值几乎不变——两边都不怎么掉分，说明逐 tile 通道位移里
有仿射场表达不了的真实成分，**不是旧方法过拟合**。9-16 那条「旧 Olig2 偏移基本是噪声」的判断
要推翻：即使一部分 tile 搜错了峰，多数 tile 各自搜对，仍然胜过「每个 tile 都错同样一截」的全局解。

所以方案改成三段不变、末尾加一步：全局解当先验，再用该 tile 自己的细胞在它附近做小范围精修。

### 做了什么

**1. 修了 held-out 对照的 bug（`solve_tile_positions.py`）**
- 原来 `off_new = off_P`，只有接缝解出的 tile 位置，**常数 `a_c` 从来没加进去**。
  Olig2 少了 (−3, −30, −6)、Sox9 少了 (+10, +6, −4)，等于拿「缺常数的新方法」比「完整的旧偏移」。
  870114 那一轮的 held-out 两行因此作废（`tile_positions.csv` 的 `s_*` 列一直是对的，只有评估环节漏了）。
- 顺带：两套摆放的 dz 不同，取 z 段时谁的 dz 离窗远谁被截掉一截。改成 TF 通道的 z 窗按各套 dz
  的最大差额往两边放宽、soma 保持原厚度，分母同样放大，对各套一视同仁。

**2. 新增 in-sample 对照**（875142 的输出里已有）
- 就在估常数用的那段 z 上也比一次。用来区分过拟合和欠拟合：新方法在这里已经是它的最优，
  旧偏移要是在**同一批细胞**上还赢，那就是模型不够。T4 的答案是后者，脚本会直接打印这句警告。

**3. 875142 的实测（修好之后，四通道 45 tile）**
| | in-sample 新 | in-sample 旧 | held-out 新 | held-out 旧 |
|---|---|---|---|---|
| Sox9  | 2490 (0.0083) | 4035 (0.0135) | 2244 (0.0075) | 3737 (0.0125) |
| Olig2 | 1293 (0.0043) | 2672 (0.0089) |  926 (0.0031) | 2089 (0.0070) |
- 最干净的证据是 **Sox9**：常数 (+9, +7, −4) 与旧中位数 (+8.3, +6.2, −4.4) 差 <1 px，
  场斜率又极小，也就是新方法给 Sox9 的摆放几乎就是「旧中位数」，照样输 1.6×。
  差的全是旧方法保留的逐 tile 残差（去场后离散度 3.1, 3.0, 0.7 px）。
  **3 px 的逐 tile 误差值 1.6× 的包含度**——这个判据要求 1–2 px 的逐 tile 精度，全局场给不了。
- **Olig2 的常数不可辨识**：870114 给 (−3, −30, −6)，875142 给 (−10, −20, −3)，同 seed、
  同 seams.csv、解算残差逐位相同，只有汇总的 GFP soma 数差了 50 个（48115 → 48165，
  应是 z-link 并列打破）。0.1% 的输入变化把 argmax 挪了 (7, 10, 3) px：粗搜索取直方图前 3 个峰，
  换个盆地就是离散跳变。得分只有 0.005 的情况下这个数靠不住。Sox9、RFP 两次一致。

**4. 新增逐 tile 局部精修 `--refine-per-tile`（默认开）**
- 以 `field_c(t) + a_c` 为中心搜 ±6 px / ±2 层（`--refine-xy/--refine-z`），判据仍是 Stage 3B 的包含度；
  同类型通道（RFP↔GFP）走质心互为最近邻。复用估常数时已经汇总好的 `parts`，不额外读盘。
- 与旧 Stage 2.5 的区别**只在搜索范围**：旧的每个 tile 从零搜 ±60 px，得分面又平，容易停在错峰；
  这里的中心是物理上说得通的量，窗口只够修掉场表达不了的那几个 px，跳不出去。
  Olig2 常数不可辨识这件事也被降级——它只决定搜索中心，不再直接决定最终偏移。
- 退回规则（就是 9-17 那条「离群偏移处理」待办）：细胞太少 `too_few_cells`、包含数 < 5 `low_score`、
  配对太少 `too_few_matches` → 退回全局解；顶到窗边记 `edge`（仍采纳，但报告里单独计数，
  超过 1/5 会警告先验偏了）。原因写进 `tile_positions.csv` 的 `refine_status_<通道>` 和 `solution.json`。
- 精修**只作用在细胞坐标**（`s_*` 列），不进各通道的 merging XML：XML 摆的是图像 tile，
  它的几何由同通道接缝决定，掺进跨通道的逐 tile 修正会破坏接缝自洽。`s_frame ≡ 0` 仍然成立。
- 对照从两套改成三套：**全局解 / 精修后 / 旧Stage2.5**，in-sample 和 held-out 各打一次
  （`score_placements`，同一批细胞、同一判据）。

**5. `solve_tile_positions.slurm` 新增开关**
- `FORCE=1` → `--force`（`0_channel_alignment_solved/` 已经写过一次，重跑会被拒）；
- `NO_REFINE=1` → `--no-refine-per-tile`，复现精修之前的行为。

### 验证状态
- ✅ `_refine_job` 合成数据自检：先验误差 0 / 3 / 6 px 都精确回到真值（包含数 98 → 280）；
  反号分支（本通道是 soma）正确；`too_few_cells` / `low_score` 退回正确；同类型通道残差正确。
- ✅ 本机用**故意调小的抽样**（每边 4000 个细胞、z 窗 ±4 层）跑通了全流程：精修的退回/edge 计数、
  三套对照、`tile_positions.csv` 的 `refine_*`/`refine_status_*` 列、`solution.json` 的 `refine` 段都正常。
  这轮的数值不能用来判方法（常数本身是噪声：Sox9 a_y 给出 +40，正式跑是 +7），
  但精修把全局解的得分翻了约一倍（held-out Sox9 0.23×→0.39×、Olig2 0.35×→0.67× 相对旧方法），
  说明机制是work的，差距来自先验太差。
- ✅ **正式抽样（878679，9 分 04 秒）过线**。held-out（验收判据）：
  | | 全局解 | 精修后 | 旧 Stage2.5 | 精修后/旧 |
  |---|---|---|---|---|
  | Sox9  | 2209 (0.0074) | 3652 (0.0122) | 3630 (0.0121) | 1.01× |
  | Olig2 | 1103 (0.0037) | 2423 (0.0081) | 2105 (0.0070) | 1.15× |
  in-sample 1.02× / 1.20×，与 held-out 几乎相同 —— 精修没有过拟合。
  逐 tile 包含数中位数 Sox9 312 → 342、Olig2 53 → 95。
- ⚠️ 两点要记住：
  - **Sox9 是打平不是赢**：3652 vs 3630 差 22 个细胞（0.6%），在 30 万/120 万的抽样噪声里。
    真正赢的是 Olig2（+15%），也正是旧方法最不可信的那个通道。
  - **Olig2 有 17/38 个采纳的 tile 顶到 ±6 px 窗边**，精修被截断了，所以 1.15× 还不是上限。
    佐证：Olig2 的 |Δ| p50 (2.7, 4.5, 1.4) 是三通道最大，常数三轮给出 (−3,−30,−6) →
    (−10,−20,−3) → (−7,−21,−4) 一直在飘。先验偏 → 精修要走更远 → 撞窗。
  - 附带收益（不体现在分数里）：7 个细胞太少的 tile 全部 `too_few_cells` 退回全局解，
    旧 Stage 2.5 在这些空 tile 上给的是 (−10,−10,−3) 那类无意义值。
- `solve_tile_positions.slurm` 再加 `REFINE_XY` / `REFINE_Z` 透传，便于放大窗口复跑。

**窗口 ±12 px / ±3 层复跑（882121，21 分 14 秒，其中精修占 12 分钟）**
放大窗口是对的，Olig2 明显继续涨，而且 in-sample 与 held-out **同步**涨——追噪声的话
held-out 不会跟着涨，所以修的是真实结构。

| held-out | 全局解 | 精修后 | 旧 Stage2.5 | 精修后/旧 | 上一轮(±6) |
|---|---|---|---|---|---|
| Sox9  | 2174 | 3670 | 3647 | 1.01× | 1.01× |
| Olig2 | 1192 | 2887 | 2099 | **1.38×** | 1.15× |

in-sample 同步：Sox9 1.02× → 1.04×，Olig2 1.20× → 1.33×。
顶到窗边：Sox9 3 → 0、RFP 4 → 0、**Olig2 17 → 11（仍未清零）**。
Olig2 逐 tile 包含数中位数 54 → 122。

**但 Olig2 还没收敛，而且卡住的 11 个 tile 有规律：**
- 第 0 列（327300）有 3 个 tile 一致地顶在 `dx ≈ +12`（314900/337500/348800/382800_327300）。
  这正是 9-16 记过的「第 1 列的 tile 一致偏 +4~+9、其他列约 −3~−5」——**通道场是行/列的一次
  函数，这一列的非线性偏离它吃不掉**，全压给了精修，精修又被窗口截住。
- 这 11 个 tile 的 `n_seams` 都是 2–4（网格边缘/角落），它们的 `P(t)` 本身也约束得最弱。
- 最直接的证据是和旧 Stage 2.5 逐 tile 偏移之差：
  全局解 vs 旧 `|差| p50 (16.5, 16.5, 7.3)` → 精修后 vs 旧 `(7.0, 11.5, 5.0)`，p90 `(30.6, 31.2, 13.0)`。
  砍掉一半，但 **y 的 p50 是 11.5，正好等于 ±12 的窗口**——不是收敛，是撞墙。
  （注意精修后并没有收敛到旧值，而是找到了**更好**的位置：held-out 上赢 1.38×。）

**要如实记住：Sox9 是打平不是赢。** 两轮都 1.01×，且这轮它的 edge 已清零，1.01× 就是它的
真实水平。新方案对 Sox9 只是追平旧方法；真正的收益在 Olig2（+38%）和 7 个空 tile 的兜底。

### 遇到的问题
- 改脚本时用 `io.open(p, 'w', newline=...)` 传了个非法的 newline 值，Python **先清空文件才校验参数**，
  把 `solve_tile_positions.py` 截成 0 字节。已从 git 恢复重打。以后写文件一律先写 `.tmp` 再 `os.replace`。
- `bjobs` 是 LSF 的命令，这个集群是 Slurm，它永远报 "No unfinished job found"。查作业用
  `squeue -u $USER` / `sacct -j <id>`。

### 下一步
0. **验收判据其实已经过线**（Olig2 1.38×、Sox9 打平、空 tile 有兜底）。下面第 1 条是
   锦上添花，不是必须——想先往下走的话，882121 这版结果可以直接用。
1. **再放大一轮看 Olig2 收不收敛**（±20 px / ±4 层，候选位移 41×41×9 = 15129，
   是 ±12 那轮的 3.5 倍，精修约 40 min，整个作业 50 min 左右，2 小时够）：
   `sbatch --export=ALL,WRITE_ALIGNED=1,FORCE=1,REFINE_XY=20,REFINE_Z=4 solve_tile_positions.slurm`
   - edge 掉到个位数、倍数稳住 → 收敛了，用这版往下走。
   - 倍数还在涨、edge 还是一堆 → **别再靠放大窗口硬掰**：±20 已接近旧方法 ±60 的无约束搜索，
     「跳不到错峰」这个保证在变弱。那说明是通道场模型不够，两条路：
     (a) 给 `delta_c(t)` 加二次项（row²/col²/row·col），先把第 0 列那种非线性吃掉；
     (b) 改成迭代——精修一轮 → 用结果重新稳健拟合通道场 → 在新先验附近用**小窗**再精修一次。
         这样总位移可以很大，但每一步搜索都是局部的，不丢「跳不到错峰」的保证。
     (b) 更可取，因为它不需要猜场的函数形式。
2. 稳定之后做顶替：`0_channel_alignment` 改名备份 → `0_channel_alignment_solved` 顶上 →
   删 `1_tile_2d_filtered/`（按旧偏移生成的）。
3. 用 `tile_positions/xml_merging_Olig2.xml` merge 配准用的全脑图；config 的 `paths.pATHXML`
   指到同一份，`stop_before_stitching` 改 `false`，跑 Stage 3+。
4. 没追上的话，候选方向：放大 `--refine-xy` 看是不是窗口太小（报告里的 `edge` 计数会先提示）；
   或者承认逐 tile 自由度必须保留，把「全局解」降格为**初值和离群判据**——用它检出旧 Stage 2.5
   里搜错峰的 tile 并替换，其余保留旧值。
5. 估常数的 z 段是按不含 `a_c` 的 dz 取的，|dz| 越大被窗口截掉越多，包含度打分**系统性偏向
   `a_z ≈ 0`**（50 层窗、Olig2 `a_z = −6` 约 12%）。干净做法是迭代一次：拿估出来的 `a_c`
   重取 z 段再估。加了精修之后这一项的重要性下降（只影响搜索中心），暂时没做。
- git：`solve_tile_positions.py`、`solve_tile_positions.slurm`、本日志的这一轮改动尚未提交
  （连同 9-17 那些未提交的）。
---

## 2026-09-21 EGFR T4: 488/Olig2 tile frame and downstream handoff

### Completed

- Confirmed the EGFR T4 channel mapping from `config_EGFR_t4.json`:
  - `GFP` = soma/reference channel for the original Stage 2.5 alignment.
  - `RFP` = soma channel.
  - `Sox9` and `Olig2` = TF/nuclear channels.
  - `Olig2` = 488 channel and final tile-stitching coordinate frame.
  - `tf_align_mode=direct`.
- First-round local tile solve completed with `MODEL=free` and `ALIGNMENT_FROM=old-offsets`:
  - Output: `EGFR_brain/T4/detection_results/5_analysis_report/tile_positions_488_oldalign_local/`.
  - 45 tiles, 76 grid seams per channel.
  - Olig2 seams: 66/76 successful, p50 match count 5218, p50 match fraction 0.76.
  - Olig2 seam MAD: `(1.33, 0.75, 0.50)`; fit residual p50: `(1.22, 0.53, 0.16)` px/slices.
  - Five tiles had no usable seams and were retained by nominal grid placement; they are edge/low-signal tiles.
- Second-round rebase completed:
  - Output: `EGFR_brain/T4/detection_results/0_channel_alignment_488frame/`.
  - 45 offset JSON files, 180 aligned CSV files (45 tiles x 4 channels), and `_align_done.flag` verified.
  - Every tile has `Olig2 = (0, 0, 0)`.
  - Other channel offsets are rebased from the original GFP reference to the Olig2/488 frame.
- Generated XMLs in the tile-position report directory. The authoritative downstream XML is:
  - `xml_merging_Olig2.xml`
- Added local GPU downstream entry points:
  - `config/config_EGFR_t4_local_gpu.json`
  - `scripts/run_inference_t4_local_gpu.cmd`
  - The local config uses `start_from_stage=2`, `stop_before_stitching=false`, local `Y:` paths, and the Olig2 XML.

### HPC submission status

- `inference_t4.slurm` was changed from `4 x L40` to `1 x A30`; memory was reduced from `240G` to `180G` to fit A30 nodes with `188000 MB` RAM.
- Jobs `906070` and `906117` remained pending with `Reason=QOSGrpGRES` under `Account=lsmsmart_gpu`, `QOS=gpu`, despite idle A30 nodes. This is an account/QOS GPU quota issue, not a node or script resource issue.
- The local GPU route is preferred until the HPC GPU quota is available.

### Next action

1. Preserve the old `0_channel_alignment` as a GFP-reference backup.
2. Rename the verified `0_channel_alignment_488frame` to active `0_channel_alignment`.
3. Rename old offset-derived caches such as `1_tile_2d_filtered` instead of deleting them; the new downstream run must regenerate them.
4. Run `scripts\run_inference_t4_local_gpu.cmd` from the repository root after confirming that the local GPU environment is active.
5. Validate Stage 3 outputs (`2_global_2d_raw`, `3_channel_3d`, `4_colocalization`) and compare GFP soma/TF containment results.
## CODEX_HANDOFF_JSON: EGFR_T4_2026-09-21

```json
{
  "record_date": "2026-09-21",
  "sample": "EGFR_T4",
  "sample_root_local": "Y:/Fengyi/EGFR_brain/T4",
  "project_root": "Y:/Fengyi/brain_detector",
  "channel_mapping": {
    "488": "Olig2",
    "561": "RFP",
    "640": "GFP",
    "730": "Sox9"
  },
  "original_stage_2_5_reference": "GFP",
  "final_tile_frame": "Olig2",
  "tf_align_mode": "direct",
  "tile_solver": {
    "model": "free",
    "alignment_source": "old-offsets",
    "n_tiles": 45,
    "grid": [9, 5],
    "first_round_output": "Y:/Fengyi/EGFR_brain/T4/detection_results/5_analysis_report/tile_positions_488_oldalign_local",
    "authoritative_xml": "Y:/Fengyi/EGFR_brain/T4/detection_results/5_analysis_report/tile_positions_488_oldalign_local/xml_merging_Olig2.xml",
    "olig2_seams_success": 66,
    "olig2_seams_total": 76,
    "olig2_match_count_p50": 5218,
    "olig2_match_fraction_p50": 0.76,
    "olig2_seam_mad_xyz": [1.33, 0.75, 0.50],
    "tiles_without_seams": [
      "303600_361200",
      "303600_372500",
      "314900_372500",
      "382800_372500",
      "394100_372500"
    ]
  },
  "rebased_alignment": {
    "directory": "Y:/Fengyi/EGFR_brain/T4/detection_results/0_channel_alignment_488frame",
    "offset_json_count": 45,
    "aligned_csv_count": 180,
    "align_done_flag": true,
    "all_olig2_offsets": [0, 0, 0],
    "meaning": "All channel coordinates were rebased from the original GFP-reference frame to the Olig2/488 frame."
  },
  "hpc": {
    "account": "lsmsmart_gpu",
    "qos": "gpu",
    "jobs": [906070, 906117],
    "reason": "QOSGrpGRES",
    "status": "blocked_by_gpu_qos_quota"
  },
  "local_downstream": {
    "config": "Y:/Fengyi/brain_detector/config/config_EGFR_t4_local_gpu.json",
    "runner": "Y:/Fengyi/brain_detector/scripts/run_inference_t4_local_gpu.cmd",
    "start_from_stage": 2,
    "stop_before_stitching": false,
    "device": "cuda",
    "required_active_alignment_directory": "Y:/Fengyi/EGFR_brain/T4/detection_results/0_channel_alignment",
    "required_xml": "Y:/Fengyi/EGFR_brain/T4/detection_results/5_analysis_report/tile_positions_488_oldalign_local/xml_merging_Olig2.xml"
  },
  "next_steps": [
    "Preserve old 0_channel_alignment as a GFP-reference backup.",
    "Rename 0_channel_alignment_488frame to active 0_channel_alignment.",
    "Rename old 1_tile_2d_filtered and other downstream caches; do not delete them.",
    "Run scripts/run_inference_t4_local_gpu.cmd from the project root.",
    "Validate 2_global_2d_raw, 3_channel_3d, and 4_colocalization outputs."
  ]
}
```
---

## 2026-09-22 Raw/Filtered contract and reusable Stage 2.75 filter

### Completed

- Added src/core/detection_filter.py as the CPU-only source of truth for Stage 2.75: ordered bbox/aspect/area/mean/IoMin filtering, per-z stable-score containment NMS, parameter validation, per-channel override resolution, statistics, legal source routing, and atomic CSV writing.
- Updated src/core/worker.py so 1_tile_2d_raw/ streams the full nine-column detector output and no longer applies configurable bbox, percentile, intensity, or containment filters. Detector-native YOLO patch stitching/model NMS and StarDist instance NMS remain.
- Updated scripts/run_inference.py: Stage 2.75 is now mandatory, has no passthrough switch, validates every required raw/aligned/fused source CSV before checkpointing, logs per-tile/channel params and counts, and leaves Stage 3 reading only filtered CSVs.
- Added CPU-only src/core/refilter_detections.py with --channels, --tiles, --output-dir, --dry-run, and explicit --overwrite. It uses existing CSV means, writes only after all filter calculations succeed, records refilter_manifest.json, and warns (without deleting) about stale downstream outputs.
- Updated 2-D visualization preview to use the shared filter before z-range cropping, read raw/post-align, aligned/pre-align, or fused/double-exposure sources, use the recorded runtime_config.json parameters when available, and distinguish source -> preview-kept from preview-rejected layers. The dual-exposure preview utility now uses the shared module as well.
- Added empty channel_filter_overrides.Olig2 placeholders to the three EGFR T4 local config files. No Olig2 QC threshold was guessed or written; Sox9 still inherits the StarDist defaults. config/ is locally ignored/skip-worktree, so these local config edits require explicit force-add or equivalent if they are intended for Git.
- Extended README with raw/filtered semantics, override/null behavior, cache invalidation, and refilter commands.

### Verification

- brain_detector environment: python -m unittest discover -s tests -p test_*.py -v passed 5 tests (filter order/stability, containment NMS, override/null validation, refilter dry-run, candidate output, and manifest).
- Compiled: shared filter, worker, main pipeline, refilter CLI, visualizer, and dual-exposure preview.
- git diff --check passed. Repository scan found no non-log stage_2_75_enabled references.

### Still requires manual QC / authorization

- Final EGFR T4 Olig2 threshold values remain pending user QC confirmation.
- No T4 data was archived, overwritten, re-filtered in place, or re-run.
- Perform the planned side-directory refilter + visual QC before using --overwrite, then regenerate Stage 3-5 outputs.

- Follow-up correction: removed the remaining obsolete stage_2_75_enabled switch and passthrough-era comments from config/config_EGFR_t4_local_gpu.json. The pipeline does not read this key; Stage 2.75 is mandatory.

---

## 2026-09-22 Visualization coordinate-frame repair

### Completed

- Added `src/utils/coordinate_context.py`. It derives visualizer geometry exclusively from `<pATHRESULT>/runtime_config.json` and its `paths.pATHXML`, validates the final frame channel, same-directory `xml_merging_<channel>.xml` files, unique tile names, complete pre-align offset JSON, and zero shift for the frame channel.
- The visualizer now uses the runtime routing/paths rather than the duplicated sample routing in `vis_config.json`. Global Stage 3/4 results use the runtime frame XML without a channel-directory or regular-grid fallback.
- Post-mode image layers and intensity-filter volumes now use the same per-channel shifts as prealign mode, including an expanded raw Z read before shift/crop so edge slices entering the requested final-frame range are retained. Post Stage-1 preview reads the filtered, final-frame CSV source.
- Startup provenance prints `P_O`, `P_c-P_O`, per-tile alignment `s`, and residual `q = P_O + s - P_c` for every channel.
- Added `tests/test_coordinate_context.py` covering global/local inversion, the two equivalent global-coordinate expressions, the T4 GFP residual, and fail-fast incomplete offsets.

### Verification

- `conda run -n brain_detector python -m unittest discover -s tests -p test_*.py -v`: 7 tests passed.
- T4 smoke test for `360100_349900`: Olig2 `P_O=(3458,8674,5)`; global `z=2` maps to local index `6` (the seventh slice); GFP `q=(-1,34,-3)`.
- Compiled `coordinate_context.py` and `visualize.py`; `git diff --check` passed.

### Notes

- No EGFR T4 detection, filtered, Stage 3, Stage 4, or colocalization result files were changed. This update changes only visualization coordinate parsing/display and its regression tests.

- Added src/utils/review_filtered_gui.py: read-only raw-image plus saved-filtered-box QC. It prints the visualize.py spatial tile grid, accepts comma-separated multi-tile selection, then opens one Napari window per selected tile with a shared Z range and selected channels.

## 2026-09-24 — score_min 后处理过滤

### 已完成
- 在共享 `src/core/detection_filter.py` 中加入 `score_min`：允许 `null` 或 `[0,1]` 有限数值，拒绝 bool/字符串/NaN/Infinity/越界值；过滤顺序在 `mean_min` 后、containment NMS 前，使用 `score >= score_min`。Filter schema 升至 `"2"`，每步统计始终包含 `removed.score_min`。
- `src/core/refilter_detections.py` 继续使用共享 filter，终端显示 score_min 独立删除数；manifest 记录参数、分步统计和 schema。Stage 2.75 日志同样报告独立删除数。
- 可视化 preview 通过共享 filter 对 CSV score 过滤，不加载像素数据；更新 README 与预览说明，区分 StarDist 推理用 `prob_thresh` 和后处理用 `score_min`。
- 所有生产模型配置加入显式 `score_min`。Olig2 redetect 的 HPC/local 配置均设为 `0.30`，其他配置为 `null`；两份 Olig2 config 阈值一致。
- 新增阈值边界、参数校验、空表、channel override、NMS 顺序、refilter manifest/overwrite 覆盖。修复过滤后 index 非连续时 containment NMS 使用行位置越界的问题。

### 验证与真实数据
- `conda run -n brain_detector python -m unittest discover -s tests -v`：12 项全部通过。
- `conda run -n brain_detector python -m compileall -q src scripts tests`：通过。
- 全部生产 config 均可通过项目 JSONC loader 解析，且 active channel 的 filter 参数校验通过。
- Olig2 本地 config dry-run：读取 21 个 raw tile，5390220 条进入 filter，5262590 条保留，累计删除 127630 条；其中 `score_min=0.30` 单独删除 0 条。dry-run 未写文件。
- 按计划生成独立候选目录 `Y:\Fengyi\EGFR_brain\T4\detection_results\redetect_norm_prob\1_tile_2d_filtered_score030`：21 个 filtered CSV 和 manifest；schema 为 `2`，每条记录 `params.score_min=0.30`，合计数据与 dry-run 一致。raw CSV 和正式 filtered 目录未修改。

### 未完成的人工验收
- Napari 视觉抽查尚未完成；需要人工检查候选目录里的信号强/暗边缘/高背景 tile。
- 不同阈值（null/0.25/0.40）的额外候选比较未生成，本次计划只指定了 score030 的输出目录。

---

## 2026-10-01 EGFR T4 共定位 QC：GFP/RFP 漏显排查

- 样本 EGFR T4、tile `371500_361200`、local z=510：RFP `glia_RFP`（中心约 652.1, 781.0；z=510–511）与 GFP `glia_GFP`（中心约 643.3, 788.5；z=510）的框满足 Stage 3 soma 3D 匹配条件。对已保存的 `3_channel_3d/*_3d_tracked.pkl` 复核，`match_soma_3d_iou` 能将两者配对。
- 已保存的 `4_colocalization/coloc_result.csv` 中存在 `glia_GFP_RFP`；global z=507 经该 tile 的 z offset=4 转换为 local z=510，tile-local 中心约 (643.3, 788.5)。可视化的 tile、z、marker 和边界筛选也保留该记录，`[coloc] GFP+RFP` 图层中包含它。
- 本例的“漏检”发生在显示环节：共定位图层创建时默认为 `visible=False`。已修改 `src/utils/visualize.py`，使加载的共定位图层默认可见；prealign 模式新增 `coloc_source`，可选 `saved`（Stage 4 CSV）或 `preview`（用当前 filtered tile CSV 与 [zlinked] 同源计算）。当前本地 `config/vis_config.json` 设为 `saved`；示例配置设为 `preview`。更新了 README。正式 T4 检测及 Stage 3/4 结果文件未改动。
- 验证：用报告的两个框确认 3D 匹配；用小型 CSV 确认 global z=507 映射到显示索引 10（local z=510）且图层可见；项目配置 loader 可解析两份可视化配置，`py_compile` 与 `git diff --check` 通过。
- 这只证实所报细胞已在正式结果中；其他可疑细胞仍需逐例对照 Stage 3/4 数据，不能由本例推断全部共定位匹配均正确。

### 同日后续：tile 348800_361200 的重叠区案例

- 用户给出的 local RFP `glia_RFP`（中心约 259.4, 360.5, z=508；z-span 506–510）和 GFP `glia_GFP`（中心约 262.3, 370.5, z=506；z-span 505–508）从该 tile 的 filtered CSV 重新 Z-link 后，`match_soma_3d_iou` 确实将两者匹配成 `glia_GFP_RFP`。
- 正式 Stage 4 也在同一物理区域有 `glia_GFP_RFP`（映射到当前 tile 后中心约 247.4, 373.9，local z=506），但其 `tile_name` 为相邻的 `348800_349900`：全局去重保留了相邻 tile 来源的检测。此前可视化优先按当前 `tile_name` 筛选，因此漏显该结果。
- 已改为按全局框与当前 tile 的空间相交关系选择 Stage 3/4 结果，且不再对全局去重后的结果重复应用 tile 左/上重叠边缘隐藏规则；同时移除保存的 Stage 3 loader 中引用未定义 `preview_rejected` 的代码。Stage 4 CSV 只在代表 Z 层画框，本例需看 local z=506，而不是 RFP 的代表层 z=508。当前 T4 QC 配置继续使用 `coloc_source: "saved"`。
- 回归测试覆盖“来源是相邻 tile、框位于当前 tile 内”的 Stage 3/4 显示；实际 T4 CSV 复核后，当前 tile 的 GFP+RFP 图层可以选出该区域的正式结果。正式检测、Z-link 和 Stage 4 CSV 未改动。
- 后续真实 CSV 验证还暴露保存的 Stage 3 可视化 loader 调用已不存在的 `_filter_df_by_size_and_intensity`；现改用共享 `filter_detection_df` 处理可视化筛选，并保留被筛掉的灰色框。实际 T4 RFP/GFP Stage 3 CSV 均可在该 tile 加载；新增测试覆盖此筛选分支。

---

## 2026-10-02 Saved-result prealign GUI

### Completed
- Reworked the prealign visualization path to load saved outputs from the current detection pipeline instead of running Z linker or channel colocalization during GUI startup.
- Added local tile and global coordinate views. The global view uses the saved runtime configuration, XML tile positions, and channel alignment offsets to place images and results consistently; missing metadata is reported instead of guessed.
- Added readers for saved tile/global 2D detections, Stage 3 cells, and Stage 4 colocalization results. Stage 4 layers show the recorded marker combinations and representative Z positions without recomputing matches.
- Kept per-Z Stage 3 track boxes available through the saved PKL files on cell selection. Added safeguards for ambiguous CSV-to-PKL matches, duplicate global rows, and invalid Z ranges.
- Updated the visualization config example and README for the new view options. The active local visualization config was also adjusted, while its sample data path remains unchanged until the new pipeline outputs exist.

### Verification and follow-up
- Synthetic tests: 12 new saved-result GUI tests passed; 5 coordinate-context tests and 1 tile-selection test passed. Visualization configs parsed, and git diff --check passed.
- A full Napari window smoke test could not run in the current environment because Qt could not create an OpenGL context. Real EGFR T4 outputs from the revised pipeline are not available yet, so image/result alignment and Stage 4 display still need validation against a complete saved dataset.


---

## 2026-10-02 Pre-align tile-position pipeline and filter configuration

### Completed

- Stage 2 can resume from existing 1_tile_2d_raw CSVs when start_from_stage is 2; it does not need a separate raw-detection path parameter.
- In pre_align, Stage 2.25 filters raw tile detections into 1_tile_2d_prefiltered before channel alignment. Stage 2.5 estimates shifts from those filtered cells. Stage 2.75 publishes aligned single-channel CSVs into 1_tile_2d_filtered without filtering them again; fused double-exposure results are filtered at publication. Post-align filters raw CSVs directly into 1_tile_2d_filtered. The unused stage_2_75_enabled setting and its passthrough comments were removed from the T70/T4 local configs and example config.
- Optional Stage 2.9 now invokes the detection-based tile-position solver after tile filtering/alignment and before Stage 3, including when stop_before_stitching is true. It reads filtered, unaligned detections and reuses the per-tile Stage 2.5 offsets. Stage 3 automatically loads the solved frame XML for global cell coordinates.
- The two meaningful references are pre_align_params.reference_channel (channel-shift measurement, GFP for T70) and stitching_reference_channel (tile/global coordinate frame, Olig2/488 nm for T70). Stage 2.5 rebases shifts into the latter. The duplicate tile_position_params.reference_channel key was removed.
- The solver writes xml_merging_<channel>.xml into the tile-position report and publishes xml_merging.xml into each original channel image directory. An existing source XML is preserved as xml_merging.original.xml. Channel image XMLs use seam-derived tile geometry plus the global channel translation; local cell-alignment residuals stay with cell coordinates.
- tile_position_params.workers controls CPU parallelism for tile seam measurement. It is separate from pre_align_params.n_workers, which controls tile-level channel alignment. The stages run sequentially, and the solver falls back to the alignment worker count when its own count is omitted.
- Solver input/output provenance is recorded in _pipeline_manifest.json. A changed solver input or XML is rejected while global Stage 3/4 checkpoints exist, preventing mixed coordinate systems.

### Verification and follow-up

- Earlier implementation verification: 32 unit tests passed, including different-reference conversion, XML output/backup, and changed-input checkpoint protection. The T70 dataset itself was not rerun during that verification.
- In this checkout, config/config_EGFR_t70.json is absent while scripts/inference_t70.slurm defaults to that path. Confirm that the T70 config exists at the submission location before running sbatch.

---

## 2026-10-08 Interactive visualization GUI updates

### Completed

- Added a light purple and white Qt launcher for `src/utils/visualize.py`. It supports sample selection, numbered Tile selection and spatial layout, editing common settings or the full configuration, larger adjustable fonts, and resizable panels. The launcher and its controls use English text; `--direct` retains the command-line flow.
- The launcher starts with no sample selected and does not scan image folders until the user selects a sample and clicks **Choose**. Changing samples clears stale Tile selections. **Refresh** becomes available after a sample is chosen.
- Scanning displays a prominent indeterminate progress dialog. Opening Tiles displays a progress dialog with the count of loaded Tiles; the dialog closes when the Napari viewer is ready. Viewer failures remain visible in the launcher.
- In prealign local mode, each selected Tile opens in its own local-coordinate viewer. In prealign global mode, selected Tiles share one viewer; all image layers are added together before result layers so they are contiguous in Napari's layer list. Images remain separate layers rather than being blended into one output file.
- Added **Start with images only**, enabled by default. TIFF image layers initially appear while detection boxes, points, colocalization, and overlap overlays start hidden in all visualization modes. Users can enable result layers inside Napari or disable the option to restore configured initial visibility.
- Reduced TIFF loading overhead for aligned image views: retain native 16-bit pixels, avoid redundant full-volume copies when applying channel shifts, and bound the image sample used to calculate display contrast. The other `load_volume` callers keep their float32 return type. These are display-only changes; saved detection CSVs and pipeline results are unchanged.
- Configured the visualization process's stdout and stderr as UTF-8 before logging. This fixes the Windows cp1252 `UnicodeEncodeError` raised while local mode printed Ctrl+click annotation instructions.
- The visualizer reads only the current result layout. Channel-relative offsets come from `3_2d_aligned`, while global Tile positions come from the configured final-frame XML, including per-channel `xml_merging.xml` files where applicable. The temporary legacy-layout read fallback was removed.
- Updated `README.md` and the local visualization configuration comments for the launcher and image-only startup behavior.

### Verification and limits

- The saved-view regression suite passed 15 tests, including multiple-Tile global layer ordering, initial visibility, uint16 TIFF alignment, and a cp1252 annotation-log reproduction. Python compilation and `git diff --check` passed.
- An offscreen launcher smoke check confirmed an empty initial sample selection, zero scan workers, and **Start with images only** enabled.
- No full multi-Tile Napari interaction or network-drive loading benchmark was run. The TIFF and CSV inputs are on a mapped network drive, so initial load time may still be limited by network throughput.

---

## 2026-10-08 YOLO 2D containment NMS: glia priority

- Confirmed that raw YOLO tile CSVs already pass the model's per-patch NMS (`yolo.nms_iou`) and a per-class, per-slice tile NMS with fixed IoU 0.4. The later `nms_containment_thresh` filter reads those raw CSVs and writes filtered tile CSVs.
- Changed the containment filter to keep glia when overlapping boxes have different classes, even if the glia box has a lower score. Boxes of the same class still use score order. The rule applies within each z slice of a tile and channel when IoMin exceeds the configured threshold.
- Corrected the active T70 config comment: `nms_containment_thresh: 0.98` means more than 98% overlap relative to the smaller box, not 60%. Earlier confidence, size, and area filters can still remove a glia box before containment NMS.
- Bumped `FILTER_SCHEMA_VERSION` to 4 so cached filtered CSVs are recomputed under the new rule. The focused detection-filter suite passed all 10 tests in the local `brain_detector` Conda environment; Python compilation and whitespace checks passed.

---

## 2026-10-08 重叠区检测丢失 bug 修复

- 原因：全局 2D 拼接时，旧逻辑无条件丢弃后处理 tile 中心落在重叠区的检测，即使相邻 tile 没有对应检测，导致检测无法进入 Stage 3。
- 修复：`combine_predictions` 只在先前 tile 的同一全局 Z 层、同一细胞类型存在 IoU > 0.4 的框时丢弃重复检测；没有匹配框则保留，并同步保留 tile/slice 溯源。
- 验证：新增重叠区独有检测、重复检测、不同类型和不同 Z 层的回归测试；在 `brain_detector` Conda 环境中，新增测试 3 项及相关流水线测试 2 项全部通过。
- 已生成的全局 2D、Stage 3 及下游 checkpoint 不会自动更新，需要重新生成才能应用修复。

---

## 2026-10-09 Pipeline-wide detection and colocalization provenance (implemented 2026-10-08)

### Completed

- Raw tile detections now carry stable `detection_id`, original TIFF path, raw slice/Z, score meaning, intensity-region meaning, and parent IDs. Each tile/channel has an input manifest recording processed, missing, or unreadable slices and validating the raw CSV. YOLO exports post-model window candidates with patch origins and tile-NMS keep/suppress decisions, winner IDs, and IoU. StarDist exports instance labels, mask areas, centroids, and available polygons.
- Both filtering passes and the standalone refilter tool retain IDs in accepted and rejected CSVs. Rejected rows record the first failing filter; containment NMS also records the winning detection ID, IoMin, and threshold. Per-tile filter manifests bind source, accepted, and rejected files by SHA256. Alignment preserves raw slice/Z and source image; its per-tile manifest validates inputs, offsets, and outputs.
- Dual-exposure fusion writes a new ID linked to both original exposure IDs, the winning box/source image, and fusion IoU. Per-tile fusion manifests record input/output hashes and counts. `fusion_summary.csv` is rebuilt from every tile manifest, including cached tiles during a partial resume.
- Global 2D stitching keeps detection ID and exact tile/slice. Cross-tile overlap rejections record the competing ID and IoU. Z-linked cells keep stable track IDs, exact member detections, representative detection/Z, observed XY envelope, and tracks rejected by the minimum-Z rule; CSV sidecars and Stage 3 manifests validate these outputs.
- Stage 4 colocalization exports stable `coloc_id`, each participating channel's original 3D track and per-Z boxes, accepted soma/TF match measurements, and exclusion decisions. `coloc_result.csv` includes a `source_3d` JSON map, exact source-trace status, and calibrated center coordinates in micrometers. The representative-centered 3D matching box and observed per-Z envelope are labeled separately. Centroid CSVs retain the cell ID and physical coordinates.
- Runtime metadata records model/code hashes, original config/run info, and run history. Tile-position solver, filtering, alignment, fusion, Stage 3, and Stage 4 checkpoints now use content signatures or completion manifests; stale downstream outputs are rebuilt where safe. The stitching XML is hashed for the global stages. README documents file joins, coordinate frames, and legacy limitations.

### Verification and limits

- `brain_detector` Conda environment: `python -B -m unittest discover -s tests -p 'test_*.py' -q` passed 76 tests. `git diff --check` found no whitespace errors.
- No T70 dataset or existing detection results were rerun for this change. New provenance fields appear when the affected stages regenerate. Historical raw detections or track summaries cannot recover original details that were never saved; raw TIFF manifests use path, size, and modification time rather than a full TIFF content hash.

---

## 2026-10-09 Stage 4 soma 3D union and nuclear-marker status

- GFP/RFP soma tracks still match by the configured 3D IoU or IoMin gate. A matched cell now uses the axis-aligned union of both source 3D boxes: min lower and max upper X/Y/Z coordinates. The merged center and per-Z display boxes are recomputed; each original channel track remains available unchanged in `source_3d`, `coloc_source_3d.csv`, and `coloc_source_boxes.csv`.
- Stage 4 applies Sox9 and Olig2 containment independently to the same merged soma geometry. The marker order does not change final cell labels. `coloc_result.csv` now exposes merged 3D center/bounds, `bounds_method`, soma/TF positive channel lists and counts, and negative/single/double/multi positivity status. Its legacy XY box is the union projection for multi-soma matches.
- The Stage 4 code hash invalidates an earlier Stage 4 manifest and rebuilds these outputs from saved Stage 3 tracks; saved raw detections or alignment shifts do not need to be recomputed for this code change. Status is defined at the soma level; two TF assignments do not by themselves prove both markers occupy one nucleus.
- Verification: the full test suite passed 78 tests after the core change; after the viewer label and source-trace test, the focused colocalization suite passed 6 tests and saved-viewer suite passed 16 tests. `git diff --check` reported no whitespace errors. T70 data were not rerun.

---

## 2026-10-12 Channel alignment quality check: offset sensitivity and per-tile plots

Recorded the completed T70 evaluation and the quality-check feature added during the preceding session.

### Implementation and decisions

- Extended `src/utils/validate_align_shifts.py` to quantify saved channel offsets by additional positive/negative X, Y and Z translations. It reuses filtered detections and saved offsets on CPU; it does not rerun inference or optimize/replace the offsets.
- Coordinates remain in the saved final offset frame (Olig2 for T70). GFP is the fixed channel for three pairwise comparisons: GFP/RFP, GFP/Sox9 and GFP/Olig2. Plot coordinate zero means the saved alignment plus zero additional translation.
- Metric: binary 3D occupancy IoU of z-linked detection boxes, including the alignment rasterizer's inferred Z extent for single-slice cells. This is detection-box IoU, not raw-image intensity or segmentation-mask IoU. Pooled IoU is sum(intersection) / sum(union); equal-tile mean and SD are also exported.
- The unaligned baseline applies GFP's saved offset to both raw channels, preserving their original relative displacement while evaluating the same ROI. All shifts and the baseline use one common valid XY/Z footprint; cells outside the ROI can move into it during a scan.
- Retained the original random-tile, random-window held-out mode. Added `sampling.tile_selection="all"` and `sampling.z_selection="center"` for all completed alignment tiles with one center window each. The center is calculated from actual common image-slice support with offset/scan/baseline margins, independently of detection density. Processed-slice manifests are preferred; legacy T70 results use original TIFF filename indices.
- Center sampling requires `held_out=false` and one region per tile. For this run, `min_cells=0` retains sparse/empty tiles rather than selecting stronger signal or replacing tiles. Both-empty union gives undefined IoU (NaN); one-empty occupancy gives IoU zero. Aggregate curves record both `n_tiles` and per-shift `n_defined_tiles`.
- All-tile evaluation uses dynamically scheduled worker jobs and writes each completed tile's CSV into `tile_curves/`, plus `progress.json`. Final tables and `sampling.json` record exact windows, offsets, settings, source support, eligibility and completion. Per-tile checkpoint CSVs provide intermediate results; automatic resume from these evaluation checkpoints is not implemented.
- Added `output.per_tile_plots=true` / `--per-tile-plots`: one 3 x 3 figure per tile, with channel rows and X/Y/Z columns, in PNG/PDF. Each plot uses that tile's own unaligned baseline, saved-alignment line, scanned maximum and exact Z bounds. Empty panels explicitly state that IoU is undefined and retain the actual scan-axis range. `tile_plots/index.csv` maps tiles to figure files.
- Added `--plot-only` to render existing scan tables without loading detections or recomputing IoU. Figure captions explain red curves/points, gray individual-tile curves in the overview, orange unaligned baselines, blue zero-shift lines and black scanned maxima. Lines connect evaluated points; there is no fitted curve. Panels use independent Y scales.

### T70 results2 run and outputs

- Config: `config/EGFR/2/align_validation_t70_all_center240.json`; versioned template: `config_example/align_validation_all_center240.example.json`. The earlier random-window template remains `config_example/align_validation.example.json`.
- Included all 45 completed tiles, one central 30-slice window per tile: 240 um at 8 um Z spacing. XY resolution is 0.65 um/px; occupancy bins are 4 px. X/Y scan +/-30 px at 2 px steps; Z scan +/-5 slices at 1-slice steps. Eight CPU workers were used.
- All 45 tiles completed with no exclusions: 9,855 per-tile scan records and 219 pooled scan points. Zero-additional-shift IoU is defined for 39 tiles per channel; six retained tiles have both-empty center occupancy.
- Current output directory: `Y:/Fengyi/EGFR_brain/T70/detection_results2/alignment_validation2_center240/`. It was renamed from the earlier `alignment_validation_all_center240`; the evaluation config now uses the current name. The earlier 10-tile/80-um output remains in `detection_results2/alignment_validation/`.

| Pair | Unaligned pooled IoU | Aligned pooled IoU | Relative improvement |
|---|---:|---:|---:|
| GFP/RFP | 0.098748 | 0.205529 | 108.14% |
| GFP/Sox9 | 0.089713 | 0.100421 | 11.94% |
| GFP/Olig2 | 0.067794 | 0.074102 | 9.31% |

- Artifacts: `T70_alignment_sensitivity.png/pdf`, `T70_curves.csv`, `T70_pooled_curves.csv`, `T70_summary.csv`, `T70_pooled_summary.csv`, `sampling.json`, `analysis_notes.md`, per-tile checkpoint CSVs, and 45 PNG plus 45 PDF figures under `tile_plots/`.
- Empty-at-zero tiles: `305500_353000`, `305500_364300`, `316800_364300`, `384700_364300`, `396000_319100`, `396000_364300`.

Reproduce the analysis on HPC (CPU only):

```bash
python src/utils/validate_align_shifts.py \
  --sample /rsstu/users/a/agrinba/DeepDesign/Fengyi/EGFR_brain/T70/detection_results2 \
  --eval-config config/EGFR/2/align_validation_t70_all_center240.json
```

Regenerate the overview and all per-tile figures from saved measurements:

```bash
python src/utils/validate_align_shifts.py \
  --sample /rsstu/users/a/agrinba/DeepDesign/Fengyi/EGFR_brain/T70/detection_results2 \
  --eval-config config/EGFR/2/align_validation_t70_all_center240.json \
  --plot-only --per-tile-plots
```

### Interpretation, verification and remaining work

- A nonzero IoU peak alone does not establish an alignment error. The plotted image-center 30-slice region can differ from the solver's detection-centered approximately 50-slice region. In sequential-joint alignment, Sox9 optimizes soma containment against the GFP/RFP collection, while Olig2 also uses fixed Sox9 spatial support; neither directly optimizes the plotted pairwise GFP IoU.
- For the 39 nonempty tiles, median relative extra IoU gains from zero to each tile's scanned X/Y peak were RFP 0.32%/0%, Sox9 0.66%/0.71%, and Olig2 1.25%/1.01%. Most nonzero peak shifts therefore reflect a shallow local IoU landscape. Larger deviations worth investigating include Sox9 X on `305500_341700` (-15.6 um, about 15% extra IoU) and Olig2 Y on `328100_364300` (+9.1 um, about 17.3% extra IoU).
- Center windows may overlap solver data, so this run is a sensitivity evaluation rather than independent held-out validation. Tile overlaps are not deduplicated into a whole-brain estimate. The active T70 job `scripts/logs/lsf_t70_360749.out` explicitly reused old offsets rather than rerunning alignment; current solver code does not by itself establish the exact historical implementation that generated those offsets.
- Verification completed during implementation: 19 focused regression tests passed (`tests.test_validate_align_shifts`, `tests.test_alignment_frames`); a separate smoke run verified serial/parallel equality and PNG/PDF rendering. All 45 real-data center windows were independently checked against source slice counts and saved offset/scan margins. Checked final table sizes, all 45 PNG/PDF pairs, the tile index, representative populated/empty plots, and `git diff --check`.
- Next diagnostic, not yet implemented or run: repeat sensitivity scans in each tile's original solver Z window using its actual optimization target (RFP IoU, Sox9 containment, Olig2 joint score), then inspect clear nonzero improvements and boundary peaks. Do not automatically replace saved offsets with peaks from the current pairwise-IoU plots.

---

## 2026-10-16 自动续跑、分阶段 checkpoint 与 T70 下游衔接

### 背景与问题

- T70 已完成 2D detection、filter、channel alignment 和人工 quality check，本次目标是保留已有结果并继续下游。
- 作业 `387352` 在主流程检查历史配置时退出：`Existing checkpoints lack runtime_config.json provenance`。当前 `config_EGFR_t70.json` 已加载成功；结果目录缺的是历史 `runtime_config.json`，但存在独立对齐流程生成的 `alignment_runtime_config.json`。
- `detection_results3` 中 raw、filtered、aligned 各有 180 份结果 CSV（45 tiles × 4 通道）；当时 `4_2d_filtered` 至下游目录尚无结果文件。
- 原 `start_from_stage>=2` 只禁止重新检测，仍会进入过滤和对齐检查。GFP/RFP 的 filter manifest 嵌入了旧 Sox9/Olig2 参数，导致本通道参数未变也可能被判失效，继而触发对齐重算。全局 2D 与 Z-Link 共用完成记录，也会让 Z-Link 中断导致重新拼接。

### 修改与关键决定

1. **统一自动续跑入口**：移除样本配置中的 `start_from_stage`。每次从入口检查各阶段，复用有效结果、补齐缺失任务。优先从图像目录发现预期 tiles；图像根目录不可用时可从已有 raw CSV 推导，但该回退不能发现从未产生 CSV 的 tile。保留 `stop_after_detection` 和 `stop_before_stitching`。
2. **取消普通通道的重复 CSV**：`pre_align` 且无双曝光时，全局拼接直接读取 `3_2d_aligned`，不再复制到 `4_2d_filtered`。双曝光通道仍经过融合及最终过滤，`post_align` 仍读取最终过滤目录；混合曝光按通道选择输入。`2_2d_filtered` 保留，供对齐和 tile position 求解使用。已有旧目录不自动删除。
3. **按阶段、通道比较配置**：raw inference 比较排除过滤、几何和报告参数；过滤 checkpoint 只依赖本通道参数及源文件内容，不再因其他通道参数变化失效。带 hash 的文件按内容比较，兼容挂载路径变化和仅时间戳变化。
4. **分离对齐与下游 Z-Link 参数**：样本配置新增 `pre_align_params.z_linker`，保存对齐内部临时 linking 原有参数；顶层 `z_linker` 继续控制下游追踪／共定位。旧配置缺少新字段时保留原回退行为。
5. **补建配置快照与历史**：缺少 `runtime_config.json` 时，以当前 `--config` 补建运行记录，并利用已有 `alignment_runtime_config.json` 提供历史对齐上下文。`resume_bootstrap_config.json` 明确标记历史 raw 来源未经验证；每次运行另存解析后的快照到 `run_configs/`，不把当前模型信息冒充为已验证的历史检测来源。
6. **保护已检查的对齐结果**：完整对齐结果的参数、输入或输出出现冲突时，明确报错，不自动覆盖；缺失的输出组可恢复。此次 checkpoint 代码变更显式兼容原 aligner 指纹，未修改其数值对齐算法。文件一致性校验不等于自动完成了人工准确性评估。
7. **同步入口**：更新保存结果的可视化、review GUI 和 pipeline QC，使其支持直接读取 aligned 数据；更新 `scripts/inference_t70.sh` 的续跑说明、10 份 EGFR 与 7 份 TSC JSON 配置及 detection 示例配置。

### 各断点的恢复行为

| 阶段 | 完成记录与恢复方式 |
|---|---|
| Detection | 按 tile／通道复用有效 CSV 和已有 input manifest；补检测缺失通道，损坏的完整结果明确报错 |
| 2D filter | 按 tile／通道 filter manifest 复用；与已有对齐冲突时保护对齐输入 |
| Channel alignment | 检查 manifest、offsets、CSV 行数和坐标系；完整冲突停止，缺失组补算 |
| Fusion／final filter | 按 tile／通道独立复用或重建 |
| Tile positions | 新增 `_solver_manifest.json`，求解完成后立即记录，XML 生成失败不丢失已求位置 |
| XML | 保留 `_pipeline_manifest.json`；求解结果有效时只补 XML |
| Global 2D | 新增 `<channel>_global_manifest.json`，在 Z-Link 开始前提交完成记录 |
| Z-Link | 新增 `<channel>_tracks_manifest.json`；中断或修改 linking 参数时复用 global 2D |
| Colocalization | 先校验上游阶段，再使用 `_provenance_manifest.json` 决定复用／重建 |
| 质心／报告导出 | 新增 `_exports_manifest.json`；从已有共定位结果补导出 |

完整旧版 Stage 3 combined manifest 可校验并拆分接入新 checkpoint，无需重算有效的 2D／3D 输出。恢复规则见 [docs/pipeline_resume.md](docs/pipeline_resume.md)。主要实现涉及 `scripts/run_inference.py`、新增 `src/core/resume.py`、`provenance.py`、`channel_stage3.py`、`point_cloud_aligner.py`、`tile_position_pipeline.py` 和 `src/utils/io.py`。

### 验证与当前状态

- **74 项相关测试通过**，覆盖自动续跑、按阶段配置比较、旧 manifest 兼容、混合曝光输入选择、XML 中断恢复、Z-Link 中断／参数变化后的恢复，以及可视化和 QC 路径。
- 新增 `tests/test_automatic_resume.py`：真实主入口使用临时小数据从已有过滤／对齐结果完成下游，随后再次运行同一命令，验证复用全部 checkpoint、对齐 CSV 和 global 2D 不被重写，且不生成 `4_2d_filtered`。
- 全部 10 份 EGFR、7 份 TSC 配置通过解析检查；修改的 Python 文件编译检查和 `git diff --check` 通过。
- T70 只读抽查：当前对齐设置与保存记录一致；tile `384700_364300` 的四通道 filter／alignment 内容校验通过，可复用。此项不是对全部 45 tiles 大型 CSV 的完整内容验证。
- **本次没有提交 HPC 作业，没有修改 T70 已有结果数据。** EGFR/TSC 配置和提交脚本受仓库现有 `.gitignore` 规则影响，修改保存在本地工作区，不能只用普通 Git diff 判断是否已更新。

### 下一步

使用原 `scripts/inference_t70.sh` 提交 T70，检查日志是否复用检测、过滤和对齐，并从 tile positions／XML、全局 2D、Z-Link、共定位及导出继续。实际 T70 全样本下游尚未运行验证；如果发现已完成结果的真实冲突，应检查具体文件及阶段记录，不直接覆盖人工检查后的结果。

---

## 2026-10-26 对齐层数改为 100、gpu30 作业卡住、续跑 checkpoint 提速

### 背景与问题

- 所有样本的对齐采样层数统一改为 100：12 份 config 的 `sample_z_center_count` 50 → 100（EGFR4、t10、t4、ET10、ETail、TSC10/11/12q/12q_local/12t/18/8）。t70、ERH 原本已是 `sample_z_count: 100`（ERH 实际取第 501–600 层）。
- LSF bme_gpu 作业在 gpu30 上全部卡在 `Starting`，从未进入 `Running`（本人 423258、423391，以及他人 423080）。Slurm 中 gpu30 为 `DOWN+NOT_RESPONDING`，且本账户在 `gpu_partners` 只有 `short_gpu` QOS，没有 bme partner QOS，暂不改用 Slurm。`gpu_l40s` 组实际有 gpu27–31，gpu31 可正常运行，临时用 `bsub -m gpu31` 提交。
- ERH 重跑时 Checkpoint 1 之后长时间无输出；而且在只改了共定位代码的情况下，Stage 2.6 融合和 Stage 3 拼接也被重新计算。

### 修改与关键决定

1. **ET10 结果归档**：改为 100 层后，ET10 因 `check_align_settings` 报 50 → 100 不一致而退出。已将 `3_2d_aligned`、`5_2d_global`、`6_3d_global`、`7_colocalization` 移到 `detection_results_20261021/old_results_align50/`（未删除），保留 `1_2d_raw`、`2_2d_filtered`。其他用 50 层跑过对齐的样本需要做同样的归档。
2. **Checkpoint 1 后的 raw 校验改为只查文件是否存在**（`scripts/run_inference.py`）：原逻辑对每个 tile×通道的 raw CSV 及 sidecar 计算 sha256，并对每张 TIFF 做 stat（ERH 约 19 万次 `/rsstu` 访问）。如今只确认 `*_result.csv` 存在。代价是不再自动发现原始 TIFF 或 raw CSV 被替换；`validate_raw_input_manifest` 保留，可在需要时手动调用。
3. **融合与拼接 checkpoint 只对实际调用的函数做 hash**：原来 Stage 2.6 的 `fusion_code_sha256` 和 Stage 3 拼接签名都对整个 `stitcher.py` 做 hash，commit `93f26c8` 只改了共定位函数 `annotate_soma_with_tf_containment`，也会触发两步重算。
   - 新增 `provenance.source_sha256(module, names)`，只对列出的函数源码和常量做 hash，支持用 `'package.module:name'` 写其他模块里的函数。
   - `stitcher.py` 末尾新增 `FUSION_CODE`（`fuse_dual_intensity_2d` 及其辅助函数、常量、`src.utils.markers:clean_markers`）和 `STITCH_CODE`（`combine_predictions` 等）。
   - `run_inference.py` 的融合签名、`channel_stage3.py` 的 `code_sha256['stitcher.py']` 改为使用上述 hash。Stage 4 共定位签名不变，仍对整个 `stitcher.py`、`run_inference.py` 做 hash。
   - 新增 `tests/test_checkpoint_code_lists.py`：用 AST 追踪列表中函数用到的项目内函数和常量（包括跨模块），有遗漏时测试失败。规则写进了新建的 `CLAUDE.md`。
4. **作业脚本**：`inference_ET10.sh` 增加带时间戳的分步日志（同时写 `.out`/`.err`），python 加 `-u`，并加 GPU 检查和退出码；`inference_ET10.slurm` 资源与 sh 对齐（4 CPU、128G、12h、`gpu:1`），也加了分步日志。

### ERH 双曝光说明

旧作业 401644（10/20）已做过 GFP 双曝光融合，Stage 3 的 GFP 用的就是融合结果（991072 框 / 524897 细胞，与这次重跑一致）。该作业在 Stage 3 共定位时以 exit 140 被终止（24h 时限），`7_colocalization` 为空。本次重跑覆盖 `5_2d_global`/`6_3d_global` 不会改变结果，共定位会首次完成。

另外，ERH 有 15 个 tile 的对齐得分为 0、偏移全为 0（主要在 x=376600 一列，可能是 501–600 层细胞太少的边缘 tile），尚未进一步核查。

### 验证与当前状态

- 本机 `brain_detector` 环境下以下测试全部通过：test_automatic_resume（9）、test_provenance_pipeline（10）、test_pipeline_steps（2）、test_coloc_sources（7）、test_stitcher_overlap（3）、test_pipeline_filter_inputs（3）、test_checkpoint_code_lists（2）。
- 首次使用新的 hash 方式时，已有的融合和拼接 checkpoint 会再失效一次（预计融合约 3 min，拼接十几分钟），之后无关改动不再触发重算。正在运行的 ERH 作业 423504 用的是旧代码。
- 代码改动尚未 commit。

### 下一步

- 用 `bsub -m gpu31` 重新提交 ET10，确认 Stage 2.5 按 100 层重算。
- 检查其他样本（ETail、TSC 等）是否已有 50 层的对齐结果，如有则归档。
- 联系 HPC：gpu30 作业卡在启动阶段；确认 bme GPU 在 Slurm 下的 QOS/分区安排。
- 核查 ERH 那 15 个对齐得分为 0 的 tile。

---

## 2026-10-27 TSC 配置统一为 pre_align，与 ETail 同步

### 背景

TSC 样本（10、8、11、12q、12t、18）准备从头重新检测。原配置混用 `post_align`（TSC8）和 `pre_align`，通道命名不一致（`GFP`/`GFP2` 与 `GFP_3`/`GFP_20`/`GFP_25`），且 12t 的 `GFP_3` 实际指向 `640nm_5`。

### 修改与关键决定

1. 6 份 `config/TSC/*.json` 由同一模板生成，对齐、z_linker、检测和过滤参数与 `config/EGFR/3/config_EGFR_ETail.json` 一致：全部改为 `pre_align`，启用 `tile_position_params`（workers 4），`n_workers` 4，`sample_z_center_count` 100，开启 alignment QC 和 direct_stitching，新增 `stage3_n_workers: null`；删除已不再读取的 `stage_2_75_enabled`、`n_permutations`、`max_soma_sample`。原配置备份在本机 scratchpad（会话临时目录）。
2. **与 ETail 不同之处（TSC 只有 RFP/GFP/Sox9）**：`sequential_joint` 硬性要求 GFP/RFP + Sox9/Olig2，因此改用 `tf_align_mode: "chain"`（GFP→RFP 用 voxel IoU，Sox9→RFP 用 containment）；`stitching_reference_channel` 和 `reference_channel` 均为 RFP（561nm）。
3. **双曝光命名统一为 `GFP` + `GFP2`**：不带下划线，避免 class 字符串中出现伪 marker（`channel_marker` 已能处理 `GFP_3`，但无下划线的命名最稳妥）。文件名匹配均为 `*_{id}_result.csv` 形式，`GFP` 与 `GFP2` 不会互相匹配。第二曝光复用主曝光的对齐偏移；融合对称（得分高者胜出，平分时主曝光胜出）。主曝光沿用各样本原设置：TSC10 为 30（长曝光），其余为短曝光（2/3/5）。
4. YOLO 模型由 `models/train18_best_0515.pt` 改为 `models/train6_1009best.pt`：前者不在 `models/` 中。
5. `pATHXML` 设为 null（tile position 求解后写到 `rfp_dir/xml_merging.xml`）；12t 的相对路径改为绝对路径；TSC8 路径保持 `sample8/aligned/*` 不变，等数据移到 research drive 后再改。

### 验证与当前状态

- 6 份配置均通过 `load_config`、`resolve_align_settings`、`expand_double_exposure_channels`、`tile_position_frame`、`resolve_stop_step` 和 QC `resolve_options` 检查。
- `test_pipeline_steps`（2）、`test_alignment_qc_runner`（5）通过；`test_qc_alignment` 进程以 exit 127 退出，没有输出汇总。该测试不读取配置文件，与本次修改无关，尚未排查。
- **注意**：XML 生成会以 `--force` 在每个通道目录写入 `xml_merging.xml`，会覆盖 12q（`561nm`、`730nm`）和 12t（`561nm`）中已有的 TeraStitcher `xml_merging.xml`。运行前应先备份，备份文件名不要以 `xml_merging_` 开头（以免被当作帧 XML 识别）。
- 尚未提交 HPC 作业。

**同日补充**：TSC 拼接参考帧改为 Sox9（`stitching_reference_channel: "Sox9"`）。Sox9 检测很密集，RFP/GFP 太稀疏，不适合求解 tile 位置。通道对齐参考仍为 RFP。`direct_stitching.enabled` 暂时全部改为 false。`tile_position_params.enabled` 保持 true，因为 XML 由它生成；生成的 XML 写到 `sox9_dir/xml_merging.xml`，会覆盖 12q、12t `730nm` 中已有的 TeraStitcher `xml_merging.xml`，运行前需要备份。

---

## 2026-10-27 模型指纹只看实际加载的 StarDist 模型；检测日志显示 tile 进度

### 背景

T10 在 CPU 节点续跑时报 `Raw detections were produced with different settings/model content (model_content)`。原因是 `model_fingerprints` 对 `stardist_basedir`（`models/`）整个目录做哈希，把 YOLO 权重等无关文件也算了进去；删掉一个不用的 `train18_best_0515.pt` 就让所有已有结果目录的检测复用失败。

### 修改

1. `src/core/provenance.py`：`stardist_basedir` 只哈希 `<basedir>/<stardist_name>/`（StarDist 实际加载的目录），文件键统一用 `/`。新增 `comparable_model_fingerprints`：比较前把 `stardist_basedir` 的记录裁剪到该子目录，兼容旧记录（旧记录哈希的是整个目录）。YOLO 仍按 `yolo_path` 单独哈希。
2. `scripts/run_inference.py`：`validate_reused_provenance` 改用 `comparable_model_fingerprints`。**此文件被 Stage 4 共定位哈希，已完成共定位的样本会重跑一次共定位。**
3. `src/core/worker.py`：Stage 2 检测的“确认通道推理路由”和“✅ Tile … 单通道 2D 特征提取完成”两行加上 `（k/N）`，k 为该 tile 在锚点通道全部 tile 中的序号。worker.py 不参与任何 checkpoint 哈希。

### 验证

- `test_provenance_pipeline`（11，含新增的指纹测试）、`test_automatic_resume`（9）、`test_checkpoint_code_lists`（2）通过。
- 用新规则比对 ET10、ETail、T10、T4、T70 的 `runtime_config.json` 中已保存的指纹，全部一致，不会触发重新检测。
- T10 因 `stitched_direct_4x_config_EGFR_t10` 是用旧 XML 拼的（Stage 2.9 重新求解后 ABS_D 变化）而失败；旧拼图已删除，改用 Slurm CPU 分区（`inference_cpu.slurm`）续跑。

---

## 2026-10-27 对齐 QC 自动挑出可疑 tile

### 背景

可视化发现部分 tile 的通道对齐不理想。原有 alignment QC（`qc.alignment.enabled`，Stage 2.5 之后自动运行）只输出灵敏度曲线，不判断好坏。

### 修改

1. 新增 `src/qc/alignment_flags.py`，在 QC 结束后逐 tile×通道给出 `ok` / `bad` / `insufficient` / `error`：
   - **Sox9 / Olig2（intensity center）**：对固定的 containment 配对，取（核亮区强度质心 − RFP 胞体亮区强度质心）残差向量，逐轴求中位数，并用 bootstrap（固定 seed）估计 SE。若某轴 |中位数| 超过 3 µm（XY）或 4 µm（Z），且不少于 3 SE，则判为 `bad`。配对少于 `sampling.min_pairs` 的判为 `insufficient`，不算 bad。
   - **GFP 等 soma 通道（voxel IoU）**：若 IoU 最优位移超过同样的阈值且比零位移高 ≥5%，或对齐后 IoU 低于未对齐的 1.1 倍（仅当保存的偏移与参考通道不同），则判为 `bad`。
   - 阈值可在 `qc.alignment.flagging` 中修改（`max_offset_xy_um`、`max_offset_z_um`、`min_z_score`、`bootstrap_samples`、`iou_min_gain`、`iou_min_vs_unaligned`），默认值无需改配置。
2. `src/qc/alignment.py`：输出 `flagged_tiles.csv`（非 ok 的 tile，最差的排在前面）和 `tile_verdicts.csv`（逐通道），`qc_report.md` 增加「Flagged tiles」表；`run_details.json` 增加 `flagged`、`insufficient`。`src/qc/run_qc.py` 在 pipeline 日志中以 WARNING 逐条列出可疑 tile。
3. QC 每个 tile 的 checkpoint 签名现在不包含 `flagging` 选项，也不再对 `alignment_flags.py`、`run_qc.py` 求 hash：之后调整阈值或判定逻辑不会触发重新计算 QC。**本次修改了 `alignment.py`，已有的 QC tile checkpoint 会失效一次。**
4. 已有 QC 结果可离线重新判定，无需重算：`python -m src.qc.alignment_flags --qc-dir <结果目录>/qc/alignment`（读取 `run_details.json`）。

### ETail（20261026）上的结果（默认阈值，只读，复制到本地运行）

45 个 tile 中 8 个可疑：293300_324900（GFP x IoU 峰在 +18.9 µm）、293300_347600（Sox9 y +4.1 µm）、315900_370200（GFP z +1 层）、327200_347600（Sox9 y +3.7 µm，206 对）、349800_336300（Sox9 x +3.3 µm）、361100_324900（GFP x −3.9 / y −3.2 µm）、361100_347600（Olig2 x −3.3 µm）、372500_370200（GFP z −1 层，对齐后 IoU 不高于未对齐）。另有 8 个边缘 tile 配对/信号不足，无法判断。

### 验证

- 新增 `tests/test_alignment_flags.py`（6 项）通过；`test_alignment_qc_runner`（5）、`test_alignment_sampling`（8）、`test_checkpoint_code_lists`（2）通过。
- `test_qc_alignment` 进程以 exit 127 退出的原因已查明：本机 matplotlib 绘图触发 Windows 原生异常 `0xc06d007f`（DLL 延迟加载失败），属于本机环境问题，修改前后表现相同。用脚本替换绘图后重跑其串行端到端流程，通过，并确认仅修改阈值时复用 tile checkpoint。

---

## 2026-10-27 ET10 对齐 QC（本机离线运行）

ET10（`detection_results_20261021`，100 层对齐）的 config 中 `qc.alignment.enabled` 为 false，因此之前没有运行过 QC。本次在本机补跑全部 45 个 tile，参数与 config 相同。本机 matplotlib 会崩溃，所以绘图函数换成了写空文件，结果只有 CSV/报告，存放在会话 scratchpad 中，没有写入结果目录。

- 核通道：**Sox9 有 10 个 tile 判为 bad**（282000_365900、304700_354600、304700_377200、316000_377200、327300_354600、327300_377200、327300_388500、327300_399800、338600_377200、361200_388500，残差 3.1–4.5 µm，方向不一致，各 tile 各自偏移）；Olig2 有 3 个（338600_354600、338600_377200、372500_365900）。判为 ok 的 tile，XY 残差中位数约 1.1–1.5 µm，Z 为 0。
- GFP：2 个 tile 的 IoU 峰值偏离（282000_365900 x +4.5 µm、338600_377200 x +7.8 µm），282000_354600 z +1 层；另有 9 个 tile 因「对齐后 IoU 不比未对齐高 1.1 倍」被标记，但 IoU 只有 0.10–0.22，差别很小，可能是 GFP 太稀疏导致规则误报。
- 8 个边缘 tile 配对不足（主要在 399800 和 388500 两列）。

---

## 2026-10-28 ET10 跨 tile 重复检测排查；按通道 2D 拼接方案（仅讨论，未改代码）

### 起因

ET10（`detection_results_20261021`）中，原图上完全重合的一个细胞（全局约 x 3712, y 6434, z 410）在 Stage 4 产生了两条共定位结果：`glia_Olig2_RFP_Sox9`（来源 tile 316000_377200）和 `glia_GFP_Olig2_RFP_Sox9`（来源 tile 316000_365900）。两者都是全局坐标，`tile_name` 只表示来源。

### 诊断

1. **同一个细胞被两个相邻 tile 各检测一次，Stage 3 没有去掉重复。** `combine_predictions` 只在同一 z 层 IoU > 0.4 时才删除重叠区里的检测：
   - Sox9/Olig2：两个 tile 中同一个核错开约 9–11 px，核宽约 12 px，IoU 约 0.1；
   - RFP：一个 tile 的框是 38×38，另一个是 62×64 且完全包住它，IoU 0.36，IoMin 1.0；
   - GFP：IoU 0.49–0.53，被正确去重，所以只有一份。
2. **Stage 4 中的连锁结果。** soma 一对一匹配时，GFP 只能配大的 RFP 框；小的 RFP 框单独成为一个细胞。同通道重复没有合并步骤，`suppress_cross_class_overlap` 只处理 neuron 与 glia 之间的重叠。两份拷贝各自配上了自己 tile 中的 Sox9/Olig2。
3. **不是个别细胞。** 在 316000_365900 | 316000_377200 这条接缝上，每个 tile 的重叠带中约有 10 万个 Olig2 框，两边都保留下来的配对约 5.5 万。
4. **tile 位置求解（Stage 2.9）没有贴合 Olig2 自己的接缝测量。**
   - 66 条 Olig2 接缝中，解出的位置与 Olig2 实测相差：x 中位数 5.0 px、p90 16.6 px、最大 31.8 px，49 条超过 3 px；y 中位数 1.5 px、p90 7.4 px。
   - 推测原因：`model=joint` 假设通道之间的差是平滑的仿射场，但 `alignment_from=old-offsets` 下，实际放细胞用的是 Stage 2.5 的逐 tile 偏移，后者不平滑。于是其他通道的接缝经仿射场混进了 Olig2 的几何。
   - 这条接缝的 Olig2 测量本身较弱（peak_contrast 17.9，其他接缝为 35–58；match_frac 0.35），四个通道测得的 dx 也互相矛盾（−2.7 / 10.6 / 19.7 / 22.0），但状态仍为 ok。
5. **刚性平移模型本身也不够。**
   - 2×2 环闭合误差：Olig2 p50 约 5 px、p90 约 12 px，Sox9 结果相同，说明测量本身是真实的。
   - 错位随 z 漂移（Olig2 重复检测，按 z 分段的直方图峰值）：

     | 接缝 | 错位随 z 的变化 |
     |---|---|
     | 316000_365900 → 316000_377200（东） | dx 恒定约 −10，dy 从 +36 变到 −4 |
     | 327300_365900 → 327300_377200（东） | 恒定约 (−20, 0)，纯求解误差 |
     | 316000_365900 → 327300_365900（南） | 从 (+22, +32) 变到 (+14, −6) |

     每个 tile 只有一个固定位置，不可能在所有深度都对齐。
   - 注意：用最近邻、半径 15 px 统计错位时，稠密通道会把随机邻居当成配对。应改用二维直方图找峰。当天曾因此误判 327300 那条接缝正常。
6. **通道对齐误差会变成其他通道的接缝错位。** 在该细胞处，Olig2 两份拷贝错开约 (−10, +2) px，Sox9 约 (−9, +6) px，多出的 y 分量与 alignment QC 判出的 316000_377200 Sox9 y +5.8 px 吻合。

### 讨论结论与计划（明天继续）

- **原则**：拼接用 2D 检测结果（更稠密，可以按 z 分段测量）。每个通道各自求拼接；GFP/RFP 检测太少时，回退到 Olig2 的结果。
- **核心设计**：把两种对齐分开。
  - 跨 tile 去重和 z-link 在各通道自己的拼接坐标里进行；
  - 共定位时，每个 3D 细胞按其主要来源 tile 换算到 Olig2 坐标系：tile 内局部坐标 + Olig2 中该 tile 的位置 + Stage 2.5 通道偏移。
- **否决硬性中线归属**：严格只保留中线一侧的检测，会丢失只在一个 tile 中检测到的细胞。改为：
  - 配上的保留离本 tile 边缘较远的那个；
  - 没配上的两边都保留。
- **分阶段**：
  - 阶段 0（只读诊断）：每通道 × 每接缝 × 每 z 段，测 2D 重复错位。确认：各通道错位是否不同；z 漂移在各通道间是否一致（决定共用漂移形状还是各自独立求解）；GFP/RFP 的配对数（决定回退阈值）；现有重复率作为基准。
  - 阶段 1：按 z 段用 2D 结果测量接缝（直方图找峰 + 互为最近邻细化；dz 在 ±几层内搜索）。
  - 阶段 2：每个通道各自求随 z 变化的 tile 位置。用稳健加权最小二乘，按接缝段把关质量；检测不足时以接缝段为单位回退到 Olig2 + 通道偏移差。
  - 阶段 3：Stage 3 去重改为配对（IoU 或 IoMin）。
  - 阶段 4：换算到 Olig2 坐标系做共定位。「通道位置 − Olig2 位置」可作为通道偏移的独立对照。
  - 阶段 5：拼接 QC（config 中默认打开）。指标包括按接缝和 z 段的残余错位、残留重复率、环闭合误差。bad 的接缝段降权或回退后重新求解，最多 N 轮，仍不合格的输出 `flagged_seams.csv` 并打 WARNING。QC 的 checkpoint 签名不含阈值。
  - 阶段 6：在 ET10 上做改进前后对比，补单元测试，维护 `STITCH_CODE` 列表。Stage 2.9、3、4 会各重跑一次。TeraStitcher XML 表达不了随 z 变化的位置，图像拼接只能用平均位置；napari 查看器的坐标换算也需相应更新。
- **待决定**：
  1. 共定位继续用 Stage 2.5 的通道偏移（建议），还是改用拼接得出的那套；
  2. 回退阈值：按阶段 0 的数据来定，还是用经验值（例如每个 z 段少于 30 对）。
- **状态**：未改任何代码。分析脚本是临时的，没有保存到仓库；结果见上文的数字。

---

## 2026-10-28 通道 tile 目录名坐标偏移的容差匹配（EGFR batch4 sample4）

### 起因

`lsf_EGFR_b4s4_428803`：488nm（Olig2）有 4 个 tile 的目录名和其他通道差 100（0.1 µm 单位，即 10 µm）：451400/474100/496700/508000 的 `_340700` 在 488nm 下叫 `_340600`，切片文件名前缀也跟着是 `_340600`（z 后缀和锚点完全一致，各 1013 张）。worker 找不到镜像目录，只打 WARNING，写出只有表头的 Olig2 CSV，并当作完成。本样本 `stitching_reference_channel` 是 Olig2，所以还会影响 tile 位置求解（`tile_position_pipeline` 会因 488 目录缺失直接报错）和 488 的 XML。

### 修改

- `src/utils/io.py`：新增 `resolve_tile_dir`（目录名完全一致优先；否则在同级目录里找各坐标差 < `TILE_NAME_TOLERANCE`=1000 的最近目录，等距多个报错，找不到时返回原路径，保持各调用方原有的缺失处理）和 `anchor_slice_key`（把 `<通道tile>_<z>` 切片名换成锚点 tile 名）。容差是代码常量，没有放进 `detection_params`，否则 `raw_detection_settings` 会让已有检测失效。
- `worker.py`：用 `resolve_tile_dir` 找镜像目录，切片 key 换成锚点名，`source_image` 仍记录真实路径；有偏移时打 WARNING。
- `tile_position_pipeline.py`、`solve_tile_positions.py`（frame 通道目录与 aligned CSV 的 slice_name）、`generate_merging_xml.py`（`DIR_NAME` 写真实目录名，切片前缀按真实目录名校验）。
- `stitch_raw_tiles.py`、`align_stitched_channels.py`：通道间按 XML 的 (ROW, COL) 比对 tile 集合，没有 ROW/COL 时退回目录名。
- 查看器/QC：`visualize.py`、`saved_gui.py`、`review_filtered_gui.py`、`alignment_intensity_qc.py`。
- 未改：`refilter_align.py` 用对齐参考通道的目录名建索引（本样本是 RFP/561nm，名字一致）。
- 测试：新增 `tests/test_tile_dir_tolerance.py`，`test_generate_merging_xml.py` 加偏移目录用例。各测试文件单独跑均通过；`test_qc_alignment.py`、`test_tile_2d_sources.py` 在本机因 Qt 崩溃（exit 127），未改动的 HEAD 上同样如此。

### Checkpoint 影响

Stage 1 只检查 CSV 是否存在，不比较代码 hash，已完成的 tile 不会重跑。未改 `stitcher.py`、`run_inference.py`，Stage 3/4 不受影响。

### 数据处理

删除了 `detection_results_20261028/1_2d_raw` 中 451400_340700、474100_340700 的全部文件（各通道 result/candidates/instances/inputs.json）和 496700_340700 的所有 `.part`，共 40 个文件；下游目录当时都是空的。重跑后需检查这 4 个 tile 的 Olig2 通道偏移与相邻 tile 的差（若 x 约多 15 px，说明是真实台面偏差，已被对齐吸收）。

---

## 2026-10-29 ET10 按通道拼接的只读诊断（阶段 0，未改代码）

### 目的

检验 10-28 的方案：channel alignment 之后，每个通道用自己的接缝单独求拼接，再借 Stage 2.5 偏移换算到 Olig2 坐标系，能否消除跨 tile 重复。

### 方法

- 全部只读，脚本和结果在本机会话 scratchpad，没有写入结果目录。
- 第 1 部分：复用 `5_2d_global/tile_positions/seams.csv`（整段 z 的 3D 接缝测量），对每个通道用 `--model free` 的同一套求解函数单独求 tile 位置。
- 第 2 部分：读 `3_2d_aligned` 各 tile 的边缘带，按「通道 × 接缝 × 50 层 z 段」统计两个 tile 之间 2D 框中心差的直方图找峰（dz 在 ±2 层内搜索）。峰附近互为唯一的配对计为重复，共 2623 个 z 段。再按 Stage 3 的判据（同一层、IoU > 0.4）计算各种摆放下重复框被去掉的比例。

### 结果

1. **现状下重复非常多。** 按 z 段计的重复配对中，没被去掉的比例：Olig2 73%，Sox9 79%，GFP 51%，RFP 41%。66 条 Olig2 接缝中，52 条超过一半的重复没被去掉。
2. **只做按通道的刚性拼接不够。**

   | 摆放方式 | Olig2 | Sox9 | GFP | RFP |
   |---|---|---|---|---|
   | 现状 | 73% | 79% | 51% | 41% |
   | 各通道各自刚性求解（free） | 49% | 57% | 30% | 25% |
   | 每条接缝取最优常数（刚性上限） | 38% | 39% | 17% | 20% |
   | 按 z 段，所有通道用 Olig2 的接缝 | 1.3% | 59% | 36% | 22% |
   | 按 z 段，各通道用自己的接缝 | 1.3% | 1.7% | 1.0% | 5.1% |

   （数值为没被去掉的重复比例）
3. **接缝错位随 z 变化。** 同一接缝内，xy 错位在 z 方向上的变化幅度 p50 约 11 px，p90 约 40 px，四个通道相同。
4. **通道之间的差基本是每条接缝一个常数。** 同一接缝、同一 z 段，Sox9 − Olig2 的峰位差：
   - 每段 p50 4.9 px；每条接缝的常数部分 p50 4.7 px、max 11.7 px；随 z 的变化（std）p50 只有 2.3 px。
   - GFP、RFP 的常数部分 p50 分别为 7.0、5.9 px。
   - 39–62% 的 z 段 dz 与 Olig2 不同（差 1 层）。

   这与 alignment QC 中核通道残差中位数约 3.4 px 的量级吻合，即逐 tile 的通道对齐误差。
5. **第 1 部分「free 几何 − Stage 2.5 偏移」约 20 px 的逐 tile 不一致是假象。** 整段 z 测出的接缝混了 z 漂移，刚性求解按通道各自分摊。该量不能直接当对齐 QC 用。
6. **即使在同一 z 段内，tile 平移模型也闭合不上。** 2×2 环闭合误差 xy p50 约 5 px、p90 约 14 px，四个通道相同，dz 有 44–58% 不为 0。说明 tile 内部有平移以外的形变（旋转/缩放）。因此无论刚性还是随 z 变化，任何「每个 tile 一个位置」的全局解，都会在部分接缝上残留 5–14 px。对 12 px 左右的核来说，IoU > 0.4 会失败。
7. **GFP/RFP 的配对数**：每个 z 段中位数约 300 对，但 13–14% 的段少于 30 对，需要回退。Olig2/Sox9 的段几乎都在 100 对以上。

### 结论（建议的方向，待确认）

- 去重不应依赖全局 tile 位置，而应在每条接缝上按「该通道 + 该 z 段」实测的局部错位（dx, dy, dz）去比对。实测上限只剩约 1–5% 的重复。
- 稀疏通道某段配对不足时，用「Olig2 该段的错位 + 本通道该接缝的常数差」回退（通道差主要是常数）。
- 最终坐标仍用现有的全局位置 + Stage 2.5 偏移，共定位不受影响。不需要求按通道、随 z 变化的全局位置，也不需要换算回 Olig2 坐标系。
- 待设计：
  - 胜出规则：选离本 tile 边缘较远的那份，并让同一个细胞的各层都由同一个 tile 胜出，避免 z-link 时两份拷贝错开几 px 被拆开；
  - 接缝错位表的存放和 checkpoint；
  - 环闭合误差带来的残余坐标误差（约 5 px）是否需要处理。

**同日补充：用接缝错位直接求全局位置的效果。** 用每个「通道 × z 段」的接缝实测错位，以稳健加权最小二乘为每个 tile 求一个位置（各通道、各 z 段各求一套）。求解后每条接缝的残余错位：xy p50 约 2 px，p90 约 7–13 px，22–31% 的接缝超过 4 px。原因是第 6 条所说的环闭合误差：一个位置不可能同时满足一个 tile 的四条接缝。

没被去掉的重复比例：

| 方案 | Olig2 | Sox9 | GFP | RFP |
|---|---|---|---|---|
| 现状 | 73% | 79% | 51% | 41% |
| 全局解（IoU > 0.4） | 14% | 19% | 3.3% | 6.9% |
| 全局解（IoU > 0.2 或 IoMin > 0.6） | 6.3% | 6.3% | 1.8% | 1.3% |
| 按接缝实测错位比对（IoU > 0.4） | 1.3% | 1.7% | 1.0% | 5.1% |
| 按接缝实测错位比对（宽松规则） | 约 0 | 约 0 | 约 0 | 约 0 |

全局解已经比现状好很多，剩下的重复集中在环闭合误差大的接缝上。两者可以结合：全局位置决定坐标，去重时再按接缝实测错位比对。（本机 numpy 的 LAPACK `lstsq` 会以 exit 127 崩溃，与 `np.corrcoef` 相同，诊断改用 scipy `lsqr`。）

---

## 2026-10-29 Stage 3 按接缝实测错位去重（Stage 2.97）

### 修改

1. 新增 `src/core/seam_offsets.py`（Stage 2.97，Stage 3 之前运行）：
   - **测量**：对每个通道 × 接缝（EAST/SOUTH）× 50 层 z 段，在 Stage 3 的输入 CSV 上，按 XML 位置摆放后测量两个 tile 拷贝之间的残余错位 (dx, dy, dz)。方法与诊断相同：中心差直方图找峰，dz 在 ±2 层内搜索。
   - **有效段**：重复配对 ≥ 20 且峰对比度 ≥ 5。
   - **回退顺序**：
     1. 坐标系通道该段 + 本通道在这条接缝上的常数差；
     2. 本通道最近的有效段；
     3. 坐标系通道该段；
     4. 坐标系通道最近的有效段。
   - **坐标系通道**：`stitching_reference_channel`，未配置时取有效重复最多的通道。
   - **输出与 checkpoint**：结果写到 `5_2d_global/seam_offsets/seam_offsets.csv`（带 manifest）。签名含输入 CSV 的大小 + mtime、几何、参数和本文件 hash。
   - **配置**：`seam_dedup.enabled`（默认 true），其他参数见 `DEFAULT_PARAMS`。
2. `stitcher.py`：`combine_predictions` 新增 seam 模式（`_combine_predictions_seam`）。
   - 一个检测落在已拼接邻居（含对角）的重叠区内时，先减去该接缝该段的实测错位，再与邻居的同类框比较。IoU > 0.4 或 IoMin > 0.6 判为重复，丢弃。
   - 对角邻居的错位取两条两步路径的平均。
   - 没配上的重叠区检测按同一错位移到邻居坐标系，使同一细胞各层不管来自哪个 tile 都对齐，便于 Z-Link。
   - 重叠区以外的检测坐标不变。
   - 不给错位表时走原来的逻辑。`STITCH_CODE` 已加入新函数和常量。
3. `channel_stage3.py`：读取错位表，传给 `combine_predictions`。启用时 Stage 3 签名加入错位表 hash。
4. `run_inference.py`：在 geom 建好之后、Stage 3 之前调用 Stage 2.97。`pipeline_steps.py` 新增 `stop_after_step: "seam_offsets"`（2.97）。
5. 新增 `tests/test_seam_offsets.py`（8 项）：
   - 合成数据上能按段恢复错位（含 dz）；
   - 回退顺序；
   - 对角路径；
   - 偏 8 px 的重复只有 seam 模式能去掉；
   - dz 匹配；
   - 未配上的检测被移入邻居坐标系；
   - 重叠区外的检测不动。
6. README 和 CLAUDE.md 已更新。

### 验证

- 本机所有测试文件逐个运行均通过（`test_qc_alignment`、`test_tile_2d_sources` 本机 Qt 崩溃，未运行）。
- ET10 2×2 块（316000/327300 × 365900/377200，含最差的几条接缝），用真实的 Stage 2.97 + `_stitch_channel`，结果只写到 scratchpad：

  | 通道 | 判为重复的框（旧 → 新） | 诊断预期 | 重叠区密度 / 单 tile 区密度（旧 → 新） |
  |---|---|---|---|
  | Olig2 | 1.5 万 → 22.1 万 | 约 16.8 万对重复 | 1.79 → 1.21 |
  | GFP | 1.3 万 → 3.1 万 | — | — |

  测量耗时 22 s。新输出中，跨 tile、同层、中心 < 4 px 的框对：
  - Olig2：930 对（共 253 万个框）；
  - GFP：1140 对，其中 1038 对是同一 soma 在两个 tile 中分别判为 glia/neuron。按类去重本来就不比较不同类，留给 Stage 4 的 `suppress_cross_class_overlap` 处理。

  GFP 有两条接缝每段只有约 10 对重复，回退到 Olig2。

### Checkpoint 影响

`stitcher.py`、`channel_stage3.py`、`run_inference.py` 均已修改。各样本 Stage 3（5_2d_global、6_3d_global）和 Stage 4 共定位会各重跑一次，预期如此。Stage 2.97 第一次运行需要读一遍所有 tile CSV 的边缘带。

### 未做

- **随 z 变化的全局 tile 位置**：XML 表达不了随 z 变化的位置，细胞坐标会与拼接图像在接缝附近错开（最多约 40 px）。2026-10-30 决定不做：全局坐标保持 XML tile 位置，本次只解决重叠区去重。
- **检测坐标与拼接图像的一致性（2026-10-30 核对，ET10）**：检测全部在 Olig2 坐标系（Olig2 XML 位置 + Stage 2.5 逐 tile 通道偏移）。Olig2 图像用同一套位置，与检测逐像素一致。其他通道图像用各自独立解出的 `P_c` + 一个全局平移，不含逐 tile 通道偏移，与检测逐 tile 相差 |dxy| p50 14–17 px、p90 21–29 px、最大约 48 px，|dz| 最多 3–4 层。其中大部分是随行列线性变化的平滑场（色差放大率，y 方向约 4–6 px/行）；去掉平滑场后 p50 3.5–5 px、p90 8–11 px，少数 tile 仍有 40 px 以上。
- **重叠区「离边缘较远者胜出」规则**：现在仍是先拼的 tile 胜出（各通道一致，按位置确定）。

---

## 2026-10-31 Stage 2.97 改为从名义重叠出发的 IoU 测量；Stage 3 跨类别去重；ET10 全片测试

### 决定

- 不做「每个通道各自求全局 tile 位置」。全局坐标仍为 Olig2 XML 位置 + Stage 2.5 逐 tile 通道偏移，通道对齐误差留在坐标里，可以接受。
- 去重只依赖按通道、按接缝、按 z 段实测的错位。
- 测量方式与 channel alignment 相同：从名义 15% 重叠、z 位移 0 出发，在重叠体积里找 IoU 最大的位移。每 50 层一块体积，不用一整块，因为错位随 z 漂移。
- soma 通道在 Stage 3 重叠区跨类别去重，glia 优先。
- 验收阈值先看 ET10 的 QC 再定。

### 修改

1. `src/core/seam_offsets.py`（测量部分重写）：
   - 名义偏移 `nominal_offset`，名义重叠区 `nominal_band`。名义步长 = tile_size × (1 − overlap_pct/100)；`overlap_pct` 默认取 `pre_align_params.tile_overlap_pct`（15）。
   - **粗搜**：两 tile 的框按 4 px 体素化，3D FFT 互相关，搜索 ±160 px、±10 层。同一接缝各段的强峰先取中位数作为共同中心，各段再在中心 ±50 px、±3 层内取峰。
   - **细搜**：在粗峰 ±5 px、±1 层内按 1 px 计算框 IoU，分子是配对框交集之和，分母是两体积框面积之和减交集，再做亚像素抛物线拟合。
   - **有效段判据**：一一配对数 ≥ 20（IoU > 0.4 或 IoMin > 0.6）；粗峰 snr ≥ 6，snr 为相关窗口中位数之上的稳健标准差倍数；与相邻 ±2 段的中位数相差 ≤ 15 px、≤ 2 层，否则标为 outlier。
   - 回退顺序不变。输出新增 `n_b, snr, iou, outlier, nom_dx/dy/dz`，`contrast` 改为 `snr`。签名 version 2，`fft_threads` 不进签名。
   - 本机 numpy 的 matmul（BLAS）会以 0xc06d007f 崩溃，细搜改为逐行相乘求和。matplotlib 的 imshow 同样会崩，本机出图改用 PIL。
2. `src/core/stitcher.py`（seam 模式）：
   - 重叠区检测同时与邻居的 glia 和 neuron 框比较。
   - B 为 glia、匹配到的都是 neuron 时，保留先拼 tile 的框，类别改为 glia，坐标不变。决策表记 `relabelled / cross_tile_glia_priority`；被删的 B 框记 `cross_tile_overlap_other_type`。
   - 新 helper `_is_glia` 已加入 `STITCH_CODE`。
   - TF 通道的 class 都是 nucleus，不受影响。
3. 测试：`tests/test_seam_offsets.py`。
   - 合成数据从名义网格出发，恢复每段 (dx, dy, dz)，稠密核和稀疏 soma 各一例。
   - 新增 outlier 和弱段不参与回退的测试。
   - 新增跨类别去重两例：glia 替 neuron；neuron 被 glia 吃掉。
   - 所有测试文件逐个运行通过（`test_qc_alignment`、`test_tile_2d_sources` 本机 Qt 崩溃，未运行）。
4. README Stage 2.97 段落已更新。

### ET10 全片测试

结果只写到 `Y:/Fengyi/EGFR_brain/ET10/seam_dedup_test_20261031/`（含 README），原结果目录未动。测试脚本在会话 scratchpad，没有进仓库。

- **耗时**：测量 8 分钟（4 通道并行，每通道 8 个 FFT 线程）。本机 Stage 3 2D 拼接：Sox9 48 分钟、Olig2 23 分钟、GFP/RFP 各约 3.5 分钟。
- **测量结果**：每通道 990 段（66 条接缝 × 15 段）。没测到的段约 300 个，几乎都是 z 两端没有组织的段（n_a < 20）；配对不足 18–31 个，snr 不足 1–32 个，outlier 3 个。
- **与旧直方图法对比**：两者都测到的段，xy 差 p50 0.1–0.5 px、p90 约 2 px。分歧段（xy > 3 px 或 dz 不同）在同一判据下比较配对数，约 85% 新位移更多，总配对多 6–16%。
- **GFP 的大错位**：接缝 327300_365900 → 338600_365900 上，GFP 每段稳定约 (−37, +48, −3)，Olig2 约 (−6, +4, 0)。差值等于两个 tile 的 Stage 2.5 GFP 偏移之差；alignment QC 也把 327300_365900 的 GFP 判为 bad。旧方法只搜 ±40 px，够不到。
- **去重决策**：被删的重复框，GFP/RFP 约为旧规则的 2 倍，Olig2/Sox9 约为 3.5–4 倍。GFP 跨类别删除 23823 个、改为 glia 8163 个；RFP 分别为 29690 和 9119。
- **2D 残留**：同一层、扣除错位后的残留重复占去重前重复数的比例：GFP 0.1%，RFP 0.2%，Olig2 2.9%，Sox9 1.5%。按峰值不分 dz 统计时为 8–14%，但其中绝大部分落在相邻层（dz = ±1），是 A 漏检、由 B 补上的同一细胞的其他层，Z-link 会把它们连成一个细胞。
- **3D 残留**：重叠区内主要来源 tile 不同、xy < 5 px（核）/ 10 px（soma）、z 范围重叠的 3D 细胞对，减去平移 30 px 的随机对照：

  | 通道 | 旧规则 | 新规则 |
  |---|---|---|
  | GFP | 28.6% | 0.11% |
  | RFP | 25.8% | 0.11% |
  | Olig2 | 49.0% | 1.5% |
  | Sox9 | 49.4% | 3.0% |

  （占重叠区 A 侧 3D 细胞数）
- **检查图**：32 张（4 通道 × 4 条接缝 × 第 175、475 层），在 `review_images/`。
  - 图像定位验证正确：B 按实测错位移动后，与 A 的核重合。
  - 每个被删的 B 框在 A 中同位置都有框。

### 未做 / 待定

- 人工检查图后再决定验收阈值。
- Sox9 剩余约 3% 的 3D 重复，可能来自段内 z 漂移和 dz 取整；可以试 25 层一段（只改配置 `seam_dedup.seg_layers`）。
- 去重 QC 尚未写进 pipeline，等确认后再做。
- 各样本下次运行时，Stage 2.97、Stage 3、Stage 4 会各重跑一次，这是预期的。

---

## 2026-10-31（晚）去重方案经人工确认；接缝去重 QC 接入 pipeline

### 确认

人工检查 ET10 的 32 张检查图后确认效果良好。新版 Stage 2.97 和 Stage 3 跨类别去重保留在 pipeline 中，与上一条记录相同。

### 修改

1. 新增 `src/qc/stitch_dedup.py`，在 Stage 3（拼接 + Z-link）之后、共定位之前运行，只读，默认打开。
   - **3D 残留**：XML 重叠区内，主要来源为 A 的 3D 细胞与主要来源为 B 的 3D 细胞，中心 < 5 px（核）/ 10 px（soma）且 z 范围重叠，一一配对。减去 B 平移 30 px 的随机对照，除以 A 侧细胞数。
   - **2D 同层残留**：按 50 层一段，同一层、< 3 / 5 px 的框对，减随机对照，除以 Stage 2.97 测得的去重前重复数。
   - **决策表计数**：rejected / relabelled 等。
   - **标记**：A 侧细胞 ≥ `min_seam_cells`（200）且 3D 残留 > `max_seam_dup_pct`（10%）的接缝写入 `flagged_seams.csv`，并打 WARNING；默认不中断（`fail_on_error`）。
   - **检查图**：每通道 `image_seams_per_channel`（2）张，分别是最差接缝和中位接缝。层取该接缝配对最多的 z 段中层，裁剪取沿接缝框最密的 512 px。三格：A + 移动后的 B、最终框、B 的删除 / 保留框。标注用英文，因为 Linux 上没有中文字体。
   - **复用**：签名包含 Stage 3 输出文件的 stamp、错位表 hash、几何、计算参数和代码 hash，不含阈值和图片数。签名不变时直接读表（ET10 5 秒），已有 PNG 跳过；签名变化时重算并删除旧 PNG。
   - **命令行**：`python -m src.qc.stitch_dedup <results> [--path-map FROM TO]`。
2. `src/qc/run_qc.py` 新增 `run_stitch_dedup_stage`；`scripts/run_inference.py` 在 `run_stage3_channel_pool` 之后调用。
3. 新增 `tests/test_stitch_dedup_qc.py`（3 项）；README 新增「Seam deduplication QC」一节。所有测试文件逐个运行通过（两个 Qt 测试本机不运行）。

### ET10 测试（测试目录 `seam_dedup_test_20261031`，先对新 2D 结果跑了 Z-link）

- **耗时**：Z-link Sox9 42 分钟、Olig2 20 分钟、GFP/RFP 各约 2.5 分钟。QC 第一次 7.5 分钟（本机，读 Y: 盘），第二次 5 秒、0 张新图。
- **结果**：

  | 通道 | 3D 残留 | 单条接缝 p50 | 单条接缝最大 |
  |---|---|---|---|
  | GFP | 0.21% | 0.02% | 12.5% |
  | RFP | 0.21% | 0.06% | 10.2% |
  | Olig2 | 1.45% | 0.43% | 13.6% |
  | Sox9 | 2.92% | 1.92% | 11.5% |

  按默认阈值标记了 1 条：Sox9 293300_388500 → 304700_388500（461 个细胞，组织边缘）。
- 第一版检查图固定取接缝中段，组织边缘的接缝会裁到空白处，已改为取框最密的一段。

### Checkpoint 影响

改了 `run_inference.py`，Stage 4 本来就会因 `stitcher.py` 的改动重跑，这次不额外增加重跑。

### 待定 / 后续

- 四个 tile 交汇的角落区：对角邻居的错位由两条接缝平均得到，QC 目前只统计相邻两 tile，角落区没有单独统计。ET10 边缘接缝的检查图里能看到第三个 tile 的框，值得以后检查。
- 327300_365900 的 GFP 通道对齐偏差约 50 px（alignment QC 判 bad），去重已吸收，但共定位坐标仍带这个误差。

**同日补充：去掉阈值标记，检查图改为随机抽样。** 按要求删除了接缝标记功能，包括 `max_seam_dup_pct`、`min_seam_cells`、`flagged_seams.csv` 和警告。残留重复统计表和日志里的数字保留。检查图改为每通道 `images_per_channel`（默认 10）张：从本通道实测的（接缝, z 段）中随机抽取，先抽不同接缝，接缝不足时再补其他段。种子由 `image_seed`（默认 0）和通道名决定，结果不变时抽到同一批，已有 PNG 跳过。ET10 测试：首次 8 分钟，生成 40 张图（每通道 10 张，各来自不同接缝）；第二次 5 秒，0 张。测试改为 5 项，全部通过。

---

## 2026-11-02 EGFR 样本复跑准备：统一到 bbox_max=100 和 Stage 2.97 拼接

### 核查结果（只读 manifest）

- 9 个 EGFR 样本的 filter manifest 都是 schema 6，代码 hash 与当前 `detection_filter.py` 一致，glia 优先的 containment NMS 都已生效。
- 与当前 config 唯一的差别：T10、T4、T70、ETail、ET1、ERH 旧结果的 `detection_params.yolo.bbox_max` 为 null，当前为 100。
- 只有 ET10 用了 Stage 2.97 新拼接，Stage 3/4 代码 hash 与当前一致，不用重跑。
- batch4 sample4/5：过滤、对齐为最新；10-30 Stage 3 Sox9 被 OOM kill（128G，4 通道同跑），Sox9（sample5 还有 Olig2）没有 3D 结果，Stage 4 未完成。

### 处理

1. batch4 sample4/5：`stage3_n_workers` null → 2；slurm `--mem` 128G → 240G。直接重新提交即可从 Stage 2.97 续跑。
2. T70 / ETail：`pATHRESULT` 的 `{date}` 改成已有目录（`detection_results3`、`detection_results_20261026`），避免新建目录重跑检测。
3. 6 个 bbox_max 样本：把 `3_2d_aligned`、`5_2d_global`、`6_3d_global`、`7_colocalization`、`qc/alignment`（ERH 另有 `3_2d_aligned_fusion`、`4_2d_filtered`）移到结果目录下的 `old_results_bboxNone/`（附 README）。否则 Stage 2.25 会报 `Filtered checkpoint conflicts with saved alignment`。
   - 模拟 checkpoint 判断：GFP/RFP（ERH 还有 GFPhi）重新过滤，Sox9/Olig2 复用；raw 检测复用（`bbox_max` 不在 raw 签名里）。
   - 重新提交后：过滤 → 对齐（参考通道是 soma，所有通道偏移会变）→ 融合（ERH）→ tile positions/XML → 2.97 → Stage 3 → 去重 QC → Stage 4。

### 未做

- 没有提交 HPC 作业。

---

## 2026-11-02 Alignment QC 兼容通道间 tile 命名微小偏差

- 问题：batch4 sample4（job 1645672）对齐 QC 有 4 个 tile 报 `Missing source image for one-based slice N`：451400/474100/496700/508000 的 `_340700`。原因是 488nm（Olig2）这 4 个 tile 的目录名和文件名是 `_340600`，其他通道是 `_340700`。主流程用 `resolve_tile_dir` + `anchor_slice_key` 能对上，QC 读图只按原始文件名匹配，所以找不到。检测/对齐/拼接/共定位结果不受影响。
- 修改：
  - `src/qc/alignment.py` `extract_pairs`：切片按 `anchor_slice_key` 换成锚点 tile 名再匹配。
  - `src/utils/validate_align_shifts.py` `tile_slice_names`：精确路径找不到时用 `resolve_tile_dir`（容差 1000）找目录，切片名同样换成锚点名。
  - 新增测试 `test_legacy_support_tolerates_drifted_channel_tile_name`。
- 真实数据验证：451400_340700 的 Olig2 1013 张切片全部对上锚点名。
- 影响：QC 代码 hash 变化，下次运行全部 81 个 tile 的对齐 QC 重跑一次；不影响 Stage 2.6/3/4 checkpoint。
- 已知：本地 Windows 上 `test_qc_alignment.py` 的 end-to-end 测试在改动前后都以 exit 127 退出（子进程环境问题），与本次改动无关。

---

## 2026-11-02 ~ 03 Sox9 假阳性：局部 SNR 与分类器离线测试（未改 pipeline）

ET10 共定位中 Sox9 假阳性多，主要来自淡的背景核状结构。StarDist score 区分不开（假阳性也有 0.73）。

- **特征**：每个框计算 mask 外 2–8 px 环形背景（排除所有检测 mask）的中位数和 MAD，SNR = (mean − ring_bg) / ring_MAD。每层计算约 1 秒；主要耗时在读原图和 CSV。
- **亮度绝对值不可用**：不同层的背景相差约 10 倍。环形背景的噪声与背景亮度成正比（MAD/bg ≈ 0.15），说明噪声来自组织纹理。人工选的每层 SNR 阈值（3–15）与背景亮度无关。
- **人工阈值**：9 个 EGFR 样本共 44 层，结果在 `Y:\Fengyi\EGFR_brain\ET10\sox9_contrast_test_20261102\`（每层有 SNR 2–16 的扫描图和标签）。
- **分类器**：输入为 SNR + 层级上下文，对 SNR 单调递增，深度 2。留一组交叉验证的平均平衡准确率：现有过滤 0.681，全局 SNR ≥ 5 0.899，分类器 0.899（最差一层 0.69，全局阈值为 0.62）。用全部特征的模型反而更差（0.883）。
- **验证**：ET10 6 层（训练没用过的 tile）+ TSC FF8/FF9/FW2/FW6 各 3 层。分类器在每层的等效阈值为 SNR 4–8，大多是 5。现有过滤在 TSC 上比分类器多保留 10–30% 的框。结果在 `Y:\Fengyi\EGFR_brain\test\sox9_classifier_20261103\report.html`。
- **待定**：人工检查验证图后，决定是用全局 SNR ≥ 5 还是用分类器。接入时在 Stage 2.25 之前新增特征阶段（读 Sox9 原图，结果缓存），再在 Stage 2.25 按概率或 SNR 过滤；Sox9 参与对齐，所以过滤和对齐以下都要重跑。

---

## 2026-11-03 Stage 4 共定位问题排查：同一细胞被拆成多个结果、TF 标签被抢（未改代码）

在 viewer 里人工检查 ET10（`ET10/detection_results_20261021`，tile 316000_377200 / 316000_388500，z 约 393–412）的 s4 结果，发现 5 个例子，归为 3 类。

### 1. 同一细胞在某个通道断成多段 track，共定位后成了重复细胞（3 例，主要问题）

- **截断原因 A**：`max_cell_z_span`（soma 5、TF 3）。track 从 `first_z` 起满 N 层就强制结束，下一层另起新 track（`z_linker.py:188`）。这批细胞在 z 上常跨 6–7 层。
  - 例：GFP 406–410 + 411。
  - 例：GFP/RFP 都是 393–397，RFP 在 398 另起；Sox9 394–396 + 397–398，正好顶到上限。
- **截断原因 B**：相邻层的框大小突变，IoU 低于 z-link `iou_thresh`，track 断开。
  - 例：RFP 在 z402 的框约 74 px，z403 缩到约 42 px，IoU ≤ 0.32。
  - 第一例 RFP 在 407/408 断开可能也是这个原因。
- **共定位是一对一贪心匹配**（`match_soma_3d_iou`，按 IoU 从高到低，每条 track 只用一次）。一个 GFP 碎片配上一个 RFP 碎片后，剩下的碎片要么互相配成第二个 GFP+RFP 细胞，要么作为单通道细胞追加进结果。
  - 例：GFP_A–RFP_A IoU 0.194 先配上；GFP_A–RFP_B IoU 0.168 因 GFP_A 已被占用而跳过；GFP_B–RFP_B 靠 IoMin = 1.0 配上。
- **匹配之后没有去重**：结果细胞 XY 几乎重合、z 区间重叠或相接，也不会合并（`run_inference.py:1086` 直接追加 unmatched）。
- **TF 标签被抢**：同一 TF 只标给中心最近的 soma（`stitcher.py:850`）。
  - 例：Sox9 `track3d:a562c7b9…` 与 GFP+RFP 细胞 `coloc:bc9cb290…` 完美重合，中心距离约 3.5 px，包含判断全部通过。但它被标给了同一位置的单 RFP 碎片 `coloc:b58df551…`（RFP z401–402，框约 74 px，中心距离 1.08 px），这个碎片成了 RFP+Sox9+Olig2。可用 `coloc_match_evidence.csv` 的 tf_containment 行查。

### 2. 合并后的框超过 bbox_max = 100（1 例）

- `bbox_max` 只作用于每个通道的 2D 框（`detection_filter.py:155`）。`merge_soma_volumes_union` 取的跨通道并集不会再检查尺寸；Stage 4 只有 TF 有 `bbox_max_w/h`。
  - 例：GFP 89×85 和 RFP 75×47 中心错开约 30 px，并集宽 112 px。

### 3. 单层、低分的 soma 拼成多阳性假阳性（2 例）

- 每个通道各一个单层、低分的框，按 IoU/IoMin 拼成多阳性细胞。在原图上看不到 GFP/RFP 细胞。
  - 例：GFP 0.20 + RFP 0.19，四阳性，mean 26078。
  - 例：GFP 被判为 neuron（0.69，2 层）+ RFP 0.155 单层，合并后类别是 glia。
- 共定位只看几何（IoU/IoMin），不看 score、`member_count`，也不看两边类别是否一致。soma 的 1 成员 track 也会保留。

### 拟修改（待定）

1. **优先**：Phase B 之后加共定位后去重。XY IoMin 高、z 区间重叠或相接的结果细胞合并为一个，soma 和 TF 标签取并集。能解决第 1 类的全部 3 例。
2. 并集之后加 soma 尺寸检查，或拒绝源框中心距离过大的配对。
3. 对单层、低分的 soma track 加更严格的跨通道匹配门槛，或拒绝 neuron/glia 跨类别配对。要放在第 1 步之后，否则会把真实细胞的 z 碎片删掉。
4. 调大 `max_cell_z_span` 前，先统计各通道 `member_count` 分布，看在上限处有没有尖峰。

以上改 `run_inference.py` 和 `stitcher.py`，Stage 4 要重跑；如果改了 `combine_predictions` 调用到的函数，还要同步更新 `STITCH_CODE`。

---

## 2026-11-03 Sox9 局部 SNR 过滤接入 pipeline（Stage 2.2），ET10 待重跑

选用全局 SNR ≥ 5（分类器平均效果相同，不值得多维护一个模型）。

- **新模块** `src/core/local_contrast.py`：
  - 计算方法与离线测试完全一致：环形背景 2–8 px，排除所有实例 mask；SNR = (mean − 环形中位数) / (1.4826 × MAD)。
  - 在 ET10 304700_365900 z150 上复算 4138 个框，与离线结果的最大差 7e-15。
  - 速度：约 230 µs/框。ET10 约 3200 万个 Sox9 框，约 2 CPU 小时。
- **配置**：顶层 `"contrast_filter": {"Sox9": {"snr_min": 5}}`，只支持单曝光 StarDist 通道（要用 instances.csv 的多边形）。不写这一节时，所有 checkpoint 签名和对齐设置都不变，其他样本不受影响。
- **Stage 2.2**（检测之后）：
  - 每个 tile×通道写 `1_2d_raw/contrast/{tile}_{ch}_contrast.csv`（detection_id, ring_bg, ring_mad, ring_n, snr）和 manifest。
  - 签名包括：raw CSV 的 hash、instances CSV 的大小、环参数、模块代码 hash。
  - 按 tile 多进程并行，进程数 = SLURM CPU 数。
- **Stage 2.25 / 2.75**：
  - 先跑原有过滤，再去掉 SNR < snr_min 的框。rejected 中的原因记为 `snr_min`，输出 CSV 多一列 `snr`。
  - 环形像素少于 10 个、无法计算 SNR 的框保留。
  - 只有配置了 contrast_filter 的通道，过滤签名里才加入 SNR 表 hash 和阈值；配置后，对齐设置里也会加入 `contrast_filter`。
- `detection_filter.py` 没改，所以其他样本已有的过滤和对齐 checkpoint 仍然有效。`run_inference.py` 改了，按惯例其他样本下次运行时会重跑 Stage 4。
- `refilter_align` / `refilter_detections` 遇到 contrast_filter 通道时直接报错：它们不算 SNR，不能静默跳过。
- **测试**：新增 `tests/test_local_contrast.py`（6 项），相关模块的测试全部通过。

### ET10
- config 已加上 `contrast_filter: {"Sox9": {"snr_min": 5}}`。
- 旧结果已移到 `detection_results_20261021/old_results_sox9_no_snr/`（附 README），包括 3_2d_aligned、5_2d_global、6_3d_global、7_colocalization、qc/stitch_dedup，以及旧的 Sox9 过滤 CSV。
- 重新提交 `scripts/egfr/inference_ET10.slurm` 后的流程：
  - Stage 2.2 计算 45 个 tile 的 SNR
  - 只重新过滤 Sox9
  - 对齐 → tile positions → 2.97 → 3 → 4
- 离线估计 Sox9 每层保留约 51%，现有过滤约 73%。

---

## 2026-11-05 可视化工具：删除 post 模式

post-alignment 流程已不再使用，可视化只保留 `prealign` 和 `2d` 两种模式。

- `src/utils/visualize.py`（2294 → 916 行）：
  - 删除 `_run_post`，以及只有它用到的 helper：tile 重叠边距遮罩、可视化端 size/intensity 预览过滤、全局 CSV → tile shapes、s4 共定位层、Shift+click 共定位 trace、s3 span 调试、pkl 读取、GUI 内 z-link 和共定位重算等。
  - 去掉相应 import（`run_z_linker`、`stitcher` 函数、`detection_filter`）。
  - `_load_tile_csv_shapes` 只负责读框：去掉 `raw_vol`/`filt`/边距参数（已无调用方传入，原 `filt` 分支实为死代码），直接返回 `(shapes, colors, meta)`；`_run_2d` 和 `review_filtered_gui.py` 已同步。
  - `--mode post` 或 config 里 `mode: "post"` 会报错退出，并提示该模式已删除。
- `visualize_gui.py`：Mode 下拉框去掉 post，删除只对 post 生效的 "Result stage" 控件。
- `config_example/visualization_config.example.json`：删除已无人读取的 `z_linker`、`stage`、`filter`、各类 opacity、`sphere_colors`、`marker_colors`；补充 `aligned_filtered` 在 layout v2 下退回 `3_2d_aligned` 的说明。本地 `config/vis_config.json` 中的这些键会被忽略，不影响运行。
- 测试：删除只覆盖 post 模式 helper 的 `tests/test_visualization_tile_selection.py`；`test_saved_pre_gui.py` 的 z-link patch 目标改为 `src.core.z_linker.run_z_linker`。`test_saved_pre_gui`（17）通过；`test_tile_2d_sources`（4）在先创建 QApplication 时全部通过。直接运行时，`_run_2d` 那一项会让进程以 127 退出，HEAD 上也一样，是已有问题。
- 不影响任何 pipeline checkpoint（`visualize.py` 不在 Stage 2.6/3/4 的哈希范围内）。

---

## 2026-11-05 Saved local 视图：s3 3D 框画回本 tile 自己的坐标系

现象：ET10 prealign local 视图里，接缝重叠区的 s3 3D 框偏离细胞，tile-local 2D 框是准的。

- **原因 1（重叠区，主要）**：Stage 3 在重叠区保留先拼接的那个 tile 的框；后拼接 tile 没配上的框会按 seam offset 移进前者的坐标系。全局 3D 框（= track 代表框的全局坐标）因此对上的是邻居 tile 的图像。GUI 只减本 tile 的 XML 位置，差一个 seam offset。316000_388500 GFP：约 40% 的 s3 框来自邻居 tile，左缝偏约 dx +16、dy −6 px，z 也错 0–2 层。RFP 统计相同。
- **原因 2（全 tile）**：s3 行的 xy 来自代表框所在层（`best_box_z`），但 `z` 列是 track 的中位层，约 34% 差 1–2 层。
- GUI 的 x/y/z 换算本身没问题（`max(ABS_D) − ABS_D` 与 Stage 3 的 z0 一致）。
- **修改**（只改 viewer，不碰任何 checkpoint）：
  - `saved_view.read_global_boxes` 加 `z_column`；s3 层按 `best_box_z` 选层、画框（老文件没有这一列时退回 `z`）。local 和 global 视图都生效。
  - local 视图新增 `s3_rows_in_tile_frame`，按 `best_detection_id` 找 Stage 3 输入 CSV 里的源框：本 tile 检测的直接用 tile-local 框和层；邻居检测的用邻居 tile-local 框 + XML 位置差 + seam offset（与 Stage 3 的 `_seam_shift` 相同，按本 tile 层所在段取值）；找不到源框时仍按 XML 放置。
  - seam 表和 seg_layers 取自 `5_2d_global/{ch}_global_manifest.json`：manifest 里的 seam 表 sha256 对不上、或 frame XML 与 manifest 几何不一致时，邻居框退回 XML 放置并打印提示。
  - 每行保留 `stage3_x1..y2`（点击查 PKL track 用）和 `source_tile`。
  - global 视图仍按 XML 放置（各 tile 图像本来就按 XML 叠加）。
  - `[global saved]` 2D 层和 Shift+click 的 track span 没改，重叠区仍按 XML 放置。
  - **s4 层**（local 视图，同一天追加）：换算逻辑抽成 `saved_view.TileFrame`，s3 和 s4 共用。
    - rep-z 行：按 `coloc_result` 的 `tile_name`/`slice_name` 找到主 track 在中位层的成员框（同一切片上宽高完全相同的唯一框；平移不改变宽高），按它换算；找不到时按主 track 代表框的位移平移。
    - union 行：每个 soma 通道的 3D 框（`source_3d` 里的 `x1_3d..`、`z_min/z_max`）按各自代表框的位移换算后重新取并集，画在 `round((z_min+z_max)/2)` 层，与 Stage 4 相同。已保存的 union 不等于这些 soma track 的并集时保持 XML 放置。TF track 不参与并集。
    - s3 和 s4 在同一次打开中共用 tile CSV 和 seam 表的读取缓存。
- **ET10 验证**（316000_388500，与本 tile 自己的检测比较，IoU>0.5 的比例）：
  - 本 tile 来源：1.00。
  - 邻居来源，同层：GFP 0.04（XML 放置、best_box_z）/ 0.10（改前）→ 0.42；±1 层内 0.64；±3 层内仍有约 22% 附近没有本 tile 的检测（本 tile 没检出）。
  - 剩余的主要是 ±1 层误差：seam dz 是每 50 层一个整数。
  - 每个邻居方向都比 XML 放置好，没有符号错误。
  - 处理一个 tile 约 4 秒。
  - s4（同一 tile，35362 行）：rep-z 本 tile 来源 0.94 → 1.00；邻居来源 0.04 → 0.39（±1 层内 0.57）。union 行 11098 个，只有 83 个本 tile 来源的框有变化（本 tile 检测在 Stage 3 被 seam offset 移过）。s4 换算单独运行约 13 秒；viewer 里与 s3 共用 CSV 读取，实际多出约 8–9 秒（读 `coloc_result.csv` 本身约 34 秒）。
- 测试：新增 `tests/test_saved_s3_tile_frame.py`（6 项，含 s4）；`test_saved_pre_gui`（17）、`test_checkpoint_code_lists`（2）通过。

---

## 2026-11-05 Stage 4：跨通道合并前，先在每个 soma 通道内做 neuron/glia 去重

现象：ET10 GFP 同一个细胞在 s3 和最终结果里都是两个（同层一个 neuron_GFP、一个 glia_GFP，IoU 0.59）。

- **原因**：
  - Stage 4 的跨类别去重原来只在 Phase A（跨通道合并）之后跑一次。
  - GFP neuron track 先和 RFP glia track 合并，合并后的细胞框变大、类别变成 glia。去重时这一对已不再是 neuron/glia，于是两个都保留。
  - 另一种情况：glia 先和别的通道合并，框变大后 IoU 掉到 0.5 以下。
  - ET10 全脑最终结果里，同通道 neuron/glia 3D IoU > 0.5、两个都保留的：GFP 5,646 对，RFP 4,876 对。
- **修改**：
  - `stitcher.suppress_cross_class_per_channel`：对每个 soma 通道各自跑一次 `suppress_cross_class_overlap`，参数相同（`cross_class_iou_thresh`、`z_pad_3d`），保留原顺序。
  - `run_inference.py` Stage 4 在 Phase A 之前调用它，Phase A 之后原有的去重不变。
  - 去掉的 track 写进 `coloc_decisions.csv`，`stage = channel_cross_class_suppression`，`channel` 为所在通道。
- **离线验证**（`X:/Fengyi/test_xclass`，ET10、batch4/sample4、TSC FF8、TSC FW2，各取一个 tile 中央 1200×1200 px × 50 层）：
  - 对“现在”的模拟与已保存的 `coloc_source_3d.csv` 完全一致。
  - 细胞数减少 0.7–1.5%；去掉的 292 对全部是两条单层 track（同层或相邻层）。
  - 抽样看图基本都是同一个细胞，多层 neuron track 不受影响。
  - 用 pipeline 里的函数重跑 ET10、FW2，结果与离线测试相同。
- **另查**：Stage 2.25 的 `nms_containment_thresh` 调低（`X:/Fengyi/test_nms`，7 个样本）解决不了这个问题。3D neuron/glia 重复约 98% 是相邻层类别不同，同层的只占约 2%；调低后 3D 重复数反而略增。所以没有改。
- **影响**：
  - Stage 4 哈希整个 `stitcher.py` 和 `run_inference.py`，下次运行会重跑共定位。
  - 新函数不在 `STITCH_CODE` / `FUSION_CODE` 里，Stage 2.6 和 Stage 3 checkpoint 不受影响。
- **待查**：batch4/sample4 的 tile `451400_340700` 2D 各步都正常，但不在 Stage 3 结果里。
- 测试：新增 `tests/test_cross_class_per_channel.py`（3 项，含 ET10 例子）；`test_checkpoint_code_lists`（2）、`test_coloc_sources`（7）、`test_stitcher_overlap`（3）通过。

---

## 2026-11-05 对齐 checkpoint 误报冲突：换行符（CRLF→LF）改变了代码 hash

现象：ET10 重跑 Stage 4（job 1719130）时，Stage 2.5 报 `Existing alignment checkpoint conflicts with inputs or outputs`（282000_354600）。

- **原因**：
  - 输入 CSV 的 hash 与 manifest 一致，只有 `aligner_sha256` 不同。
  - 保存的 `0f042f60…` = 2239e80 版 `point_cloud_aligner.py` 的 CRLF 字节；现在是同一内容的 LF 版（`0d250537…`）。
  - cd135d9 新增 `.gitattributes`（`* text=auto eol=lf`），工作区被转成 LF。代码本身没改。
- **修改**：`tile_alignment_done` 的 `compatible` 集合加入这两个 hash（LF 版也加，之后再改这个文件时，11/4 之后用 LF 跑的样本也不会报错）。
- **验证**：ET10 45 个 tile 的对齐 checkpoint 全部通过，没有报错。本机 env 没装 torch，`test_pipeline_filter_inputs` 无法导入，没跑。
- **ET10 其他 checkpoint**（同样按整个 .py 文件算 hash）：
  - Stage 2.2：`local_contrast.py` 保存的是 LF hash，仍有效。
  - Stage 2.97：`seam_offsets.py` 是 CRLF hash，会重算。
  - Stage 3：`channel_stage3.py`、`provenance.py` 是 CRLF hash，会重算。
  - 这几步只会重算、不会报错，代码没变，结果应相同。上次 2.97+3 约 35 分钟。
- 其他在 11/4 之前跑的样本，下次运行时情况相同。
- **续（同日）**：再次提交（job 1719932）后，对齐已通过，但 Stage 2.9 报 `Tile positions or their inputs changed while global checkpoints exist`。原因相同：`solve_tile_positions.py`、`generate_merging_xml.py` 的 hash 是 CRLF 版。
  - 新增 `local_scripts/migrate_crlf_code_hashes.py`：对每个当前 .py 文件，算出同一内容 CRLF 版的 hash；结果目录里 checkpoint manifest 中出现这个 hash 的，替换成现在的 LF hash。默认只预览，`--apply` 才写入，并在原处保留 `.bak_crlf` 备份。跳过 `run_configs/`、`runtime_config.json`、`old_results*`。
  - ET10 预览：8 个 manifest（tile_positions 2 个、seam_offsets 1 个、`6_3d_global/*_stage3_manifest.json` 4 个、stitch_dedup QC 1 个）。应用后 2.9 / 2.97 / 3 都不用重算，只重跑 Stage 4。
  - 后续阶段只有 Stage 4 的签名包含 stage3 manifest 的 hash，Stage 4 本来就要重跑。

---

## 2026-11-06 Stage 2.9：求解器只哈希影响几何的代码

现象：ET10（job 1720756）手动迁移 checkpoint 后，Stage 2.9 仍报 `Tile positions or their inputs changed while global checkpoints exist`。

- **原因**：`migrate_crlf_code_hashes.py` 只替换了 hash 文本。`_solver_manifest.json` 里 `solve_tile_positions.py` 的 `size` 仍是 CRLF 版（80592，LF 版 79163，正好差 1429 行）。manifest 按 sha256 + size 比较，所以判为输入变了。其余 225 个输入（filtered CSV、offsets JSON）都一致。
  - 已手动把 ET10 的 size 改为 79163（备份 `_solver_manifest.json.bak_size`）。其余 7 个迁移过的 manifest 没有 size 字段问题。
  - `migrate_crlf_code_hashes.py` 现在同时更新 `size`。
- **修改**：
  - `tile_position_pipeline.SOLVE_CODE`：`solve_tile_positions.main()` 用到的函数/常数（含 compare_stitching、point_cloud_aligner、z_linker、io、markers、config.loader 里的 helper）。`SOLVE_CODE_SKIP`：流程不会跑的 XML / `--write-aligned` 写出函数。
  - `provenance.code_sha256`：按源码行算 hash，忽略注释、空行、docstring、换行符，以及 `say`/`print`/`say_scores` 这类日志语句。不用 `ast.dump`，因为它在不同 Python 版本输出不同。
  - `run_tile_position_stage(..., solver_code=)`：给了就用它代替整个 `solve_tile_positions.py` 的文件 hash。
  - 旧 manifest（整文件 hash）：如果当前文件与记录的 hash 一致（LF 或 CRLF 都算），自动升级，不重算。文件真改了的仍会报错。
  - 列表放在 `tile_position_pipeline.py` 而不是求解器里：这样 `solve_tile_positions.py` 一个字节都没变，旧样本才能自动升级。旧样本第一次用新代码跑之前，不要改 `solve_tile_positions.py`，否则还是会报错。
  - 影响：现在 point_cloud_aligner / z_linker / compare_stitching 里求解器用到的函数改了，也会让 Stage 2.9 失效（以前没覆盖）。
- 测试：`test_checkpoint_code_lists`（4，新增 SOLVE_CODE 闭包检查、hash 归一化）、`test_tile_position_pipeline`（6，新增 3 项）通过。

---

## 2026-11-06 可视化：s3 层显示同通道细胞类别去重之后的结果

现象：`6_3d_global/{cid}_3d_tracked.csv` 是 Stage 3 写出的，同通道 neuron/glia 去重（`suppress_cross_class_per_channel`）在 Stage 4 才做，所以 GUI 的 s3 层是去重前的结果，无法检查单通道 3D 去重效果。

- **修改**（`src/utils/saved_gui.py`，只影响 GUI，不影响 checkpoint）：读 `7_colocalization/coloc_decisions.csv` 中 `stage=channel_cross_class_suppression` 的 track_id，从 s3 中去掉这些 track，层名改为 `[s3 after class dedup] {cid}`（球体层也用去重后的行）。被删的 track 不单独建层，免得加载太多。
  - 没有 Stage 4 结果时照旧显示 `[s3 saved summary]`；`3d_tracked.csv` 比 decisions 新时打印提示（需重跑 Stage 4）。
- **验证**：ET10 GFP 10716 / RFP 10439 条删除记录全部能在 s3 中找到，且都是 neuron。`test_saved_pre_gui`（17）通过。

---

## 2026-11-07 Stage 2.25：去掉被 YOLO patch 边切断的重复框（patch_fragment_iomin）

现象：ET10 RFP 同一个 glia 细胞在 s3 里是两条 track（`track3d:2b1d98…` z416–419、`track3d:d878ee…` z414–417），两条都是 glia_RFP，与类别去重无关。

- **原因**（tile 316000_365900，全部 8 个成员框都来自这个 tile）：
  - 细胞位于 4 个 YOLO patch 的交界处（512 px patch，步长 384，交界在 x≈1920、y≈1280）。
  - raw z=423：patch (1536,1152) 看到完整细胞（a445，0.325）；patch (1920,1152) 的框被 patch 左边 x=1920 切断（bec6，0.338）；patch (1536,768) 的框被 patch 下边 y=1280 切断（e7d5，0.293）。
  - tile 内 NMS（`stitchDetection`，只看 IoU>0.4）保留分数最高的 bec6，压掉了完整框 a445；e7d5 与 bec6 IoU 0.37（IoMin 0.81），也留了下来。z=424 情况相同。
  - 同一层有两个框，z-linker 一对一匹配，只能分成两条 track。
  - ET10 全样本：保留框中被 patch 内边切断的 GFP 12.4%、RFP 15.0%；同层同类 IoMin>0.6 的保留框对里，含切断框的 GFP 48%（71k/147k）、RFP 77%（56k/74k），所以 RFP 更明显。
- **修改**（不重跑 YOLO）：
  - 新模块 `src/core/patch_fragments.py`：每层（不分类别）按面积从小到大，框的某条边落在自己 patch 的内边上（±2 px，tile 外边不算），且同层另一个不小于它的保留框盖住它面积的 > `patch_fragment_iomin`，就删掉。patch 位置取自 `1_2d_raw/{tile}_{ch}_candidates.csv`（fused 行用 `winner_detection_id`）。删掉的行写进 rejected CSV，`rejection_reason = patch_fragment`，带 `suppressed_by_detection_id`、`suppression_iomin`。
  - 开关：`detection_params.yolo.patch_fragment_iomin`（null/缺省 = 关）。只对 YOLO；设在 stardist 上报错。
  - Stage 2.25：在共享 filter 之后、SNR 之前执行。Stage 2.75：只在 post_align 时执行（pre_align 的 fused 框已对齐、坐标不在 patch 边上，每个曝光已在 2.25 处理过）。
  - 开启时 filter manifest 的 settings 多一项 `patch_fragment`（参数、本模块 hash、candidates CSV 的 sha256）；关闭时签名不变。**没有改 `detection_filter.py`**，所以其他样本的 2.25 checkpoint 不受影响。
  - `resume.raw_detection_settings` 忽略这个键（不算 raw 检测设置的变化）。
  - `refilter_align` / `refilter_detections` 遇到开启的通道直接报错（与 contrast_filter 相同）。
  - `run_inference.py` 改了，按惯例其他样本下次运行会重跑 Stage 4。
- **ET10 验证**（tile 316000_365900，阈值 0.5，用 runtime_config 的 filter 参数）：
  - 例子里两个切断框（e7d5 z423、1063 z424，覆盖率 0.81 / 0.59）都被删。
  - 删框 GFP 671（0.62%）、RFP 1021（1.08%）；按 Stage 2.5 的 z_linker 参数单 tile 连 3D，track 数 GFP −0.8%、RFP −1.4%。
  - 每通道随机抽 16 个看图：绝大多数是同一细胞被 patch 边切下的一块；覆盖率 0.55–0.57 的个别例子像是相邻两个细胞。阈值 0.6 会漏掉本例的 z=424。
- **对已有样本生效**：在 config 的 `detection_params.yolo` 加 `"patch_fragment_iomin": 0.5`，把 `3_2d_aligned` 及之后的结果（5_2d_global、6_3d_global、7_colocalization）挪走，从 Stage 2.25 重跑（2.25 已有对齐结果时会报错，这是原有的保护）。YOLO 不重跑。
- 测试：新增 `tests/test_patch_fragments.py`（8 项）；`test_checkpoint_code_lists`（4）通过。`test_pipeline_filter_inputs`、`test_automatic_resume` 本机缺 torch 无法导入（已有问题）。

## 2026-11-07 同通道 neuron/glia 去重：加包含判据（cross_class_contain_thresh）

现象：s3 after class dedup 仍有 GFP neuron（z396，31×31）完全落在 GFP glia（z397，64×62）框内（seam tile 316000_377200，`track3d:73937e…` / `track3d:63a612…`）。

- **原因**：`suppress_cross_class_overlap` 只看 3D IoU > 0.5。小框套在大框里，IoU 只有 ≈0.24（IoMin = 1.0）。两框在相邻层，2D containment NMS 也看不到。
- **修改**：`suppress_cross_class_overlap` / `suppress_cross_class_per_channel` 新参数 `contain_thresh`（None = 关）：neuron 体积 ≤ glia 且 IoMin ≥ 阈值时也删 neuron；反过来（大 neuron 包小 glia）不删。decision 行 `reason = inside_glia`，metric 为 IoMin。`run_inference.py` 读 `z_linker.soma.cross_class_contain_thresh`（默认 0.8），Phase A 前后两次去重都用。
- `run_inference.py`、`stitcher.py` 改了：下次运行所有样本重跑 Stage 4（colocalization）。
- 测试：`test_cross_class_per_channel` 新增 2 项（本例被删；大 neuron 包小 glia 保留），共 5 项通过；`test_checkpoint_code_lists`、`test_detection_filter` 通过。

## 2026-11-08 TF 共定位改为逐 soma 通道判定（soma_channel_rule = all）

现象：GFP+RFP 细胞（seam 338600_388500+338600_399800，z419–423，`coloc:be92311d…`）被标成 Sox9+，但细胞本身不表达 Sox9。

- **原因**：Phase A 合并后 soma 框取 GFP/RFP 的并集。这里 RFP 框（score 0.32，74×70 px）是 GFP 框（38×38 px）的两倍，并集就等于 RFP 框。旁边的 Sox9 核（多半是贴着神经元的星形胶质细胞）在 RFP 框内，中心距 17.3 px，上限 25.5 px，能通过。用 GFP 框判的话两条都不过：Sox9 下沿超出 GFP 框 4 px，中心距 20.5 px，上限 13.5 px。
- **修改**：`annotate_soma_with_tf_containment` 新参数 `soma_channels`。给出时，合并细胞里每个 soma 通道在 `source_tracks` 中的原始框各算一个 gate（包含 + 中心距），TF 要通过全部 gate 才归给这个细胞。多个细胞都接受同一个 TF 时，最远 gate 距离最小的胜出。没有 soma 通道 track 的细胞回退用自身框。单通道细胞的结果和以前一样。
- 配置：`z_linker.tf.soma_channel_rule`，可选 `all`（默认）或 `union`（旧行为），写其他值报错。
- `match_evidence.csv` 新增 `tf_gates` 列（JSON，列出每个 soma 通道的中心距和比值）。`center_distance*` 两列改记比值最大的那个 gate。
- `run_inference.py`、`stitcher.py`、`coloc_sources.py` 改了：所有样本下次运行会重跑 Stage 4。Sox9+/Olig2+ 的计数预计会下降（只影响多通道 soma）。
- 测试：`test_coloc_sources` 新增 2 项（本例在 all 下不再是 Sox9+、union 下仍是；Olig2 在中心仍匹配；无 soma 通道 source 时回退），共 9 项通过；`test_checkpoint_code_lists` 通过。其余测试文件逐个跑通过；`test_qc_alignment`、`test_tile_2d_sources` 在本机原生崩溃，原代码上也一样（与本次无关）。

## 2026-11-08 TF 共定位 all 规则：z 改回按合并 soma 判定

现象：ET10 tile 327300_388500 的 GFP+RFP glia（`coloc:3844a55f…`），Sox9 核（`track3d:e4981edb…`，z425–427）在两个框的中心，却是 `unmatched_tf / no_accepted_soma`。

- **原因**：上一条改动把 z 包含也改成了逐通道判断。GFP track 只有一层（z427，member_count=1），ET10 的 `containment_z_pad = 1`，要求 Sox9 zmin ≥ 426，实际 425，不过；RFP（z425–428）能过。旧 union 规则下能匹配，这是 all 规则带来的假阴性。
- **修改**（`annotate_soma_with_tf_containment`）：xy 包含和中心距仍逐个 soma 通道判；z 包含改用该 soma 自身（合并后）的 z_min/z_max。上一条的 Sox9 误配例子是被 GFP 框的 xy 条件拒掉的，不受影响。
- `stitcher.py` 改了：所有样本下次运行重跑 Stage 4。
- 测试：`test_coloc_sources` 新增本例回归测试，共 10 项通过；`test_checkpoint_code_lists`（4）、`test_cross_class_per_channel`（5）通过。

## 2026-11-09 tsc11 在 gpu18 上 StarDist 加载失败（节点问题，未改代码）

现象：tsc11（job 1773560，gpu18）阶段 2 一开始就退出，StarDist 报 `CUDA_ERROR_DEVICE_UNAVAILABLE`（device ordinal 1）。TSC10（gpu43）同样的配置正常。

- 最初怀疑 GPU 是 Exclusive_Process 模式（双卡时每个 worker 的 TF 放在另一块卡上，每块卡有两个进程）。在 gpu18 上用 `srun` 查到 compute_mode 为 `Default`，排除了这个原因，为它加的 worker 改动已撤回。
- 目前判断是 gpu18 的某块卡本身不可用（被占用或状态异常）。处理方式：提交时加 `--exclude=gpu18`。
- `inference_tsc11.slurm` 的 GPU 检查改为同时输出 compute_mode，以后能直接从 .out 里看到。

## 2026-11-09 TF 共定位 z 条件改为“TF 至少一半的层落在 soma z 范围内”（未提交，规则待定，见文末“交接”）

现象：tile 327300_388500 的 GFP neuron（`track3d:9177120871d0…`，只在 z409 检出，score 0.247）和 Olig2 核（`track3d:ec7612ce5c0b…`，z408–410，xy 在 GFP 框中心）没有共定位。同一位置的 Sox9（`track3d:245491e904…`，z409）按 GFP 框算三项都能过，但也没挂上，原因未查（可能 GFP 在 Stage 4 被跨类 dedup 删了、和 RFP/GFP2 合并后过不了 all 规则，或者 Sox9 被别的 soma 抢走）。要查需要该样本（含 Olig2 通道）的 `7_colocalization/coloc_decisions.csv`、`coloc_source_3d.csv`，按这三个 track_id grep。

- **原因**：旧规则要求 TF 的整个 z 范围都在 soma z 范围内，`containment_z_pad` 只能加在一侧。单层 soma 包不住上下各多一层的核。
- **修改**（`stitcher.py`）：新增 `_tf_z_contained(t_zmin, t_zmax, s_zmin, s_zmax)`，规则是 `soma.z_min − 0.5 ≤ (tf.z_min + tf.z_max)/2 ≤ soma.z_max + 0.5`，即 TF 至少一半的层与 soma 重叠，不加 padding。`annotate_soma_with_tf_containment` 调用它，去掉了 `z_pad` 参数；xy 包含、中心距、all 规则都不变。
  - 中间版本用过 `cz`（`int(median)`），偶数层 TF 会被向下取整（[408,409] → 408），导致本来能过的被拒，所以改用真实中点。
  - TF 的 `max_cell_z_span=3`，所以新规则下 TF 最多在 soma 上下各多出 1 层。
- `run_inference.py`：Stage 4 不再读取 `z_linker.tf.containment_z_pad`；`coloc_match_evidence.csv` 中 tf_containment 行的 `z_pad` 列为空。
- **没改** `point_cloud_aligner._containment_score`（Stage 2.9 / 通道对齐用，在 `SOLVE_CODE` 里），它仍用 `containment_z_pad`。改了会让已有 tile 位置失效、流程停下。所以配置里的 `containment_z_pad` 不能删。
- `stitcher.py`、`run_inference.py` 改了：所有样本下次运行会重跑 Stage 4。
- 测试：`test_coloc_sources` 新增本例回归测试（[408,410]、[408,409]、[409,410] 匹配；[409,411]、[407,409]、[407,408] 不匹配），共 11 项通过；`test_checkpoint_code_lists`、`test_cross_class_per_channel` 通过。

**新旧规则对比**：脚本 `src/utils/compare_tf_z_rule.py`（读已有的 `6_3d_global/*_3d_tracked.pkl`，按 `run_inference.py` 复现 Phase A，然后对每个 TF 通道分别用新、旧 z 规则跑 Phase B；旧规则通过替换 `stitcher._tf_z_contained` 实现）。在其他电脑上重跑：

```
cd Y:\Fengyi\brain_detector
set PYTHONPATH=.
<brain_detector env python> src/utils/compare_tf_z_rule.py --out W:/Fengyi/tf_z_rule_compare ^
    Y:/Fengyi/TSC_brain/sample10/detection_results_20261107 ^
    Y:/Fengyi/TSC_brain/sample8/detection_results_20261107
```

输出在 `W:\Fengyi\tf_z_rule_compare\`：`summary.csv`、`changed_tfs.csv`（每个变化的 TF 的 track_id、坐标、新旧 soma，可在 GUI 里定位）、`1_summary.png`、`2_z_patterns.png`、`3/4/5_examples_*.png`（XY + XZ 示意图）。需要 Sox9 pkl（各约 2 GB），本机内存够用。

**对比结果（sample10 / sample8，Sox9，旧规则 `containment_z_pad=1`）**——新规则整体**更严**，不是更宽：

| | sample10 | sample8 |
|---|---|---|
| 旧规则匹配的 TF | 94,958 | 98,746 |
| 新规则匹配的 TF | 77,901 | 81,538 |
| 只有新规则匹配（gained） | 2,323 | 1,982 |
| 只有旧规则匹配（lost） | 19,380 | 19,190 |
| 匹配到不同 soma | 911 | 841 |
| Sox9 阳性 soma：旧 → 新 | 74,340 → 64,423（−13%） | 81,739 → 70,821（−13%） |

- gained 共 4,305 个，全部是“TF 有 3 层，soma 只在中间那 1 层”（即 Olig2 这种情况）。
- lost 共 38,570 个，全部是“TF 只有 1 层，与 soma 的 z 范围**完全不重叠**，紧挨在 soma 上一层（20,919）或下一层（17,651）”。旧规则的单侧 z_pad=1 放过了它们。这些 soma 的层数：1 层 21,831，2 层 9,935，3 层 4,076，4 层及以上 2,728；neuron 24,501，glia 14,069。
- switched 中 1,545 个是“1 层 TF 与 soma 重叠，但被分给了别的 soma”（因为 lost 的那些不再参与竞争）。

**交接（换电脑后从这里继续）**

1. **待定（需要人决定）**：只有 1 层、在 soma 相邻层（相距 8 µm）、xy 和中心距都满足的核，算不算共定位？
   - 算 → 规则改成“新规则 OR 旧规则”：`_tf_z_contained` 里返回新条件 `|` 旧的单侧 pad 条件（需要重新传入 `containment_z_pad`，即把 `run_inference.py` 和函数签名里的 z_pad 加回去）。效果：旧的全部保留，再加 4,305 个。
   - 不算 → 保持现在的代码。
   - 先看示例图再决定（第 2 步）。
2. **出图还没完成**。`W:\Fengyi\tf_z_rule_compare\` 里只有第一次运行的 `summary.csv`、`changed_tfs.csv`，没有 `soma_gates` 列，所以示例图要完整重跑一次（约 8 分钟）：
   ```
   set MKL_THREADING_LAYER=SEQUENTIAL
   set PYTHONPATH=.
   <env python> src/utils/compare_tf_z_rule.py --out W:/Fengyi/tf_z_rule_compare ^
       Y:/Fengyi/TSC_brain/sample10/detection_results_20261107 ^
       Y:/Fengyi/TSC_brain/sample8/detection_results_20261107
   ```
   之后只改图的话用 `--out W:/Fengyi/tf_z_rule_compare --replot`，不用重新读 pkl。脚本在 F: 盘那台电脑上的首次运行，画图时崩了（`0xc06d007f`，numpy 默认 MKL 线程层下矩阵乘法崩溃）；设 `MKL_THREADING_LAYER=SEQUENTIAL` 就好了。别的电脑不一定需要。`compare_tf_z_rule.py` 出图后还没人看过效果，需要检查标签是否重叠。
3. 决定后：更新 `test_coloc_sources` 中 `test_tf_z_uses_representative_layer_inside_soma_range` 的期望值，跑 `test_coloc_sources`、`test_checkpoint_code_lists`，再提交。目前的改动都**还没提交**（`stitcher.py`、`run_inference.py`、`tests/test_coloc_sources.py`、`src/utils/compare_tf_z_rule.py`、本日志）。工作区里原本就有的 `saved_gui.py` / `test_saved_pre_gui.py` 改动和本次无关。
4. 原始问题里的 Sox9（`track3d:245491e904…`）为什么没挂上 GFP，还没查（见本条开头）。

## 2026-11-09（续）TF z 规则对比：ET10 4 个 tile；GUI 可显示变化的 TF（未提交，规则仍待定）

换到新电脑（conda env 在 `C:\ProgramData\miniconda3\envs\brain_detector`；旧电脑的 `W:\Fengyi` = 这台的 `X:\Fengyi`）。

- **TSC 重跑出图**：sample10 / sample8 数字与上一条完全一致，图在 `X:\Fengyi\tf_z_rule_compare\`。
- **ET10**（只有 ET10 用的是当前 pipeline）：tile 327300_388500、327300_377200、316000_388500、316000_377200，结果在 `X:\Fengyi\tf_z_rule_compare_ET10\`。

  | | Sox9 | Olig2 |
  |---|---|---|
  | 旧 / 新规则匹配的 TF | 58,040 / 54,275 | 36,280 / 34,152 |
  | gained / lost / switched | 2,070 / 5,835 / 494 | 1,802 / 3,930 / 286 |
  | TF 阳性 soma 旧 → 新 | 47,406 → 46,183（−2.6%） | 31,465 → 30,635（−2.6%） |
  | matched soma 为 neuron 的比例：lost / 新旧相同 / gained | 59% / 51% / 52% | 63% / 55% / 72% |

  - 变化模式与 TSC 相同（gained = 3 层 TF 包住 1 层 soma；lost = 1 层 TF 紧贴 soma 上/下一层）。影响比 TSC（−13%）小得多。
  - 原始 Olig2 例子（`track3d:ec7612ce5c0b…`）在新规则下匹配到 GFP+RFP soma（gained）。
  - neuron 比例：新旧都匹配的 Sox9 也有一半是 neuron，所以这个比例不能用来判断 lost 是否错配。
  - Sox9 `track3d:245491e904…`（交接第 4 条）：按现在的代码，新旧规则下都挂在 GFP `9177120871d0…` + RFP `e61e163353ab…` 这个细胞上（旧 GFP+RFP+Sox9 → 新 GFP+Olig2+RFP+Sox9）。之前看到没挂上，应是 ET10 已保存的 s4 用较早的代码跑的，不需要再查。
- **`compare_tf_z_rule.py`**：
  - 新增 `--tiles a,b,c`（逗号分隔；保留任一成员框在这些 tile 的 track）；
  - TF 通道逐个载入；
  - `summary.csv` 加 `{kind}_neuron`；
  - `changed_tfs.csv` 加 `tf_best_detection_id`、`tf_best_box_z`，`soma_gates` 每项末尾加 best_detection_id、best_box_z；
  - 修了 `1_summary.png` 标签重叠；
  - 新增 `somas.csv`：每个 Phase A soma 一行，新旧规则下的 marker 组合（`old_combo`/`new_combo`）、挂上的 TF track（`old_tfs`/`new_tfs`）、各 soma 通道 track 的框和代表框（`gates`，GUI 定位用）。
- **GUI 新模式 `zrule_compare`**（`saved_gui.run_saved_zrule_compare`；launcher Mode 下拉框，“Z-rule comparison” 填对比输出文件夹 → config `tf_rule_compare`；命令行 `--mode zrule_compare`）：
  - 只显示原始图像和对比结果，tile-local。每个 marker 组合一层（与 s4 相同，neuron/glia 不分），层名带删除/保留/新增个数。
  - 每个 soma 画成各 soma 通道 track 的 3D 并集框，画在其 z 范围的每一层：白 = 新旧组合相同（保留），黄 = 只有旧规则是这个组合（删除），蓝 = 只有新规则是（新增）。组合变化的 soma 同时出现在两层。
  - 各 soma 通道 track 按 s3 层的方式（代表检测框 + seam offset）放回本 tile 坐标系。
  - 不含 TF 的组合（GFP、RFP、GFP+RFP）默认隐藏，因为它们的变化只是 TF 层的镜像。
  - 点框时状态栏显示状态、新旧组合、soma z 范围，终端打印 TF track id。
  - ET10 tile 327300_388500（GUI 编号 [023]）离线检查：50,238 个 soma，GFP/RFP track 全部找到源检测，没有退回 XML 放置。
  - 这次加在 prealign 模式里的 6 层 overlay 已删除，被这个模式取代。
  - `test_saved_pre_gui`（17）、`test_saved_s3_tile_frame`（6）通过。不影响任何 checkpoint。
- **下一步**：在 GUI 里看 lost 的例子，决定“新规则”还是“新 OR 旧”（见上一条交接第 1、3 条）。

## 2026-11-11 TF z 规则对比：ET10 old vs nucleus（未提交，规则仍待定）

- **补记（2026-11-09 17:15 的改动，当时没写日志）**：`compare_tf_z_rule.py` 新增 `--base`/`--cand`（`old` / `new` / `nucleus`）和 `--nucleus-iomin`（默认 0.7）。`nucleus` = new 规则 + 同层 2D IoMin ≥ 0.7、一一对应的不同通道 TF track 合并为同一个核；合并后任一 track 按 new 规则过 z 即整个核通过（例：Olig2 只有 1 层在 soma 旁，但配对的 Sox9 伸进 soma）。未合并的 TF 与 new 完全相同；xy 包含、中心距仍各用自己的框。只在对比脚本里，pipeline（`stitcher._tf_z_contained`）没改。
  - 当时已跑 ET10 new vs nucleus：`X:\Fengyi\tf_z_rule_compare_ET10_nucleus\`。
- **本次**：ET10 同 4 个 tile，`--base old --cand nucleus`，结果在 `X:\Fengyi\tf_z_rule_compare_ET10_old_vs_nucleus\`（约 8 分钟）。"old" 是在同一份 Stage 3 上用当前 Stage 4 代码按旧 z 规则重算，不是读已保存的 s4（那是更早的代码跑的）。

  | | Sox9 | Olig2 |
  |---|---|---|
  | old / nucleus 匹配的 TF | 58,040 / 55,395 | 36,280 / 35,535 |
  | gained / lost / switched | 2,840 / 5,485 / 552 | 2,821 / 3,566 / 301 |
  | TF 阳性 soma old → nucleus | 47,406 → 46,991（−0.9%） | 31,465 → 31,624（+0.5%） |

  - Sox9-Olig2 配对的核 368,180 个。
  - 与 old vs new（−2.6% / −2.6%）相比，nucleus 补回了一部分：Sox9 lost 5,835 → 5,485，Olig2 lost 3,930 → 3,566，gained 都增加约 1,000。
- **下一步**：GUI `zrule_compare` 模式填这个文件夹，看 lost（黄）的例子，决定用 new / nucleus / new OR old。

## 2026-11-11（续）残片 soma 的来源；测试脚本 relink_soma_test.py（未提交，pipeline 未改）

- **现象**（GUI 例子，ET10 全局约 x 5176, y 6970, z 426–431）：一个 GFP+RFP 细胞在 Phase A 里被拆成 3 个 soma：本体（GFP d36db2b1 + RFP ef1aa108）、RFP 261e19e9（z428 单层 glia，score 0.16）、RFP a4465ac5（z431 单层 neuron，score 0.20）。Sox9 在不同规则下在这些碎片之间挪动（nucleus 下挪到 261e，old 下 a4465 多算一个 RFP+Sox9）。
- **原因链**：
  1. Stage 3 z 连接只连同类（`z_linker._match_sparse` 的 base 检查），z428 的 glia 框连不上 z429–431 的 neuron track；
  2. z431 两个来自不同 tile（316000_388500 / 327300_377200）的同一细胞框 IoU 0.33 / IoMin 0.49，没过跨 tile 去重阈值（0.4 / 0.6）；
  3. Phase A `match_soma_3d_iou` 一对一，GFP 只配 ef1a，另两条 RFP 成了独立 soma（与 GFP 的 3D IoMin 0.49 / 0.94）；
  4. `suppress_cross_class_overlap` 只删 neuron 且要求 neuron 不大于 glia；同类之间无去重。
- **规模**（old vs nucleus 的 somas.csv）：残片 soma（与更大 soma 的 3D IoMin ≥ 0.5 / 0.8）12,897 / 6,914 个（8.9% / 4.8%），多为单通道单层。switched TF 约 60% 涉及残片，lost 只约 7%。
- **测试脚本 `src/utils/relink_soma_test.py`**：复用 compare_tf_z_rule.py（不改它），只对 soma 通道从 `5_2d_global` 重做 Stage 3 后半段：
  - 修复 B：同层不同 tile 的框 IoU > 0.25 或 IoMin > 0.45 视为同一细胞，留高分框（glia 优先改标）；
  - 修复 A：z 连接不分 neuron/glia；含 glia 成员的 track 记为 glia（用户决定）。
  - 额外输出 `relink_changes.csv`、`relink_dropped.csv`、`relink_settings.json`，somas.csv 多 `relinked` 列；GUI `zrule_layer_rows` 有此列时点框打印出来。
- **ET10 4 tile，old vs nucleus**（`X:\Fengyi\tf_z_rule_compare_ET10_relink_old_vs_nucleus\`，约 8 分钟）：
  - 删框 GFP 4,735 / RFP 4,509；混合类别 track GFP 7,308 / RFP 8,503；与 Stage 3 不同的 soma track 13,871。
  - Phase A soma 144,972 → 139,679；neuron 105,573 → 100,063，glia 39,399 → 39,616。
  - 残片（IoMin ≥ 0.5 / 0.8）12,897 / 6,914 → 9,994 / 5,188。
  - Sox9：lost / gained / switched 5,485 / 2,840 / 552 → 5,316 / 2,480 / 404；Olig2：3,566 / 2,821 / 301 → 3,412 / 2,664 / 217。
  - 例子细胞合成一个 soma（RFP track 493fda0a，z428–431），两种规则下都是 GFP+Olig2+RFP+Sox9，类别 glia（因含 261e 的 glia 层）。
- **下一步**：GUI 里对照两个文件夹看修复效果，抽查 `relink_dropped.csv` 有无误删相邻细胞；剩余残片是否还需要 Phase A 吸收。

## 2026-11-12 四通道细胞被 nucleus 规则删掉 Sox9：z 跨度上限造成的残片抢走 TF（未改代码）

- **现象**（GUI zrule_compare，relink old vs nucleus，tile 坐标 z431, x1759, y923；全局约 x 6970, y 7867）：GFP eca5a303 + RFP 61c848ee（z424–429）旧规则 GFP+Olig2+RFP+Sox9，nucleus 规则变 GFP+Olig2+RFP。Sox9 6777d010（z428–430）和 Olig2 11e0c4ac（z428–430）都 switched 到 GFP 07825977。
- **原因**：
  1. GFP 07825977 只有 z429 一层，xy 框与 eca5 几乎相同（IoU 约 0.95），是同一个细胞。Stage 3 `z_linker` 在 track 达到 `max_cell_z_span=5`（eca5 = z424–428）后关闭，z429 只能另起一条 track（span-cap 残片，与 11-11 那条的类别/跨 tile 残片来源不同，`relink_soma_test.py` 不处理）。
  2. Phase A 一对一配对：RFP 61c8 已配 eca5，07825977 成了单独的 soma。
  3. 旧规则下 3 层 TF 包不进 1 层的残片，只有本体能接；new/nucleus 规则下两者都能接，`annotate_soma_with_tf_containment` 选“最远 gate 距离最小”的：残片 1 个 gate 4.45 px，本体 GFP gate 5.16 px / RFP 3.96 px，残片以 0.7 px 之差胜出。
- **规模**（ET10 4 tile，`somas.csv`；残片判据 = 同通道 track 紧接在一个满 5 层 track 之后/之前，xy IoU ≥ 0.5）：relink 文件夹 5,337 个 span-cap 残片 soma（3.8%；1 层 2,480，2 层 1,179，≥3 层 1,678），其中持有 TF 的 old 1,191 / nucleus 1,135。old→nucleus 中 TF 从本体换到残片 86 个（Sox9 54、Olig2 32），反方向 87 个；对 z 规则对比的净影响很小，但两种规则下残片都在多计细胞、抢本体的 TF。
- 统计脚本只在临时目录，未加入仓库。
- **待定**：是否在 Phase A 把残片并回本体（同通道、z 相邻或落在本体 z 范围内、xy IoU 高），或者 TF 竞争时优先 z 重叠层数多的 soma，或者放宽 Stage 3 的 span 上限（会重跑 Stage 3）。
- **soma `max_cell_z_span` 5 是否太小**（ET10 4 tile，old_vs_nucleus 的 somas.csv，未 relink）：
  - GFP track 层数 1/2/3/4/5 = 29,913 / 26,660 / 19,934 / 10,911 / 10,091；RFP 30,738 / 27,140 / 16,367 / 8,988 / 8,319。5 层明显堆积（按前面的下降趋势应约 6k），说明更长的细胞被截断了。
  - 5 层 track 的下一层有同通道、xy IoU ≥ 0.5 的框：GFP 30%、RFP 27%（IoU 中位数 0.63 / 0.61）。
  - 这些后续段的层数：GFP 1 层 1,901、2 层 670、3 层 219、4 层 91、5 层 110；RFP 1,352 / 494 / 208 / 96 / 117。后续段偏短（1 层占约 64%），而独立细胞的层数分布是 31% / 27% / 20% / …，所以大多是同一细胞的尾巴。
  - cap 6 可接回约 64%，cap 7 约 86%。
  - 注意：Stage 2.5 对齐（`point_cloud_aligner.resolve_align_settings` 的 `z_link`）也读 `z_linker.soma`，并保存在 `_align_settings.json`。直接改配置会让 `check_align_settings` 报错，需要删对齐目录从 2.5 重跑。要只改 Stage 3，需要给 Stage 3 单独的配置键。
- **6 还是 7**（ET10 全脑 GFP/RFP 的 `6_3d_global/*_3d_tracked.pkl`，逐层 member 框；脚本在临时目录）：把每个 5 层 track 和它下一层 IoU ≥ 0.35、同类的 track（linker 没有 cap 时会连上的那个）接起来，看接缝之后面积或平均亮度是否再升高 ≥ 1/0.85（第二个细胞的迹象）。对照 = 普通 5 层 track 内部在第 3 层后切开、后面 2 层的同一检验。

  | GFP（RFP） | 后续 1 层 | 2 层 | 3 层 | 4 层 | 5 层 |
  |---|---|---|---|---|---|
  | 个数 | 9,292（6,854） | 2,814（2,480） | 1,115（1,162） | 579（654） | 721（720） |
  | 接缝后面积再升高 | — | 8.0%（20%） | 10.6%（28%） | 13.6%（37%） | 21%（43%） |
  | 接缝后亮度再升高 | — | 3.4%（2.5%） | 4.8%（9.9%） | 13%（28%） | 29%（47%） |
  | 后续段最亮 / 本体最亮 | 0.81（0.71） | 0.87（0.84） | 0.95（0.95） | 0.99（0.99） | 1.01（1.01） |
  | 后续段最高 score（本体约 0.74 / 0.43） | 0.41（0.28） | 0.65（0.36） | 0.69（0.39） | 0.70（0.40） | 0.73（0.41） |

  - 对照（同一细胞内部）：面积再升高 6.8%（17%），亮度再升高 2.4%（4.0%）。后续 2 层与对照几乎一样，而且更暗，是同一细胞的尾巴；4–5 层的亮度与本体相同、再升高比例高很多，像是叠在下面的另一个细胞；3 层介于两者之间。
  - cap 6 / 7 / 8 后仍被切断的链：GFP 36% / 17% / 9%，RFP 42% / 21% / 12%。
- **8 是否更好**：8 比 7 多接回的只有“后续 3 层”的链（GFP 1,115 / RFP 1,162）。这组后续段最亮层是本体最亮层的 0.95，几乎一样亮；按“比本体暗 10% 以上、且之后不再变亮”判为尾巴的只有 34%（GFP）/ 34%（RFP），2 层后续段是 57% / 64%，1 层是 82% / 88%。所以 cap 8 多连上的大多是另一个细胞；同时后续 4–5 层（多半是另一个细胞，每通道约 1,300）会被多并 1 层。8 层按 8 µm 层距跨约 56–64 µm，也远大于胞体。结论：7 合适，不用 8。

## 2026-11-12（续）relink 测试：soma z 跨度上限 6 / 7（未提交，pipeline 未改）

- **`relink_soma_test.py`**：
  - 新增 `--soma-span N`，覆盖配置里的 `z_linker.soma.max_cell_z_span`，只用于 relink 的 soma track；值写进 `relink_settings.json`。
  - 新输出 `soma_tracks_{GFP,RFP}.csv`：每个 soma 通道的 relink track 经过同通道 neuron/glia 去重之后的结果（Phase A 跨通道合并的输入），一行一个 track。列包括 3D 框、代表框 `rep_*`、`layers`（每层的框）、`relinked`、`stage3_track_ids`（与 Stage 3 不同的 track 记原来的 track id）。在 `suppress_cross_class_per_channel` 返回时立刻取行，因为之后 Phase A 合并会原地改这些 dict。
- **GUI `zrule_compare` 模式**（`saved_gui.zrule_soma_tracks`、`soma_tracks_in_tile`）：文件夹里有 `soma_tracks_{ch}.csv` 时，每个 soma 通道加一层 `[relink s3 after class dedup] {ch}`，默认隐藏。每个 track 在它连上的每一层画该层自己的框（neuron 蓝、glia 橙），用 `_place_gates` 按代表检测放回本 tile 坐标系，和 z-rule 层一样。点框会打印 track_id、`track_z`、`n_layers`、`relinked`、`stage3_track_ids`。
- **ET10 4 tile，old vs nucleus**，结果在 `X:\Fengyi\tf_z_rule_compare_ET10_relink_span{6,7}_old_vs_nucleus\`（两个并行跑，约 8 分钟）。对照组是 span 5 relink（`..._relink_old_vs_nucleus`）：

  | | span 5 | span 6 | span 7 |
  |---|---|---|---|
  | Phase A soma | 139,679 | 136,300 | 135,096 |
  | span-cap 残片 soma（持有 TF：old / nucleus） | 5,337（1,191 / 1,135） | 1,882（475 / 444） | 837（232 / 211） |
  | 残片 IoMin ≥ 0.5 / ≥ 0.8 | 9,994 / 5,188 | 8,300 / 3,670 | 7,777 / 3,233 |
  | Sox9 lost / gained / switched | 5,316 / 2,480 / 404 | 5,222 / 2,437 / 316 | 5,208 / 2,410 / 303 |
  | Olig2 lost / gained / switched | 3,412 / 2,664 / 217 | 3,384 / 2,630 / 171 | 3,359 / 2,611 / 161 |
  | GFP track 6 / 7 层（去重后） | — | 4,790 / — | 2,859 / 1,943 |
  | RFP track 6 / 7 层（去重后） | — | 3,752 / — | 2,203 / 1,547 |

  - 本次的例子细胞：span 6、7 都合成一个 soma（GFP 85de1ea3 + RFP e4610c8d，z424–430，neuron），old 和 nucleus 下都是 GFP+Olig2+RFP+Sox9。
  - span-cap 残片判据和上一条一样：同通道 track 紧接在一个满 cap 层的 track 之后或之前，xy IoU ≥ 0.5。
- 测试：`test_saved_pre_gui` 新增 1 项（共 18 项通过），`test_saved_s3_tile_frame`（6）通过。
- **下一步**：在 GUI 里看 span 7 的 6–7 层 track 有没有把上下两个细胞连成一个（`[relink s3 after class dedup]` 层，点框看 `n_layers`）；没问题就给 Stage 3 加单独的 span 配置键（对齐继续用 5）。

## 2026-11-13 Olig2 假阳性：没有 SNR 过滤；挑阈值用的图（未改 pipeline）

- **现象**（GUI zrule_compare，relink 文件夹，ET10 tile 327300_388500）：两个 GFP+RFP 细胞被判成 GFP+Olig2+RFP+Sox9，实际没有 Olig2。old 和 nucleus 规则下都分到了这个 Olig2，所以与 z 规则无关。
  - cell #2（全局约 x 6170, y 7008, z479）：Olig2 track cc8ae5de 只有 1 层，只在相邻 tile 327300_388500 的重叠区检测到，score 0.40，mean 800，SNR 2.5（该层最低的 5%）。检测到 Sox9 核的 tile 316000_388500 在这里没有 Olig2 框；它旁边的真 Olig2 核 mean 约 2200，SNR 5.7–7.5。
  - cell #3（全局约 x 5866, y 7660, z484–485）：Olig2 track 5a982b03 与 Sox9 track 94b2e50d 的框几乎重合（同一 tile），SNR 3.9 / 5.6，可能是 Sox9 核在 Olig2 通道里的弱信号；Sox9 的 Stage 3 detection id 与现在的 Sox9 raw CSV 对不上，没能核实。
- **原因**：`contrast_filter` 只配了 Sox9，Olig2 没有 SNR 过滤。
- **SNR 阈值影响**（6 层，Stage 3 的 Olig2 框 4,015 个）：SNR < 4 / 5 / 6 的占 12% / 22% / 34%。snr_min 5 能删掉 cell #2 的 Olig2，删不掉 cell #3 的（z485 那层 5.6，track 只要 1 层就保留）。
- **挑阈值用的图**：`Y:\Fengyi\EGFR_brain\ET10\olig2_contrast_test_20261113\`，ET10 5 个 tile × 3 层（含两个病例层），每层 SNR ≥ 3…15 的图和标签。SNR 直接调用 `local_contrast.slice_ring_stats`；现有过滤已删的框画灰色、不计数。脚本 `scripts/build_olig2_slices.py`，约 2.5 分钟。
- **下一步**：用户看图填 `threshold_choices.csv`，再定 Olig2 的 `snr_min`（Olig2 参与对齐的话，要从 Stage 2.25 重跑）。

## 2026-11-13（续）Olig2 SNR ≥ 4 加入 relink 测试（未改 pipeline）

- 用户按挑阈值的图选定 Olig2 `snr_min 4`（15 层里大多选 4，范围 3–5.5）。核对过：加上绝对亮度（mean − 背景、mean / 背景）没有提升，见上一条。
- **SNR 表**：ET10 区域内的 15 个 tile（4 个测试 tile + 邻 tile）用 Stage 2.2 的 `tile_contrast` 计算，结果在 `X:\Fengyi\olig2_contrast_ET10\`（脚本 `compute_olig2_snr.py` 把 /rsstu 路径映射到盘符；15 个并行约 15 分钟）。没写 manifest，以后正式跑 Stage 2.2 时会重算。
- **`relink_soma_test.py` 新增 `--tf-snr CH=V`、`--snr-dir`**：从区域内的 5_2d_global 删掉 SNR < V 的 TF 框（无 SNR 的保留，与 Stage 2.25 一致），再用配置里的 `z_linker.tf` 参数重新 z 连接这个 TF 通道（Stage 3 对 TF 的做法）。没有模拟的：pipeline 里过滤在对齐和拼接去重之前，所以拼接时输给被删框的重复框会回来（本次 9,717 个，只计数）。`relink_settings.json` 记 `tf_snr_min`、`tf_snr_stats`。
- **ET10 4 tile，old vs nucleus**：`X:\Fengyi\tf_z_rule_compare_ET10_relink_span{6,7}_olig2snr4_old_vs_nucleus\`
  - 区域 Olig2 框删掉 193,808 / 2,356,673（8.2%）；Olig2 track 850,768 → 775,732。自检：没丢框的 Stage 3 track 有 701,038 / 715,524 原样回来，其余约 2% 因为相邻 track 丢层后 3 层上限的位置变了，重新连接。

  | span 7（span 6 相近） | 无 Olig2 SNR | Olig2 SNR ≥ 4 |
  |---|---|---|
  | Olig2 阳性 soma old / nucleus | 31,241 / 31,423 | 29,912 / 30,021 |
  | GFP+Olig2+RFP+Sox9（nucleus） | 7,928 | 7,604 |
  | GFP+RFP+Sox9（nucleus） | 7,139 | 7,458 |
  | Olig2 lost / gained / switched | 3,359 / 2,611 / 161 | 2,895 / 2,212 / 153 |
  | Sox9 匹配 old / nucleus | 58,358 / 55,560 | 58,358 / 55,497 |

  - 病例：cell #2 两种规则下都变成 GFP+RFP+Sox9（Olig2 只有 SNR 2.5 那一层，被删）。cell #3 的 Olig2 只剩 z485 那层（SNR 5.6）：old 规则下仍是 GFP+Olig2+RFP，nucleus 规则下变成 GFP+RFP。中点 485 超出 soma z481–484 半层，它的 Sox9 搭档（z484–486）原来也是靠这个 Olig2 才通过的，现在一起被拒。

## 2026-11-13（续）soma max_z_gap = 1 测试（未改 pipeline）

- **起因**：GUI 里两个四通道细胞在 nucleus 规则下被拆开，都是因为 GFP 或 RFP 漏检一层、`max_z_gap = 0` 让 track 断开：
  - 6c37/c164（全局约 x 6370, y 7720）：RFP 在 z435 漏检，拆成 GFP+RFP（z434–435）和 RFP（z436–437）。z436 的 Sox9 和 Olig2 在 nucleus 规则下都去了后者。
  - cdb2/26e5（约 x 7030, y 7790）：RFP 缺 z420、GFP 缺 z421，拆成 z418–420 和 z421–423 两个 soma。跨在断点上的 Sox9 和 Olig2 按 xy 距离分到两边，变成 GFP+RFP+Sox9 和 GFP+Olig2+RFP。
- **`relink_soma_test.py` 新增 `--soma-gap N`**，覆盖配置里的 `z_linker.soma.max_z_gap`，只用于 relink 的 soma track；值记进 `relink_settings.json`。
- **ET10 4 tile，Olig2 SNR ≥ 4，old vs nucleus**：`X:\Fengyi\tf_z_rule_compare_ET10_relink_span{6,7}_gap1_olig2snr4_old_vs_nucleus\`，对照组是同 span 的 `..._span{6,7}_olig2snr4_...`。soma track 用 `soma_tracks_{ch}.csv`（同通道 neuron/glia 去重之后）按 track_id 比较：

  | | span 6 GFP | span 6 RFP | span 7 GFP | span 7 RFP |
  |---|---|---|---|---|
  | gap 0 → gap 1 track 数 | 92,859 → 90,699 | 86,567 → 84,330 | 92,007 → 89,590 | 85,935 → 83,442 |
  | 净变化 | −2,160 | −2,237 | −2,417 | −2,493 |
  | 消失（并入别的 track） | 5,924 | 6,931 | 6,125 | 7,137 |
  | 新增 | 3,764 | 4,694 | 3,708 | 4,644 |
  | 新增中跨过一层空缺的 | 3,137 | 3,761 | 3,251 | 3,866 |

  - 1 层 track 减少约 2,400 个/通道。Phase A soma：span 6 136,300 → 132,541，span 7 135,096 → 130,934。
  - span 7 nucleus：Sox9 lost / gained / switched 5,220 / 2,359 / 297 → 5,044 / 2,186 / 327；Olig2 2,895 / 2,212 / 153 → 2,823 / 2,068 / 143。
  - 两个病例都合成一个 soma（z434–437、z418–423），两种规则下都是 GFP+Olig2+RFP+Sox9。
- **GUI（11-13 续）**：`zrule_compare` 模式的 `[relink s3 after class dedup] {ch}` 改成一个 track 一个框（代表框画在代表层，同 s3 层），统一白色，不再按 neuron/glia 分色；点框多打印 `bridged_layers`（z 范围内跨过的空缺层数）。
  - `relink_soma_test.py` 带 `--before` 时写 `soma_tracks_removed_{ch}.csv`：before 文件夹里本次不再存在的 track，加 `absorbed_by`（本次哪些 track 包含它的逐层框）。两个 gap1 文件夹已补写：span 7 GFP 6,125（6,123 被吸收）、RFP 7,137（7,107）；span 6 GFP 5,924（5,922）、RFP 6,931（6,907）。
  - GUI 读到这个文件时加两层：`[gap removed] {ch}`（黄色，消失的 track）和 `[gap merged] {ch}`（蓝色，吸收它们的 track），默认都显示。
  - 测试：`test_saved_pre_gui` 19 项通过（改 1 项、新增 1 项），`test_saved_s3_tile_frame` 6 项通过。

## 2026-11-13（续）soma z 连接加 IoMin（大框套小框也连）；GUI 打印逐层框（未改 pipeline）

- **起因**（GUI，span7 gap1，全局约 x 6765, y 8420, z445–452）：同一细胞的 RFP 框在大框（约 85 px）和小框（约 27×38）之间来回变，相邻层 IoU 约 0.14，过不了 0.35。gap 1 让 41ce 跳过 z449、z451 连上 z450、z452，但 z449、z451 的框各自成了单层 track（da6b、90c7）。z445 的大框 f9c7 成了单独的 RFP soma，还拿到 Sox9/Olig2。
- `z_linker` 本身只按 IoU 连接。用户记得的包含判断在别处：Stage 2.25 containment NMS（同层 2D）、Phase A `cross_class_contain_thresh`、`patch_fragment_iomin`，都不管 z 连接。
- **`relink_soma_test.py` 新增 `--link-iomin T`**：soma z 连接时 IoU ≥ `iou_thresh` 或 IoMin ≥ T 都可连（同类 base；修复 A 下不分 neuron/glia）。每个连通块一对一，先使连接数最多，再使 IoU 和最大。不加此项时仍用 Stage 3 原来的匹配函数。值记进 `relink_settings.json`（`soma_link_iomin`）。
- **ET10 4 tile，span {6,7} + gap 1 + IoMin 0.8 + Olig2 SNR ≥ 4**：`X:\Fengyi\tf_z_rule_compare_ET10_relink_span{6,7}_gap1_iomin08_olig2snr4_old_vs_nucleus\`（`--before` = 同 span 的 gap1 文件夹）

  | span 7（span 6 相近） | gap1 | gap1 + IoMin 0.8 |
  |---|---|---|
  | GFP / RFP track | 89,590 / 83,442 | 88,300 / 79,017 |
  | RFP 单层 track | 22,620 | 18,263 |
  | RFP 7 层 track | 1,481 | 2,013 |
  | Phase A soma | 130,934 | 125,560 |
  | 残片 soma IoMin ≥ 0.5 / 0.8 | 7,602 / 3,025 | 6,414 / 1,867 |
  | Sox9 lost / gained / switched | 5,044 / 2,186 / 327 | 4,846 / 1,944 / 117 |
  | Olig2 lost / gained / switched | 2,823 / 2,068 / 143 | 2,660 / 1,932 / 54 |
  | Sox9 阳性 soma old / nucleus | 46,293 / 45,666 | 45,303 / 44,647 |

  - 相对 gap1 消失的 track：GFP 2,686、RFP 10,715（`soma_tracks_removed_*`）。
  - 例子细胞：RFP 合成 e42d（z445–451，7 层大小框连续）；f9c7、da6b、90c7 三个 RFP 单独 soma 消失。z452 的大框 cb3c 因为 7 层上限又成了单层 track（无 TF）。附近另有 RFP a83d（z449–452）配上 GFP 96eb，成了新的 GFP+RFP soma，待 GUI 确认是不是另一个细胞。
- **GUI**：点 relink 层（含 gap removed / merged）的框，会逐层打印该 track 的框（全局坐标、宽×高），跨过的空缺层标 `bridged`；状态栏显示 bridged 层数。
- 测试：`test_saved_pre_gui` 21 项通过（新增 IoMin 连接、逐层打印各 1 项），`test_saved_s3_tile_frame` 6 项通过。
- **待查**：IoMin 连接可能把上下相邻的两个细胞连成一个（大 glia 框盖住下一层另一个细胞的小框）。RFP 7 层 track 增加约 530 个，需要在 GUI 抽查。

## 2026-11-13（续）z 规则对比结果文件夹改为数字编号

- 用户要求测试输出文件夹名改短。`X:\Fengyi\tf_z_rule_compare*` 共 13 个按完成时间移到 `X:\Fengyi\zrule_tests\01` … `13`。`index.csv` 记每个编号的旧名、完成时间、样本、tile、base/cand 规则、relink、soma span/gap、link_iomin、TF SNR 和 `before`（对照组编号）。
- 本日志之前写的旧路径对应：ET10_relink_old_vs_nucleus = 05；relink_span{6,7} = 06/07；relink_span{6,7}_olig2snr4 = 08/09；…_gap1_… = 10/11；…_gap1_iomin08_… = 12/13（偶数 span 6，奇数 span 7）。
- `relink_settings.json` 以后也记 `before`（之前没存，08–13 的对照组是按本次会话补记的）。以后新的测试接着编号（14 起），并更新 `index.csv`。
- **决定（11-13）**：soma z 连接上限先定 7（GUI 里看不出 6 和 7 的差别，7 的残片更少：12 vs 13 残片 soma IoMin ≥ 0.8 为 2,292 vs 1,867，单层 1,860 vs 1,367）。以后的测试以 13（span 7 + gap 1 + IoMin 0.8 + Olig2 SNR ≥ 4）为基线，不再同时跑 span 6。

## 2026-11-13（续）测试 13 的改动正式写进 pipeline；测试脚本和 GUI zrule_compare 模式删除

用户决定：Stage 4 用 nucleus 规则，soma z linker 用 gap 1，以及测试 13 的其余改动都进 pipeline，作为所有样本的默认。Olig2/Sox9 的 SNR 阈值先不改配置，等每个样本的抽样报告。

- **Stage 3 soma 连接**（`src/core/z_linker.py`）：
  - 新增 `STAGE3_LINK_DEFAULTS` / `stage3_link_params(config z_linker)`（run_inference 和 pipeline_qc 共用）、`dedup_cross_tile`、`link_tracks`。`run_z_linker` 及其 helper 一行没改：它们在 Stage 2.9 的 `SOLVE_CODE` 里，也被 Stage 2.5 对齐调用。核对过：ET10 的 solver hash 不变，下次运行不会被 2.9 的保护拦下。
  - `link_tracks` = 连接前跨 tile 去重（同层不同 tile，IoU > 0.25 或 IoMin > 0.45，留高分框，glia 优先改标）+ IoU ≥ 0.35 或 IoMin ≥ 0.8 都可连（一对一，先使连接数最多，再使 IoU 和最大）+ neuron/glia 可互连（含 glia 成员的 track 为 glia）+ span 7 / gap 1。每项都可在 config 里设 null 关掉；全关时与 `run_z_linker` 相同（有测试）。匹配函数通过 `_matchers` 临时替换，`run_z_linker` 调用时才去取。
  - TF 通道参数不变（span 3、gap 0、只看 IoU）。
- **Stage 3 checkpoint**（`channel_stage3.py`）：去重删掉的框写 `6_3d_global/{ch}_link_dedup.csv`，列入 track manifest 的输出。track 签名含新参数和整个 `z_linker.py` 的 hash，所以所有样本下次运行都会重新连接（不重新拼接，5_2d_global 保留）。
- **Stage 4 nucleus 规则**（`stitcher.py`、`run_inference.py`）：`tf_nucleus_groups`、`tf_nucleus_z_ranges` 从测试脚本移过来。`annotate_soma_with_tf_containment` 新参数 `tf_z_ranges`；`_tf_z_contained` 改为对中点区间 [lo, hi] 判断（单个 TF 时 lo = hi，与原 new 规则相同）。Phase B 先对所有 TF 通道做尺寸过滤，再配对，再逐通道标注。配对记进 `coloc_decisions.csv`（stage `tf_nucleus`，decision `same_nucleus`，metric = IoMin），已在 Stage 4 manifest 里。config `z_linker.tf.nucleus_iomin`（默认 0.7，null = 关）。
  - 测试脚本的 docstring 说"同一核的成员中点最多差一层"，不成立（z400–402 与 z402–404 共享 z402，中点差 2）。实际用的是区间判断，与测试 13 一致，docstring 已改。
- **配置**：25 个 config（EGFR、TSC、TSC2）的顶层 `z_linker.soma` 改为 span 7、gap 1，加 `link_iomin_thresh`、`link_across_classes`、`cross_tile_dedup_iou/_iomin`，`tf` 加 `nucleus_iomin`。`pre_align_params.z_linker`（对齐用）不动；脚本核对过每个 config 除 `z_linker` 外其余设置完全不变。原文件备份在会话临时目录。
- **QC**（`pipeline_qc.py`）：span/gap/min_z_layers 用 `stage3_link_params`（原来缺省 5/0 会误报）；`{ch}_link_dedup.csv` 里的框计入 detection_partition。
- **删除**：`src/utils/compare_tf_z_rule.py`、`src/utils/relink_soma_test.py`；GUI `zrule_compare` 模式（saved_gui 的 zrule/relink 层、visualize/visualize_gui 的模式选项）和对应测试。同期的 contrast 面板、点击编号保留。`X:\Fengyi\zrule_tests\01–13` 留在磁盘上，GUI 不能再打开。
- **核对**：用新的 pipeline 代码（ET10 config）对 4 个 tile 区域的 5_2d_global 重连 GFP/RFP，再做同通道类别去重，与测试 13 完全一致：GFP 88,300、RFP 79,017 条 track 的 id 和类别全部相同，去重删掉的框 4,735 / 4,509 个也相同。
- **测试**：新增 `tests/test_stage3_link_tracks.py`（6 项）；`test_coloc_sources` 新增 nucleus 1 项；`test_pipeline_qc` 新增 link_dedup 1 项；`test_automatic_resume` 的 patch 目标改为 `link_tracks`。全部测试文件逐个运行通过（238 项），`test_tile_2d_sources.py` 进程崩溃，改动前就如此。
- **注意**：顶层 `z_linker.tf.containment_z_pad` 已无人读取（Stage 4 从 11-09 起不用，对齐读 `pre_align_params` 里的），config 注释还是旧的。
- **下一步**：HPC 上重跑样本时，Stage 3 只重新连接，Stage 4 重算；Olig2/Sox9 每个样本的 SNR 抽样报告。

## 2026-11-13（续）各样本 Olig2/Sox9 SNR 抽样报告（未改配置）

- **新工具 `src/utils/snr_survey.py`**（只读）：对每个 config 的每个单曝光 StarDist TF 通道，从组织多的 tile 里随机抽 4 个（seed 20261113），每个 tile 按深度三等分抽 3 层（常规过滤后 ≥ 100 个框）。SNR 优先用 Stage 2.2 已有的 contrast 表，没有就用 `slice_ring_stats` 现算（公式相同）。只统计常规过滤保留的框（2_2d_filtered 的结果 + 原因为 snr_min 的 rejected），报告各阈值去掉的比例；以 ET10 为参照（Olig2 4、Sox9 5），并给出"匹配阈值"（去掉与 ET10 相同比例时的 SNR）。每个样本写 report.html（表、SNR 分布图、每层一张按 SNR 分色的图），总表 summary.csv / index.html。每个样本×通道完成后缓存，断了可续跑。Windows 盘符从 `net use` 读取（这台机器 Chlamydia = X:）。测试 `tests/test_snr_survey.py`（3 项）；连同上一条的 238 项，全部 241 项通过。
  - 修正：config 路径先 normpath 再去重，否则参照样本（ET10）因路径分隔符不同会被排两次。
- **结果** `X:\Fengyi\snr_survey\01\`（25 个样本，44 个样本×通道，8 进程约 1.5 小时；`X:\Fengyi\snr_survey\index.csv` 记设置）：
  - Olig2：ET10 在 SNR 4 去掉 11.5%。多数样本在 7–19%，匹配阈值 3.1–5.8。偏离较大的有 TSC_FW2（18.9%，匹配 3.1）、batch4_sample5（16.2%，3.5）、TSC_FW8（3.7%，5.8）。
  - Sox9：ET10 在 SNR 5 去掉 35.1%。多数样本在 26–43%，匹配阈值 4.2–6.1。batch4_sample5（69.5%，环形背景中位数仅 176，SNR 中位数 3.2，匹配 2.4）和 batch4_sample4（51.6%，3.7）明显偏离。
  - 层与层之间差别很大（同一样本的单层去除比例可差 3–10 倍），所以每个样本的数字只是 12 层的合计。
  - 注意：匹配阈值假设各样本假阳性比例与 ET10 相同，不一定成立，需要看图判断。
- **下一步**：用户看报告后决定每个样本的 `contrast_filter.{Olig2,Sox9}.snr_min`；改了之后该样本要从 Stage 2.2/2.25 重跑（对齐也会重跑）。

## 2026-11-15 SNR：局部噪声 vs 本层噪声对比图（未改 pipeline）

- **起因**（用户看 ERH 抽样图）：挤在一起的亮核 SNR < 3 被去掉，孤立在黑背景里的暗框 SNR ≥ 5 却留下。ERH 抽样数据确认问题在分母（环噪声 = 框外 2–8 px 环的 1.4826 × MAD）：SNR < 3 但亮度差（均值 − 环中位数）在本层前一半的框，环噪声是本层中位数的 4.4 倍（Sox9）/ 6.3 倍（Olig2），这类框占 SNR<3 的 20% / 25%；SNR ≥ 5 但亮度差在本层最低 1/4 的框，环噪声只有 0.6 倍。原始亮度不适合直接做阈值：ERH 各层背景中位数 Olig2 3221–8417、Sox9 689–1445。
- **新工具 `src/utils/snr_slice_compare.py`**（只读）：分子不变，分母换成本层噪声（同 tile 同层所有框环噪声的中位数，0 不计）。复用 `snr_survey/01` 的 features.csv（同样的层），每层一张图左右对照：左边按现在的 SNR 上色，右边按新算法上色；新算法的阈值取"在该样本去掉同样多的框"，青点 = 只有现在的算法去掉，品红点 = 只有新算法去掉。图上写了整层在 <3 … <8 各阈值下两种算法去掉的框数和占比（用户要求）。截取区域选这一层里结果不同的框最多的地方。测试 `tests/test_snr_slice_compare.py`（2 项），连同 test_snr_survey 共 5 项通过。
- **结果** `X:\Fengyi\snr_survey\02\`（25 个样本，44 个样本×通道，`index.csv` 已登记）：ET10 上新算法相当于现在阈值的值为 Olig2 3.7、Sox9 5.3。去掉同样多的框时，约三分之一换成别的框（如 ERH Sox9：两种都去掉 4,181，只有一种去掉的各 2,288）。
- **看到的问题**：组织边缘的亮带（如 TSC_FW2 Olig2）上的框，现在的算法判成低 SNR 去掉，新算法反而保留。这些可能是边缘亮光，不是核。备选折中：分母仍用环噪声，但限制在本层噪声的 0.5–2 倍之间。待用户看图决定。

## 2026-11-15（续）可视化 GUI 打开时的默认布局

- `src/utils/visualize.py` 新增 `_apply_initial_layout(viewer)`，在所有面板加好之后调用（`visualize.py` 的 2D 查看器，`saved_gui.py` 的 local / global 两个查看器）：
  - 所有 box 层（napari Shapes 层）打开时一律隐藏，不受"Start with images only"选项影响；其他层仍按该选项处理。
  - 左侧只放 layer list；layer controls、Contrast (manual)、Source image、Video export 全部移到右侧，叠成一组标签页（默认显示 layer controls）。napari 自带的 console（默认隐藏）不动。
- `tests/test_saved_pre_gui.py` 的假 viewer 没有 Qt 窗口，setUp 里把 `_apply_initial_layout` patch 掉（与 contrast / video 面板相同）。test_saved_pre_gui（17 项）、test_tile_2d_sources、test_video_export 通过；布局逻辑用纯 Qt 窗口单独验证过（本机 Claude 会话里无法创建 napari 层，DLL 加载报 0xC06D007F，未在真实窗口里看）。

## 2026-11-16 SNR 过滤：可选本层噪声 + 按层自动降低阈值（配置未改）

- 用户决定 Sox9/Olig2 的 SNR 用本层噪声（`snr_survey/02` 对比过的算法），并希望每层自动调阈值：从 `snr_min` 开始，若某层会去掉超过 `max_removed_frac` 的框，阈值减 `snr_step`，直到不超过或再减就低于 `snr_floor`。
- **新模块 `src/core/snr_filter.py`**（`resolve_snr_filter`、`apply_snr_filter`、`snr_filter_signature`、`slice_thresholds`），`run_inference.py`、`refilter_align.py`、`refilter_detections.py` 改用它。配置：
  `"contrast_filter": {"Sox9": {"snr_min": 5, "noise": "slice", "max_removed_frac": 0.35, "snr_step": 1, "snr_floor": 2}}`
  - `noise`：`ring`（默认，原算法）或 `slice`（分母 = 同 tile 同一张层图像上所有原始框环噪声的中位数，0 不计；与 snr_slice_compare 相同）。
  - 层 = 同 tile 同一张 source_image。比例的分母 = 这一层进入 SNR 这一步的框（常规过滤、patch fragment 之后），没有 SNR 的框保留并计入分母。默认 step 1、floor 2，`max_removed_frac` 默认 null（不自动调）。
  - 输出多两列：`snr_threshold`（该层实际阈值），slice 模式还有 `slice_noise`；`snr` 列是实际比较的值（slice 模式下是本层 SNR）。日志打印每个 tile 降了几层、最低到多少。
  - 只写 `snr_min` 的旧配置（简单形式）结果和 checkpoint 签名与原来完全一样（有测试对比旧函数），这些样本不会重跑。用了新选项的签名加 `snr_filter.py` 的 hash。
- **`local_contrast.py` 一个字节没改**：Stage 2.2 签名对整个文件做 hash，改了会让所有样本重新读图算 SNR 表。因此里面旧的 `resolve_contrast_filter` / `apply_snr_filter` 已不被 pipeline 调用（只在测试里用来对比），以后 2.2 本身必须改时再删。
- SNR 过滤每组框只执行一次（pre_align 在 2.25，其他模式在 2.75），不会出现 2.25 降了阈值、2.75 又按原阈值去掉的问题。
- `run_inference.py` 改动 → 下次运行 Stage 4 colocalization 会重算（CLAUDE.md 所述）。
- **抽样估计**（`snr_survey/01` 的 12 层，本层噪声，Olig2 4 / Sox9 5，35%，floor 2）：Olig2 多数样本 0–1 层被降，TSC_FW2 5 层；Sox9 每个样本 2–11 层被降（约一半），总去除比例从 25–66% 变为 21–36%（batch4_sample5 66% → 36%，ET10 33% → 28%）。降到 floor 2 的层不少（ET10、batch4_sample4/5、TSC8/10、tsc12q/t 等）。
- 测试：新增 `tests/test_snr_filter.py`（4 项）；`test_local_contrast` 增加新选项的校验和 slice 模式管线测试。全部测试文件逐个运行通过（`test_tile_2d_sources.py` 未跑，改动前就崩溃）。
- **下一步**：用户决定每个 config 的 Sox9/Olig2 参数。改了的样本从 Stage 2.25 重新过滤，已有对齐的会被 2.25 的冲突检查拦下，需先归档对齐及之后的结果。

## 2026-11-16（续）TF 通道去掉百分位过滤；Sox9/Olig2 SNR 配置全部改为本层噪声 + 自动降阈值；预览 snr_survey/03

- **配置（25 个，原文件备份在会话临时目录）**：
  - `detection_params.stardist` 删掉 `bbox_area_pct_min`、`bbox_mean_pct_min`、`bbox_mean_min`。只有 Sox9/Olig2 用 stardist；YOLO（GFP/RFP）的 `bbox_area_pct_min 5` 不动，代码里这些选项也保留。TF 的 2.25 过滤顺序现在是 bbox 8–28 → 长宽比 ≤ 3 → score ≥ 0.35 → SNR（stardist 注释已改）。
  - `contrast_filter`：25 个 Sox9 都是 `{"snr_min": 5, "noise": "slice", "max_removed_frac": 0.35, "snr_step": 1, "snr_floor": 2}`；有 Olig2 的 19 个加 `{"snr_min": 5, "noise": "slice", "max_removed_frac": 0.35, "snr_step": 1, "snr_floor": 4}`（之前没有任何 config 给 Olig2 设 SNR）。参数都写明在 config 里，用户会逐个样本看报告再改。
  - 脚本核对过：除这三项和 contrast_filter 外，每个 config 解析后完全不变。
  - 注意：所有样本的 2.25 签名都变了，下次运行重新过滤 Sox9/Olig2；已有对齐的样本会被冲突检查拦下，需要先归档对齐及之后的结果。2.25 的结果用于对齐和 tile 位置（Olig2 是 stitching_reference_channel），所以拼接也会变。Stage 2.2 SNR 表不用重算。
- **`snr_filter.py`**：本层噪声 SNR 提成 `slice_snr()`，供管线和预览工具共用。
- **新工具 `src/utils/snr_filter_preview.py`**（只读）：读 snr_survey/01 缓存的抽样层（每层所有原始框及环形统计），按各 config 的新常规过滤 + contrast_filter 计算（调用管线同一套函数；遇到需要整个 tile 的百分位或 patch_fragment 规则就报错）。每个样本写 report.html：每层的阈值、去掉的框数、各 SNR 下的占比，每层一张图（框按 SNR 分色，品红点 = 被 SNR 去掉，灰 = 被常规过滤去掉）。测试 `tests/test_snr_filter_preview.py`：预览保留的框与管线 `filter_detection_df` + `apply_snr_filter` 完全相同。
- **结果 `X:\Fengyi\snr_survey\03\`**（index.csv 已登记）：去掉百分位过滤后，常规过滤多保留 7–20% 的框。
  - Olig2：SNR 去掉 15–32%（固定 5 时 15–41%），每样本 1–9/12 层降到 4。降到 4 仍超过 35% 的层：TSC_FW2 5 层（最高 62%），ERH 3 层，另有 9 个样本各 1 层。
  - Sox9：SNR 去掉 23–30%（固定 5 时 31–50%）；batch4_sample5 例外，12 层全降，仍去掉 41%，其中 4 层在 floor 2 仍超过 35%（最高 75%）。最低阈值 2 或 3。
- 测试：test_snr_filter_preview（1）、test_snr_filter（4）、test_local_contrast（6）、test_snr_slice_compare、test_snr_survey 通过。
- **（11-16 续）** 用户要求：所有 config 的 `max_removed_frac` 默认改为 0.4（25 个 Sox9、19 个 Olig2，脚本核对过其他设置不变）。规则不变（逐步降，每步重新算比例）；之后由用户按报告逐个样本、分通道手动调。snr_survey/03 是按 0.35 算的。
- **（11-16 续）** 用户要求：所有 config 的 `snr_floor` 统一为 3（原 Sox9 2、Olig2 4）。现在 25 个 Sox9、19 个 Olig2 都是 `{"snr_min": 5, "noise": "slice", "max_removed_frac": 0.4, "snr_step": 1, "snr_floor": 3}`，阈值只会是 5、4、3。
- **（11-16 续）** 用户要求：所有 config 的 Sox9 `snr_step` 改为 0.5（Olig2 仍为 1）。Sox9 阈值可取 5、4.5、4、3.5、3。
- **（11-16 续）** 用户要求：16 个 TSC 样本（config/TSC、config/TSC2）的 Sox9 `snr_min` 改为 5.5；EGFR 的 9 个仍为 5。TSC_FF6 的 Sox9 `max_removed_frac` 是用户手动设的 0.45，未动。

## 2026-11-16（续）Sox9 参数全部统一；SNR 过滤敏感性检查 snr_survey/04

- **配置**：用户决定所有样本（EGFR + TSC，25 个）用同一套参数，便于比较。Sox9 统一为 `{"snr_min": 5.5, "noise": "slice", "max_removed_frac": 0.45, "snr_step": 0.5, "snr_floor": 3}`（之前 EGFR 9 个是 5/0.4，TSC 13 个 5.5/0.4，3 个已手动设 0.45）。Olig2 仍为 `{"snr_min": 5, "noise": "slice", "max_removed_frac": 0.4, "snr_step": 1, "snr_floor": 3}`。
- **新工具 `src/utils/snr_sensitivity.py`**（只读，无图，约 40 秒）：在 snr_survey/01 的抽样层上，以各 config 的参数为基线，每次只改一个参数（snr_min ±0.5、max_removed_frac ±0.05 和关掉、snr_floor ±步长、换步长、不做 SNR），用 `snr_filter_preview.apply_filters`（管线同一套函数）。指标：各样本保留框数相对基线的比值在样本间的范围（max/min）和样本排序的 Spearman。
- **结果 `X:\Fengyi\snr_survey\04\`**：
  - 基线：Sox9 中位样本去掉 39%，Olig2 26%。
  - 单个参数在上述范围内变化：各样本保留框数变化 ≤ 10%，样本间的比值差（max/min）Sox9 ≤ 1.10、Olig2 ≤ 1.09，Spearman ≥ 0.996。样本间比较不依赖这些参数的具体值。
  - 关掉自动降阈值：Sox9 max/min 1.51（batch4_sample5 少 35%，其他样本少 2–10%），Olig2 1.14（TSC_FW2）。
  - 不做 SNR：Sox9 多保留 47–135%（max/min 1.59），Olig2 17–50%（1.28，Spearman 0.96）。用不用 SNR 过滤会改变样本间比较，参数的细调不会。
  - 局限：每个样本只有 12 层；只说明结果稳不稳，不说明过滤对不对（要靠看图）。

## 2026-11-16（续）对齐 QC 全部打开；ERH QC 设置修正；QC 签名不再 hash 整个 z_linker.py

- **配置**：25 个 config 的 `qc.alignment.enabled` 全部为 true（之前只有 batch4_sample4/5、ETail）。ERH 的 `qc.alignment.soma_channels` 由 `["RFP"]` 改为 `["GFP"]`（与 reference_channel RFP 重复，一打开就会报错）。脚本核对过其他设置不变，25 个都能通过 `resolve_options`。对齐 QC 读图像，每个样本运行时间会增加。
- **对齐 QC checkpoint**（已有，按 tile：`qc/alignment/tiles/{tile}.json` + manifest）：签名原来含整个 `z_linker.py` 的 hash，11-13 加 Stage 3 连接代码后所有样本的 QC 都会无谓重算。现在改为 `ALIGN_LINK_CODE`（`run_z_linker` 及其 helper，按函数 `code_sha256`），与 Stage 2.9 的做法相同。新测试（`test_checkpoint_code_lists`）发现 `run_z_linker` 还用到 `src.utils.markers` 的 `split_class`、`clean_markers`，原来的整文件 hash 也没覆盖，已加入列表。CLAUDE.md 已记。
  - 签名格式变化 → 下次运行所有 tile 的对齐 QC 重算一次（本来也会：Sox9/Olig2 过滤改了，对齐要重跑）。
- 测试：test_checkpoint_code_lists（5）、test_alignment_qc_runner（5）、test_qc_alignment（5，本机现在能跑通）、test_alignment_flags、test_alignment_sampling 通过。

## 2026-11-16（续）25 个样本的旧下游结果归档，准备从 Stage 2.25 重跑

- 用户要求所有 EGFR/TSC 样本按新的核通道过滤重跑（选择移到归档而不是删除；确认没有正在运行的作业）。
- 每个样本结果目录下新建 `old_results_snr_slice/`（附 README.txt，写明原因、移动清单和新参数），移入存在的 `3_2d_aligned`、`3_2d_aligned_fusion`、`4_2d_filtered`、`5_2d_global`、`6_3d_global`、`7_colocalization`、`qc`，以及 `1_2d_raw/histograms`（Stage 2.8 只看文件是否存在，不移走会留下旧图）。t10、ETail 的 `stitched_direct_4x_*` 拼接图像也移入（tile 位置会变，留着会让 direct stitching 报 FileExistsError）。都是同一共享盘上的改名，不是复制。
- 保留：`1_2d_raw`（原始检测、contrast SNR 表；Olig2 的 SNR 表重跑时由 Stage 2.2 新算）、`2_2d_filtered`（Sox9/Olig2 签名变了会重新过滤，soma 复用）、日志、run_configs、以前的 old_results_*。
- 核对：25 个样本 `runtime_config.json` 与当前 config 的原始检测设置一致（删掉的三项在 FILTER_KEYS 里，不算检测设置），启动时的 provenance 检查不会拦。现在每个结果目录只剩 1_2d_raw、2_2d_filtered 和归档。
- 重跑时会依次：2.2 补算 Olig2 SNR → 2.25 重新过滤 Sox9/Olig2 → 2.5 对齐 + 对齐 QC → 2.6/2.75 → 2.8 直方图 → 2.9 tile 位置 → 拼接/2.97 → Stage 3 → Stage 4。

## 2026-11-16（续）25 个样本提交 HPC 重跑（从 Stage 2.25 起）

- 提交前核对：25 个结果目录只剩 1_2d_raw、2_2d_filtered（及归档、日志）。新建了缺失的日志目录 `scripts/logs`、`scripts/tsc_log`（slurm 的 --output 目录不存在时作业会直接失败）。
- 每个样本用原 slurm 脚本，命令行覆盖 `--gres=gpu:l40s:1`（QOS p_bme_gpu 共 4 张 L40S，同时最多跑 4 个），CPU/内存/时间沿用脚本。作业号 1942624（batch4_sample4）… 1942648（TSC_FW8），EGFR 9 个在前，TSC 16 个在后。
- 用户要求全部取消：25 个作业已 scancel。只有 1942624（batch4_sample4）启动过，运行约 2 分钟后被取消，其余都没开始。
- **（11-16 续）拼接图像**：用户要求删掉以前的拼接图像、关掉所有样本的图像拼接。25 个 config 的 `direct_stitching.enabled` 都为 false（之前 t10、ETail 为 true）。已删除 pipeline 生成的拼接图像：t10、ETail 的 `stitched_direct_4x_*`（刚移进 old_results_snr_slice，README 已注明删除）和本机 `J:/EGFR/T70/stitched2`（只有 GFP、无 manifest 的未完成输出）。TeraStitcher 的输出（10 个 TSC2 样本的 561_stitched/stitched_561、T4/stitched、T4/488_terastitcher_backup）按用户要求保留。tile 位置（Stage 2.9）不受影响，照常计算。
- 25 个 slurm 脚本的 `--time` 统一为 24:00:00（ET10 原 12h、batch4_sample4 原 48h），然后重新提交，仍用 `--gres=gpu:l40s:1`：作业号 1942770（batch4_sample4）… 1942794（TSC_FW8）。

## 2026-11-17 25 个样本重跑结果检查：完成情况与 QC 问题（未改代码和配置）

- **完成情况**（11-17 08:37 查看）：22 个作业结束，日志都有"全部完成"，exit 0，`.err` 里没有 error 或 traceback。仍在运行：TSC_FW2（Stage 4 3A）、TSC_FW8（Stage 3 Sox9 z-link）、TSC_FW6（2.75，最慢）。EGFR 用时 2.5–5 小时，TSC 1–2.5 小时。
- **汇总脚本和表**（会话临时目录，只读）：`summarize_logs.py` → `log_summary.csv`（每个样本的 SNR 降阈值比例、2.25 保留率、对齐 QC、2.9 接缝、残留重复、soma/TF 数）；`zero_offsets.py`、`zero_tiles_detail.py` → `zero_tiles.csv`；`seam_resid.py` → `bad_seams.csv`。

### 问题 1：ERH、t70 有含细胞的 tile 没被对齐（固定采样窗口）

- 只有 ERH、t70 用 `sample_z_start_slice: 501`、`sample_z_count: 100`（取第 501–600 层），其余 23 个样本用细胞 z 中位数为中心的窗口。
- 窗口里没有参考通道（RFP）细胞时，`compute_sequential_joint_shifts` 返回 `missing_reference`：所有通道偏移为 0，得分为 0，pipeline 不报警。
- ERH 15 个 tile 得分为 0（11-04 记过、未核查的就是这些），其中 5 个 tile 的参考通道框 ≥ 2,000：314700_331400（4,006，细胞全在 z≈50–350）、314700_354000（32,592）、326000_331400（12,488）、337300_376600（3,399）、360000_376600（4,503）。对齐 QC 在这些 tile 上测到 GFP z 偏 +2 到 +4 层（16–32 µm），对齐前后 IoU 完全一样。t70 有 1 个这样的 tile：316800_353000（3,396）。
- 其余 23 个样本得分为 0 的 tile（每个样本 0–18 个）参考通道框都少于 2,000，都是基本没组织的边角 tile，不影响结果。
- ERH 对齐 QC 可疑 22/45，除上面这些 tile 外都是 TF 通道 xy 偏 3–6 µm 或 GFP z 偏 ±1 层，与其他样本相当。
- **待修**：ERH、t70 改为中位数窗口（或加自动回退），然后从 Stage 2.5 重跑。`check_align_settings` 发现设置不一致会报错，需要先归档 3_2d_aligned 及之后的结果。

### 问题 2：2.9 tile 位置，部分接缝多通道一致地偏离求解结果

按 seams.csv 和 tile_positions.csv 重算的残差与 report.txt 一致（batch4_sample5 x/y 最大 148.5/148.3 px）。下面这些接缝上，多个通道的残差方向一致，说明 tile 位置本身可疑，不是某一次测量出错：

- **batch4_sample5**：435100 → 446500 → 457800 行之间的 SOUTH 接缝，4 个通道残差 60–150 px（约 40–95 µm），y 方向最多约 116 px。共 14 条接缝、38 个接缝×通道超过 20 px 或 3 层。
- batch4_sample4：496700_306700 → 508000_306700，GFP/RFP/Sox9 约 48 px；451400_374600 → 462800_374600，4 个通道约 25 px。
- ET10：316000_354600 → 327300_354600、316000_365900 → 327300_365900，4 个通道约 30 px；另有 5 条 20–30 px。
- t70：316800_319100 → 328100_319100，4 个通道约 27 px。t70 GFP 108 px 那条只有 35 个配对，是单次测量出错。
- t10（333400_330300 → 344800_330300，约 22 px）、ERH（几条 20–54 px，多为 Sox9）、FF11（Sox9 一条 46 px）、FF8（36 px）。
- 其余 TSC 样本最大残差 < 20 px。

接缝去重用的是 2.97 在本地量出的偏移，所以残留重复不受影响；但这些 tile 的全局坐标（atlas 配准）会偏。

### 问题 3：接缝残留重复（stitch_dedup QC）

- GFP/RFP 全部 ≤ 0.03%。
- Sox9 总体 0.3–3.4%，单条接缝最大：ERH 14.8%、FW2 11.6%、FF8 10.7%、ET10/t10/ETail 约 10.5%。
- Olig2：ETail 单条接缝 25.0%、ET10 12.8%，其余 ≤ 9.3%。

### 问题 4：SNR 自动降阈值用得很多，TF+ 比例有离群样本

- Sox9 被降过阈值的层：EGFR 多数样本 28–49%，batch4_sample4 77%，batch4_sample5 96%；TSC 39–76%。对 TSC 和 batch4 来说，起始值 5.5 大多不起作用。Olig2 为 12–48%。
- 日志只写每个 tile 最低降到多少，看不出降到 floor 3 之后仍然超过 `max_removed_frac` 的层有多少。
- 有 TF 的 soma 比例：EGFR 38–50%，但 batch4_sample4 63%、batch4_sample5 56%，正好是 Sox9 降阈值最多的两个，需要核查是不是过滤造成的。TSC 22–46%，没有 Olig2 的 6 个老 TSC 样本是 22–32%。

### 其他

- 现成的离线 QC `src/utils/pipeline_qc.py` 没有在这批结果上跑过：`config/qc_config.json` 里只有 4 个旧样本（T4、T70、ET10、ETail），路径也是旧的。
- 下一步：用户要求把这些 QC 全部加入 pipeline，并对所有样本评估。EGFR 与 TSC 分组分析，DT70/DT4/DT10/ET10/ETail（config 中 t70/t4/t10/ET10/ETail）是两组共用的对照。先做计划，不改代码。

## 2026-11-17（续）样本分组；QC 加入 pipeline 的计划；DT47 新建 config（未改代码）

### 分组（用户确认）

- **WT 对照（7）**：t70（DT70）、t4（DT4）、t10（DT10）、ET10、ETail、ET1、ERH，两套分析共用。
- **EGFR 疾病（3）**：batch4_sample4、batch4_sample5、DT47。
- **TSC FF（8）**：TSC_FF6/8/9/11/19、TSC8、tsc12q、tsc12t。
- **TSC FW（8）**：TSC_FW2/6/7/8/11、tsc18、TSC10、tsc11。FW 也是疾病组，不是对照。
- 分析分开做：EGFR = WT vs EGFR；TSC = WT vs FF vs FW。FF、FW 各有 3 个老样本没有 Olig2。
- 注意：对照都是 EGFR 那几批成像，TSC 是另外的批次，组间差异里可能混有批次差异。

### DT47 新建 config 和 slurm（未提交）

- `config/EGFR/5/config_EGFR_DT47.json`：以 ERH 为模板，只改了以下几项：
  - 路径改为 `Y:\Fengyi\EGFR_brain\DT47`：GFP 用 `power3_exp50/640nm`，GFPhi 用 `power30_exp50/640nm`；结果目录 `detection_results_20261117`。
  - 对齐窗口改为 `sample_z_center_count: 100`（以细胞 z 中位数为中心，与另外 23 个样本相同），不用 ERH 的固定 501–600 层。
- DT47 共 55 个 tile、每个 tile 788 层，5 个图像目录的 tile 一致。config 用 `load_config` 和 `resolve_align_settings` 检查过。
- `scripts/egfr/inference_DT47.slurm`：以 ERH 为模板，240G 内存、2 张 L40S、24 小时（tile 数和 t70、ETail 相近）。从检测开始全新运行；超时后重新提交会续跑。

### 已定的决定

- 已跑完的 23 个样本保持现有对齐结果，不重跑。
- ERH、t70 的固定窗口导致 6 个含细胞的 tile 没对齐（见上一条）。修法是换窗口，然后归档 `3_2d_aligned` 及之后的结果，从 2.5 重跑。尚待用户确认。
- 新的对齐采样规则（以后的样本用）：
  - 每个 tile 取所有通道都不是黑图的层，以这些层的中间为中心，前后一共取 N 张连续的图。
  - N 由 `sample_z_count` 指定，默认 100。不到 N 张就全部用上；一张都没有就跳过，标为"无组织"。
  - 黑图 = 文件 < 1 MB（用户确认；ERH 的黑图是 131,782 字节，真实图片约 8 MB）。
  - 这个规则要写进 `point_cloud_aligner.py`。改动前文件的 hash 加入 `compatible` 列表，`check_align_settings` 给旧设置补默认的窗口模式，保证已有样本的对齐不会因此失效。
- QC 写进 `run_inference.py`，以后的样本跑完 pipeline 自动出 QC。已跑完的样本用单独命令 `python -m src.qc.sample_qc --config ...` 补跑，不碰 pipeline 结果。改了 `run_inference.py` 以后，已有样本如果再走 pipeline，Stage 4 会重算一次。

### QC 计划

新代码都放在 `src/qc/` 下，不改被 checkpoint hash 的文件（对齐窗口那一处除外，按上面的兼容做法处理）。每项 QC 有自己的 manifest，重跑时只算变了的部分；QC 不删除任何结果。

| 项 | 检查内容 | 何时跑 | WARN 条件 | 可视化（真实图片 ≥ 1 MB；每样本约 40 张以内） |
|---|---|---|---|---|
| A | tile 内通道对齐：得分为 0 但 tile 里有细胞 | 2.5 后 | 参考通道框数 ≥ 200 且得分为 0；空/边缘 tile 只记录。默认不停 pipeline，`qc.alignment.fail_on_unaligned` 可打开 | 4 通道叠图（RFP 红、GFP 绿、Sox9 青、Olig2 品红）加单通道灰度图；左右对照"pipeline 实际用的偏移"和"QC 测出的最佳偏移" |
| 对齐偏差大 | 现有对齐 QC 里的 bad | 2.5 后 | 不变 | 最差的几个（soma z ≥ 2 层、xy ≥ 6 µm 或 IoU 提升 ≥ 1.5 倍；TF > 6 µm），出图方式同上 |
| B | 2.9 接缝一致性 | Stage 3 后 | ≥ 2 个通道残差都 > 20 px 或 > 3 层，且方向一致 | 两个 tile 的重叠区（A 绿、B 品红），左右对照"按解出的位置摆"和"按实测位移摆" |
| 接缝重复 | 现有接缝去重 QC | Stage 3 后 | 不变 | 现在只随机抽图，另外加上残留重复最高的几条接缝 |
| C | SNR 过滤 | 2.5 后 | 降到 floor 后仍超过 `max_removed_frac` 的层；阈值随 z 的曲线 | 原图，保留的框标绿、SNR 去掉的框标品红 |
| D | 每层、每 tile 的细胞数；TF+ 比例随 z 和按 tile 的分布；单层 track 比例 | Stage 4 后 | 坏层、离群 tile | 坏层画上下各一层；离群 tile 画 soma 框并按有无 TF 着色 |
| E | 完整性（现成的 `pipeline_qc.py`，改为读 pipeline config） | Stage 4 后 | 现有规则 | 不出图；先在 HPC 上对一个样本计时 |
| F | 汇总：`qc/qc_summary.json` + `qc/index.html` | 最后 | — | 链接到各项的图 |

- 共用模块 `src/qc/review_images.py`：读图和坐标换算复用 `stitch_dedup.py` 的代码，黑图界限在 `qc.review.min_image_bytes` 里设（默认 1,000,000）。
- 分组 QC `src/qc/cohort_qc.py` 读 `config/cohorts.json`：技术指标和本组中位数比较（用中位数和 MAD）；生物学指标只比较技术 QC 通过的样本；离群样本链接到它的审查图；每个通道出一张跨样本、相同显示范围的截图对比，用来看批次差异。
- 执行顺序：写代码和测试 → 补跑 25 个样本的 QC → 跑分组 QC → 修 ERH/t70。

## 2026-11-17（续）代码实施计划（给 HPC 窗口实施用；本会话未改代码）

用户确认：ERH、t70 从 2.5 重跑；另外 23 个样本保持现有对齐；黑图 = 文件 < 1 MB；QC 写进 pipeline，已跑完的样本用单独命令补跑。这一条取代上一条末尾的执行顺序。建议顺序：步骤 1 → 2 → 3 → 4（ERH/t70 重跑时就能顺便验证新 QC）→ 5 → 6。

### 步骤 1：对齐采样窗口新增"非黑图中间"模式

- **配置**（`pre_align_params`，只在写了 `sample_z_mode` 时生效）：
  `"sample_z_mode": "nonblank_center", "sample_z_count": 100, "blank_image_max_bytes": 1000000`
  N 由用户定，默认沿用 100。
- **新模块 `src/core/align_window.py`**：
  - `nonblank_indices(tile_dirs, max_bytes)`：对一个 tile 的所有通道目录（含 GFPhi），按与 worker 相同的排序列出 TIFF，用 `os.stat` 判断大小，返回所有通道都 ≥ `max_bytes` 的层号（从 1 开始）。各通道层数不一致时报错。
  - `nonblank_center_window(indices, count)`：以非黑层的中位层号为中心，取 `count` 张连续图，并限制在第一个到最后一个非黑层之间。非黑层不足 `count` 张就取全部。返回 `(start, stop_exclusive, n_nonblank_in_window)`；没有非黑层时返回 None。
- **`run_inference.py`**（约 690 行 `run_align_pool` 之前）：
  - 新模式下，对待对齐的 tile 先算窗口。每个通道的 tile 目录按 `config['paths'][ch['dir_key']]`（以及 `second_intensity_dir_key`）加上与 `listTile` 相同的 `<x>/<x_y>` 结构拼出来。
  - 结果写 `3_2d_aligned/_sample_windows.json`（tile → start/stop/n_nonblank/n_slices），再传给 `run_align_pool`。
- **`point_cloud_aligner.py`**（这个文件整体被 hash，改动要尽量小）：
  - `run_align_pool` 和 `align_tile` 加可选参数 `sample_window_override=None`。有值时代替 `alignment_sample_window()` 的结果，后面的流程不变（`measured_offsets.json` 已经会记 `sample_window`）。值为 None 且是新模式时（没有组织），所有通道偏移为 0，report 状态写 `no_tissue`。
  - `resolve_align_settings`：沿用已有的 `**({...} if ... else {})` 写法，只在 config 写了 `sample_z_mode` 时才把 `sample_z_mode`、`blank_image_max_bytes` 放进 settings。这样旧样本的 `_align_settings.json` 不变，`check_align_settings` 也不会报不一致。新模式与 `sample_z_start_slice`、`sample_z_start_fraction` 互斥。
  - 在 `tile_alignment_done` 的 `compatible` 集合里加入改动前的文件 hash `95f6dba865c6552761c2f15a0698cc3e426442755432a2bed9bac0def55da44f`（11-17 在共享盘上用 `provenance.file_sha256` 算的），并注释："nonblank_center 窗口之前；旧模式计算不变"。否则 23 个样本的对齐 checkpoint 都会报冲突。
- **测试**：
  - `align_window` 的单元测试：黑图在两端、全是黑图、非黑图不足 N 张、各通道层数不一致。
  - 旧 config 的 settings 与改动前完全相同。
  - 用旧 hash 的 manifest 能通过 `tile_alignment_done`。
  - `test_checkpoint_code_lists`、`test_alignment_*` 照常通过。

### 步骤 2：QC 公共部分

- **新模块 `src/qc/review_images.py`**：
  - 读图和坐标换算复用 `stitch_dedup.py` 的 `_Renderer`（`slices`/`render`/`offset`），只 import 不改 `stitch_dedup.py`。改它会让接缝去重 QC 的 manifest 失效、重算一次；真要改也可以接受。
  - `real_slices(tile, ch, min_bytes)`：跳过 < `qc.review.min_image_bytes`（默认 1,000,000）的文件。
  - `pick_layers(z_candidates, n=3)`：在有检测、且所有通道都是真实图片的层里，沿 z 均匀挑。
  - `composite(images_by_channel)`：RFP 红、GFP 绿、Sox9 青、Olig2 品红，每个通道按 1–99.5 百分位拉伸；另出单通道灰度图。
  - `crop_around(boxes, size=512)`：截取细胞最密或问题最明显的位置。tile 缩略图上标出截取框，可选叠加检测框。
  - 每个样本每项检查最多 5 个对象；图已存在且输入没变就跳过（manifest 记录输入文件的 stamp 和本模块的 hash）。
- **配置**：`qc.review`：`{"enabled": true, "min_image_bytes": 1000000, "max_items_per_check": 5, "layers_per_item": 3, "crop_px": 512}`。
- QC 代码不进任何 pipeline 的 hash 列表；QC 失败只写 `qc/<项>_error.json`，不删除任何结果。

### 步骤 3：各项 QC（`src/qc/` 下的新文件，入口都在 `src/qc/run_qc.py`）

- **A `unaligned.py`**
  - 输入：`3_2d_aligned/*_measured_offsets.json` 和 `_sample_windows.json`（有的话）；用 `2_2d_filtered/{tile}_{ref}_result.csv` 统计参考通道框数（整个 tile 和窗口内）。
  - 分类：`empty`（框数 < `qc.alignment.unaligned_min_ref_boxes`，默认 200）只记录；`unaligned`（框数 ≥ 200 且非参考通道得分都为 0）→ WARN。`qc.alignment.fail_on_unaligned`（默认 false）为 true 时抛异常。
  - 依据：11-17 统计 25 个样本里得分为 0 的 176 个 tile，用中位数窗口的样本最多 87 个框；固定窗口的 ERH/t70 有 9 个是 362–32,592 个框。
  - 出图：`unaligned` 的 tile，以及现有对齐 QC `tile_verdicts.csv` 里 verdict=bad 且偏差大的 tile（soma `|dz|` ≥ 2 层、`|dxy|` ≥ 6 µm 或 IoU 提升 ≥ 1.5 倍；TF 残差 > 6 µm），按严重程度排序取前 5。每个 tile 出 4 通道叠图，左右对照：左边用 `offsets.json` 里的偏移，右边用 QC 测出的最佳偏移（`tile_verdicts` 里的 dx/dy/dz_um 换算成 px 和层）。
  - 调用：`run_alignment_stage` 里，现有对齐 QC 之后（`run_inference.py` 约 716 行，这里不用改 `run_inference.py`）。
  - 输出：`qc/alignment/unaligned_tiles.csv`、`qc/review/alignment/*.png`。
- **B `seam_consistency.py`**
  - 输入：`5_2d_global/tile_positions/seams.csv`（status == ok）和 `tile_positions.csv`。残差 = (P_ch[nb] − P_ch[tile]) − meas_d，ch ∈ 各通道、d ∈ x/y/z；与 report.txt 一致（11-17 用会话脚本验证过，b4s5 最大 148.5/148.3 px）。
  - WARN：同一条接缝 ≥ 2 个通道残差都 > 20 px 或 > 3 层，且各通道残差向量两两相差 < 10 px。只有单个通道超限、而且 n_match < 100 的记为"单次测量离群"，不报警。
  - 出图：重叠区原图，tile A 绿、tile B 品红，左右对照"按解出的位置摆"和"按实测位移摆"，每条接缝取 3 个真实图片的层。
  - 调用：`run_stitch_dedup_stage` 之后（`run_inference.py` 约 1105 行），在 `run_qc.py` 里新增 `run_seam_consistency_stage`。
  - 输出：`qc/seam_consistency/{seams.csv,report.md}`、`qc/review/seams/*.png`。
  - 接缝去重 QC 另外加一项：给残留重复最高的 3 条接缝出三联图（现在只随机抽）。
- **C `snr_qc.py`**
  - 输入：`2_2d_filtered/{tile}_{Sox9,Olig2}_result.csv` 和 `_rejected.csv`（列：`snr`、`slice_noise`、`snr_threshold`、`rejection_reason`；reason 取值 bbox/aspect_ratio/score_min/snr_min）。进入 SNR 这一步的框 = result 全部 + rejected 中 `snr_min` 的；"层" = 同 tile 同一个 `source_image`。
  - 统计每层的阈值和去掉比例；降过阈值的层数；**饱和层** = 阈值等于 `snr_floor` 且去掉比例 > `max_removed_frac`。参数从 config 的 `contrast_filter` 读。
  - 出图：阈值和去掉比例随 z 的曲线（每个 tile 一条线）；去掉比例最高的 5 个饱和层出原图，保留的框标绿、被 SNR 去掉的标品红，写上阈值和比例。
  - 调用：2.5 之后，在 `run_qc.py` 新增 `run_snr_qc_stage`，由 `run_alignment_stage` 之后调用，或并进它里面。
  - 输出：`qc/snr/{slices.csv,summary.csv,report.md}`。
- **D `distribution.py`**
  - 输入：`7_colocalization/coloc_result.csv`（`tile_name`、`z`、`cz`、`soma_positive_channels`、`tf_positive_channels`）和 `6_3d_global/{ch}_3d_tracked.csv`（`z_min`、`z_max`、`member_count`）。
  - 统计每层每通道的细胞数、单层 track 比例、TF+ 比例随 z 和按 tile 的分布。
  - WARN：坏层 = 组织范围内某层细胞数 < 上下各 5 层中位数的 30%；离群 tile = TF+ 比例偏离本样本 tile 中位数超过 4×MAD，且该 tile soma ≥ 500。
  - 出图：坏层画这一层和上下各一层的叠图；离群 tile 叠图加 soma 框，有 TF 绿、无 TF 红。
  - 调用：Stage 4 之后（`run_inference.py` 约 1488 行 "Stage 4 complete" 之后、"全部完成"之前）。
- **E 完整性**
  - 改 `src/utils/pipeline_qc.py`，支持 `--pipeline-config config/....json`（直接从 pipeline config 取 `result_dir`），`qc_config.json` 保留作阈值的默认值。
  - 先在 HPC 上对 ET1 计时：relational checks 在约 1,400 万行时可能很慢。超过 30 分钟就默认关闭（`qc.integrity.enabled`）。
- **F `summary.py`**
  - 汇总 A–E 和现有的对齐 QC、接缝去重 QC，写 `qc/qc_summary.json`：每项给 status（PASS/WARN/FAIL/NOT_RUN）、关键数字、报告和图片的路径。另写 `qc/index.html`（表加缩略图链接），日志结尾打印一张表。
  - 调用：pipeline 最后一步。
- **单独命令 `src/qc/sample_qc.py`**：`python -m src.qc.sample_qc --config <cfg> [--only A,B,...] [--force]`。从 config 和结果目录重建 `derived`、`geom`、`src_dirs`（参考 `stitch_dedup.main` 的做法），依次跑 A–F。对已跑完的样本不重算现有的对齐 QC 和接缝去重 QC，只读它们的输出。
- **对 checkpoint 的影响**：`run_inference.py` 只加调用点（约 1105 行之后和约 1488 行之后），会让每个样本下次走 pipeline 时 Stage 4 重算一次（CLAUDE.md 所述）。不碰 `stitcher.py`、`coloc_sources.py`、`detection_filter.py`、`snr_filter.py`、`local_contrast.py`，也不碰 `tile_position_pipeline` 的 `SOLVE_CODE`。
- **测试**：每个模块用合成数据测试（小 CSV 加几张假 TIFF，含 < 1 MB 的黑图），检查分类、计数和出图数量上限；`test_checkpoint_code_lists` 通过。CLAUDE.md 补一句：`src/qc/*` 不进 hash 列表，`run_inference.py` 新增的调用点会让 Stage 4 重算。

### 步骤 4：ERH、t70 从 2.5 重跑

1. 两个 config 的 `pre_align_params`：删掉 `sample_z_start_slice`，保留 `sample_z_count: 100`，加 `"sample_z_mode": "nonblank_center", "blank_image_max_bytes": 1000000`。
2. 归档（同盘改名，不复制）：把 `3_2d_aligned`、`3_2d_aligned_fusion`、`4_2d_filtered`、`5_2d_global`、`6_3d_global`、`7_colocalization`、`qc` 移到 `old_results_fixed_window/`，附 README（原因：固定 501–600 窗口在 ERH 5 个、t70 1 个含细胞的 tile 落在黑图上，偏移为 0）。
   - 两个结果目录：ERH 是 `/rsstu/users/t/tekaeser/Chlamydia/Fengyi/EGFR/ERH/detection_results`，t70 是 `/rsstu/users/a/agrinba/DeepDesign/Fengyi/EGFR_brain/T70/detection_results3`。
   - 保留 `1_2d_raw`、`2_2d_filtered`。
   - 提交前确认 2.9 会覆盖图像目录下的 `xml_merging.xml`（11-16 那批重跑时是正常覆盖的）。
3. 用 `scripts/egfr/inference_ERH.slurm`、`inference_t70.slurm` 提交。
4. 核查：
   - `_sample_windows.json` 里 ERH 的 314700_331400、314700_354000、326000_331400、337300_376600、360000_376600 和 t70 的 316800_353000，窗口都落在非黑层。
   - 这 6 个 tile 的对齐得分 > 0，对齐 QC 不再是 bad。
   - A 不再报 `unaligned`。

### 步骤 5：已跑完的样本补跑 QC

- 写 `scripts/qc_all.slurm`（只用 CPU）。用 job array 或循环，对 23 个已跑完的样本执行 `python -m src.qc.sample_qc --config ...`；DT47 跑完后也要补跑，除非它是在 QC 代码合入之后才提交的。
- 核查：每个样本的 `qc/qc_summary.json` 都生成了；11-17 记录的问题都被报出来：b4s5 的接缝、ET10/b4s4/t70 的多通道接缝、batch4 的 SNR 饱和。

### 步骤 6：分组 QC

- **`config/cohorts.json`**：
  - 每个样本：`{"id", "config", "group", "panel", "batch"}`。group 取值 `WT`/`EGFR`/`TSC_FF`/`TSC_FW`（分组见上一条）；panel 是有无 Olig2；batch 用 config 所在的子目录（EGFR/1–5、TSC、TSC2）。
  - 两套分析：`"analyses": {"EGFR": ["WT", "EGFR"], "TSC": ["WT", "TSC_FF", "TSC_FW"]}`。
- **`src/qc/cohort_qc.py --cohorts config/cohorts.json --out <dir>`**：
  - 读各样本的 `qc_summary.json` 和关键指标，每套分析出一张表和 `index.html`。
  - 技术指标（对齐、接缝、SNR 饱和、残留重复）：和本组中位数比较，偏离 > 3×MAD 标为离群，链接到该样本的审查图。
  - 生物学指标（密度、TF+ 比例、多阳性比例）：只用技术 QC 通过的样本，按组画图，同时标出批次。
  - 每个通道一张跨样本对比图：每个样本随机 2 个有组织的 512 px 截图，所有样本用相同的显示范围，按组排列。
- 输出放 `X:\Fengyi\cohort_qc\NN\`，按 `zrule_tests` 的惯例编号，用 `index.csv` 登记。

## 2026-11-17（续）QC 写进 pipeline；对齐窗口新模式；ERH/t70 重跑；其余样本补跑 QC；DT47 提交

按上一条的实施计划（步骤 1–5）完成；步骤 6（分组 QC）还没做。

### 代码

- **对齐窗口 `nonblank_center`**：新模块 `src/core/align_window.py`。每个 tile 列出所有通道（含 GFPhi）都 ≥ `blank_image_max_bytes`（默认 1,000,000）的层，以中位非黑层为中心取 `sample_z_count` 张；非黑层不足 N 张就从第一个到最后一个全部用；一张都没有就标 `no_tissue`，偏移全 0。窗口写 `3_2d_aligned/_sample_windows.json`，`measured_offsets.json` 的 `sample_window` 也记 mode/no_tissue。
  - 与计划的不同：新键不在 `resolve_align_settings` 里加，而是 `run_inference.py` 调用 `align_window.resolve_window_mode`。原因：`resolve_align_settings` 在 Stage 2.9 的 `SOLVE_CODE` 里，改它会让所有样本的 2.9 hash 失效、pipeline 停下。没写 `sample_z_mode` 的 config，settings 与以前完全一样。
  - `point_cloud_aligner.py`：`align_tile` 加 `sample_window_override`；`tile_alignment_done` 的 compatible 加入旧 hash `95f6dba8…`。`run_align_pool` 把每个 tile 的窗口传进去。
- **对齐 QC 的代码签名**：原来 hash `src/qc/*.py` 全部（除 alignment_flags/run_qc），新加 QC 模块会让所有 tile 重算。改为显式列表 `ALIGN_QC_FILES`（就是原来那几个文件，签名不变）。`point_cloud_aligner.py` 改了，所以对齐 QC 下次走 pipeline 时会重算一次。
- **QC 模块**（`src/qc/`，都不进 hash 列表；失败只写 `qc/<项>_error.json`，不停 pipeline）：
  - `review_images.py`：读原图（< `qc.review.min_image_bytes` 的黑图不画）、按 Stage 2.5 偏移放到对齐坐标、四通道叠图（RFP 红、GFP 绿、Sox9 青、Olig2 品红）、灰度图、manifest（输入没变就不重画）。没复用 `stitch_dedup._Renderer`（那个依赖 XML 几何），单独写了按 tile 的读图。
  - A `unaligned.py`：`ok/empty/unaligned/no_tissue`；出图 = unaligned tile + 对齐 QC 里偏差大的 tile（左 pipeline 偏移、右 QC 最佳偏移；soma 用 +best_delta，TF 用 −残差）。
  - B `seam_consistency.py`：残差与 report.txt 一致（b4s5 x/y 最大 148.54/148.28）。**判定改了**：原计划"两两相差 < 10 px"会把 b4s5 那几条 60–150 px 的接缝判成 mixed，现在是超限通道的残差向量（z 按 µm 折成 px）两两余弦 ≥ 0.5 或相差 < 10 px 即 consistent。现有结果：b4s5 7 条、ET10 7 条、b4s4 3 条、t70 2 条、FW6 0 条，与 11-17 的人工检查一致。
  - C `snr_qc.py`：每层阈值/去除比例；饱和 = 去除比例仍 > `max_removed_frac`，只算 ≥ 20 个框的层（`qc.snr.min_boxes`；不加这条会挑到只有 1 个框的层出图）。saturated 层 > 5% 时 WARN。
  - D `distribution.py`：每 tile 每通道每层（tile 局部、对齐后 z，读 Stage 3 输入 CSV）的计数，坏层分 blank_image / dropout；单层 track 比例；TF+ 比例按 tile 和 z。离群 tile 出图时 soma 框坐标用 detection_id 对 2D global 和 tile CSV 求偏移换回 tile 坐标。
  - E `integrity.py`：包 `pipeline_qc.PipelineQC`，阈值取 `config/qc_config.json`；pipeline 里默认关（`qc.integrity.enabled`）。`pipeline_qc.py` 另加了 `--pipeline-config`。
  - `stitch_dedup_top.py`：每通道残留重复最高的 3 条接缝（`qc.review.top_dedup_seams`），调用 `stitch_dedup.review_image`，`stitch_dedup.py` 没改。
  - F `summary.py`：`qc/qc_summary.json` + `qc/index.html`，日志打印汇总表。接缝去重单条接缝 > 10% 记 WARN（`qc.summary.stitch_dedup_warn_seam_pct`）。
  - 单独命令 `python -m src.qc.sample_qc --config <cfg> [--only A,B,C,D,E,T,F] [--force]`。
- **pipeline 调用点**：A、C 在对齐 QC 之后（`run_qc.run_alignment_stage` 内部）；B 和 top 接缝图在接缝去重 QC 之后（`run_inference.py`）；D、E、F 在 Stage 4 之后。`run_inference.py` 改了 → 已有样本再走 pipeline 时 Stage 4 重算一次。
- 测试：新 `test_align_window`（10）、`test_sample_qc`（6）；`test_checkpoint_code_lists`、`test_alignment_*`、`test_qc_alignment`、`test_stitch_dedup_qc`、`test_refilter_align`、`test_automatic_resume` 等通过。`test_pipeline_qc`、`test_provenance_pipeline` 各 1 个失败，HEAD 上同样失败（Windows 路径在 Linux 上），与本次无关。
- 冒烟测试：TSC_FW6 跑 sample_qc 全部（除 E）3.3 分钟，各项正常出结果和图。

### 配置

- ERH、t70：删 `sample_z_start_slice: 501`，加 `"sample_z_mode": "nonblank_center", "blank_image_max_bytes": 1000000`（`sample_z_count` 仍 100）。预算窗口：ERH 314700_331400 163–262、314700_354000 229–328、326000_331400 204–303、337300_376600 288–387、360000_376600 276–375；t70 316800_353000 295–394，都在非黑层内。
- DT47：原来写的中位数窗口（`sample_z_center_count`）改成同样的 `nonblank_center`（按"以后的样本用新规则"）。`scripts/egfr/inference_DT47.slurm` 改为 4 张 L40S、16 CPU。

### HPC

- ERH、t70 归档到各自结果目录的 `old_results_fixed_window/`（附 README），保留 1_2d_raw、2_2d_filtered。提交 `--gres=gpu:l40s:1`：ERH 1952936、t70 1952937。
- 其余 23 个样本只跑 QC：`scripts/qc_all.slurm`（CPU，compute 分区）+ `scripts/qc_samples.txt`，array 作业 1952934（1–23，最多 8 个同时）。
- ET1 完整性检查（E）计时：1952935（`ONLY=E`）。超过 30 分钟就保持默认关闭。
- DT47：1952945，4 张 L40S，`--dependency=afterany:1952936:1952937` + `--nice=10000`，ERH、t70 结束后才开始。
- 待核查：ERH/t70 的 `_sample_windows.json` 和 6 个 tile 的对齐得分 > 0、A 不再报 unaligned；23 个样本的 `qc/qc_summary.json`；ET1 的 E 用时。

## 2026-11-17（续）atlas 配准用的拼接图像：计划（给 HPC 窗口实施用；本会话只改了 config）

下一步要把检测结果配准到 atlas，需要每个样本一张拼好的降采样图像。

### 结论：用 pipeline 自己拼，不用 TeraStitcher 的图

- 检测坐标用的是 Stage 2.9 解出的 tile 位置，TeraStitcher 用的是它自己的位置。两者的差别是每个 tile 不同的平移，一个整体仿射变换消不掉，配准后细胞会按 tile 成块错开。而且 TeraStitcher 在部分接缝上会退回机械默认位移。
- `src/core/stitch_raw_tiles.py` 读 2.9 写在各通道目录的 `xml_merging.xml`，直接拼原始 tile，按 XYZ 块平均降采样。不需要 TeraStitcher。

### 通道：每个样本只拼 `stitching_reference_channel`

- **TSC2**（FF6/8/9/11/19、FW2/6/7/8/11）拼 **Olig2（488nm）**。**老 TSC**（TSC8/10/11/12q/12t/18）拼 **Sox9（730nm）**：它们没有 Olig2，原始目录里也没有 488nm。
- 理由：
  - 全局坐标按 `stitching_reference_channel` 为基准（`point_cloud_aligner.rebase_shifts`），共定位结果也在这个坐标系里。拼这个通道，配准变换可以直接用在细胞坐标上，不用再加通道偏移。
  - 从图像上看，Olig2 也最合适：488nm 信号强、自发荧光强，Olig2 在白质里很密，降采样后结构清楚。GFP 抗体渗透不均，会造成假的亮度梯度；RFP 部分样本噪声大；Sox9 弱但分布均匀。
- **待用户确认**。

### 已完成（本会话）

- 16 个 TSC config 的 `direct_stitching`：`enabled: true`，并加 `markers: ["Olig2"]`（TSC2）或 `["Sox9"]`（老 TSC）。其余不变：`downsample_factor` 4，`blend_width_px` 256。
  - 输出目录：TSC2 是 `<样本>/stitched_4x`，老 TSC 是 `<样本>/stitched_direct_4x_config_<名>`。目前都不存在。
  - `direct_stitching` 不进任何 checkpoint hash，已有结果不会重算。以后再走 pipeline，Stage 3 会顺带拼图，已完成的会跳过。
- 16 个样本都已跑到 `7_colocalization`，参考通道的 XML 都是 11-17 求解写的。
- 本机 `--dry-run` 结果：
  - TSC8：Sox9 45 tile、608 层，画布 2257×3999×148。
  - FW6：Olig2 27 tile、563 层，画布 1384×4002×138。
  - 本机不能直接 dry-run TSC2：`platform_path` 只认 Y:（DeepDesign）。FW6 是用 X: 路径的临时 config 跑的。HPC 上没有这个问题。

### 实施步骤（HPC 上做）

数据量：每个 tile 每层约 8 MB，一个样本一个通道 125–220 GB，16 个样本共 2–3 TB。计算很轻：单线程，内存只放一张降采样画布。瓶颈是 I/O，所以必须在 HPC 上跑；本机走 SMB 一个样本要 6 小时以上。

1. **（可选，待用户决定）z 方向不降采样。**
   - 现在 4x 是 XYZ 一起降，0.65×0.65×8 µm 降成 2.6×2.6×32 µm。atlas 一般是 10/25 µm 各向同性，z 方向 32 µm 偏粗。
   - 改法：`direct_stitching` 加 `downsample_factor_z`（缺省 = `downsample_factor`，旧行为不变）。改动点：
     - `geometry` 的 depth / discarded 改用 z 因子。
     - `stitch_channel` 的 z 循环（`first_raw`、`range(factor)`）用 z 因子，`np.divide` 里的 `denominator * factor` 也改成 z 因子。
     - manifest 写 `output_voxel_size_um` 和 `downsample_factor_z`。
     - `completed_output_matches` 也要比较 z 因子。
   - z 不降时每个样本输出是现在的 4 倍（约 600 层），读取量不变。
   - `stitch_raw_tiles.py` 不在任何 hash 列表里，改了不会让 pipeline 重算。要补单元测试。
2. **`scripts/stitch_tsc.slurm` + `scripts/stitch_tsc_samples.txt`**（16 行 config 路径）。
   - 照 `scripts/qc_all.slurm` 写：`compute` 分区，`lsmsmart_cpu` 账号，`--cpus-per-task=4 --mem=32G --time=24:00:00`，array 一个样本一个任务，`%8` 限并发。
   - 执行 `python -u -m src.core.stitch_raw_tiles --config "$CONFIG"`。
   - 不占 GPU，不影响 ERH（1952936）、t70（1952937）、DT47（1952945）。
   - 先 `--dry-run` 跑一遍 16 个（可以 `DRY=1`），再正式提交。
   - 输出目录已存在且不完整时会报错，要换目录或删掉后重跑。
3. **删除 TeraStitcher 图像**（用户已同意删；可以和步骤 2 同时做，用 HPC 上的 `rm -rf`，比 SMB 快）：
   - `/rsstu/users/t/tekaeser/Chlamydia/Fengyi/TSC/{FF6,FF8,FF9,FF19,FW2,FW6,FW8}/561_stitched`
   - `/rsstu/users/t/tekaeser/Chlamydia/Fengyi/TSC/{FF11,FW7,FW11}/stitched_561`
   - `/rsstu/users/a/agrinba/DeepDesign/Fengyi/EGFR_brain/T4/stitched`（4 通道全分辨率）
   - **保留**：`T4/488_terastitcher_backup`，只有 XML 和 mdata.bin。
   - **不动，待用户确认来源**：`EGFR_brain/data_for_bmes/stitched`、`batch4/sample4_other/sample4_stitched`，以及老 TSC 目录里以前配准留下的 `registration.tif`、`s*_registration.tif`、`resampled*.tif`、`atlas_*.tif`、`s12t_ants`。
4. **核查**：
   - 每个输出目录都有 `stitch_manifest.json`，`z*.tif` 的数量等于 `output_slices`。
   - 抽 2–3 个样本看拼接缝和亮度是否均匀。
   - **坐标对应**：把该样本 `7_colocalization`（或 `6_3d_global`）的细胞按下面的换算叠到拼接图上，确认细胞落在核上，尤其是接缝两侧。
     - xy：降采样像素 = (全局 px − `reference_frame.output_origin_shift_from_frame_raw_xy`) / 4。
     - z：降采样层 = (全局 z − `leading_frame_z_slices_removed`) / z 因子。
     - 要先核实全局坐标的零点是不是参考帧 tile 的最小 ABS 值。
   - 另一个要核实的点：拼图只用 XML 里的单一位置（XML 表达不了随 z 变化的位置）。如果 Stage 3 用了随 z 变化的位置，两者会有差别，需要量出差多少。
5. TSC 做完再拼 WT 对照（t70、t4、t10、ET10、ETail、ET1、ERH）和 EGFR 样本。ERH、t70 要等这次重跑完，DT47 要等全流程跑完。WT 和 EGFR 的参考帧看各自 config 的 `stitching_reference_channel`。

## 2026-11-17（续）atlas 配准拼接：通道规则定稿，Z 不降采样，21 个样本准备就绪（未提交作业）

### 通道选择（用户确认）

- 规则：有 Olig2 的拼 Olig2，没有 Olig2 的（老 TSC：TSC8/10/11/12q/12t/18）拼 Sox9。即每个样本只拼 `stitching_reference_channel`。不做 Sox9 与 RFP 的对比。
- config 里有两个"参考通道"，作用不同：
  - `pre_align_params.reference_channel`（Stage 2.5 通道对齐，测各通道相对谁的偏移）：TSC 和大部分 EGFR 都是 RFP，t4/t10/t70 是 GFP。
  - `stitching_reference_channel`（Stage 2.9 用哪个通道的检测求解 tile 位置，即全局坐标帧）：有 Olig2 的是 Olig2，老 TSC 是 Sox9。老 TSC 在 10-27 由 RFP 改成 Sox9，因为 RFP/GFP 太稀疏，解不稳 tile 位置。
- 所有通道的细胞都在这一个坐标帧里：Stage 2.5 把每个 tile 的各通道检测平移到参考通道（`_offsets.json` 已经过 `rebase_shifts`，参考通道恒为 0）；Stage 3 只加载参考通道的 `xml_merging.xml` 放全局坐标（TSC8 日志：`Stitching frame: Sox9`，加载 `730nm/xml_merging.xml`）。所以拼参考通道的图，配准变换可以直接用到所有通道的细胞上。
- 其他通道目录里的 `xml_merging.xml` = 该通道自己的接缝解 `P_c` + 一个全局中位数平移，不含逐 tile 偏移（`generate_merging_xml.image_positions`）。它只用来让该通道的图本身没有接缝，和细胞坐标对不上（TSC8 RFP：xy p50 7 px、p90 13 px、最大 33 px，z 最多 8 层原始切片）。以后如果要拼非参考通道给配准用，必须用"参考通道 XML + 逐 tile `_offsets.json` 偏移"放置，这个功能还没写。
- 发现的问题（与拼接无关，未处理）：老 TSC 的 Sox9→RFP 对齐（chain 模式，用 containment 打分）分数很低（TSC8 大多 0.004–0.03）。几个大偏移 tile（326300_332600 (17,13)、337600_355200 (17,16)、348900_332600 (−16,−24)、337600_377900 (−10,8,−6)）在对齐 QC 里都是 insufficient，可靠性未知，影响老 TSC 的 Sox9–RFP/GFP 共定位。

### 代码：`src/core/stitch_raw_tiles.py` 加 `downsample_factor_z`

- `direct_stitching.downsample_factor_z`，缺省等于 `downsample_factor`，旧行为不变。`geometry`、`stitch_channel` 的 z 循环和分母、`completed_output_matches` 都改用 z 因子。
- manifest 新增 `downsample_factor_xy`、`downsample_factor_z`；两者相等时仍写 `downsample_factor_xyz`。旧 manifest 只有 `downsample_factor_xyz` 的也能被识别。`output_voxel_size_um` 的 z 用 z 因子。
- 测试 `tests/test_stitch_raw_tiles.py` 新增 1 项（XY 2x、Z 1x：层数、逐层取值、manifest、改 z 因子后不再判为已完成）。共 5 项通过；`test_pipeline_steps`、`test_checkpoint_code_lists` 也通过。这个文件不在任何 hash 列表里，不会触发重算。

### config

- 16 个 TSC + 5 个对照（t4、t10、ET10、ETail、ET1）的 `direct_stitching` 加 `"downsample_factor_z": 1`。XY 仍是 4x（2.6 µm），Z 保持原始层距。
- 5 个对照另外改为 `enabled: true`，加 `markers: ["Olig2"]`。输出目录名沿用旧的（含 "4x"），Z 实际没降，以 manifest 为准。
- ERH、t70 正在重跑（1952936、1952937），tile 位置可能会变，config 暂时没动。等它们跑完再同样修改后拼。DT47 等全流程跑完。EGFR 疾病组（batch4_sample4/5、DT47）排在后面。
- 改前的 config 备份在会话临时目录（未保留）。

### 作业准备（未提交）

- `scripts/stitch_atlas.slurm` + `scripts/stitch_samples.txt`（21 行）：compute 分区，lsmsmart_cpu，4 CPU、32G、24 h，array 一个样本一个任务。`DRY=1` 只做检查。
- 21 个样本已在登录节点用 `--dry-run` 检查通过：tile 数、XML、原始层数都一致，没有丢弃尾部层。画布 1376×2254 到 2268×4016，Z 468–842 层。
- 21 个参考帧 XML 都是 11-16/11-17 求解写的，晚于各自的 `7_colocalization`；输出目录都不存在。

### （同日续）输出改为单个 3D TIFF 并集中存放；删除 TeraStitcher 图像

- 用户要求所有拼接图集中输出到 Chlamydia 盘的 `Fengyi\stitched_imgs`（`/rsstu/users/t/tekaeser/Chlamydia/Fengyi/stitched_imgs`，剩余约 23T）。DeepDesign 盘已用 100%，只剩 306G。文件命名规则是 `样本_通道_降采样.tif`。
- `stitch_raw_tiles.py` 新增 `direct_stitching.output_name`：
  - 设置后，每个通道写一个 ZYX BigTIFF（未压缩，逐层流式写入，不占大内存）：`<output_name>_<marker>_<tag>.tif`，旁边写一个同名 `.json` manifest（原 manifest 内容 + `file`、`axes`，`channels` 只含该通道）。
  - `tag`：XY 和 Z 因子相同时写 `4x`；Z 为 1 时写 `xy4x`；其他情况写 `xy4x_z2x` 这种形式。
  - 先写 `.tif.part`，完成后改名，再写 `.json`。只有 `.json` 存在才算完成；目标 `.tif`/`.json` 已存在时报 FileExistsError，不覆盖。
  - 不设 `output_name` 时仍按旧方式输出 z*.tif 序列。
  - 拼图计算逻辑抽成生成器 `stitched_slices`，两种输出共用。测试新增 1 项，共 6 项通过。
- 21 个 config：`output_dir` 都改为上面的共享目录，加 `output_name`：TSC_FF6/8/9/11/19、TSC_FW2/6/7/8/11、TSC8/10/11/12q/12t/18、t4、t10、ET10、ETail、ET1。例如 `TSC8_Sox9_xy4x.tif`、`TSC_FF6_Olig2_xy4x.tif`、`t4_Olig2_xy4x.tif`。21 个都重新做过 dry-run，通过。
- 预计输出共约 197 GB，单个文件 2.9–15.2 GB。
- **已删除** TeraStitcher 图像（用户同意）：`TSC/{FF6,FF8,FF9,FF19,FW2,FW6,FW8}/561_stitched`、`TSC/{FF11,FW7,FW11}/stitched_561`、`EGFR_brain/T4/stitched`。保留 `T4/488_terastitcher_backup`。删完后 DeepDesign 的 df 没有马上变化（可能是快照还占着空间）。
- 仍未处理、待用户确认来源：`EGFR_brain/data_for_bmes/stitched`、`batch4/sample4_other/sample4_stitched`，以及老 TSC 目录里以前配准留下的文件。
- 已提交 `scripts/stitch_atlas.slurm`，作业 1954065，array 1–21，最多 8 个同时跑。日志在 `scripts/logs/slurm_stitch_1954065_<n>.out`。

## 2026-11-17（续）Stage 2.5 对齐窗口位置排查；对齐 QC soma 误报修复

### 起因

- 用户逐张看了老 TSC 的对齐审查图（`qc/review/alignment`）：只有 tsc18 325300_342500 是 QC 的偏移更好（GFP z 差 2 层，按 QC 偏移后 RFP 细胞明显和 GFP 重合），其余都是 pipeline 的更好或差不多。TSC10 401700_394600 那张，按 QC 偏移明显更差。
- tsc18 325300_342500 的原因：z 方向搜索范围是 ±5 层，够用。问题是窗口位置：Stage 2.5 的窗口中心 = 该 tile 所有通道细胞 z 的中位数。Sox9 的数量比 soma 多一个数量级以上，而且整个深度都有，于是窗口被拉到 312–412 层；RFP/GFP 却集中在 50–250 层，窗口里只有 85 个 soma 细胞，GFP 匹配分数 0.097。
- `nonblank_center`（ERH/t70/DT47 在用）按非空白图像层定中心，同样解决不了，因为这个 tile 整个深度都有组织。

### 第 1 步：窗口位置统计（只读，21 个 TSC/对照样本）

- 对每个 tile，比较当前窗口和 soma 最密的 100 层窗口里 min(GFP 2D 框数, RFP 2D 框数) 的大小。只统计最佳窗口里至少 50 个框的 tile（733 个 tile 中 577 个）。
- TSC 16 个样本：每个样本有 6–11 个 tile（约 30–50%）的当前窗口不到最佳窗口的一半，3–8 个不到四分之一。当前窗口和最佳窗口的起点相差中位 50–120 层。
- 对照（t4、t10、ET10、ETail、ET1）好一些：每个样本 1–7 个 tile 不到一半，不到四分之一的有 0–1 个。

### 第 2 步：soma 最密窗口试算（只读，原型脚本在会话临时目录，没有写结果目录）

- 做法：只用 RFP/GFP 两个通道，按 Stage 2.5 同样的 z-link 设置和 `compute_tile_channel_shifts` 参数。窗口取"100 层内 min(GFP 细胞数, RFP 细胞数) 最大"的位置。
- 用当前窗口重算，29 个 tile 都和 pipeline 结果一致（t4/t10 的参考通道是 GFP，原型按 RFP 算，不可比）。
- tsc18 325300_342500：窗口 116–216，soma 细胞从 85 增加到 2978，分数从 0.097 升到 0.204，GFP 偏移从 (0,−4,1) 变成 (−4,−4,3)；QC 给的目标是 (−3,−3,3)。
- 每个样本挑窗口最差的 1 个 tile，共 19 个：soma 细胞从几十、几百增加到几千，分数从 0.03–0.12 升到 0.17–0.34。结果多数更接近 QC 的独立估计，例如 tsc12t 326500_337900 从 (0,0,5) 变成 (0,−8,4)（QC (0,−6,4)）；FF8、FF19、tsc11、FW11 的 z 都改了 1 层，和 QC 一致；TSC10 367700_371900 的 x 从 0 变成 4（QC 3）。
- 6 个 QC 原来标 bad 的 GFP tile（FF19 345000_321800、FW2 323100_322900、FW6 363000_335100、FW8 369000_357100、ET10 372500_388500、ETail 293300_324900）：新窗口下基本不变。其中 QC 的目标偏移有几个大得不合理（FW2 −22 px、ETail +33 px、FW6 (12,10)）。
- **结论**：窗口应该按 soma 密度来定。还没改代码。方案是在 `align_window.py` 加 `sample_z_mode: "soma_dense"`（窗口限制在非空白层内；soma 太少时退回旧做法），只对改了 config 的样本生效。生效后需要归档并从 Stage 2.5 开始重跑。

### QC soma 误报修复（`src/qc/alignment_flags.py`，不在任何 hash 里）

- soma（GFP 对 RFP 的体素 IoU）判 bad 需要同时满足：峰值不在扫描边界上；z 偏移 > 1 层（`iou_max_offset_z_slices`），或 xy 偏移 > 6 µm（`iou_max_offset_xy_um`）；IoU 提升 ≥ 1.3 倍（`iou_min_gain`，原来 1.05）。
- 峰值卡在扫描边界上的（单调上升，没有真正的峰），改判 insufficient。
- "对齐后 IoU < 1.1 倍不对齐的 IoU" 也改判 insufficient，不再判 bad。依据：tsc18 302700_365100、314000_342500 被这条判 bad，但用 soma 最密窗口重算，结果和 pipeline 完全一致（(0,0,3)、(0,−4,3)），314000 的分数从 0.07 升到 0.21。QC 只在每个 tile 的一小块区域（10 层）里算 IoU，信息不够。
- TF 规则没改（中位残差 > 3 µm 且 ≥ 3 SE）。
- 新增 `refresh_flags` / `python -m src.qc.alignment_flags --qc-dir <qc/alignment> --refresh`：用代码里的新默认值重新判定（`run_details.json` 里存的旧阈值不再沿用），同时更新 `run_details.json` 和 `qc_report.md` 的 flagged 部分。不重算 IoU。
- 测试 `test_alignment_flags` 新增 2 项（z 规则：真峰、边界峰、1 层、提升不够；refresh），共 8 项通过；`test_qc_alignment`、`test_sample_qc`、`test_checkpoint_code_lists` 也通过。
- 已对 21 个 TSC/对照样本重新判定（改前的 4 个文件备份在各自 `qc/alignment/flags_before_20261117/`）。bad tile 数（改前 → 改后）：FF11 4→1、FF19 4→1、FF6 5→2、FF8 6→0、FF9 3→0、FW11 2→1、FW2 7→2、FW6 5→1、FW7 3→0、FW8 4→1、TSC10 6→0、tsc11 6→1、tsc12q 4→0、tsc12t 11→2、tsc18 4→1、TSC8 3→3、t4 4→3、t10 7→4、ET10 13→9、ETail 7→4、ET1 8→7。还剩的 soma bad：FF19 345000_321800、FW2 323100_322900 / 368400_334200、FW6 363000_335100、FW8 369000_357100、tsc11 351600_294700、tsc18 325300_342500（已确认是真问题）、TSC8 394200_343900、ETail 293300_324900。其余剩下的是 TF。
- 重跑 sample QC 的 A（审查图）和 F（汇总）：作业 1955594（`LIST=stitch_samples.txt ONLY=A,F`）。注意 `sbatch --export=ALL,ONLY=A,F` 会把逗号当成变量分隔符，第一次提交（1955593）已取消；改为在命令前设环境变量，再用 `--export=ALL`。

## 2026-11-17（续）Stage 2.5 新窗口 `soma_dense`；TSC + 对照 23 个样本归档，CPU 上从 Stage 2.5 重跑

用户接受变慢，要求归档旧结果、改 pipeline、对所有 TSC 和对照重新对齐。CPU 用 BME 的还是学校普通分区，哪个排队快用哪个。DT47 优先级最低。另外取消了 ET1 完整性检查的计时作业 1952935。

### 计时（tsc18 325300_342500，登录节点单线程，含 Sox9）

- 所有通道 z-link 52 s（两种窗口相同）；找窗口 0.02 s。
- 对齐计算：旧窗口 132 s，soma_dense 窗口 689 s（约 5 倍）。主要是 Sox9→RFP 包含度打分随窗口里的 RFP 数量增长（85 → 2978 个 soma 细胞）。
- Sox9 偏移 (−1,6,3) → (−2,5,−1)，分数 0.003 → 0.035；GFP (0,−4,1) → (−4,−4,3)，分数 0.097 → 0.204。老 TSC 的坐标帧是 Sox9，所以 Sox9 偏移变化会影响所有通道细胞的相对位置。

### 代码

- `src/core/align_window.py`：
  - 新增 `soma_dense_window(soma_centres, count, first, last)`：在 [first, last] 非空白范围内，取 min(各 soma 通道细胞数) 最大的 `count` 层；分数相同时取最靠近范围中间的；范围比 count 短时用整个范围；没有任何窗口同时含所有 soma 通道的细胞时返回 None。
  - `resolve_window_mode` 接受 `sample_z_mode: "soma_dense"`；`tile_windows` 多记录 `first_nonblank`、`last_nonblank`。
- `src/core/point_cloud_aligner.py` `align_tile`：soma_dense 模式和 nonblank_center 一样需要预先算好的 `_sample_windows.json`（无组织 tile 偏移仍记 0）。z-link 之后用 soma 通道（`soma_ch_ids`）细胞的 `cz` 选窗口；返回 None 时沿用 nonblank_center 窗口。`measured_offsets.json` 的 `sample_window` 记录 `soma_cells_in_window`、`fallback_nonblank_center`。
  - `tile_alignment_done` 的兼容列表加了改前的 hash `df829b13…`（ERH/t70/DT47 11-17 的对齐用的就是这个版本），所以 EGFR 疾病组和 DT47 的已有对齐不会被判为冲突。CLAUDE.md 已补充这条规则。
- `scripts/run_inference.py`：soma_dense 也先算 `_sample_windows.json`。Stage 4 会因为这个文件的 hash 变化重算一次（重跑的样本本来就要重算）。
- 测试：`test_align_window` 新增 5 项（共 16 项），通过；`test_checkpoint_code_lists`、`test_pipeline_steps`、`test_automatic_resume`、`test_refilter_align`、`test_alignment_flags`、`test_sample_qc`、`test_stitch_raw_tiles` 通过。真实数据核对：tsc18 325300_342500 的 soma_dense 窗口是 116–216（2978 个细胞），和原型一致；nonblank_center 会给 294–394。

### config（23 个：16 个 TSC + t4、t10、ET10、ETail、ET1、ERH、t70）

- `pre_align_params` 加 `"sample_z_mode": "soma_dense"`、`"blank_image_max_bytes": 1000000`（ERH、t70 由 nonblank_center 改为 soma_dense）；`n_workers` 4 → 8（不在对齐设置里，不触发额外重算；2.9 的 workers 跟着变，2.9 本来就要重算）。
- ERH、t70 的 `direct_stitching` 改成和其他样本一样：拼 Olig2，Z 不降采样，`output_name` 是 ERH / t70，输出到 `stitched_imgs`。
- 改前的 config 备份在会话临时目录（未保留）。

### 归档

- 23 个结果目录：`3_2d_aligned`、`3_2d_aligned_fusion`、`4_2d_filtered`、`5_2d_global`、`6_3d_global`、`7_colocalization`、`qc`、`1_2d_raw/histograms` 移到 `old_results_window_center/`（ERH、t70 是 `old_results_nonblank_window/`），附 README。只剩 `1_2d_raw`、`2_2d_filtered`。旧对齐 QC 判定的备份 `flags_before_20261117` 在归档里的 `qc/alignment/` 下。
- 拼接图：取消 1954065_19–21（ET10、ETail、ET1，删了它们未完成的 `.part`）。已完成的 18 个移到 `stitched_imgs/old_align_window_20261117/`（附 README），因为 2.9 的 tile 位置会变。新的拼接图由重跑时 Stage 3 的 direct_stitching 写回 `stitched_imgs/`。

### 提交

- `scripts/realign_cpu.slurm` + `scripts/realign_samples.txt`（1–16 TSC，17–23 对照）：compute 分区、lsmsmart_cpu、normal QOS（每节点 ≤ 188G、≤ 4 天），16 核 / 160G / 48 h，不占 GPU。作业 1955802（array 1–23，不限并发）。
- 选 compute 的原因：当时 compute 空闲约 488 核、gpu_partners 约 354 核，但 gpu_partners 走 p_bme_gpu QOS，不申请 GPU 可能不让提交；之前的 CPU 作业在 compute 上几分钟内就能开始。
- DT47（1952945，GPU）照常在跑，优先级最低，不动它。
- 待核查：每个样本 `3_2d_aligned/_sample_windows.json` 有 first/last_nonblank；`measured_offsets.json` 的 `soma_cells_in_window` 和 fallback 数量；tsc18 325300_342500 的 GFP 是否约为 (−4,−4,3)；对齐 QC 的 bad 数；拼接图重新生成。
- 提交后资源调整：16 核 / 160G 在 compute 上排不到（0 个空位）；BME gpu_partners 不收纯 CPU 作业，而 p_bme_gpu 的 4 张 L40S 被 DT47 占着。TSC_FF11（16 核 8 进程）Stage 2.5 峰值约 49G，所以用 scontrol 把排队中的任务改成 8 核 / 80G（`MinMemoryNode=81920`、`CPUsPerTask=8`），脚本默认值同步修改。1–3 号以 16 核启动。

### 2026-11-17 停 DT47，BME GPU 改给重对齐用

- 按用户要求 `scancel 1952945`（EGFR_DT47 全流程，gpu_partners 4×L40S）。它停在 Stage 2 检测。之后重新提交可以从检测 checkpoint 接着跑。
- 重对齐 1955802：TSC 1–16 都已在 compute 上运行（8–16 核）。task 6 TSC_FW11 已经跑完全流程，用时 73 分钟，拼接图已重新生成。
- 还在排队的对照组 19–23（ET10、ETail、ET1、ERH、t70）已从 compute 取消，改到 BME 重新提交：
  `sbatch -p gpu_partners -A lsmsmart_gpu --qos=p_bme_gpu --gres=gpu:l40s:1 --cpus-per-task=16 --mem=120G --array=19-23 realign_cpu.slurm` → 1957198。
  QOS p_bme_gpu 上限 4 张 L40S，所以 19–22 在跑，23（t70）等空位。
- GPU 只在 Stage 3B 的 TF containment（stitcher cdist）里用到。Stage 2.5 对齐纯 CPU，申请 GPU 主要是为了借用 BME 节点的 CPU。

### 2026-11-17 19:40 重对齐进度核查；t70 改到 compute

- 核对：代码最后修改 16:30、23 个 config 16:34，所有重对齐任务都在 16:35 之后启动，用的是 soma_dense 新规则，不需要重新提交。
- 1955802：1、2、3、5、6、7、8、9 已完成（exit 0）；4、10–18 在跑（大多已到 Stage 3，16 在拼接，17/18 在对齐 QC）。
- 1957198（BME，ET10/ETail/ET1/ERH）仍在 Stage 2.5：已对齐 tile 数分别为 36/40/26/28（共 45）。
- t70（第 23 行）在 BME 上因 QOSGrpGRES（4 张 L40S 用满）排队，compute 当时空闲 609 核，于是 `scancel 1957198_23`，改为 `sbatch --array=23 realign_cpu.slurm`（compute，8 核/80G）→ 1957807，已在 c202n10 上运行。

### 2026-11-17 20:40 接缝一致性 QC（B）审查图坐标修复；FF8 接缝随 z 变化

- **bug**：`seam_consistency.seam_review` 出图时给 A、B 都加了 Stage 2.5 通道偏移，但 Stage 2.9 是在 `2_2d_filtered` 原始坐标上测接缝、解位置的，图上 B 被多挪了 shift_B − shift_A（FF8 RFP 那条接缝是 (0, −9, +1)），所以"实测位移"那栏也没完全重合。数值（残差、flag）不受影响。
- **修复**（不在任何 hash 里）：两个 tile 都读原图不加偏移，B 只加 d；选层、定裁剪中心的框改读 `2_2d_filtered`；每条接缝加一行坐标帧通道（`stitching_reference_channel`）；每栏标重叠区相关系数 r。`test_sample_qc`、`test_checkpoint_code_lists` 通过。
- 用 `python -m src.qc.sample_qc --only B --force` 给 FF8、batch4_sample4、batch4_sample5 重出 `qc/review/seams/`。FF8 RFP 实测那栏 r 0.68 → 0.91。
- **FF8 365500_325400 → 365500_336700**：按 z 扫图像相关，Olig2 和 RFP 在每一层的最佳 dx 一致，但从 z100 的约 1650 走到 z640 的约 1705（两个 tile 相对倾斜）。Olig2/Sox9 细胞多在深层，接缝中位数约 1703；GFP/RFP 多在浅层，约 1660。接缝只有一个平移，拟合不了，Stage 2.9 跟着稠密通道走，浅层细胞在这条接缝上偏到约 40 px。对比图和逐层表在 FF8 `qc/seam_consistency/check_365500_325400__365500_336700/`。
- batch4_sample5 446500_313700 → 457800_313700：修正后两种摆法都对不上（GFP 与 Olig2 实测差 60–110 px），还没查。

## 2026-11-18 soma_dense 重对齐结果核查；对齐 QC 两处修复；t4 OOM 重跑

### 作业结果

- 1955802 / 1957198 / 1957807：23 个中 22 个 exit 0。t4（1955802_17）在 Stage 3 Sox9 Z-Link（1500 万个 2D 框）时 OOM（80G）。用 `sbatch --array=17 --mem=160G realign_cpu.slurm` 重新提交 → 1961262，从 checkpoint 接着跑（2.5、对齐 QC、2.9、拼接图都复用）。
- 拼接图：23 个 `<样本>_<通道>_xy4x.tif` + `.json` 都在 `stitched_imgs/`，都是单个 ZYX BigTIFF（uint16，tifffile 读出 series 形如 (842, 3998, 2255)）。

### 核查（只读脚本，在会话临时目录）

- 所有样本 `_sample_windows.json` 都有 first/last_nonblank；所有有组织的 tile 都是 `soma_dense`。
- tsc18 325300_342500：GFP (−4,−4,3)，分数 0.204，窗口 116–216，2978 个 soma，和预期一致。
- 退回 nonblank_center 的 tile：每个样本 0–15 个（tsc12t 最多 15/45），基本在组织边缘。
- 703 个用了 soma_dense 窗口的 tile：窗口内 soma ≥ 200 的 595 个，< 50 的 61 个。soma 只有 1–5 个的 tile，新旧 GFP 偏移分数都是 0.00，偏移是噪声（如 (−36,−36,−5)），旧结果也一样，不是这次改动引入的。
- 可疑：tsc11 351600_294700 窗口内只有 43 个 soma，GFP 偏移 (0,−4,3) → (−32,36,7)，分数 0.178 → 0.057，很可能变差了。TSC10 401700_383200 分数 0.129 → 0.058。这说明 soma 稀疏但又没少到触发 fallback 时，新窗口可能不如旧窗口。还没改，待用户决定是否给 soma_dense 加最少细胞数门槛。

### 对齐 QC 修复（`src/qc/run_qc.py`，不在任何 hash 列表里，不让已有 QC/下游结果失效）

1. soma_dense / nonblank_center 下无组织 tile 的 `sample_window` 没有 `z_start`，`src/qc/sampling.py` 读它报 KeyError，被记为 error 并算进 bad。现在 `_run_alignment_qc` 先用新函数 `no_tissue_tiles` 把这些 tile 去掉，记在 `run_details.json` 的 `skipped_no_tissue` 里；全是无组织 tile 时直接返回 complete。直接运行 `python -m src.qc.alignment` 指定这些 tile 仍会报错（那个文件在 ALIGN_QC_FILES 里，没改）。
2. 对齐 QC 成功后删除旧的 `qc/alignment_error.json`。之前一旦失败过，汇总会一直显示 FAIL。
- 测试 `test_qc_alignment` 新增 1 项（无组织 tile 跳过 + 旧 error 文件删除），共 6 项通过；`test_sample_qc`、`test_checkpoint_code_lists`、`test_alignment_flags` 通过。
- 受影响的 FF11、FF19、FW7、FW8（共 11 个无组织 tile）用作业 1961285 重跑对齐 QC（其余 tile 复用 checkpoint）+ 汇总 F。注意：在登录节点跑会 BrokenProcessPool；驱动脚本必须有 `if __name__ == '__main__'`，因为 QC 用 spawn 启动子进程。

### 对齐 QC bad tile 数（refresh 后的旧结果 → 新结果）

FF11 1→0、FF19 1→1、FF6 2→2、FF8 0→3、FF9 0→1、FW11 1→0、FW2 2→2、FW6 1→3、FW7 0→0、FW8 1→1、TSC10 0→2、tsc11 1→4、tsc12q 0→0、tsc12t 2→0、tsc18 1→0、TSC8 3→2、t4 3→5、t10 4→3、ET10 9→10、ETail 4→7、ET1 7→4、ERH 14→12、t70 6→4。
- 新增的 bad 大多是 TF 残差（Sox9/Olig2 3–6 µm）。soma bad 的 tile 里多数新偏移和旧的相同或分数更高，QC 给的目标偏移经常是 ±30 px / ±4 层，不可信（QC 只看 10 层的小区域）。
- 已确认 tsc18 325300_342500 修好。仍是 soma bad：FF19 345000_321800、FW2 311800_322900 / 323100_322900、FW8 369000_379700（IoU 提升 ×61，新旧偏移相同）、TSC8 348900_332600（×9.7）、tsc11 340300_294700（×6.7）/ 351600_294700 等，需要看审查图。
- t4 重跑 1961262 完成（exit 0，60 分钟，160G），汇总 WARN（对齐 bad 5/45，其余 PASS）。至此 23 个样本全部跑完，23 个拼接图齐全，没有残留的 `.part`。

## 2026-11-18 soma 通道重新拼接（stitched_imgs/soma）；t4 用了旧 XML 的 bug

- 用户目测 Olig2/Sox9 拼接图效果不好，要求再拼一份 soma 通道：默认 RFP；`pre_align_params.reference_channel` 是 GFP 的样本拼高 power 的 GFP。输出到 `X:\Fengyi\stitched_imgs\soma` = `/rsstu/users/t/tekaeser/Chlamydia/Fengyi/stitched_imgs/soma`。原来的 Olig2/Sox9 图用户已移到 `stitched_imgs/nucleus/`。
- 23 个样本里 20 个拼 RFP，t4、t10、t70 拼 GFP。这 3 个只有一个 640nm 曝光（`gfp_dir`），所以不涉及选高/低 power。双曝光的样本（TSC 和 ERH）参考通道都是 RFP。
- `stitch_raw_tiles.py`：
  - 新增命令行参数 `--markers`、`--output-dir`，覆盖 config 里 `direct_stitching` 的对应设置，不用改 config。
  - **bug 修复**：`read_channel` 原来只要存在 `xml_merging_<marker>.xml` 就优先用它。T4 的 4 个通道目录里都有 09-21 的这种旧文件，所以 11-17 的 `t4_Olig2_xy4x.tif` 用的是旧 tile 位置（manifest 里 xml 是 `xml_merging_Olig2.xml`，日期 09-21），而不是 Stage 2.9 11-17 发布的 `xml_merging.xml`。现在两个文件里取较新的一个，并打印被跳过的是哪个。其他 22 个样本没有这种文件，不受影响。**t4 的 Olig2 图需要重拼**（还没做）。
  - `test_stitch_raw_tiles` 6 项通过。
- `scripts/stitch_atlas.slurm`：列表行可以写成 `<config> <marker>`，环境变量 `OUT` 覆盖输出目录。列表文件是 `scripts/stitch_soma_samples.txt`。
- 作业：1962907（compute，1–16 是 TSC，最多同时 8 个）；1962908（BME gpu_partners，p_bme_gpu，每个任务 1 张 L40S，17–23 是对照 + ERH/t70，QOS 只允许同时 4 个）。文件名是 `<样本>_<RFP|GFP>_xy4x.tif`。
- **调整：先拼 TSC**（用户要求 EGFR 优先级低于 TSC）。取消 1962908（EGFR 17–23，正在跑的约完成 10%）。compute 上还在排队的 TSC 7–14 也取消了（预计 12:14 才能开始），改到 BME：1962927（7–14）。TSC 15–16 仍在 compute 上，属于 1962907。EGFR 17–23 重新提交为 1962928，`--dependency=afterany:1962927`，等 BME 上的 TSC 跑完再开始。取消的 EGFR 任务留下 4 个 `.tif.part`，重跑时会被覆盖。
- **t4 Olig2 重拼**：旧的 `nucleus/t4_Olig2_xy4x.tif/.json` 移到 `stitched_imgs/old_t4_olig2_stale_xml/`（附 README，可以删）。1962929（列表 `scripts/stitch_t4_olig2.txt`，`OUT=.../nucleus`，BME）同样等 1962927 跑完再开始。
- **14:49 全部完成**：1962907、1962927、1962928、1962929 一共 24 个任务都是 exit 0，每个 22–97 分钟。`soma/` 里 23 个 `.tif` + `.json` 都在，没有残留的 `.part`。`nucleus/t4_Olig2_xy4x.tif` 已重拼，xml 用的是 11-17 的 `xml_merging.xml`。所有 manifest 的体素都是 2.6×2.6×8 µm，xml 都是 11-17 的 `xml_merging.xml`。

## 2026-11-19 DT47 重新提交检测

- 1952945 在 11-17 被取消时停在 Stage 2 检测。重新提交 `sbatch --gres=gpu:l40s:2 inference_DT47.slurm` → 1986479（BME gpu_partners / p_bme_gpu，2 张 L40S，16 CPU / 240G，24h），从检测 checkpoint 续跑。
- 用户要求改成 4 张卡：运行中的作业不能改 GPU 数，于是 `scancel 1986479`（已跑 33 分钟，检测中），按脚本默认设置（4×L40S）重新提交 `sbatch inference_DT47.slurm` → 1987144，从检测 checkpoint 续跑。

## 2026-11-20 H10T4 提交检测

- 原始数据 `EGFR/H10T4` 4 个通道各 28 个 tile、19964 个文件，11-19 23:59 采集完。`sbatch inference_H10T4.slurm`（BME gpu_partners，4×L40S，config `config/EGFR/6/config_EGFR_H10T4.json`）→ 2009219，因 QOSGrpGRES 排队（28T1 2004199 在跑）。
- 顺手建了 `config/EGFR/6/config_EGFR_H10T7.json` 和 `scripts/egfr/inference_H10T7.slurm`（由 H10T4 替换名字得到），没有提交：H10T7 16:42 时还在采集（只有 1–2 个 tile）。

## 2026-11-23 ET10 Sox9/Olig2 共表达报告（只读分析）

- 用户对 `X:\Fengyi\ET10_Sox9_Olig2_analysis` 旧分析（只算了 3 个子体积）不满意，重做：`report_v2/et10_coexpression_report.py` → `ET10_Sox9_Olig2_coexpression.pdf` + 计数 CSV。
- MADM（coloc_result，不分 neuron/glia）：646,548 个，Sox9+Olig2+ 123,375（19.1%），Sox9 only 17.7%，Olig2 only 5.0%，都没有 58.2%。
- 全部 Sox9（7,354,164）/Olig2（4,289,515）3D 核：中心 ≤6 px 且 z 范围重叠、1:1 贪心配对 → 共表达 2,569,194（占 Sox9 34.9%，占 Olig2 59.9%）。把 Olig2 整体移 40 px 仍有 293,297 对（随机水平），扣掉后约 2.28M。配对中位偏移 dx/dy/dz≈0。
- 原图示例用 `CoordinateContext` + `TileImages`（全局 → 帧坐标 → 原始 tile，含 Stage 2.5 偏移），随机抽样，部分 MADM 共表达判定在原图上存疑。
- 环境：这台机器 brain_detector 环境的 numpy 矩阵乘法（matplotlib 画 patch 也会）默认会崩（0xc06d007f，MKL），设 `MKL_THREADING_LAYER=sequential` 解决。
- 同日更新例子页：按 MADM 类（GFP+、RFP+、GFP+/RFP+、无 MADM）各一页，每页 Sox9+ / Olig2+ / 共表达 / 双阴（无 MADM 页不含双阴）各 2 个，挑高分 + 原图核对（阳性 ≥2× 周围、框内最亮、亮度 ≥ 典型细胞 60%（Sox9/Olig2）/ 35%（MADM））。彩色显示：GFP 绿、RFP 红、Sox9 品红、Olig2 青；阳性通道按本细胞拉伸。挑好的例子缓存在 `<cache>/examples_v1.pkl`，删掉才会重挑。

## 2026-12-04 YOLO 2D 检测 + 过滤说明报告和独立脚本（给同门）

- 输出在 `Y:\emre\lsm_data\yolo_inference_pipeline`（不在仓库里）：
  - `yolo_inference_pipeline.py`：基于 `Batch_04/sample4_7_YOLO_outputs_4/inference/run_inference_eval.py`，单张 2D 图上跑完整的 Stage 2 → 2.25（bbox → 长宽比 → 面积百分位 → 亮度/score → 包含 NMS → patch 碎片）→ 2.6 双曝光融合 → 2.75 再过滤；`--preset tsc|egfr`（只差 patch_fragment 开/关）或 `--config <brain_detector config>`；逐步框数、逐步 P/R/F1、被删框及原因、逐步示意图。
  - 与管线函数（`filter_detection_df`、`patch_fragments.patch_cut/fragment_keep`、`fuse_dual_intensity_2d`）在 3 帧 × 2 曝光 + 融合上结果完全相同。唯一差别：面积百分位按单张图算（管线按整个 tile 所有层）。
  - `report/YOLO_detection_report.html`（英文，图片内嵌；12-04 下午由 md 改为只留 html）：流程、最新 TSC/EGFR 参数表、两个例子（462800_318000_322780 密集、428800_306700_314940 稀疏）、sample4 cohort 20 帧逐步效果。
- sample4 cohort（conf 0.15 + 全部过滤）any-cell F1：power3 0.692、power15 0.637、融合 0.651（旧 conf 0.1、只做 ③⑧⑨：0.667 / 0.610）。
- 顺带发现：2048 图每个方向的 crop 起点是 0…1920，共 6×6 = 36 个，最后一行/列只有 128 px 宽（管线同样如此）。
- 各 config 的 patch_fragment_iomin：TSC10/8/11/12q/12t/18、FF11、FF19、FW7、FW8、FW11、EGFR ET10 = 0.5；其余（FF6/8/9、FW2/6、所有其他 EGFR）没开。

### 2026-12-05 YOLO 报告加 FP 分析（5.1 节）

- 新脚本 `Y:\emre\lsm_data\yolo_inference_pipeline\fp_analysis.py`：把 IoU 0.5 下的 FP 按与 GT 的重叠分成 box mismatch / slight overlap / no GT nearby，出图和复查页（`results_sample4_cohort/fp_analysis/`，`review/` 294 个框 R001–R294 + `review_list.csv`）。
- power3 506 个 FP：box mismatch 212（42%），slight overlap 63，no GT nearby 231（46%）。GT glia 框和 neuron 一样大（中位 44 vs 43 px，只框胞体），预测 glia 中位 67 px，mismatch 中预测/GT 约 1.58×。匹配 IoU 0.3 时 any-cell F1 0.69→0.81。
- 抽样看 no GT nearby：很多像未标注的带突起 glia 和暗的 neuron 胞体，也有饱和团块和空背景的真误检。GT 可能不完整，需要标注同事复查；提高 conf 或 mean 百分位过滤都不能分开。
- 报告 HTML 重新生成（约 4 MB，9 张嵌图）。
- 同日补充：FP 分组 "box mismatch" 改名为 "same cell, different box"（类别不参与；IoU 0.3–0.5，glia 框约 1.6×，居中时 IoU≈0.39）。示例图改成 160 px 成对图（原图 | 框），复查页 20 个/页共 15 页。报告另建了一份可直接编辑的 Claude 文档（https://claude.ai/artifact/Ggciy4c77e4nBrT6yBGMwz），HTML 版未同步这次改动。

## 2026-12-07 HPC 资源利用率提醒：每 GPU 多个 tile 进程 + GPU/CPU 作业拆分；EGFR 目录重组

### 起因
- HPC Support 邮件（Hazel）：几周内多个作业申请的 CPU/内存/GPU 明显多于实际使用，要求提交新作业前调整资源申请（申请过大排队更久，也占着别人的资源）。
- 代码分析，GPU 利用率低的两个原因：
  1. **检测完后 GPU 空占**：原来的 `inference_<样本>.slurm` 一个作业跑完整条管线（4×L40S，24h）。Stage 2 检测之后的 2.2/2.5/对齐 QC/2.6/2.9/拼接图/Stage 3/4/sample QC 全是 CPU，4 张卡一直空到作业结束。这很可能是被提醒的主要原因。
  2. **检测时单进程 GPU 也很空**：每个 tile 一个进程，按切片串行处理：从 `/rsstu` 读图 → CPU 归一化/补边 → YOLO 每批 4 个 512 patch → CPU NMS；StarDist 的 NMS 和 regionprops 也在 CPU 上；每个 tile 还要约 25 s 加载模型。
- 还没实测 GPU 利用率和 MaxRSS（用 `nvidia-smi dmon -s u`、`seff` 测，用来决定每卡进程数和 `--mem`）。

### 代码
- `scripts/run_inference.py`：
  - 新增 `detection_slots(num_gpus, workers_per_gpu)`，返回每个并发检测进程的 GPU id，按卡交错排列（2 卡 × 2 → `[0,1,0,1]`），没有 GPU 时返回 `[None]`。`run_detection_pool` 不用改：同一个 gpu_id 出现几次，那张卡就同时跑几个 tile 进程。
  - 顶层 config 键 `detection_workers_per_gpu`（默认 1），命令行 `--workers-per-gpu` 可以覆盖，在开始处理前做校验。这个键没有放进 `detection_params`，因为 `raw_detection_settings` 会比较 `detection_params`，放进去会让已有 raw 检测被判为参数改变。
  - 新增 `--require-detection-done`：还有 tile 没检测完时直接报错，不会在 CPU 上跑 YOLO/StarDist。CPU 作业用这个参数。
  - **注意**：Stage 4 共定位对整个 `run_inference.py` 做哈希，所以这次修改后，已完成的样本下次续跑时会重跑一次共定位（一次性）。
- `src/core/worker.py`：每个 tile 进程的读图线程从固定 16 改为 `max(4, 16 // detection_workers_per_gpu)`。worker.py 不在任何 checkpoint 哈希列表里。
- 新测试 `tests/test_detection_slots.py`（4 项）；`test_checkpoint_code_lists`、`test_automatic_resume`（9 项，含真实调用 `run_inference.py` 的端到端用例）都通过。

### EGFR 目录重组（`X:\Fengyi\EGFR` = `/rsstu/users/t/tekaeser/Chlamydia/Fengyi/EGFR`）
- 用户把样本按组移到了 `EMX/`、`GSX/`、`NKX/`（目前是空的）、`WT/` 下。已检测样本的 config 路径（通道目录和 `pATHRESULT`）已经改成新位置，所有路径都确认存在：
  - `6/config_EGFR_28T1.json` → `EMX/FF_28T1`，`28RH` → `EMX/FW_28RH`，`H10T4` → `GSX/FF_H10T4`，`H10T7` → `GSX/FW_H10T7`
  - `4/config_EGFR_ERH.json` → `WT/WT_ERH`（包括 `power3_exp50`/`power15_exp50`），`4/config_EGFR_ET1.json` → `WT/WT_ET1`
  - config 文件名和 `output_name` 没改，拼接图文件名仍然是 `28T1_...` 这种格式。仓库里没有其他地方写死旧路径。
- **注意**：这 6 个样本都已经跑完（有 5_2d_global/6_3d_global/7_colocalization），结果目录里的 `runtime_config.json` 和约 200 个 manifest 还记着旧的绝对路径。`pATHXML` 由 488nm 目录推出来，路径变了，所以用新 config 续跑 `run_inference.py` 会被 `validate_cached_geometry` 拦下（"Stitching geometry/reference changed"）；contrast/fusion 等以路径为键的 manifest 也会失效并重算。结果数据没有改。以后如果要对这些样本重跑 Stage 2.5 以后的阶段，需要先处理这个问题（例如批量替换结果目录里 json 的旧路径前缀，或者让几何检查能识别目录重命名）。只读的查看/QC 工具按新 config 找图，不受影响。

### 新样本（未检测）：config + GPU/CPU 分开的 slurm
- `config/EGFR/7/config_EGFR_{28T4,74T1,74T7}.json`：从 `config_EGFR_28T1.json` 复制（单曝光 640nm，4 通道，pre_align，参数相同）；`pATHRESULT` 固定为 `detection_results_20261207`（GPU 段和 CPU 段可能不在同一天运行，所以不能用 `{date}`）；`detection_workers_per_gpu: 2`。
  - `EMX/FF_28T4`：4 通道各 32 个 tile，每个 tile 626 层，12-06 采集完。
  - `GSX/FF_74T1`：4 通道各 32 个 tile，每个 tile 744 层，12-04 采集完。
  - `GSX/FW_74T7`：**还在采集**（12-07，每通道 4–5 个 tile），采完再提交。
- `scripts/egfr/inference_<样本>_gpu.slurm`：BME gpu_partners / p_bme_gpu，**2×L40S**，16 核 / 240G / 24h，`--stop-after-step detection`，`WORKERS_PER_GPU=n` 可以覆盖每卡进程数。并发仍是 4 个 tile，和原来 4 卡 × 1 一样，只是 GPU 申请减半。CUDA 的 libnvrtc/libdevice 链接放在 `~/.cache/brain_detector_cuda_shim`（`ln -sfn`，可以重复执行，不用清理）。
- `scripts/egfr/inference_<样本>_cpu.slurm`：compute / lsmsmart_cpu / normal，8 核 / 120G / 48h，`--require-detection-done`。OOM 时用 `--mem=160G` 重新提交，会从 checkpoint 续跑。
- `scripts/egfr/submit_split.sh <样本>`：先提交 GPU 段，再以 `--dependency=afterok` 提交 CPU 段。检测失败时 CPU 段会挂着 DependencyNeverSatisfied，需要 scancel。
- 都还没有提交。建议第一次跑 28T4 时用 `seff`/`nvidia-smi dmon` 记下 GPU 利用率和 MaxRSS，再决定每卡进程数是 2 还是 3、240G 能不能降。

## 2026-12-09 EGFR config 按基因型重排

- `config/EGFR/` 改为按 `X:\Fengyi\EGFR` 的基因型分组，文件名用新样本名：
  - `EMX/config_EGFR_{FF_28T1,FF_28T4,FW_28RH}.json`
  - `GSX/config_EGFR_{FF_74T1,FF_H10T4,FW_74T7,FW_H10T7}.json`（`GSX/FF_74T10` 还没有 config）
  - `WT/config_EGFR_{WT_ERH,WT_ET1}.json`
  - 不在 `X:\Fengyi\EGFR` 里的样本放在 `1/`：batch4_sample4/5、t4、t10、t70、ET10、ETail、DT47。旧的 `2/`–`7/` 目录已删除。
- config 内容没改（通道路径之前已经指向新位置；`output_name`、`pATHRESULT` 不变）。只有 `FW_74T7` 改成只拼 RFP，`detection_workers_per_gpu: 3`。
- 引用改到新路径的文件：`scripts/egfr/*.slurm`、`scripts/inference_cpu.slurm`、`scripts/align_t70.sh`、`scripts/{qc,realign,stitch,stitch_soma}_samples.txt`、`scripts/stitch_t4_olig2.txt`，以及 `src` 里的 docstring 示例和 `snr_survey`/`snr_slice_compare` 的 `--reference` 默认值。
- `stitch_raw_tiles` 跳过已完成拼接时会比较 manifest 里的 `source_config`，所以 `X:\Fengyi\stitched_imgs` 里 11 个 EGFR 的 `.json`（含 `soma/`）的 `source_config` 也改成了新路径，否则续跑会报 FileExistsError。
- 注意：`snr_survey` 等工具用 config 文件名当样本名，新输出里样本名会变成 `EGFR_FF_28T1` 这种。已经提交但还没开始的作业仍然用旧 config 路径，会找不到文件，需要重新提交。
- 同日补充：`scripts/egfr/` 里这 9 个样本的 slurm 也改用新样本名：`inference_{FF_28T1,FW_28RH,FF_H10T4,FW_H10T7,WT_ERH,WT_ET1}.slurm`、`inference_{FF_28T4,FF_74T1,FW_74T7}_{gpu,cpu}.slurm`，文件里的用法注释也一起改了。`submit_split.sh` 的参数随之变成新名字（例如 `bash submit_split.sh FW_74T7`）。`#SBATCH --job-name` 和日志文件名没改（仍然是 `EGFR_74T7_det` 这种）。

## 2026-12-09 检测跳过全 0 补齐图；74T7 提交（2×L40S，每卡 3 进程）

### 做了什么
- 74T7 提交：`bash scripts/egfr/submit_split.sh FW_74T7` → 检测 2503153（gpu27，2×L40S，`detection_workers_per_gpu=3`，6 个 tile 进程），
  后处理 2503154（compute，afterok）。GPU 监测：作业内 `srun --overlap nvidia-smi ... -l 30` → `scripts/logs/gpu_monitor_EGFR_74T7_2503153.csv`。
- 实测（前 1 小时）：每卡 GPU 平均 11–14%（峰值 ~50%），显存 ~5.5 GB/卡；CPU 平均 ~6 核/16；MaxRSS 1 小时涨到 143 GB（申请 240G，需继续观察）。
  GPU 和 CPU 都没吃满，瓶颈可能是从 `/rsstu` 读图（未直接测）。
- 发现显微镜为使各 tile 层数一致用全 0 图补齐：~128 KB PackBits 压缩 TIFF（2048×2048 uint16 全 0），实拍图 ~8 MB 未压缩。
  74T7 有 34% 的图（8115/23808）是补齐图；全空 tile 也要约 35 min（StarDist 逐张推理全 0 图）。
- `src/core/worker.py`：读图后 `not img_raw.any()` 即标记 `status='blank'` 并跳过推理。按内容判断，不按文件大小，实拍图不会被跳过。
  结果等价：YOLO 本来就跳过 max<10 的 patch；StarDist 在两个全空 tile（744 层 × 2 个 TF 通道，实际参数）上输出 0 个检测。
  tile 完成信息改为英文，并附各通道跳过的补齐图数。
- `_inputs.json` 新状态 `blank`：`provenance.validate_raw_input_manifest`、`validate_align_shifts.load_slice_support`、
  `pipeline_qc`（verify_input_files）都把 `blank` 视同 `processed`，下游行为不变。这些函数都不在任何 checkpoint 哈希列表里。
- 验证：替换 YOLO/StarDist 的假 tile（1 张全 0 + 1 张有信号）→ 全 0 层标记为 blank、模型只调用一次、有信号层正常写出；
  相关单测改动前后失败集合相同（5 个原有失败：Windows 路径/导入问题）。
- 新 worker.py 在 74T7 作业运行中（11:46）原子替换；每个 tile 是新进程，之后开始的 tile 用新代码。

### 关键决定
- 用户要求：代码里新写的注释和打印内容一律用英文。

### 下一步
- 74T7 后续 tile 看跳过补齐图后的耗时和 GPU 利用率；看 MaxRSS 是否逼近 240G。

### 2026-12-09 补充：74T7 每卡 5 进程实测（作业 2507077，gpu48，--mem=320G）
- 每卡 3 进程的 2503153 中途杀掉，改 `WORKERS_PER_GPU=5 --mem=320G` 重交；gpu48 不在登录节点 DNS（srun/ssh/sstat 都连不上），
  所以把资源监测写进 `inference_FW_74T7_gpu.slurm`（作业内后台循环，job cgroup 的 memory.current / cpu.stat + nvidia-smi，
  每 30 s 写 `scripts/logs/monitor_EGFR_74T7_<job>.csv`）。
- 结果：24 个 tile 81 min 跑完（COMPLETED），后处理 2507078 自动开始。
  GPU 工作期间平均 31.5% / 24.9%（3 进程时 ~12%），显存 ~9.5 GB/卡；CPU 平均 8.3 核、峰值 ~10 核（seff 52% of 16）。
  有细胞 tile 33–41 min（3 进程且不跳补齐图时 36–49 min）；全空 tile 0 min（之前 32–33 min）；半空 tile 8–22 min。
- 内存：监测和 seff 都显示 320 GB（100%），从 12:39 起贴着上限 40 多分钟、期间完成 ~15 个 tile、没有 OOM；曲线线性上涨、
  tile 结束时从不回落 → 主要是页缓存（读图 + 大 CSV），不是进程内存。Slurm 的 MaxRSS 也包含缓存，所以 3 进程时的
  158 GB 同样不代表真实需求。下次监测应记录 memory.stat 的 anon 才能定 --mem。

## 2026-12-09（续）28T4 / 74T1 / 74T10 提交检测（每卡 5 进程）

- 还没检测的 EGFR 样本：`EMX/FF_28T4`（32 tile × 626 层）、`GSX/FF_74T1`（32 × 744）、`GSX/FF_74T10`（32 × 922，12-09 16:03 采集完）。
  74T7 的检测（2507077）和后处理（2507078，3.5 h）都已 COMPLETED。
- 按 74T7 的实测设置：
  - config：`detection_workers_per_gpu: 5`（28T4、74T1 原来是 2）；新建 `config/EGFR/GSX/config_EGFR_FF_74T10.json`（复制自 FF_74T1，
    `pATHRESULT` = `detection_results_20261209`，`output_name` = `74T10`）。拼接仍只拼 Olig2，XY 4 倍降采样、Z 不降采样（74T7 只拼 RFP 是它自己的设置，没有照搬）。
  - GPU 段 slurm 由 `inference_FW_74T7_gpu.slurm` 生成（含作业内资源监测 → `scripts/logs/monitor_EGFR_<样本>_<job>.csv`）：2×L40S、16 核、`--mem=320G`、24h。
    CPU 段由 `inference_FW_74T7_cpu.slurm` 生成（compute，8 核 / 120G / 48h，不变）。
- `bash submit_split.sh <样本>`：28T4 2522601 → 2522602，74T1 2522603 → 2522604，74T10 2522605 → 2522606。
  3 个 GPU 段提交时都因 QOSGrpGRES 排队（BME 组 GPU 上限），CPU 段等依赖。
- 同日补充：用户要求所有样本都只拼 RFP。`config/EGFR/` 下另外 14 个 config 的 `direct_stitching.markers` 从 `["Olig2"]` 改成 `["RFP"]`
  （FW_74T7 原来就是 RFP；DT47、batch4_sample4/5 没有 `direct_stitching`）。改的时候 28T4/74T1/74T10 的作业还在排队，所以会按 RFP 拼接。
  已拼好的 Olig2 图没有删除。

## 2026-12-10 EGFR GPU 检测模板改为 1×L40S × 10 进程、12 核

- 起因：HPC 邮件说 74T7 等作业已没有"GPU 利用率极低"问题，但 CPU 用得少、GPU 不到 1/3 仍存在。
- 昨天 4 个检测作业（74T7 2507077、28T4 2522601、74T1 2522603、74T10 2522605，都是 2×L40S × 每卡 5 进程、16 核）的监测：
  CPU 平均 8.0–8.4 核，平台稳定在 ~10.3 核（每个 tile 进程 ~1 核，worker 设 `OMP_NUM_THREADS=1`），seff CPU 效率 50–52%；
  GPU 工作期间平均每卡 18–19%（74T7 33/26%）；内存全部贴满 320G（页缓存为主，无 OOM）。
  4 个样本的后处理也都 COMPLETED，`X:\Fengyi\EGFR` 下 10 个样本全部检测完。
- `scripts/egfr/inference_{FF_28T4,FF_74T1,FF_74T10,FW_74T7}_gpu.slurm`：`--gres=gpu:l40s:1`、`--cpus-per-task=12`、`--mem=320G`；
  默认传 `--workers-per-gpu 10`（`WORKERS_PER_GPU=n` 可改；覆盖 config 的 `detection_workers_per_gpu`，config 未改）。并发仍是 10 个 tile。
  监测 CSV 新增 `anon_gb`（真实进程内存）和 `file_cache_gb`（页缓存）两列，用来定 `--mem`。新注释为英文。
- 还没有用新模板跑过。新样本：复制一份模板改样本名/config，`bash submit_split.sh <样本>`；跑完看 GPU 利用率（预计 ~35–40%）、
  CPU 是否接近 10–11 核、anon_gb 峰值，再定是否降 `--mem` 或调整进程数。

### 写新 slurm 脚本时的资源申请参考（2026-12 HPC 两次提醒后的实测总结）
- **GPU 和 CPU 分成两个作业**：检测（Stage 2）用 GPU 作业 `--stop-after-step detection`；之后所有阶段都是 CPU，
  用 compute 分区作业 `--require-detection-done`，以 `--dependency=afterok` 串起来（`scripts/egfr/submit_split.sh`）。
  一个作业跑完整条管线会让 GPU 在检测后空占几个小时，这是第一次被提醒的主要原因。
- **CPU 核数 ≈ tile 进程总数 + 2**：每个 tile 进程实测只用 ~1 核（worker 设 `OMP_NUM_THREADS=1`），10 个进程 CPU 就稳定在 ~10 核。
  多申请的核一直空着（16 核时 seff 只有 ~50%）；少于进程数则互相抢核、变慢。
- **每卡进程数**：每卡 5 进程时 GPU 才 18–33%，显存 ~9.5 GB/卡，所以单卡 10 进程（~19 GB / 48 GB）还有余量。
  优先把进程集中到更少的卡上，不要为了并发多要卡。总并发受 tile 数限制（32 tile 时 10 并发 ≈ 3–4 轮）。
- **全 0 补齐图自动跳过**（worker 按内容判断）：全空 tile 几乎不耗时，不用为它们多留墙钟。
- **内存**：`memory.current`、seff 和 MaxRSS 都把页缓存算进去，读图多时总会贴满 `--mem`，不代表真实需求。
  以监测 CSV 的 `anon_gb` 峰值为准，再留余量定 `--mem`（待新模板第一次实测）。
- **作业内监测**：GPU 段模板里的后台循环每 30 s 写 `scripts/logs/monitor_<样本>_<job>.csv`
  （GPU 利用率/显存、job 内存、anon、页缓存、CPU 核数、进程数），不依赖 srun/ssh 能否连上计算节点（gpu48 连不上）。
  新脚本建议复制这段；跑完用 `seff <job>` 对照。
- **排队**：BME 组 `p_bme_gpu` 最多同时 4 张 L40S、单作业最长 4 天，超出会显示 QOSGrpGRES 排队。
  4 张占满时可用 `-q scavenger_gpu`（优先级 0、可能被抢占，管线能从 checkpoint 续跑）。
  集群已从 LSF 迁到 Slurm，旧 LSF `bme_gpu` 队列已关闭。

## 2026-12-11 NKX/WT_66Tail 提交检测（2×L40S × 每卡 5 进程、12 核）

- 样本 `X:\Fengyi\EGFR\NKX\WT_66Tail`：12-11 02:36 采集完。4 通道各 24 tile × 632 层（15168 张/通道），文件名逐一对应；tile 4、24 整个是补齐图。
- 新建 `config/EGFR/NKX/config_EGFR_WT_66Tail.json`（复制自 FF_74T10；`pATHRESULT` = `detection_results_20261211`，
  `output_name` = `66Tail`，拼 RFP、XY 4 倍降采样、Z 不降采样）和 `scripts/egfr/inference_WT_66Tail_{gpu,cpu}.slurm`。
- 用户指定 2×L40S × 每卡 5 进程（不是模板的 1×L40S × 10）；12 核（10 进程 + 2）、320G。CPU 段不变（compute，8 核 / 120G）。
- `bash submit_split.sh WT_66Tail`：检测 2656142（gpu48，09:15 开始）→ 后处理 2656143（afterok）。
  监测：`scripts/logs/monitor_EGFR_66Tail_2656142.csv`；跑完后看 anon_gb 峰值再定 `--mem`。
- 同日改为 1×L40S × 10 进程（用户同意）：2 卡 × 5 启动后 7 分钟 CPU 9.4/12 核、GPU 32/36%，但以前同配置整个作业 GPU 平均只有 17–30%，
  达不到 HPC 要求的 1/3。取消 2656142/2656143，重新提交：检测 2656277 → 后处理 2656278。监测 CSV 为 `monitor_EGFR_66Tail_2656277.csv`。
- 2656277 落在 gpu18，启动即失败（StarDist/YOLO 报 `CUDA_ERROR_DEVICE_UNAVAILABLE`，同 11-09 tsc11 的节点问题）。
  `inference_WT_66Tail_gpu.slurm` 加 `--exclude=gpu18`，启动时同时输出 compute_mode；重新提交：检测 2656303 → 后处理 2656304（监测 CSV `monitor_EGFR_66Tail_2656303.csv`）。
- 检测 2656303 COMPLETED（gpu19，2 h 10 min，23 个 tile，另 1 个空白 tile 沿用取消作业的结果）。全程 GPU 平均 27.8%（前 40 分钟约 41%，未达 1/3），
  CPU 平均 7.2/12 核（seff 60%），显存峰值 15.7 GB，**进程内存 anon 峰值 43.7 GB**（320G 几乎全是页缓存）。

### 2026-12-11 结论：1×L40S × 10 进程模板首次实测（WT_66Tail，作业 2656303）

| 指标 | 实测 | HPC 要求 ≥ 1/3 |
|---|---|---|
| GPU 平均利用率 | 27.8% | 未达标 |
| CPU（seff，12 核） | 60%（平均 7.2 核，满载时 9.7 核） | 达标 |
| anon 峰值 / 申请内存 | 43.7 GB / 320 GB | 申请过多 |

- **GPU 未达标主要因为收尾**：09:27–10:56 每 10 分钟平均 27–49%（约 36%）；10:56 起剩余 tile 不够 10 个进程分，
  降到 15% → 12% → 3%，最后约 40 分钟卡基本空着。12-10 的预估（35–40%）只在 10 个进程都有 tile 时成立。
- **满载时的瓶颈在 CPU（推断，未做 profile）**：每个 tile 进程按层串行，跑满约 1 核，GPU 在等。开头的层约 2–3 s/层，
  中段的层约 4–7.5 s/层，推测是细胞更密、StarDist NMS / regionprops 更慢。单加 CPU 核数不会更快，要加进程数。
- **预估全程利用率时要把收尾算进去**，不能用前 40 分钟的平均值外推（这次前 40 分钟约 41%，据此误判能过 1/3）。
- **下个样本建议（都还没试）**：
  1. 1×L40S × 14 进程、16 核（10 进程显存峰值 15.7 GB / 46 GB，够用）。只提高满载段，收尾仍会空，不保证过 1/3。
  2. 调度改为实拍层数多的 tile 先跑，空白和层数少的最后跑，缩短收尾（要改 `run_inference.py` 的 tile 顺序；
     注意 Stage 4 对整个文件做哈希，改了会让已完成的样本续跑时重跑一次共定位）。
  3. `--mem` 从 320G 降到约 120G（anon 按 14 进程折算约 61 GB）；页缓存变少会不会拖慢读图，还没测。
- **GPU 节点**：提交检测时加 `--exclude=gpu18`（11-09 和这次两次 `CUDA_ERROR_DEVICE_UNAVAILABLE`）。目前只有 WT_66Tail 的脚本加了。
- 后处理 2656304 在跑（11:37 开始，compute，c025n01）。
- 同日按上面建议 1、3 和节点一条更新 GPU 模板：`scripts/egfr/inference_{FF_28T4,FF_74T1,FF_74T10,FW_74T7,WT_66Tail}_gpu.slurm`
  → 1×L40S × 14 进程、16 核、`--mem=120G`、`--exclude=gpu18`，启动时输出 compute_mode。还没用新模板跑过。建议 2（先跑大 tile）没做。

## 2026-12-11 新对齐模式 nucleus_first（核通道优先、位移随深度变化）+ Stage 4 以核为整体匹配；所有样本从 Stage 2.5 重跑

### 起因
- 统计分析（Registration_ants `stats/tsc_ctx/`）发现 FF8、FW2 的 Sox9–Olig2 局部错位（30–36% 的区域偏移 > 5 px，随深度变化），
  旧批次 soma–Sox9 也有一半左右区域偏移 > 5 px（TSC11 76%）。FF8 的 Sox9/Olig2 共表达只有 9%（其他样本 21–40%）。
- 原因：sequential_joint 每个 tile 每个通道只有一个平移，只用 MADM 最密的 100 层、以稀疏的 MADM 细胞为锚（Sox9/Olig2 打分 0.01–0.06）；
  tile 在通道间有倾斜时，离这 100 层越远偏得越多。

### 做了什么（用户确认：位移允许随深度变化、Stage 4 以核为整体、EGFR 先不动）
- 新模块 `src/core/nucleus_align.py`（`pre_align_params.nucleus_first: true`，可用 dict 覆盖参数）：
  1. Sox9 ↔ Olig2 直接对齐（锚 = 拼接参考通道）：按深度分段（60 层、步长 30）做核心位移直方图找峰；
  2. 合并后的核 → 参考 soma（RFP），120 层分段；3. GFP → 对齐后的 RFP。
  每步 dz 为整数常数（中点距离 ≤ 1 / 1.5 层的配对，峰值减背景、取高分平台的加权中心），xy 为分段线性（异常段用滑动中位数剔除）。
  旧批次（只有 Sox9）跳过第 1 步。
- `offsets.json` 仍有每通道一个 `dx/dy/dz`（tile 中位深度处的值，给只认一个平移的读者），另加 `z_profile`；对齐 CSV 用的是 profile。
- `stitcher.unify_nucleus_matches`（`z_linker.tf.nucleus_unit_match: true`）：Stage 4 里同一个 Sox9/Olig2 核的两条 track
  落到同一个 soma（取中心距离比最小的那个；只有一半匹配上时另一半跟过去）。
- `scripts/run_inference.py`：设置解析加 `resolve_nucleus_first`；Stage 2.5 按模式选 `nucleus_align.align_tile` / `tile_done`；Phase B 后调用 unify。
- 重跑方式：冻结 tile 位置（`pATHXML` = 参考通道目录下已求解的 xml_merging.xml，`tile_position_params.enabled: false`），
  这样细胞坐标仍在配准用的坐标系里，配准不用重跑；`direct_stitching` 关闭（位置不变，拼接图已有）。
  `scripts/tsc/prepare_nucleus_first.py`（默认只检查；`--apply` 备份 config 为 `*.before_nucleus_first.json`、改 config、
  把 3_2d_aligned … 7_colocalization 和 qc 移到 `old_results_before_nucleus_first/`）。16 个 TSC 样本的 XML 都核对过：
  sha256 出现在现有 stage3 manifest 里。
- `scripts/tsc/rerun_nucleus_first_cpu.slurm`：纯 CPU，`--require-detection-done`，作业内资源监测 `scripts/logs/monitor_<样本>_<job>.csv`。

### 验证
- FF8 三个 tile 离线试算：tile 342900_336700 的 Sox9 x 位移从浅层 +10.5 px 变到深层 −1 px（倾斜）；dz 与旧结果相差 ≤ 1 层。
- `tests/test_nucleus_align.py`（7 个：合成倾斜还原、apply、unify 三种情况）通过；全部测试修改前后失败项相同
  （4 个原有：test_saved_pre_gui、test_tile_2d_sources、test_video_export 导入失败，test_path_mapping_boundary）。

### 运行
- 用户定的顺序：新批次 TSC → 旧批次 TSC → EGFR。FF8 先试：作业 2675854（compute_partners / scavenger，8 核 / 120G）。

### 交接（2026-12-11 15:10）：nucleus_first 重跑的当前状态和接下来的步骤

**当前状态**
- FF8 试跑：作业 2675854（compute_partners / scavenger，c034n01，8 核 / 120G），15:01 进入 Stage 2.5。
  日志 `scripts/logs/slurm_nf_TSC_FF8_2675854.out`、结果目录 `inference.log`；资源 `scripts/logs/monitor_TSC_FF8_2675854.csv`
  （每 30 s：内存、anon、页缓存、CPU 核数、python 进程数、阶段）。scavenger 可能被抢占：被杀就原样重新提交，会从 checkpoint 续跑。
- FF8 的 config 已改（备份 `config/TSC2/config_TSC_FF8.before_nucleus_first.json`），旧结果在
  `TSC/FF8/detection_results_20261101/old_results_before_nucleus_first/`。
- 其余 15 个 TSC 样本**还没动**：`scripts/tsc/prepare_nucleus_first.py` 只做过检查（16 个 XML 都核对通过）。
- 用户决定：**FF8 跑完、质量检查通过后**才处理其他样本。顺序：新批次 TSC → 旧批次 TSC → EGFR。

**第 1 步：FF8 跑完后，先用现有 transform 重新给细胞归区**（细胞坐标变了，配准不重跑）
- `Registration_ants/scripts/reassign_cells.py` 12-11 修了一个 bug：原来没传 `cells.offset_px`（主流程第 6 步会传），
  新批次每个样本都有几 px 偏移。现在已修。
- 在 PC 上跑最省事（快照 config 是 X:/ 路径）：
  `python scripts/reassign_cells.py X:/Fengyi/registration_ants/TSC_FF8/DeMBA_P5 X:/Fengyi/registration_ants/TSC_FF8/DeMBA_P5_nucleus_first`
  （输出新目录，体积和 transforms 用符号链接；Windows 上符号链接可能要管理员权限，不行就在 HPC 用
  `--config Registration_ants/configs/guided_hpc/...` 的 /rsstu 路径版，FF8 的 HPC 版要先照 FF6 的做法生成）。

**第 2 步：质量检查（和旧结果对比）**
| 检查 | 怎么做 | 通过标准 |
|---|---|---|
| Sox9–Olig2 错位 | Registration_ants `stats/tsc_ctx/channel_offset.py`，config 的 `run_subdir` 指向 `DeMBA_P5_nucleus_first`，只跑 FF8 | 偏移 > 5 px 的块从 36% 降到 ≤ 3% |
| soma–Sox9 错位 | 同上 | 从 26% 下降 |
| 共表达率 | `stats/tsc_ctx/extract.py` 的 nuclei 表 | Sox9+ 中共表达从 9% 回到 21–40% |
| 真信号 vs 随机 | extract 的 chance 表（核平移 26 µm） | 真实与随机的差距变大 |
| 流程自带对齐 QC | `qc/alignment`、`qc/qc_summary.json` | bad tile 不多于旧结果（旧 FF8：3） |
| 细胞数 | 7_colocalization 各类 csv 行数 vs 旧结果 | 总数基本不变；分类变化有合理解释 |
| 原图抽查 | 新旧偏移各出几个 tile 的叠图（深层、浅层各一） | 新的更贴合 |
| 资源 | monitor CSV、`seff 2675854` | CPU 使用率 ≥ 1/3；按 anon 峰值定 `--mem` |
注意：`channel_offset.py` / `extract.py` 按行号把 cell_registration 和 centroid csv 对上，
所以必须先做第 1 步，否则会报 "does not match its centroid csv"。用一个只含 FF8 的临时 config（output_dir 另起一个）。

**第 3 步：通过后批量提交**
- 新批次 9 个：`python scripts/tsc/prepare_nucleus_first.py --apply config/TSC2/config_TSC_{FF6,FF9,FF11,FF19,FW2,FW6,FW7,FW8,FW11}.json`，
  然后每个 `sbatch -J <样本> -p compute_partners -q scavenger --export=ALL,SAMPLE=<样本>,CONFIG=<config> scripts/tsc/rerun_nucleus_first_cpu.slurm`
  （核数 / 内存按 FF8 的监测结果调整）。
- 旧批次 6 个（config/TSC/ 下），同样流程；它们只有 Sox9，nucleus_first 跳过 Sox9↔Olig2 那一步。
- EGFR 最后：config 结构不同，`prepare_nucleus_first.py` 要先对一个 EGFR config 试运行检查。
- 每个样本跑完后都要做第 1 步（重新归区）。PC 端在重跑 FF6、FW6、FW8、FW11 的配准（开两个仿射开关）；
  这 4 个要等新配准完成后再重新归区。

**第 4 步：统计**
- Registration_ants `stats/configs/tsc_ctx.yaml` 的 `run_subdir` 改成重新归区后的目录，`output_dir` 用新的日期目录，
  `sbatch stats/tsc_ctx/extract.slurm`，再 `python -m stats.tsc_ctx.run_stats --config ...`。
- 主指标是绝对数量和比例并列；FF8、FW2 修好后，原来"去掉错位样本"的敏感性分析应自动不再剔除它们
  （`misaligned_samples` 按 `channel_offset` 的结果判断）。

**已知小问题**：monitor CSV 的阶段列取的是 `inference.log` 里最后一条匹配，`inference.log` 会累加历史运行，
开头几行显示的是上次运行的 "Stage 4"，进入新阶段后就对了。

### 2026-12-11（续）FF8 第一次试跑失败，修复后重新提交

- 作业 2675854 在 Stage 2.5 失败（15:03，8 分钟）：边缘 tile 308900_359400 几乎没有组织，所有 dz 的信号都不高于背景，
  `_best_dz` 加权平均时权重全为 0（ZeroDivisionError）。
- 修复（`src/core/nucleus_align.py`）：
  - 信号都 ≤ 0 时取 dz_center，该步标记为测不出。
  - 新增 `fill_unmeasured`：所有 tile 对齐完后，测不出的通道用全样本已测 tile 代表平移（dx, dy, dz）的中位数作为常数平移，
    重写对齐 CSV、offsets（`filled_from_sample_median: true`）和 manifest；重复运行不会再改。参考 soma 测不出时，
    其他 soma 通道一起按测不出处理；无组织 tile 也标为测不出，不参与中位数。`run_inference.py` 在 Stage 2.5 进程池之后调用。
  - `offsets.json` 每个通道加 `measured`；diagnostics 记下 `slice_names`（补值时用）。
  - 测试加 1 个端到端用例（一个正常 tile + 一个只有 5 个细胞的 tile，补值后与正常 tile 的平移一致，checkpoint 仍有效），共 8 个通过；
    checkpoint 列表测试通过。
- 失败作业写出的 137 个半成品文件移到 `old_results_before_nucleus_first/3_2d_aligned_failed_run_1211_1506`
  （代码哈希变了，留着会被判为冲突）。重新提交：作业 2678390（compute_partners / scavenger，c042n01）。

### 2026-12-11（续）对齐 QC：nucleus_first 样本改用“样本内”窗口

- 作业 2678390 的对齐 QC 35/35 tile 全部失败：`no valid held-out Z window`。原因：nucleus_first 用全部深度拟合，
  `measured_offsets.json` 的 `sample_window` 是 1 → 总切片数+1；QC 要求测试窗口避开拟合窗口 ± guard，所以一个都不剩。
  各通道切片完整（663/663），偏移也很小，与通道无关。旧结果（soma_dense，220–320）35/35 正常完成。
- 修改（`src/qc/sampling.py`、`alignment_features.py`、`alignment.py`）：`sample_window.mode == 'nucleus_first'` 时 `fit = None`：
  - 测试窗口只要求各通道有源切片（`valid_region_starts` 的 `held_out=False`），细胞也不再按拟合窗口排除；
  - 窗口按离 `z_center`（细胞中位深度，`offsets.json` 的单一 dx/dy/dz 在这里最准）最近排序，不再随机；
  - tile 记录加 `held_out: false`（`fit_window: null`），图标题写 "in-sample Z"，`qc_report.md` 注明样本内 tile 数
    （能发现明显错位，但不是独立检验）。
  - 其他对齐模式不变。改了 `ALIGN_QC_FILES` 里的文件，对齐 QC 会全部重算一次；不影响其他阶段的 checkpoint。
- 测试：`test_qc_alignment.py` 加 1 个 nucleus_first 端到端用例，7 个通过；`test_alignment_qc_runner`、`test_alignment_flags`、
  `test_checkpoint_code_lists` 通过。`test_pipeline_qc.test_path_mapping_boundary` 在 Linux 上本来就失败（Windows 路径），与本次无关。
- FF8 当前作业用的是旧 QC 代码，跑完后需单独补跑对齐 QC（`python -m src.qc.alignment --sample <results>`）。

## 2026-12-11 新增 `src/validation/`：单通道 3D 检测的人工 GT 与混淆矩阵（文章用）

### 起因
- 2D 混淆矩阵难做：glia 跨度大，多数切面只有 processes 没有核，人工 2D 标注主观。改为评估单个 MADM 通道 Stage 3 z 连接后的结果（每个细胞一个 track）。

### 流程（三步，每个样本一个 session，最后合并计算）
1. **抽样（HPC）** `python -m src.validation.sample_blocks --config <样本config>`
   - 默认每通道 5 块（256×256 px × 12 层，四周多显示 32 px / 4 层），只在 tile 非重叠中心区（overlap + 48 px 以内不抽），避开拼接去重的影响。
   - 有组织的块 = Sox9 检测 ≥ 20（与被评估通道无关）。分两层：有该通道 track 的块抽 4 块（深度等分 4 段各 1 块），无 track 的块抽 1 块（查空白区漏检）。各层候选数记入 `session.json`。
   - track 通过 detection_id 对回该通道自己的原始 tile 图（RFP 直接查 `2_2d_filtered`；GFP 的 `fused2d` 经 `3_2d_aligned_fusion` 的 winner 找到 GFP/GFP2 原始框），不经过通道对齐和拼接。层号按 `source_image` 文件名定位（`raw_z` = 排序序号 + 1，代码不依赖这一点）。
   - 每个细胞只显示中间层的一个框（用户要求）。session 文件夹自带裁剪图（GFP 另带第二曝光）、pred 表，坐标都是裁剪内的，拷到 PC 直接用。
   - FF6 试跑（结果写在临时目录，没写进结果目录）：约 5 分钟。GFP 计分框内 17/14/1/1/0 个 track，RFP 16/1/2/1/0；把框叠到原图上看，位置都对。
2. **复查 GUI（PC，napari）** `python -m src.validation.review_app <session>`：默认在预测上修改（保留 = TP、删除 = FP、新画 = FN、改类别 = 分类错误，不需要匹配阈值）；`--blind` 从空白开始标，评估时按位置匹配（z 在 track 范围 ±1 层内、xy 中心距离 ≤ 0.5 × 框边长，可调）。快捷键 n/g/u/c/v/,/.；每次修改自动保存。
3. **混淆矩阵** `python -m src.validation.confusion <session1> <session2> ... --out <目录>`：每通道 + 合并的 3×3 矩阵（GT neuron/glia/无细胞 × pipeline neuron/glia/漏检，CSV/PNG/PDF）、P/R/F1、匹配细胞的分类准确率、分类别 P/R/F1、按块 bootstrap 95% CI（在 样本×通道×分层 内重抽样）、按分层大小加权的估计、逐细胞结果、GT 的 tile 坐标。只算标为 reviewed 的块。

### 验证
- `tests/test_validation_gt3d.py`（12 个）通过。GUI 用 napari 0.7.1 的无渲染 ViewerModel 测过加框、改类别、不确定、删除、移动、复制、切换块、保存（HPC 没有 OpenGL，真实界面要在 PC 上试）。
- 不在任何 checkpoint hash 列表里，不影响 pipeline。

### 下一步
- 选样本：建议只用没参加训练的样本，6–8 个，覆盖 TSC 新旧批次和 EGFR。

## 2026-12-11 检测模型训练数据的来源样本（`Y:\Fengyi\detection_training\new_MADMdata`）

按训练图文件名里的 tile 名（`<x>_<y>_<z>`，04 里有一部分是 `<tile>_GFP_z35`）和各样本原始数据目录里的 tile 文件夹比对。
每个 tile 名只在一个样本里出现，所以对应关系是唯一的。没有逐张核对层号（用户说只核对到 tile 就够了）。

| 文件夹 | 是否已用于训练 | 来源样本（原始数据目录 → config） | tile |
|---|---|---|---|
| 01 | 是 | EGFR batch4 sample4（`Fengyi/EGFR_brain/batch4/sample4` → `EGFR/1/config_EGFR_batch4_sample4`） | 451400_295400、451400_306700、451400_318000 |
| 02 | 是 | EGFR batch4 sample5（4 个 tile）+ TSC sample11（2 个） | sample5：435100_325000、446500_313700、469100_325000、469100_336300；sample11：340300_317300、362900_328600 |
| 03 | 是 | TSC sample11（`tekaeser/.../TSC/sample11` → `TSC/config_tsc11`） | 295000_306000 |
| 04 | 是 | TSC sample8（3 个 tile）+ TSC sample10（1 个） | sample8：348900_355200、348900_366600、360200_366600；sample10：345100_383200 |
| 05 | 是 | EGFR T10（4）、T4（3）、T70（2）（`Fengyi/EGFR_brain/T*` → `EGFR/1/config_EGFR_t{4,10,70}`） | T10：333400_364200、344800_375500、367400_364200、378700_364200；T4：337500_349900、337500_361200、360100_372500；T70：350700_330400、362000_330400 |
| 06 | 是 | EGFR T70 | 328100_353000、339400_341700、339400_364300 |
| 07 | **否（还没用）** | EGFR ET10（2）+ T70（2） | ET10：316000_377200、327300_388500；T70：350700_353000、362000_353000 |

- **01–06 用到的样本共 8 个**：EGFR batch4_sample4、batch4_sample5、t4、t10、t70；TSC 旧批次 TSC8、TSC10、tsc11。
  （之前记的"不到 5 个"不对；batch4 两个样本与记忆一致。）
- 07 如果以后加入训练，会再加 ET10（T70 已经在训练集里）。
- 各文件夹的 `false_negatives.csv` 记的是标注时查漏检的记录，涉及的样本比训练图多（例如 04 的 csv 里还有 T4/T10/T70/sample12_410q），不能用来判断训练图来自哪里。
- **对 3D 验证（`src/validation`）的影响**：验证样本应避开上面 8 个（如果 07 会用于训练，ET10 也要避开）。
  没参加训练的样本：TSC 新批次全部（FF6、FF8、FF9、FF11、FF19、FW2、FW6、FW7、FW8、FW11）、旧批次 tsc12q、tsc12t、tsc18；
  EGFR 的 DT47、ETail、EMX/GSX/NKX/WT 组的样本。

### 2026-12-11（续）FF8 作业 2678390 在 Stage 4 失败（写 coloc_match_evidence.csv），修复后重新提交

- 16:44 失败（1 h 27 min）：`unify_nucleus_matches` 给移动 / 补上的 TF track 加的证据行带 `reason` 字段，
  `coloc_sources.MATCH_COLUMNS` 没有这一列，`csv.DictWriter` 报 "dict contains fields not in fieldnames: 'reason'"。
  Stage 2.5 → Stage 3 都已完成（checkpoint 有效），Stage 4 的 3A/3B 也算完了，只是没写出。
- 修复：`MATCH_COLUMNS` 末尾加 `reason`；`pipeline_qc` 的边缘匹配检查跳过 `tf_nucleus_unit` 行（没有阈值数值，否则会被判为
  invalid_match_evidence FAIL）。`test_nucleus_align.py` 加 1 个用例（unify 后写证据文件），9 个通过。
- 资源：真实内存峰值约 56 GB（Stage 3 Sox9 Z-Link，1098 万框），加页缓存最高约 105 GB；CPU 效率 24%（Stage 3/4 大多单进程）。
- 重新提交：作业 2685269（同样参数），从 checkpoint 续跑，会用新代码重算对齐 QC 和 Stage 4。

### 2026-12-11（续）FF8 nucleus_first 完成（作业 2685269，55 min），与旧结果对比

对比脚本（临时，scratchpad `compare_ff8.py`）直接调用 Registration_ants `stats/tsc_ctx` 的 `channel_offset.block_offsets`、
`extract.nuclei_table`，用现有配准（tile 位置冻结，坐标系不变）的皮层板掩膜，不用先重新归区。旧结果算出的数与之前统计一致。

| 指标（皮层板） | 旧 sequential_joint | 新 nucleus_first | 通过标准 |
|---|---|---|---|
| Sox9–Olig2 偏移 > 5 px 的块 | 36%（50 块，中位 3.2 px） | **0%**（中位 1.4 px） | ≤ 3% ✔ |
| soma–Sox9 偏移 > 5 px 的块 | 26%（27 块，中位 3.2 px） | **0%**（中位 1.4 px） | 下降 ✔ |
| Sox9 核中与 Olig2 共表达 | 9.0% | **15.6%** | 21–40% ✘（明显上升，但仍低于其他样本） |
| 几何配对（IoMin≥0.7）真实 / 平移 26 µm | 201275 / 33980 = 5.9× | 355627 / 32740 = **10.9×** | 差距变大 ✔ |
| 对齐 QC bad tile | 3 | 3（全部样本内窗口） | ≤ 3 ✔ |
| 7_colocalization 细胞总数 | 246895 | 246454（−0.2%） | 基本不变 ✔ |
| Sox9+ / Olig2+ / Sox9+Olig2+ 细胞 | 90777 / 21544 / 15523 | 92042 / 23441 / 19222（+1% / +9% / +24%） | |

- 新的 3 个 bad tile 与旧的不同：320300_314100 GFP x −17 px（IoU 峰）、354200_336700 Olig2 x −14 px、376800_325400 GFP z −3 层
  （旧 +2 层）。都要看原图确认；GFP 两个是 soma→soma 那一步。
- 还没做：重新归区（第 1 步）、原图抽查、统计全流程。

### 2026-12-11（续）新批次 9 个 TSC 样本提交 nucleus_first 重跑（4 核 / 80G）

- FF8 资源：CPU 效率 22–24%（只有 Stage 2.5 对齐和对齐 QC 是 8 进程），真实内存峰值约 57 GB → 其余样本改用 4 核 / 80G。
- `prepare_nucleus_first.py --apply` 后提交（compute_partners / scavenger），顺序：FW2（已知 Sox9–Olig2 错位）→ FF9、FF11、FF19、FW7
  （配准已完成，可直接重新归区）→ FF6、FW6、FW8、FW11（PC 上正在重跑配准）。
  作业：FW2 2690192、FF9 2690193、FF11 2690194、FF19 2690195、FW7 2690196、FF6 2690197、FW6 2690198、FW8 2690201、FW11 2690202。
- FW11 的旧结果没有 `3_2d_aligned_fusion`、`4_2d_filtered`（只归档了已有的目录），XML 核对通过。
- 旧批次 6 个也已提交（同样 4 核 / 80G，scavenger；只有 Sox9，nucleus_first 跳过 Sox9↔Olig2 一步，拼接参考通道 Sox9）：
  tsc11 2690277（soma–Sox9 错位最重，76%）、TSC8 2690278、tsc12q 2690279、tsc12t 2690280、TSC10 2690281、tsc18 2690282。
  XML 都核对通过（3 个 manifest）。

### 2026-12-11（续）16 个 TSC 样本 nucleus_first 全部完成，新旧对比

- 15 个作业（4 核 / 80G）全部 COMPLETED，43–85 min，对齐 QC 无 tile 失败。
- 对比（scratchpad `compare_all.py`，Registration_ants `channel_offset.block_offsets` / `extract.nuclei_table`，作业 2694337）：
  皮层板内块；FF6、TSC18 配准无法按原始坐标查区（FW8 配准重跑中无标签 / 重新摆位），用全部块。

| 样本 | soma–Sox9 >5px 块 旧→新 | Sox9–Olig2 >5px 块 旧→新 | Sox9 核共表达 旧→新 | 真实/随机 旧→新 | Sox9+Olig2+ 细胞 |
|---|---|---|---|---|---|
| FF6 | 29%→0% | 0%→0% | 22.7%→28.0% | 11.4→14.9 | +19% |
| FF8 | 26%→0% | 36%→0% | 9.0%→15.6% | 5.9→10.9 | +24% |
| FF9 | 9%→0% | 0%→0% | 28.1%→35.7% | 15.4→20.3 | +19% |
| FF11 | 14%→0% | 2%→0% | 23.1%→26.6% | 13.6→16.5 | +19% |
| FF19 | 14%→0% | 0%→0% | 27.5%→31.1% | 19.3→22.3 | +15% |
| FW2 | 24%→0% | 30%→0% | 21.5%→34.9% | 10.8→18.9 | +26% |
| FW6 | 60%→0% | 0%→0% | 40.1%→43.3% | 21.4→24.2 | +13% |
| FW7 | 12%→0% | 0%→0% | 34.0%→38.2% | 18.1→21.3 | +19% |
| FW8 | 22%→0% | 0%→0% | 33.9%→39.0% | 18.6→21.9 | +23% |
| FW11 | 0%→0% | 3%→0% | 32.1%→40.5% | 14.1→18.5 | +26% |
| TSC8 / 12q / 12t | 17% / 51% / 52% →0% | — | — | — | — |
| TSC10 / 11 / 18 | 19% / 73% / 35% →0% | — | — | — | — |

- 细胞总数变化 −0.1 ~ −0.5%；Sox9+ 细胞 +0.5 ~ +4%；GFP+RFP 双标 ±0.4% 以内（GFP 对齐没有把双标拆开）。
- 对齐 QC bad tile 合计 22→23：TF（Sox9/Olig2）10→4，GFP 12→19（多为 z 差 2–4 层或 xy 14–30 px；新 QC 是样本内窗口，不完全可比）。
- 下一步：重新归区（FF6/FW6/FW8/FW11 等配准重跑完）→ 统计；GFP 坏 tile 看原图（FW2 379700_322900、FF9 318800_366000）。

### 2026-12-12 TSC 重新归区核对 + 统计重跑完成（交接计划第 1、4 步）

- 16 个样本的 `DeMBA_P5_nucleus_first` 归区都独立核对过，用的是最新 transform 和当前检测结果，不需要再转化。
- 统计结果 `X:/Fengyi/stats/1212_01_tsc_ctx/`（report.md / xlsx / figures）；数字和解读见 Registration_ants 的 PROGRESS_LOG 2026-12-12 一节。
  要点：astro 绝对数量 FF 是 FW 的 1.81 倍（p_adj 0.007），百分比没有一项主要检验过校正；新批次皮层体积两组本身就不同（FF 24.6 vs FW 15.2 mm³）。
- 通道错位 > 5 px 的块在所有样本里都是 0%。
- 还没做：坏 tile 的原图抽查；EGFR 的 nucleus_first 重跑。

### 2026-12-12 修复 tile 目录名容差匹配漏掉行目录偏移的情况（EGFR NKX/FW_66T4）

- FW_66T4：488nm 的 tile 1 叫 `249200/249200_297800`，其他通道是 `249100/249100_297800`（差 100 = 10 µm）。各通道都是 24 tile × 619 层，z 编号一致。
- `resolve_tile_dir`（容差 < 1000，2026-10-28 加的）原来先进入同名行目录 `249100/`，里面没有这个 tile 就放弃，不看旁边的 `249200/`。
  后果：488nm 当作缺失，Stage 1 会写出空的 Olig2 CSV。现在按距离依次找容差内的行目录；原来能找到的 tile 结果不变。
- 函数在 `SOLVE_CODE` 里，hash 变了。新增 `SOLVE_CODE_EQUIVALENT`（`tile_position_pipeline.py`）把新 hash 对应到旧 hash `2e24d22e…`，已完成样本的 Stage 2.9 不失效。
- 测试：`tests/test_tile_dir_tolerance.py` 加 2 个用例。
- 注意：容差只解决目录配对，实际位移由 Stage 2.5 对齐吸收，`xy_search_range_px` = 30 px ≈ 19.5 µm；差 100 ≈ 15 px 在范围内，差 200 ≈ 31 px 会超出。

### 2026-12-12 NKX/FW_66T4 配置和 slurm（还没提交作业）

- 新建 `config/EGFR/NKX/config_EGFR_FW_66T4.json`（复制自 WT_66Tail；`pATHRESULT` = `detection_results_20261212`，`output_name` = `66T4`，只拼 RFP，
  对齐模式仍是 sequential_joint，和现有 EGFR 样本一致）和 `scripts/egfr/inference_FW_66T4_{gpu,cpu}.slurm`。
- 检测段（用户先定 2 卡 × 12，看过下表估算后改为 1 卡 × 24 进程，24 个 tile 同时跑）：1×L40S、24 核（22 个有图 tile × 1 核 + 2）、180G（22 进程 anon 估计 ~96 GB）、`--exclude=gpu18`。
  后处理段不变：8 核 / 120G（实测 CPU 效率 74T7 40%、66Tail 44%）。
- 用 66Tail（2656303）每个 tile 的耗时、层数和总 GPU 工作量估算 66T4（有图 10609 层，最长的 tile 决定总时间）：

| 配置 | 预计时长 | 全程 GPU 平均利用率（每卡） | 平均 CPU |
|---|---|---|---|
| 1 卡 × 10 | 108 min | 31% | 8 核 |
| 1 卡 × 14 | 86 min | 39% | 10 核 |
| 1 卡 × 24 | 62 min | 54%（显存约 38/46 GB，没试过） | 14 核 |
| 2 卡 × 12 | 62 min | 27%（范围 25–29%） | 14 核 |

  假设 GPU 利用率随进程数线性增加（每进程约 3.8%），进程之间不互相拖慢。跑完用监测 CSV 核对。

### 2026-12-12 NKX/FW_66T4 检测完成（1 卡 × 24 进程实测）

- `submit_split.sh FW_66T4`：检测 2745092（gpu48）COMPLETED，24/24 tile，49 min 43 s；后处理 2745093 以 afterok 排队。
- 监测 CSV（`scripts/logs/monitor_EGFR_66T4_2745092.csv`，99 个采样）与估算对比：

| 指标 | 估算 | 实测 |
|---|---|---|
| 时长 | 62 min | 50 min |
| GPU 平均利用率 | 54% | 62%（22 个 tile 同时跑时 5 分钟平均最高 95%） |
| 显存峰值 | ~38 GB | 33.0 GiB（33831 MiB） |
| 平均 CPU | 14 核 | 12.5 核（Slurm 效率 51.9%） |
| 进程内存（anon）峰值 | ~96 GB | 77 GB（加页缓存到 180G 上限，没有 OOM） |

- 1 卡 × 24 进程可行，没有显存不足；峰值时 GPU 接近跑满。
- 后处理 2745093（c022n01，8 核 / 120G）COMPLETED，2 h 36 min 48 s，CPU 效率 42.7%，没有 OOM。拼接图 `stitched_imgs/66T4_RFP_xy4x.tif`（5.9 GB）。
- 样本 QC 总评 WARN：对齐 bad 4/22、insufficient 5；接缝重复 Sox9 1.15%（最大 11%）、Olig2 0.73%（最大 5%），GFP/RFP ≤ 0.01%。
  bad tile 都是 TF 通道 y 方向 4.7–8.2 px：294400_309100 [Olig2 +8.2]、271800_297800 [Sox9 −5.2]、260500_297800 [Sox9 +4.8]、249100_309100 [Olig2/Sox9 +4.7]。还没看原图。

### 2026-12-13 去掉 YOLO 窄 patch（tile 右/下边缘多检）+ 16 个 TSC 样本重新提交

- 原因：2048 px tile（patch 512、步长 384）多切了一个起点 1920、只有 128 px 宽的 patch，YOLO 在上面检出过多细胞。
  `src/core/patch_grid.py` 修正窗口（worker 已改用）；`src/core/narrow_patch_fix.py` 用已存的候选框重做 NMS，不用 GPU。
- 提交前核对（只读）：
  - FF8、FW11、tsc11 各抽 2 个 tile：原候选框重做 NMS 能还原已存结果；`test_narrow_patch_fix`（8 个）和 `test_checkpoint_code_lists`（5 个）通过。
  - 全部 tile 的 x/y 位置剖面（每 128 px 一格，除以中位数），最后一格（1920–2048）修正前→后：
    FW11 RFP x 5.41→1.16、y 4.43→1.34；FW11 GFP x 4.33→1.23、y 3.86→1.32；FF8 RFP x 2.41→1.33、y 1.90→1.04。
    修正后和 tile 内部 patch 重叠带（约 1.2–1.5）相当。
- TSC 数据已移到 `TSC/imgs/`，16 个 config 的路径改到新位置（备份 `*.before_imgs_move.json`），其他设置没变；
  冻结的 XML 与现有 Stage 3 manifest 记录的 sha256 一致。
- 提交（compute_partners / scavenger）：每个样本先跑 `scripts/narrow_patch_fix_cpu.slurm`（8 核 / 64G），
  afterok 后跑 `scripts/tsc/rerun_nucleus_first_cpu.slurm`（4 核 / 80G）。旧结果归档到各样本 `old_results_before_narrow_patch_fix/`。
  修正作业号 2768975–2769005（奇数），重跑为对应的下一个偶数：FF8 2768976、FW2 …78、FF6 …80、FF9 …82、FF11 …84、FF19 …86、
  FW6 …88、FW7 …90、FW8 …92、FW11 …94、TSC8 …96、TSC10 …98、tsc11 2769000、tsc12q 2769002、tsc12t 2769004、tsc18 2769006。
- 跑完后还要做：重新归区 → 重跑 TSC 统计（2026-12-12 的统计用的是修正前的检测）；EGFR/WT 样本同样受影响，还没修。

### 2026-12-13 NKX/FW_66T7 配置、slurm 和提交

- 样本 `X:\Fengyi\EGFR\NKX\FW_66T7`：12-13 00:18 采集完。4 通道各 24 tile × 601 层，文件名逐一对应；tile 252800_299800 全是补齐图，有图 23 个 tile、每通道 10558 层。
- 新建 `config/EGFR/NKX/config_EGFR_FW_66T7.json`（复制自 FW_66T4；`pATHRESULT` = `detection_results_20261213`，`output_name` = `66T7`，其他参数不变）
  和 `scripts/egfr/inference_FW_66T7_{gpu,cpu}.slurm`。
- 检测段：1×L40S × 24 进程、24 核、180G、`--exclude=gpu18`，同 66T4（实测 50 min、显存峰值 33 GiB）。后处理段：8 核 / 120G。
- 检测用的是修正后的 patch 窗口（`patch_grid.py`），66T4 / 66Tail 还是修正前的，三者比较前要先修那两个。

### 2026-12-13（续）窄 patch 修正作业改 1 核；20 个 EGFR/WT 样本排在 TSC 之后重跑

- 修正作业几乎都在等 `/rsstu` 读图：8 核时平均只用约 0.2 核（效率约 2.5%）。`scripts/narrow_patch_fix_cpu.slurm` 改为 1 核 / 32G，
  读图进程数由 `WORKERS` 控制（默认 8）。改后约 0.28 核，速度不降反升。
  正在跑的 16 个 TSC 修正作业已取消并换成新版（2769127–2769146，从已完成的 tile 续跑），重跑作业号不变（2768976–2769006 偶数）。
- 重跑作业（4 核）上次实测平均 1.7–2.0 核（约 45%），保持 4 核；进程内存峰值 25–57 GB（TSC 过滤后 CSV 约 6–7 GB）。
- EGFR：20 个已检测样本（含 WT 对照）都是旧窗口检出的。`prepare_nucleus_first.py` 新增 `--keep-results`（只改 config，旧结果由
  narrow_patch_fix 归档），并允许没有开启 `direct_stitching` 的 config（DT47、batch4）。20 个 config 已切到 nucleus_first、
  冻结 tile 位置（XML 都与现有 Stage 3 一致），备份为 `*.before_nucleus_first.json`。
- 作业（compute_partners / scavenger）：16 个 TSC 重跑全部结束（afterany）后开始。修正 2769240–2769278（偶数，1 核，WORKERS=12），
  重跑为下一个奇数 2769241–2769279（4 核；120G，batch4 两个样本 200G）。顺序：batch4_sample4、sample5、DT47、ET10、ETail、t10、t4、t70、
  FF_28T1、FF_28T4、FW_28RH、FF_74T10、FF_74T1、FF_H10T4、FW_74T7、FW_H10T7、FW_66T4、WT_66Tail、WT_ERH、WT_ET1。
- 旧结果归档到各样本 `old_results_before_narrow_patch_fix/`。NKX/FW_66T7 还没检测，不在其中；它的检测会直接用修正后的窗口，但 config 还没开 nucleus_first。
- 预检（只读，作业 2769150）：重做 NMS 能否还原、TF 对比度表是否仍有效、图像能否找到。

### 2026-12-13（续）nucleus_first 不再是 config 选项，一律使用

- 用户要求：不再给新对齐方式设置 config。`scripts/run_inference.py` 新增 `always_nucleus_first`：`pre_align` 模式一律用 nucleus_first 对齐
  和 Stage 4 核整体匹配，config 里写什么都不影响。需要至少一个 soma 和一个 TF 通道，否则直接报错。
- 36 个 TSC/EGFR config 删掉了 `nucleus_first`、`nucleus_unit_match` 两行（其他内容不变）。EGFR FW_66T7 等新样本自动用新对齐。
- `src/core/refilter_align.py` 单独运行旧对齐的入口已停用，只能配合 `--filter-only` / `--dry-run`；`scripts/align_t70.sh` 因此不能再用。
- `scripts/tsc/prepare_nucleus_first.py` 现在只冻结 tile 位置、归档旧结果。
- 没有改 `src/core/nucleus_align.py`：每个 tile 的对齐 checkpoint 记录它的哈希，TSC 重跑正在进行。改动时没有样本进入 Stage 4，不会多跑共定位。
- 测试：`test_nucleus_align`（加 1 项）、`test_automatic_resume`（端到端用例加 Sox9 通道，9 项）等 8 个相关测试文件通过。
- 注意：新样本会先做 nucleus_first 对齐，再做 Stage 2.9 tile 位置求解。之前的 nucleus_first 样本都用冻结的位置，这个组合还没实际跑过，
  FW_66T7 会是第一个，跑完要看接缝 QC。
- `submit_split.sh FW_66T7`：检测 2770167（gpu23）→ 后处理 2770168（afterok）。监测 CSV：`scripts/logs/monitor_EGFR_66T7_2770167.csv`。

### 2026-12-13（续）删除旧对齐代码

- 删掉 `point_cloud_aligner.py` 里的旧单平移对齐（chain / direct / sequential_joint：`align_tile`、`compute_*_shifts`、`find_shift*`、
  `tile_alignment_done` 等），`align_window.soma_dense_window`，以及 `refilter_align.py`、`test_three_ref_alignment.py`、
  `check_containment_equivalence.py` 和对应的测试、文档。`scripts/align_t70.sh`（不在 git 里）移到 `unused/`。
- 保留：对齐 QC 和 Stage 2.9 共用的函数（体素化、包含度搜索、`apply_shift_to_csv`、坐标系检查、`resolve_align_settings`）。
  `SOLVE_CODE` 哈希没变（2e24d22e…），已求解的 tile 位置仍有效。config 里的 `tf_align_mode`、`sample_z_*` 不再影响对齐，但仍会被读取和校验。
- 验证：全套测试前后失败项相同（5 个原有失败）；FW11 两个 tile 用新代码重做对齐，4 个通道的 CSV 和 offsets 与正式结果完全一致。
- 影响：对齐 QC 的哈希包含整个 `point_cloud_aligner.py`，续跑替换前做过 QC 的样本会重做对齐 QC；Stage 4 哈希 `run_inference.py`，
  替换前已完成 Stage 4 的样本续跑时会重跑共定位。还没用 nucleus_first 重跑的旧结果不能续跑，要先归档。

### 2026-12-13（续）清理 TSC config 备份

- 删除 `config/TSC`、`config/TSC2` 下 32 个备份（`*.before_imgs_move.json`、`*.before_nucleus_first.json`），每个样本只留当前的
  `config_<样本>.json`（共 16 个，内容没动）。前面条目里提到的这些 TSC 备份已不存在。EGFR 的 20 个备份没动。

### 2026-12-14 窄 patch 修正后的重跑全部完成；合并代码清理

- 37 个样本（16 TSC、21 EGFR/WT）的后处理全部 COMPLETED、exit 0，共定位已写出。QC 没有 FAIL；WARN：TSC 12/16，EGFR 18/21。
- FW_66T7：后处理 2770168 从 `compute` 改到 `compute_partners` / scavenger 后立即开始，2 h 39 min。QC 总评 PASS：
  对齐 bad 0/23（insufficient 7），接缝一致性 36/36 正常（残差最大 x 1.8 / y 2.5 px / z 0.5），接缝重复 Sox9 1.11%、Olig2 0.68%。
  这是第一个 nucleus_first + Stage 2.9 重新求解的样本，组合可用。
- Sox9 SNR 过滤饱和层比例高：batch4_sample5 51.1%、batch4_sample4 27.7%、DT47 18.5%、tsc12q 16.6%。还没看原图。
- TSC 重新归区（`DeMBA_P5_narrow_patch_fix`）和主统计（`X:/Fengyi/TSC/stats/1213_01_tsc_ctx/`）由 PC 会话完成；HPC 上独立重算，
  归区（除舍入外）和 704 项检验都一致。astro 数量 1.81 → 1.91 倍（p_adj 0.006），占比、密度仍不显著；
  3 通道 Sox9− glia RFP 密度不再过校正（p_adj 0.017 → 0.053）。1212_02–06 还是修正前的数据，没有重跑。
- `TSC/registration_mask/TSC18/TSC18_guide.reposition.json` 的 `labels_path` 仍是搬家前的路径，没有改。
- 代码清理（原 worktree `brain_detector_cleanup`）合并到主目录：删掉 `pipeline_mode`（post_align 分支）、`ENABLE_Z_LINKER`、
  `stage3_n_workers`、`device`、`generate_histograms`、`cross_tile_iomin_thresh`、`gmm_p_thresh`、Stage 3/4 的 `containment_z_pad`，
  以及 `refilter_detections.py`、`vis_stitched.py`、`geometry.py` 和 scikit-learn 依赖。37 个 config 同步删掉这些键，其他值不变。
- 验证：全套测试合并前后失败项相同（4 个原有失败）；37 个 config 都能加载。
- 影响：`stitcher.py`、`run_inference.py` 变了，已完成样本续跑时会重跑共定位。tile 位置不失效（`SOLVE_CODE_EQUIVALENT`）。

## 2026-12-14 共定位人工检验工具（`src/validation`）+ 检出抽样按脑区

### 起因
- 第一轮 TSC 统计（`X:/Fengyi/TSC/stats/1213_01_tsc_ctx`）里 MADM 细胞 Olig2 单阳约 1%、Sox9 单阳约 23%，需要人工检验共定位。
- 统计缓存的平移对照（TF 核平移 26 µm 再匹配，cortical plate，10 个四通道样本）：Olig2 单阳真实 1.6–2.4% vs 平移后 2.3–2.9%（10 个都不高于随机）；
  neuron 形态双阳 3.4–6.7% vs 3.5–7.0%；glia 形态双阳 14–24% vs 8–14%，Sox9 单阳 21–36% vs 8–16%（有真信号）。
  Sox9+ 细胞里 14–27% 配到 ≥ 2 个 Sox9 track。全部核里 Olig2+ 有 23–50% 是 Sox9−，MADM 的 Olig2+ 里只有约 7–17%。

### 设计（用户决定）
- 检出（漏检/误检）用已有的子体积工具 `sample_blocks`（GFP/RFP 各自 z-link 后的 track）；共定位只从检出的 Stage 4 细胞里抽单细胞。
- 每个样本抽同样多：4 种 Sox9/Olig2 组合 × YOLO 形态 = 8 层，各 10 个，neuron 形态双阴 30 个，共 100 个；层内按 (tile, z, y, x) 排序做系统抽样
  （等概率、分散到各 tile 和深度）。区域 = cortical plate 去掉嗅球（与统计相同，用配准已写好的每个细胞的归区）。
- 人工只标看得见的：是否一个细胞（一个 / 不是细胞 / 2+ 个 / 不确定）、每个 TF +/−/?、TF 全阴时的形态（glia 样 / neuron 样 / ?）。
  5 个 class 由标注按统计的规则推出。颜色这个课题不分层、不标（`strata_by_color` / `label_color` 可为其他课题打开），pipeline 的颜色自动记录。
- 盲法：不显示样本名和分组；pipeline 的答案在自己的答案完整后才能显示，显示时冻结为 blind 答案（评分用它）。约 5% 细胞重复出现，测一致性。

### 代码
- `atlas.py`：配准运行（yaml、`labels_in_sample`、`cell_registration` 按行对回 `cell_centroids`）、CCF 本体和区域选择、X:/↔/rsstu 路径。
  坐标：全局 px/层 + `offset_px`，× `cells.voxel_size_um`（0.65, 0.65, 8）÷ 标签 zoom（20 µm）；xy 和 z 分开换算，不假设降采样倍数
  （配准图只是 xy 降 4 倍）。检查配准的 `cell_centroids_dir` 就是这个检测结果、体素一致；重新摆位过的样本（TSC18）拒绝。没用 nibabel（自带最小 NIfTI 读取）。
- `sample_coloc.py`：抽样 + 导出各通道裁剪（160 px，soma z 范围 ±3 层）。每个通道按自己的 Stage 2.5 位移（xy 随深度的 profile，按原始层号求值 + 整数 dz）
  放到拼接参考帧；显示用细胞离边缘最远的 tile；只解码需要的 tiff 条带（约快 100 倍）+ 16 线程读图。对比度按样本×通道固定（1–99.5 百分位），不按细胞拉伸。
- `coloc_review.py`（napari，一次一个细胞，快捷键见文件头）、`coloc_common.py`、`coloc_confusion.py`：每个样本按 N_h/n_h 加权成占比矩阵，
  样本间等权平均；CI = 先抽样本再在层内抽细胞的 bootstrap；输出 5-class 混淆矩阵（含"不是细胞"）、各类 precision/recall/真实占比、
  每个 marker 的 sensitivity/specificity/PPV/NPV（全部、按 YOLO 形态、按颜色），按 all / FF / FW / 每个样本，以及重复一致性。
- `sample_blocks.py`：加 `--registration --regions --exclude-regions --min-region-frac`（默认 0.8），块按 Stage 2.5 位移（中位深度）+ XML 放到全局再查标签。
- 配置：`config/validation/tsc_coloc_ctx.json`（10 个样本，输出 `X:/Fengyi/TSC/validation/coloc_01`），示例 `config_example/validation_coloc.example.json`。
  依赖加 `pyyaml`。不在任何 checkpoint hash 列表里，不影响 pipeline。

### 验证
- `tests/test_validation_coloc.py` 13 个（NIfTI、区域、配准查表与拒绝条件、分层/系统抽样等概率、答案规则、加权、重复项、条带读取 + 位移、评分端到端）；
  `test_validation_gt3d`、`test_checkpoint_code_lists` 通过。GUI 用隐藏窗口实际操作过（作答、显示 pipeline 后冻结、改答、保存、翻页）。
- 坐标链实测（10 个样本，RFP track）：原始 tile → 全局 中位误差 x ≤ 1.5 / y ≤ 0.5 px / z 0 层，CTXpl 判定一致 99.5–99.7%。
- FW2 抽样的各层细胞数与统计缓存完全一致（CTXpl 156,058）；FW2 区域模式块抽样：12,539 个组织块里 8,440 个 CTXpl < 80% 被去掉。

### 试标
- `X:/Fengyi/TSC/validation/coloc_pilot_FF8_FW6`：210 个（200 + 10 重复），334 MB，约 3 分钟/样本（PC，经网络盘）。
  `python -m src.validation.coloc_review X:/Fengyi/TSC/validation/coloc_pilot_FF8_FW6`，标完 `python -m src.validation.coloc_confusion <同一目录>`。
- 预览里可见：组织边缘强 GFP 亮带上的"细胞"、预测 GFP 单色但图上只见红色的细胞等，正是要判断的情况。

### 下一步
- 用户试标，确认界面、判断标准和对比度；之后对 10 个样本生成正式 session（`--out` 用默认 `coloc_01`，试标不并入）。
- 检出质控：10 个样本各跑 `sample_blocks` 区域模式（GFP、RFP 各 5 块）。

### 2026-12-15 NKX/WT_66T10 配置、slurm 和提交

- 样本 `X:\Fengyi\EGFR\NKX\WT_66T10`：12-15 00:43 采集完。4 通道各 24 tile × 582 层，tile 目录名各通道一致；
  561nm 有图 22 个 tile、共 9774 层（253100_312500、253100_323800 全是补齐图）。
- 新建 `config/EGFR/NKX/config_EGFR_WT_66T10.json`（复制自 FW_66T7；`pATHRESULT` = `detection_results_20261215`，`output_name` = `66T10`，其他参数不变）
  和 `scripts/egfr/inference_WT_66T10_{gpu,cpu}.slurm`。检测段 1×L40S（p_bme_gpu）× 24 进程、24 核、180G，同 66T4/66T7；后处理段 8 核 / 120G，compute_partners / scavenger。
- 已提交（`submit_split.sh WT_66T10`）：检测 2813039（gpu27，p_bme_gpu）→ 后处理 2813040（compute_partners / scavenger，afterok）。

### 2026-12-15 TSC 幻灯片：每个 class 3 个示例细胞（进行中，转到 HPC 继续）

- 幻灯片 https://claude.ai/artifact/X8n4KtJwUbmVm9E78gc4cF（slug `f408223e-24f0-44ef-9ca4-0e37d98095b0`）第 12–16 页
  （`ex-astro`、`ex-oligo`、`ex-dp`、`ex-dngl`、`ex-nonglia`，接在 `classes` 页后）。每页 3 行细胞，每行 GFP | RFP | Sox9 | Olig2 | Merge。
  同时有另一个会话在改这份幻灯片（开头加了 `clear_rehyd`、`clear_ab`，重排了页码），发布前先读线上版本，只改这 5 页和 deck.css 的 `.exg` 行。
- 源文件：`Y:\Fengyi\pre\tsc_ff_fw_deck_source\`（HPC：`/rsstu/users/a/agrinba/DeepDesign/Fengyi/pre/tsc_ff_fw_deck_source/`），有 README。
  - `class_examples/class_examples.py <session_dir> <out_dir>`：从试标 session `X:/Fengyi/TSC/validation/coloc_pilot_FF8_FW6`
    （HPC：`/rsstu/users/t/tekaeser/Chlamydia/Fengyi/TSC/validation/coloc_pilot_FF8_FW6`，FF8 + FW6，CTXpl 去嗅球，200 个细胞）挑细胞、画图。
    class 由 pipeline 的 tf + form 推出（同统计规则）。打分 = 阳性通道（框内前 25% 均值 − 局部背景）的最小值 − 阴性通道的最大值；
    GFP/RFP 背景 > 0.35（组织边缘饱和带）−1，soma 框不在 20–60 px −0.5，GFP/RFP 框中心相距 > 10 px −0.5；每样本最多 2 个，同色 −0.4。
    目测排除 c0199（RFP 细胞挤在一起）、c0044（两个细胞相邻）。
    显示：soma z 范围最大投影，65 µm 视野，减去 104 µm 裁剪区中位数，按样本固定范围，GFP/RFP ×0.6、Sox9/Olig2 ×1.6，merge = 四色相加。
  - `class_examples/images/`：15 张图 + `summary.json`。`build_ex_slides.py` 写 `project/slides/ex-*.html`（页码从 12 起），
    文件里的 CSS 已手动改进线上 deck.css。图片已上传为 asset，blob id 写在 `build_ex_slides.py` 的 `BLOBS`；旧图已删。
- 上传/发布工具只能读会话 scratchpad：先把文件复制到 scratchpad，上传后删掉（用户不想在 C 盘留东西）。
- **待做（用户刚提出）：Oligo 页换成 Olig2 更亮的细胞。** 现在 3 个 Oligo 的 Olig2 都很淡（这一类在平移对照下不高于随机）。
  下一步：把 40 个 oligo 细胞按 Olig2 信号（框内 − 背景）排序、Sox9 要低，看前 15 个的图；试标池里不够亮的话，
  从 10 个样本的全量 Stage 4 细胞里按 Olig2 亮度挑（`src/validation/sample_coloc.py` 的裁剪导出可复用）。
  从 PC 经网络盘读 X: 太慢（排序脚本 10 分钟没跑完，已停止），改在 HPC 上做。

### 2026-12-15 vis_config 加入全部 TSC / EGFR 样本；可视化容忍 tile 目录名漂移

- `config/vis_config.json` 的 `samples` 共 39 个：保留原 EGFR4、EGFR_t4/t10/t70/ET10/ETail，其余按 `config/EGFR/**`、`config/TSC*` 的
  paths / channels_routing 生成（名字 = 配置文件名去掉 `config_`；`/rsstu/.../DeepDesign/` → `Y:/`，`/rsstu/.../Chlamydia/` → `X:/`）。
  旧 TSC 条目（`X:/Fengyi/TSC/sampleN`、通道 id `GFP_3`）已失效，换掉；老 TSC 名字变成 `tsc11`、`tsc12q`、`tsc12t`、`tsc18`。
- EGFR_batch4_sample4、EGFR_FW_66T4 在 prealign 下报 "Tile mapping differs"：488nm 有些 tile 目录名的坐标差 100
  （`451400_340600` vs `451400_340700`，`249200_297800` vs `249100_297800`）。pipeline 靠 `resolve_tile_dir` 容差匹配，
  可视化的 `CoordinateContext` 要求名字完全一致。新增 `coordinate_context._match_tile_names`：读完各通道 XML 后，
  把 frame XML 和各通道 XML 中锚通道（routing[0]）没有的名字，改成 TILE_NAME_TOLERANCE 内最近且未占用的锚通道名。
  只影响可视化，不在任何 hash 列表里。33 个新样本 `saved_run_context` 全部通过；加了测试。

### 2026-12-15 Oligo 页重选（HPC）

- 试标池 40 个 oligo 按 Olig2 信号排：最亮的 c0174、c0207、c0061 都是 FF8，FW6 的都淡或模糊，不够 3 个。
- 改从 10 个样本全量挑：每个样本 CTXpl（去嗅球）里 Sox9− Olig2+ 的细胞按 Olig2 track 的 `source_mean` 取前 20，
  另作一层 `top`，和正常的 100 个/样本一起用 `sample_coloc` 导出（slurm 2813810，约 25 分钟）。显示对比度只用正常抽样的细胞算（同试标），
  前 20 不参与。框内 Olig2 信号 2–8（试标池最高 0.6）。
- 选中：c1151 TSC_FW6 RFP neuron（最干净）、c0807 TSC_FF8 GFP neuron、c0377 TSC_FF9 RFP glia（有突起）。
  备选 c0158 FW6 RFP、c0981 FF8 RFP、c1025 FF9 GFP。
- 文件：`pre/tsc_ff_fw_deck_source/class_examples/oligo_bright/`（脚本、3 张图、`summary_oligo.json`、前 32 个的对照图、`rank.txt`）。
  导出的 session（2.3G）在会话 scratchpad，会被清掉；要重做就重跑 `run.slurm`。
- 已发布（deck 版本 1797354208-6ea8）：`ex-oligo` 页换成这 3 张图（asset 2767b2dd…、18f5a90b…、298afd3b…），
  改了细胞标签、红字提示（"Picked from the 20 brightest Olig2-only cells per sample, not typical: this class is not above chance"）
  和讲者备注。线上图例之前被手动改过（更短），保留。旧的 3 张 oligo 图 asset 没删（旧版本还在引用）。
- DP 页（`ex-dp`）第 3 个细胞（FW6 c0086，Olig2 在 soma 边上）换成 c0253 TSC_FW11 GFP neuron：从同一次导出的正常抽样 DP 细胞
  （10 样本 × glia/neuron 各 10 = 200 个，有代表性）里按信号和 Sox9/Olig2 框中心距离排序后目测挑的，Sox9 和 Olig2 核在同一位置。
  asset b85279be…，deck 版本 1797354445-1c17。cell 1、2 没动。文件在 `oligo_bright/dp/`。
- Astro 页（`ex-astro`）3 个都换了（旧的：RFP 挤成一团、像锥体神经元、Sox9 不在 GFP soma 里）：c0570 TSC_FW2 RFP、c0190 TSC_FF8 GFP、
  c0678 TSC_FW2 GFP+RFP，都是 MADM 形态判为 glia 的 Sox9+ Olig2−，从同一次导出的正常抽样（10 样本 × 10 = 100 个）里排序后按星形胶质形态目测挑。
  asset dd70bc93…、4ec559bc…、814cd53d…，deck 版本 1797355421-5a63；讲者备注改成新来源。文件在 `oligo_bright/astro/`。
- DN glia 页（`ex-dngl`）3 个都换了，GFP/RFP 显示增益这一页改成 1.0（其他页仍 0.6，讲者备注已写明）：c0527 TSC_FW7 RFP、c0851 TSC_FW2 RFP、
  c0241 TSC_FW11 GFP+RFP，从正常抽样的 Sox9− Olig2− glia 形态细胞（100 个）里按有细突起、soma 里无核标记目测挑。
  三个都是 FW：FF 的候选要么发糊要么框里有 Sox9 核。asset 0cce1ab1…、3666928a…、11979464…，deck 版本 1797355704-db2c。文件在 `oligo_bright/dngl/`。

### 2026-12-15 ⚠ Double-negative glia 这一类可能是系统性误判

- 看了两批细胞：正常抽样的 DN glia（Sox9− Olig2− 且 YOLO 判 glia，10 样本 × 10 = 100 个）和每个样本 soma glia 分数最高的 20 个
  （`source_score` 0.79–0.88，共 200 个，slurm 2814943）。两批一样：
  - 大多数是圆形 soma、突起少，看着像 neuron；
  - 少数真正"毛茸茸"像星形胶质的，soma 里或紧挨着几乎都有 Sox9 核（如 c1069 FW8、c0136 FF6、c0164 FF19、c0878 FF8），
    更可能是 Sox9 漏配的 astro，不是真的双阴。
- 结论：DN glia 很可能 = 被判成 glia 的 neuron + 漏了 Sox9 的 astro，是系统性误判。目测在 10 个样本里情况一样，
  所以 FF vs FW 的比较受影响应该相近，但这一类的绝对比例不可靠。统计里用到 DN glia（以及 glia/neuron 形态划分）的结果要带这个 caveat；
  共定位人工检验（coloc_01）会给出这一类的 precision。可能的根源：YOLO glia/neuron 形态分类，以及 Sox9 匹配漏配（Sox9+ 细胞里 14–27% 配到 ≥2 个 Sox9 track，见 12-14）。
- 幻灯片 `ex-dngl` 换成 c0181 FF19 GFP、c0556 FW7 GFP+RFP、c1019 FW6 RFP（高分里最像 glia、soma 无核标记的；asset 232bf428…、0e4ed0b9…、aa3ce684…），
  图例加了红字 caveat，讲者备注写了上面的发现。GFP/RFP 增益这一页 1.0。deck 版本 1797357168-6b46。
  文件在 `pre/tsc_ff_fw_deck_source/class_examples/oligo_bright/dngl_conf/`。
- 第 12–14 页（Astro、Oligo、DP）的 GFP、RFP 两列调亮到增益 1.0；Sox9、Olig2 和 merge 列不变（逐像素一致，merge 里 GFP/RFP 仍 ×0.6）。
  讲者备注的显示说明已改。DN glia 页（15）的 merge 仍是之前的 1.0。deck 版本 1797357493-980a。脚本 `oligo_bright/bright_madm/rerender.py`。
- DN glia 页（`ex-dngl`，deck 重排后现在是第 28 页）也统一：GFP/RFP 列 1.0，merge 里 GFP/RFP 回到 0.6（其他列逐像素不变）。
  四个示例页现在显示一致。deck 版本 1797358374-bfc5。
- 加了两页（`ex-dngl2`、`ex-dngl3`，接在 `ex-dngl` 后）：DN glia 随机细胞，不挑长相。从正常抽样的 100 个 DN glia 里按固定种子（20261215）打乱，
  每样本 1 个、3 FF + 3 FW，只跳过组织边缘亮带（c0134、c1176、c0430、c0437）：c0332 FF11、c0702 FW6、c0866 FF9、c0767 FW11、c1156 FF6、c1195 FW7。
  看得出：成团/像 neuron 的 soma，有的旁边或重叠有 Sox9/Olig2 核，c1156 几乎没有 MADM 信号。显示同其他页（列 1.0，merge 0.6）。deck 版本 1797358629-4f3d。

### 2026-12-15 共定位复查界面：快捷键改版 + 打开细胞时缩小视野

- `src/validation/coloc_review.py`（用户要求）：图层开关 q w e r t（按 session 通道顺序 GFP GFP2 RFP Sox9 Olig2）；
  cell a s d f；Sox9 o p [；Olig2 l ; '；形态 , . /；上一个/下一个细胞 ← →（覆盖了 napari 用左右键换 z 层，z 层用滑条）；
  显示 pipeline 从 p 改成 h（p 被 Sox9 占用）。每个细胞打开时 `reset_view` 后再缩放 `VIEW_FILL` = 0.5（裁剪宽度占画布一半 ≈ 面积 1/4）。
- 用 session 副本（3 个细胞，scratchpad）和隐藏窗口测过全部新键；试标已存的答案没动。
- `o` 起初不管用：当前图层的快捷键优先于 viewer 的，napari 在图像图层上把 O 绑成 orient_plane_normal（shapes 图层还占了 a/s/d/f/r/e/t/l/p/b 等）。
  改为每个图层也绑一遍复查键（`_bind_layer`）；经 `_key_map_handler.press_key` 实测图像层、框图层上全部键都走到复查动作。
- GFP2（第二曝光）照旧加载、默认隐藏（试过不加载，用户决定保留）；`LOAD_HIDDEN_CHANNELS = False` 可跳过。图层键 q GFP、w GFP2、e RFP、r Sox9、t Olig2。
- 快捷键再改（用户要求，以此为准）：图层 1–5（GFP GFP2 RFP Sox9 Olig2）、cell q w e r、Sox9 a s d、Olig2 z x c、形态 0 - =；← → 翻细胞、h 显示 pipeline、b 框不变。经按键分发实测。
- 重新保存会覆盖计分答案（用户要求）：`blind` 改为最后一次按 Enter（或 h）保存的答案，不再只冻结第一次。
  第一次按 h 显示 pipeline 时另存 `pre_reveal`；`coloc_confusion` 的 `changed_after_reveal` 改用它比较（旧记录没有它时用当时冻结的 blind）。
  `test_validation_coloc` 13 个通过；副本上测过：保存 → 回去改 → 再保存，blind 跟着变；看 pipeline 后改，pre_reveal 保留、changed_after_reveal = True。
- 每个细胞打开时只显示 GFP 图层（`VISIBLE_ON_OPEN = ("GFP",)`），其他图像图层隐藏、按 1–5 打开；细胞框照常显示。
- 上一个/下一个细胞改回 `,` `.`（用户要求）；← → 不再绑定，恢复 napari 自己的切换 z 层。实测在图像层和框图层上 ← → 都切 z、不翻细胞。
- 用户觉得试标前 18 个很多标错，删掉了 `coloc_pilot_FF8_FW6/answers/`（c0001–c0018），从头标。图层键 1 和 2 对调：1 = GFP2、2 = GFP，3–5 不变。
- `coloc_review --unsure-morphology`：只打开已保存答案（blind，没有则当前答案）形态为 `?` 的细胞，列表在启动时固定；没有这类细胞时退出并提示。
  副本上测过：3 个细胞里只筛出形态 `?` 的那个，改成 glia 并保存后覆盖成功，再次启动提示没有。

### 2026-12-16 新样本 WT_66T70（EGFR/NKX）开跑

- 数据 `/rsstu/users/t/tekaeser/Chlamydia/Fengyi/EGFR/NKX/WT_66T70`（X:\Fengyi\EGFR\NKX\WT_66T70），成像 12-16 01:16 完成；
  4 通道各 24 tile × 607 层，561nm 有图的 tile 21 个（263300_325500、263300_336800、274600_336800 全是 padding），单曝光 640nm。
- `config/EGFR/NKX/config_EGFR_WT_66T70.json` 从 WT_66T10 复制，只改路径、结果目录 `detection_results_20261216`、拼接图名 `66T70`。
- `scripts/egfr/inference_WT_66T70_{gpu,cpu}.slurm`，`submit_split.sh WT_66T70` 提交：检测 2834664（gpu31）→ 后处理 2834665（afterok）。

### 2026-12-19 难例挖掘第 1 步：从现有 Stage 3/4 输出找 YOLO 可能出错的细胞（`src/training/mine_candidates.py`）

- 目的：重训 YOLO 用的难例，不翻 tile。只读已有 CSV（6_3d_global 的 tracked / members / link_dedup / rejections，
  3_2d_aligned_fusion 的胜出曝光，7_colocalization 的 cell_centroids / coloc_source_3d / coloc_decisions）+ 帧 XML，不跑模型。
- 训练样本（用户定的划分：TSC 两批各 2 个，EGFR 每批 2 个，其余用于评估）：TSC 新批次 **FF11 + FW8**（QC 全 PASS；FF8/FW6 已用于 validation），
  旧批次 **TSC8（FF）+ TSC10（FW）**：这两个已在旧训练集里（04 文件夹），用它们不会再占用没训练过的样本，
  旧批次 tsc12q、tsc12t、tsc18 留给评估；已训练的 tile（TSC8 348900_355200、348900_366600、360200_366600，TSC10 345100_383200）用 `--exclude-tiles` 排除。
- 每个 soma track 的 flag：类别（glia_minority、mixed_class、tile_conflict、dn_glia、neuron_tf_pos、glia_ate_neuron、low_score）、
  非细胞（short ≤ 2 层、dim、tiny、huge、tile_edge ≤ 4 px）、框（z_span_max = 7 层、iomin_link）。层的投票：被跨 tile 去重改成 glia 的框按它自己的 neuron 计。
  阈值按样本×通道的分位数（score/dim 5%，尺寸 2%/98%；GFP 按胜出曝光分开）。soma 的 min_z_layers = 1，rejections 表为空，只计数。
  YOLO 只输出胜出类的分数，"两类分数接近"拿不到，用 low_score 代替。
- 抽样：每样本通道合并、每个 Stage 4 细胞只出一次；先抽 15% 随机对照，再按 flag 顺序各 20 个（同 tile 同 flag ≤ 4，同 tile 总数 ≤ 平均份额的 2 倍）。
  记录每层总数（`stratum_population`），复查后可乘命中率估计错误总数。
- 结果 `X:/Fengyi/TSC/hardmine/01_candidates`：每样本 329 个，共 1316 个（`candidates.csv`，带全局框、tile 坐标框、slice_name）；
  `summary.csv`；`tracks/<样本>_<通道>.csv.gz` 全部 track 的特征（重抽不用再读）。PC 经网络盘 4.5 分钟。
- **glia 有多少是只有 1–2 层判 glia 才被算成 glia（glia_minority / 全部 glia track）**：FF11 15.0% / 13.3%（GFP/RFP），FW8 7.4% / 8.2%，
  TSC8 12.5% / 13.7%，TSC10 12.9% / 17.3%。改成多数票会翻成 neuron 的比例几乎相同（+0.1–0.3%）。
  另外每个 glia track 里 25–40% 至少有一层判 neuron；只靠跨 tile 改标签（自己没有一层判 glia）的 19–287 个。
- 参考：DN glia track 每通道 4.6k–14.5k，neuron 但 TF 阳性 2–4.8 万（多数应是随机重叠，命中率预计低）。
- `tests/test_mine_candidates.py` 3 个通过。不在任何 hash 列表里，不影响 pipeline。
- 下一步：第 2 步缩略图网格快速复查（4 键：正确 / 类别错 / 不是细胞 / 旁边有漏检），按 stratum 统计命中率；GFP 框是对齐后坐标，裁原图要减 Stage 2.5 位移（复用 `sample_coloc`）。
  漏检（低阈值重跑 YOLO）放后面。EGFR 训练样本还没挑。

### 2026-12-21 训练 / 评估样本划分（用户确认，取代 12-19 条目里的样本名单）

评估样本完全不参与训练，只用于 inference 和 confusion matrix。

| 课题 | 训练 | 评估 |
|---|---|---|
| TSC 新批次 | FF11、FW8 | FF6、FF8、FF9、FF19、FW2、FW6、FW7、FW11 |
| TSC 旧批次 | TSC8、TSC10、tsc11 | tsc12q、tsc12t、tsc18 |
| EGFR | batch4_sample4、batch4_sample5、t4、t10、t70、GSX/FF_H10T4、NKX/WT_66T70 | DT47、ETail、ET10、ET1、ERH、EMX/FF_28T1、FF_28T4、FW_28RH、GSX/FF_74T1、FF_74T10、FW_74T7、FW_H10T7、NKX/FW_66T4、FW_66T7、WT_66T10、WT_66Tail |

- tsc11 的 3 个 tile（295000_306000、340300_317300、362900_328600）早已在训练集（02、03），所以归训练。
- ET10 不训练：`new_MADMdata/07` 里 ET10 的 6 张 crop（316000_377200 4 张、327300_388500 2 张）和 `false_negatives.csv` 的 6 行已删除（无 zip）。
  07 里 T70 的 9 张 crop、7 个 zip、csv 10 行保留（用户定），下次重训可加入。
- 难例挖掘 12 个训练样本都已跑完（见下一条）。

### 2026-12-21 难例挖掘第 1 步：补 tsc11 和 7 个 EGFR 训练样本

- 输出 `X:/Fengyi/TSC/hardmine/02_candidates`：8 个样本各 329 个，共 2632 个，编号 h01317–h03948，接在 `01_candidates`（h00001–h01316）后面，列相同；
  参数与 01 相同，每样本单独进程和 seed（20261221–20261228），各样本 run.json 合并在 `run.json` 的 `merged_from`。每类每样本都抽满 20 个。
- 已训练的 tile 已排除并核对；T70 另外排除 07 的 2 个 tile（350700_353000、362000_353000），下次重训会加入。
- `mine_candidates.py`：config 的 `pATHXML` 为 null 时（WT_66T70），改读结果目录 `runtime_config.json` 里的 XML，否则 tile_edge 和 tile 内坐标是空的。
  `test_mine_candidates.py`、`test_checkpoint_code_lists.py` 通过。
- glia_minority / 全部 glia track（GFP / RFP）：tsc11 15.2% / 16.5%，batch4_sample4 12.1% / 4.5%，batch4_sample5 13.5% / 6.0%，t4 5.6% / 6.3%，
  t10 6.4% / 7.1%，t70 7.2% / 6.7%，FF_H10T4 14.2% / 10.9%，WT_66T70 19.3% / 13.3%。
- 下一步：第 2 步缩略图网格复查，两批一起看。

### 2026-12-21 旧训练数据精简：`T…` 图自动改框 + 标注 UI（`src/training/`）

- **VER3 清查**（train6 用的训练集，`Y:/Fengyi/MADM_training/Fengyi_trainingData/VER3`，已从 `VER3.tar` 解压并逐个比对；md5 c9b781bf35739552944af691fd9bbe7c）：
  训练 4898 张 / 18,523 框，验证 2099 张 / 10,362 框。来源：
  - `T…`（3464 张）和 `*_RG0_*`（3064 张）是别人标的：每个视野 8 个文件，`GR`/`GRs` 只是交换通道名、图像相同，`s` 是轻微处理过的版本；
    真正不同的只有 866 + 766 张。框固定 20 / 32 px，只框胞体，只有突起的 glia 基本没标。
  - 用户自己标的 471 张（训练 316，验证 155），两边有 9 个 tile 重叠，验证集不独立；框中位数 neuron 39 px、glia 60 px。
  - **按 tile 名比对没有评估样本**：只有 t4、t10、t70、batch4_sample4、batch4_sample5、tsc11。
  - **更正 12-11 和 12-19 的条目**：TSC8、TSC10（`new_MADMdata/04`）和 03 文件夹不在 VER3 里，train6 没有用过。划分不变。
  - train6 验证混淆矩阵：匹配到真实细胞的 glia 预测里 26%（601/2272）其实是 neuron；真 glia 有 16%（334/2056）判成 neuron。
- neuron 胞体直径：`T…` 约 10–11 px，RG0 约 15–16 px，用户的图约 16 px → `T…` 图放大 1.5 倍（实测 1.46–1.64），RG0 只需放大框。
- **标注规则（用户定）**：glia 成团、能认出是一个细胞就标，框住整团突起；零散细丝不标。`T…` 保留（标准图），用户自己的图多是难图。
- 新脚本（不在任何 hash 列表里，不影响 pipeline）：
  - `prep_old_labels.py`：去重复变体、放大 1.5 倍、neuron 框 39 px、glia 框扩到整团突起；用 train6 模型 + 亮团检测找漏标；分成 review / audit / auto。
  - `label_app.py`：napari 标注 UI，快捷键见文件头，断点续审；对比度面板（黑白电平、gamma、每张自动）只影响显示。`T…` 已换成 16-bit（见下）。支持 16-bit 图和前后层 stack，之后的难例也用它（stack 还没用真实数据试过）。
  - `export_labels.py`：导出 512 图 + YOLO txt + `manifest.csv`；**抽查没审完时不导出自动通过的图**。`--report` 看进度。
  - `label_session.py`：公共部分。测试 `tests/test_label_session.py` 11 个通过；UI 用真实 Qt 键鼠事件测过。
- **`T…` 处理结果**（`Y:/Fengyi/MADM_training/label_sessions/T_x1.5`，CPU 11 分钟）：866 张、1558 框（neuron 901，glia 657）。
  - 自动通过 536 张，要审 280 张，随机抽查 50 张（种子 20261221）。
  - glia 框可靠 371 / 657（56%），边长 10/50/90 分位 41 / 67 / 91 px；不可靠：挤在一起 153，太小 70，没信号 38，太大 19，类别有争议 6。
  - 疑似漏标 323 个。按图计：没标的突起团 145 张，模型认为有 glia 50 张、有 neuron 67 张（一张图可有多种原因）。
  - 核对全部通过（866 张）：图尺寸、框数、类别数与旧标注一致，每个旧标注都落在同类新框里，框不出界，分组与标记一致。另看了 12 张自动通过的图，没发现明显错误。
- PC 有 Quadro P5000，但 `brain_detector` 环境的 torch 是 CPU 版，没用上。
- 下一步：审 280 + 50 张 → 导出；RG0 同样处理（图不放大）；3948 个难例按 512 + 前后层做成 session；重新划分验证集（只用用户标的 TSC/EGFR 图，按 tile）。
- **`T…` 换成 16-bit 原图**（`src/training/attach_16bit.py`）：原图 `J:/Data_compression_study/tiff_split`，与 VER3 同一批裁图，两个通道合在一个 3 通道 uint16 TIFF 里
  （通道 0 = ch1，1 = ch2，第三通道全 0）；`RG0` 有 376 个视野也在里面。866 张逐张按内容核对（相关系数最低 0.963，中位 0.9998，并确认不是另一个通道）后切换，
  放大 1.5 倍，`low/high` = 该 crop 的 0.1 / 99.9 百分位（没有整层图，不能按整层算）。框不变；8-bit 的清单备份在 `items_8bit.csv`，PNG 保留。
  导出时按 low/high 转 8-bit PNG，同时存 16-bit。自动改框和找漏标用的是 8-bit 版。
  tiff_split 的 label 是 6 类（RG GG YG RN GN YN，区分红 / 绿 / 黄），以后可能有用。
- 注意：直接跑含 `np.corrcoef` 的脚本要设 `MKL_THREADING_LAYER=sequential`，否则无提示退出（127）。
- **标注 UI 改版**（用户要求）：去掉“看另一个通道”。绿 = 确定，红 = 不确定的自动框，品红 = 疑似漏标（接受后才保存）；实线 = neuron，虚线 = glia。
  面板加了增 / 删 / 改类 / 撤销按钮；鼠标拖动可画框、改大小、移动；N / G / D 直接作用于鼠标下的框。框的编辑逻辑拆到 `label_editor.py`，界面在 `label_app.py`。
  红框不处理也会按标签保存。检查：`test_label_session` 13 个测试通过；真实鼠标 / 键盘事件测试 22 项通过（试验 session）。改版时 `T_x1.5` 还没有已保存的标注。
- **修复标注 UI 报错** `index 26 is out of bounds for axis 0 with size 26`：框图层隐藏时（按 `B`，或当前图没有框）napari 不更新线段编号，再写入更少的线段颜色就报错，框会一直不显示。
  改为先显示图层再写数据（`label_app.py` 的 `draw`）。另加 `--item t0345`，可直接打开到某一张。试验 session 上复现后修复，隐藏后重画的 3 种情况和 22 项操作测试通过。只影响显示，不影响已保存的框。
- **`T…` 去掉重复通道**（`src/training/drop_duplicate_channels.py`，用户确认规则）：每个视野有 ch1 / ch2 两张，两个通道都有信号的细胞让两张图像同一张图的清晰版和模糊版。
  两张相关系数 >= 0.7 且框相同 >= 80% 时只留一张（已标过的优先，其次框多，再次更清晰），另一张改到 queue `duplicate`，UI 不打开，导出跳过（`export_labels.py` 已改）。
  433 个视野中 182 个去掉一张（auto 114、review 55、audit 13）；待审 200 -> 156；被去掉的已标图 5 张（另一张同样有这些框），只在被去掉那张里的细胞 3 个。
  原图、pre/、labels/ 不动，旧清单备份为 `items_before_dedup.csv`。`test_label_session` 14 个测试通过。
- **`T…` 只用用户审过的图**：抽查 37 张中 14 张（38%）被 Exclude，自动通过的 422 张估计约 160 张不可用，用户决定不看、不用（`T_x1.5/meta.json` 设 `use_auto: false`，`export_labels.py` 遵守）。
  用户审完：review 225 张（exclude 96、edited 95、correct 34），audit 37 张（exclude 14、correct 22、edited 1）；保留 152 张，切成 203 个 512 块（neuron 244、glia 333）。
- **新建 `Y:/Fengyi/MADM_training/Fengyi_trainingData/VER4`**（只复制，VER3 和 session 不动；1551 个文件逐个 md5 核对）：
  training 519 张 = 用户自己标的 316 + 审过的 T 块 203；val 155 张 = 用户自己标的；T 块的 16-bit 在 `extra/T_16bit`；`manifest.csv` 记录每张来源；`README.txt` 说明。
  未包含：RG0（还没审）、VER3 的 _s/_GR/_GRs 副本、自动通过的 T 图。`data.yaml` 的 path 按 VER3 的 HPC 路径改成 VER4。
- **RG0 按 T 图方式处理，先抽查**（用户决定）：`prep_old_labels.py` 加 `--kind RG0`（不放大，旧框固定 32 px，编号 r0001…）；`attach_16bit.py` 加 `--allow-missing`（无原图的保留 PNG）。
  Session `Y:/Fengyi/MADM_training/label_sessions/RG0`：766 张（383 视野），旧框 4838（glia 793，可靠 577），疑似漏标 919（glia 突起团 324 张图、模型找到的 neuron 215 张图）。
  766 张全部对上 16-bit 原图（最低 0.953，中位 0.9997）。重复通道只去掉 26 张。队列：review 500、audit 46、auto 194、duplicate 26。
  RG0 的 neuron 标得比 T 齐，框的大小合适；问题主要是 glia 突起团漏标。先让用户标 audit（`label_app ... --queue audit`），再决定 review 怎么处理。`test_label_session` 15 个测试通过。

### 2026-12-22 训练数据整理：当前进度（取代 12-21 条目里的“下一步”）

- **T 图（`label_sessions/T_x1.5`）已完成**：用户审完 review 225 + audit 37；只用审过并保留的 152 张（203 个 512 块），自动通过的 422 张不用（`meta.json` 的 `use_auto: false`）。
  用户的判断：T 系列整体质量一般，glia 标注也一般；数量不够的部分由用户新标的数据补。
- **VER4 已建**（`Y:/Fengyi/MADM_training/Fengyi_trainingData/VER4`）：training 519 张（用户自己标的 316 + T 块 203），val 155 张（用户自己标的），还没有 RG0。
- **RG0（`label_sessions/RG0`）正在抽查**：用户在 UI 里标 46 张 audit（`python -m src.training.label_app Y:/Fengyi/MADM_training/label_sessions/RG0 --queue audit`），12-22 开始时 0 张已答。
  - 抽查结果好（Exclude 少）：自动通过的 194 张直接用；待审 500 张再商量怎么减（例如只看疑似漏标 glia 的图）。
  - 抽查结果差：同 T 图，只用审过的图。
  - 定下来后用 `export_labels` 导出，加进 VER4（同样只复制，写进 manifest）。
- **之后**：用户自己样本的难例 session（3948 个候选，`X:/Fengyi/TSC/hardmine/01_candidates`、`02_candidates`，重点 DN glia；512 px、16-bit、前后层），尚未开始，裁图数量等细节未定；
  new_MADMdata 03 / 04 / 07 中标完的部分是否加入未定；之后重新训练。
- **代码**：`src/training/` 下的标注工具（label_session / label_editor / label_app / prep_old_labels / attach_16bit / drop_duplicate_channels / export_labels）和 `tests/test_label_session.py`（15 个测试）都还没 commit。
- **注意**：
  - 远程桌面断开时 napari 拿不到 OpenGL，标注窗口启动即退出（`GL_MAX_TEXTURE_SIZE invalid operation`），重新连上即可。
  - 同一个 session 不要同时开两个标注窗口；改了 `items.csv`（例如去重）后要重开窗口才生效。

### 2026-12-22 RG0 加进 VER4；P5 难例第一批 session（`hardmine_01`）；标注 UI 改快捷键

- **RG0 抽查结论**（46 张，全部来自没有漏标提示的图）：正确 38、修改 5、排除 3。neuron 205 个旧框一个没删没改类，只补 2 个；glia 原 21 个补了 7 个（4 张图），找漏标的程序在这几张上都没报。
  噪声集中在少数视野：`357000_321700_275300`（第 46 张 r0752 所在，像素噪声中位 43，全体中位 4）、`333100_310100_230900`、4 个 `*_10x_*` 视野。
  旧图都是 P30，用户的新样本是 P5，形态不同 → 不再审旧图，精力放在 P5 难例。
- **RG0 进 VER4**（用户定：待审 500 张也纳入，重复通道和噪声图不纳入）：82 张改到 queue `noisy`（上述 6 个视野 + 单张噪声 > 15；规则写在 `RG0/meta.json`，旧清单 `items_before_noisy.csv`）。
  `export_labels.py`：meta 的 `use_unreviewed: true` 时没审的 review 图按自动框导出（品红疑似漏标不导出），queue `duplicate`、`noisy` 一律跳过。
  导出 `label_sessions/RG0_export` 657 张（auto 172、审过 41、没审 444）→ 复制到 VER4 `training/`（16-bit 在 `extra/RG0_16bit`），1971 个文件 md5 全对；
  manifest 来源 `old_RG0_auto / _reviewed / _unreviewed`，旧 manifest 备份 `manifest_before_RG0.csv`，README 已更新。VER4 training 现在 1176 张（neuron 4680、glia 2195），val 不变。
- **标注 UI 改版**（用户要求）：所有按钮都有快捷键并写在按钮上。Q / W = 鼠标下的框（鼠标不在图上时为选中的框）设为 neuron / glia，空白处加框；1 / 2 = 加 neuron / glia 模式；
  E / D / Delete 删框；左右键换层，Z 回到标注层；B 或按钮“Hide boxes”一键隐藏框；C 自动对比度、F 全范围、T 切换每张自动、[ ] 明暗；其余不变（Enter、S、X、U、A、, . J）。
  橙色 = 这张图是为哪个难例裁的。meta 里 `order: items` 时按 items.csv 顺序打开，`auto_contrast: false` 时默认不每张自动对比度。
- **P5 难例 session**（`src/training/prep_hardmine.py`，只读原始数据）：`F:/Fengyi/label_sessions/hardmine_01`（本地 SSD；审完能用的图才导出到 Y:）。
  600 个候选 → 599 张（1 张含 2 个候选），每样本 50（FF11 49），2.4 GB，11 分钟；预标注 5419 框，每张中位 8。
  每样本 glia 5 类（dn_glia、glia_minority、mixed_class、glia_ate_neuron、tile_conflict）各 9 个 + random 5 个，12 样本共 600 个（seed 20261222）。
  从 YOLO 当时看的那张原图裁：best detection 的那一层和曝光（fused 的 GFP 取胜出曝光的 raw 检测），raw tile 坐标，512 px，居中、碰边内移不补黑；
  图存原始 16-bit 不拉伸；前后各 3 层存 stack 只供查看；low/high = 整层 [::4, ::4] 的 0.1/99.9 百分位（同推理的 normalize_for_detection），只用于导出 8-bit PNG 和 UI 的 Full range。
  预标注 = 该层该曝光 2_2d_filtered 的所有框（可见 ≥ 30%），红色；难例本身橙色。试裁 14 张：与原图逐像素一致，框都落在细胞上；不少 dn_glia 是组织边缘亮带 / 碎片（难负例）。
  导出：只有答了 correct / edited 的图（X 排除、S 不确定、没打开的都不导出），以后导出到 `Y:/Fengyi/MADM_training/detection_training/new_MADMdata/08`。
- 测试：`test_label_session` 19 个通过（新增 export 的 unreviewed / noisy、难例的裁图位置、抽样顺序、框裁切）；UI 在试验 session 上用 napari 键绑定逐个测过（隐藏窗口）。

### 2026-12-23 `hardmine_01` 前 201 张审完的结论；剩下 398 张按可疑程度重排

- **已审 201 张**（全是 dn_glia 108、glia_minority 93，因为按 items 顺序）：edited 101、exclude 98、unsure 2、correct 0。
  修改共加框 463（neuron 357、glia 85）、删 97、改类 37 → 主要错误是 **neuron 漏检**，不是 glia 判错。
  dn_glia 选进训练集 69%（74/108），glia_minority 只 29%（27/93）。难例框本身被删 / 改类的 42 张全部选进；难例框保持不变的 157 张有 62% 被排除。
- 能预测“会被选进训练集”的特征：track 短（z_extent ≤ 2：约 75% 被选进，> 2：约 27%）、score_max 低（< 0.24：88%）、图里没被框住的 neuron 大小亮点多（DoG 计数）、预标注框多。
  亮度 / 噪声 / 饱和度、glia 突起团计数基本没用。
- **重排**：用 5 个特征（短 track、log score、log 亮点数、log 突起团数、log 预标注框数）做 logistic 回归，按样本留一交叉验证 AUC 0.78；
  在已审图上，看前 50 / 100 / 150 张就能拿到 45 / 72 / 89 张（共 103 张）被选进的图，以及 44% / 79% / 92% 的改动。
  剩下 398 张（mixed_class 108、glia_ate_neuron 108、tile_conflict 108、random 59、glia_minority 15）**在各类内按 p 排名，再按排名百分位交错**，
  因为模型只见过 dn_glia / glia_minority，这样每类最可疑的都在前面。前 200 张的平均 p = 0.70，后 198 张 0.27。
  `items.csv` 里已审的图不动，没审的按新顺序，`reasons` 前面加了 `suspect k/398 (p=…)`；原顺序 `items_before_rank.csv`，排名表 `suspect_rank.csv`，脚本在 `rank_scripts/`。
  标注窗口要重开才会用新顺序。建议：先审前约 100 张，看各类实际被选进的比例，再决定是否继续。
- **改成以 DN glia 为重点**（用户：排除的图基本是检测正确的；neuron 已补了不少，现在重点看 DN glia）。
  已审图里带 dn_glia 标记的 147 张：难例框被删 30、改成 neuron 10、不变 106 → DN glia 的错误主要是**不是细胞**（短 track 的碎片 / 亮带），其次是 neuron 判成 glia。
  短 track（≤ 2 层）47% 错，长 track 6% 错。只用 DN 图拟合“难例框错”的 logistic（短 track、log score、log 亮点数、log 预标注框数、log 难例框边长），按样本留一 AUC 0.86（只用短 track 0.76）。
  `items.csv` 重排：没审的图里带 dn_glia 标记的 158 张在前（按 p 从高到低），其余 240 张在后；`reasons` 前缀 `DN k/398 (p=…)` / `other …`。
  上一版顺序 `items_before_dnrank.csv`，排名 `suspect_rank_dn.csv`。剩下 DN 图预计只有约 26 张难例框是错的（p > 0.4 的 23 张，前 50 张约 19 张）。
- **已审图的修改类型**（edited 101 张）：补 neuron 365（56 张图）、补 glia 87（40 张）、删 glia 75（46 张，67 个在 dn_glia 图，32 个是难例框本身）、
  glia 改 neuron 26（18 张，FW8 占 9，几乎都是 RFP / GFP2）、改大小 29、删 neuron 17、neuron 改 glia 8。漏标 glia 现有特征预测不了。
- **定下的审图顺序**（用户同意；`items.csv` 已改，上一版 `items_before_plan.csv`，清单 `review_plan.csv`，`reasons` 前缀 `step …`）：
  1. DN 图 p_dn 前 50 张（第 1–50 张）；2. mixed_class、glia_ate_neuron、tile_conflict 各 10 张（按 p_use 取，三类交错，第 51–80 张），
  看类别错误多不多再决定这三类要不要继续；3. 其余 DN 图 101 张；4. 其他 217 张。

### 2026-12-23 只含 DN glia 的难例 session `hardmine_02`

- **打分**：用 hardmine_01 已审的 147 张 DN 图，只用 track 自己的特征拟合“难例框错”（删 / 改类）：短 track（≤ 2 层）、log score_max、log side_med；
  按样本留一 AUC 0.845（加 rep_mean 到 0.875，但亮度跨样本 / 曝光不可比，没用）。系数 b −1.51、short 0.86、lscore −1.02、lside 0.31（标准化后）。
- **候选**（`X:/Fengyi/TSC/hardmine/03_dn_candidates`，脚本 `dn2cands.py`、`dn2fit.py`、`order2.py` 同目录，`run.json` 有参数）：
  01 / 02 的 `tracks/*.csv.gz` 里所有 f_dn_glia 的 track，去掉训练用的 tile（同 mine_candidates 的 exclude）、hardmine_01 候选池里的细胞；每个细胞只取一次；
  只从 p ≥ 0.3 里按 p 加权抽，每样本 25、每 tile 最多 2，共 300（seed 20261223）。平均 p 0.60（hardmine_01 的 DN 图约 0.28），99% 是短 track，score 中位 0.18。
  - 全部样本里 p ≥ 0.3 的 DN glia 细胞占四到五成（batch4_sample4 / 5 超过一半）→ Stage 4 的 DN glia 计数里可能有不少短 track 碎片，审完再确认。
- **Session** `F:/Fengyi/label_sessions/hardmine_02`（`prep_hardmine --per-stratum 25 --random 0`，379 s，1.2 GB）：300 张，每张 1 个难例（橙色），预标注中位 5 框。
  `items.csv` 按样本内 p 排名交错（每轮 12 个样本各一张，轮内 p 从高到低），`reasons` 前缀 `DN k/300 (p_dn=…)`；prep 的原顺序 `items_prep_order.csv`。
  抽看 12 张：橙框多在组织边缘亮带、碎片、空背景或贴 tile 边。
  打开：`python -m src.training.label_app F:/Fengyi/label_sessions/hardmine_02`。
- **hardmine_01 第二批结果**（12-23 15:54–16:31，按 review_plan 的第 1–61 张）：edited 37、exclude 23、correct 1。
  - 第 1 步 DN 50 张：edited 32、exclude 17；难例框删 12、改 neuron 8（另有 1 张 step 2 的 DN 图），共 20/51 = 39%，打分预计 19.4 → **总体错误率估得准**，
    但在这 50 张内部排序没区分力（AUC 0.51：都是短 track、低分，特征范围太窄）。修改：补 neuron 97、补 glia 25、删 glia 15、glia 改 neuron 8、删 neuron 9、neuron 改 glia 3。
  - 第 2 步已看 11/30：glia_ate_neuron 4 张 edited 3（2 张难例改 neuron）；mixed_class 4 张 edited 2（1 改 neuron、1 删）；tile_conflict 3 张全部 exclude。

### 2026-12-24 `hardmine_01` 改过的图加进 VER4；打开 `hardmine_02`

- `hardmine_01` 当前进度：edited 138、exclude 121、unsure 2、correct 1、没审 337。
- 导出 `F:/Fengyi/label_sessions/hardmine_01_export_20261224`（139 张：edited 138 + correct 1）；用户要的是改过的图 → **只把 edited 138 张**复制到 VER4 `training/`，
  改名 `hardmine01_k…_0`（`hardmine_02` 也用 k 编号，避免重名），16-bit 在 `extra/hardmine01_16bit`，414 个文件 md5 全对；
  manifest 来源 `hardmine01_edited`，旧 manifest 备份 `manifest_before_hardmine01.csv`，README 已更新。VER4 training 现在 1314 张（neuron 5972、glia 2546），val 不变。
- 打开 `hardmine_02` 标注窗口（300 张 DN glia 难例）。

### 2026-12-28 `hardmine_02` 改过的图和 new_MADMdata 04 / 07 加进 VER4

- `hardmine_02` 300 张全部审完：edited 172、exclude 128。导出 `F:/Fengyi/label_sessions/hardmine_02_export_20261228`（172 张，neuron 1053、glia 363），
  复制到 VER4 `training/`，改名 `hardmine02_k…_0`，16-bit 在 `extra/hardmine02_16bit`；manifest 来源 `hardmine02_edited`。
- new_MADMdata 里不在 VER3 的文件夹（12-21 查过：03、04、07）：
  - 04（TSC8 / TSC10）：有 label 的 18 张加入（neuron 207、glia 123），没有 label 的 3 张不加。来源 `new_MADMdata_04`，文件名 `new04_…`。
  - 07（T70 两个 tile）：标注在 zip 里（模型框 + 用户手动补框，txt 第一列是通道 C1，已去掉），有 zip 的 7 张加入（neuron 144、glia 35），
    没有 zip 的 2 张 crop 不加。来源 `new_MADMdata_07`，文件名 `new07_…`。
  - 04 / 07 的 PNG 按每张 crop 的 0.1 / 99.9 百分位转 8-bit（同 `normalize_crops_to_png.py`，VER3 自己的图也这样做）；16-bit 原 crop 在 `extra/new_MADMdata_16bit`。
  - 03 不加：tsc11 tile 295000_306000 的 31 张整层图没有 label；唯一的 label `NCre_1.txt`（837 neuron、4 glia）对应 `NCre_1.tif`，
    是 P30 NCre_MADM_5077 的 8-bit RGB 图，不属于训练 / 评估划分里的样本。
  - 这 6 个 tile 在 VER4（含 val）和两个 hardmine session 里都没有出现。
- 591 个文件 md5 全对；旧 manifest 备份 `manifest_before_hardmine02.csv`，README 已更新。抽 2 张画框核对位置正确。
  **VER4 training 现在 1511 张（neuron 7376、glia 3067）**，val 不变（155 张，470 / 528）。
- 同日（用户定）：03 不加。VER4 里 hardmine01 / hardmine02 共 310 张 PNG 改用每张 crop 的 0.1 / 99.9 百分位，用 `extra/hardmine0*_16bit` 重新生成
  （label 不变；F: 上的导出仍是整层百分位版本，`export_labels.py` 没改）。`new_MADMdata/04/images` 里没有 label 的 3 张已删除（现在 18 图 18 label）。
  VER4 README 重写（各来源张数 / 框数表、8-bit 转换方式）。
- `export_labels.py` 加 `--levels crop|item`，**默认 crop**：16-bit patch 按自己的 0.1 / 99.9 百分位转 8-bit（四舍五入，同 `normalize_crops_to_png.py`；碰边补 0 的 patch 只用图像部分算；
  全平的 patch 退回 item 的 low/high）；`item` = 旧做法（整层 low/high）。8-bit 图始终用 item 的 low/high。manifest 新增 `levels`、`low`、`high` 列。
  用新默认重导 hardmine_02，172 张与 VER4 里的 PNG 逐像素一致。`test_label_session` 20 个通过（新增 test_levels）。

### 2026-12-28 对照训练集 VER5（VER4 去掉 RG0 未审 444 张）

- `Y:/Fengyi/MADM_training/Fengyi_trainingData/VER5`：从 VER4 只复制（VER4 不动），去掉 source = `old_RG0_unreviewed` 的 444 张（png、txt、`extra/RG0_16bit` 的 tif），3195 个文件 md5 全对。
- training 1067 张（neuron 4901、glia 2635，glia 占框 35.0%；VER4 是 1511 张、7376 / 3067、29.4%），val 与 VER4 相同（155 张）。
  manifest 去掉 444 行；`data.yaml` 的 path 改成 VER5；README 写了与 VER4 的区别和原因（未审 RG0 的 glia 突起团常没标，与现行规则冲突）。VER4 README 加了指向 VER5 的说明。
- 用途：VER4 / VER5 各训一个模型，在评估样本上比较，看未审 RG0 是帮忙（neuron 多）还是有害（突起团被当背景）。评估样本的 GT 还没做（在讨论直接做 3D blind GT）。

### 2026-12-28 评估样本 3D blind GT：抽块方案定稿 + FF6 试抽

- **用户定的方案**：评估样本先用 FF6、FW2、FW7、tsc12q、DT47、EMX/FF_28T1、NKX/FW_66T4（tsc18 先不纳入：配准重新摆位过，查不了区）。
  块 256×256×12 层（四周多显示 32 px / 3 层，只看不计分）；每个 tile z 方向首尾各排除 50 层（常是黑色填充 / 组织表面）。
  有配准的样本：皮层（CTXpl 去掉嗅球 507 / 151 / 1016，块内占比 ≥ 0.5）占 70%，其余 30%；EGFR 还没配准 → 不分区，按细胞密度抽。
  标注：一个细胞只标一个框，标在细胞中心最清楚的一层；被块边缘切得只剩一点（中心在块外）的不标。
- **`sample_blocks.py` 改动**（不在任何 hash 列表里）：
  - 去掉旧的"有 track 4 块 + 空块 1 块、按深度分段"抽法（它按 train6 的检出选块，比较新模型会偏）。
  - 新抽法：每层（region / other，或无配准时 all）内按 (tile, z, y, x) 排序做**系统 PPS 抽样**，权重 = (该 tile 每块的 track 数) ^ `--density-power`（默认 0.5；
    最低取中位数的 1/4，保证每块都有机会）。只用 tile 级密度，不看某块有没有 track。每块的入样概率写进 block.json，评分时按 1/概率加权回整个样本。
  - 新参数 `--z-margin 50`、`--region-share 0.7`、`--density-power 0.5`；默认 `--n-blocks 10`、`--guard-z 3`、`--min-region-frac 0.5`（区分 region / other，不再是筛选）。
  - 每块多导出 `pred_members.csv`（track 每层的框）；session 的 `review_mode: blind`，`review_app` 打开时自动 blind；blind 块在标为 reviewed 之前看不到、也不能复制 pipeline 框。
- **评分规则（`common.py`、`confusion.py`）**：一对一匹配；GT 层在 track 的 z 范围 ±1 层内，且在 track 离 GT 层最近的那层上，GT 中心落在 track 框里或 track 框中心落在 GT 框里，就算同一个细胞
  （glia 的整团大框对小 track 框也能配上）。断成两段的 track 多出的一段算 FP，两个细胞连成一个 track 少的那个算 FN。
  块边缘：没配上的 track 如果越出计分区的上 / 下面、且中间层离该面 ≤ 1 层，不算 FP（它的中心可能在块外，那里不标）。加权估计用入样概率。
- 测试：`test_validation_gt3d` 17 个通过（新增 PPS 入样概率与模拟频率一致、tile 权重下限、z 边缘排除、逐层框匹配、大框匹配、z 边缘的 track、入样概率加权）；
  `test_validation_coloc`、`test_label_session`、`test_checkpoint_code_lists` 通过。
- **FF6 试抽**（PC 上跑 8 分钟，`X:/Fengyi/TSC/validation/gt3d_pilot_FF6`，106 MB，seed 20261228，配准 `DeMBA_P5_narrow_patch_fix`）：
  每 tile 5×5×41 个候选块（601 层去掉首尾 50）。GFP：皮层 4789 块、其他 6962 块；RFP 相近。train6 平均每块 track 数：皮层 14.9（GFP）/ 13.1（RFP），其他 1.7 / 1.9。
  每通道抽 10 块（皮层 7 + 其他 3）：计分区内 train6 track 皮层 7 块共 78（GFP）/ 82（RFP），其他 3 块共 2 / 3（6 块里 4 块为 0）。
  → 每样本两通道约 165 个细胞（按 train6 估），7 个样本约 1100 个；"其他"那 30% 的块几乎没有细胞，标得快但对细胞数贡献很小。
  抽看 3 块画框：track 框落在细胞上，计分框、外围都对。
- 打开标注：`python -m src.validation.review_app X:/Fengyi/TSC/validation/gt3d_pilot_FF6`。
- 下一步：用户试标 FF6，看界面和每块用时；再定每样本块数，以及"其他"区要不要降比例；然后生成其余 6 个样本的 session（EGFR 3 个不加 `--registration`）。

### 2026-12-29 3D GT 标注界面：跳过块 + GFP 双曝光并排显示

- **跳过块**（`review_app.py`）：侧栏新按钮 "Skip block (cannot be judged)"，选或填原因（图像差 / 失焦 / 组织破损 / 伪影），
  `review.json` 记 `status: skipped`、`skip_reason`、`skipped` 时间，跳到下一块；再点 "Un-skip" 恢复。列表显示 `[skip]`，打开时从第一个既没审完也没跳过的块开始。
  对话框写明：**细胞少 / 没有细胞不是跳过的理由**（空块用来量 FP，应标 reviewed）。
- `confusion.py`：skipped 块永远不计分（`--include-unreviewed` 也不算），`summary.json` 的 `skipped_blocks` 带原因，终端打印被跳过的块数。
  加权估计里被跳过的块按同层其他块补回（`n_sampled / reviewed`），即假设跳过与检测好坏无关。
- **双曝光**：有 `image2.tif` 的块（GFP + GFP2，同一 tile 同一批层，坐标一致）默认用 napari grid 并排显示：左边 GFP 是要标的 GT 层，
  右边 GFP2 只作参考，显示同一套 GT 框的只读副本（每次修改后同步）、自己的计分框和 pipeline 框（跟 `v` 一起开关）；两边 z 同步、各自对比度。
  在任一边画 / 点都写进左边的 GT（napari 按各自 viewbox 换算到同一坐标）。快捷键 `e` 切换并排 / 单图。RFP 块不变。
- 测试：`test_validation_gt3d` 17 个通过（confusion CLI 加了 skipped 不计分的检查），`test_checkpoint_code_lists` 通过。
  用 FF6 试抽的两块副本实际开窗测过：加框、副本同步、改类别、`e` 切换、跳过、切块、计分。不在任何 hash 列表里。

### 2026-12-29 VER4 / VER5 按样本重新划分，正式训练已提交（作业 3202215）

- **划分（用户定：按样本，不丢图）**：验证 = FF11、TSC10、T4、T10 全部图（137 张，neuron 934、glia 342；用户标的 32 张 + 难例 105 张），其余 8 个样本和 P30 的 T / RG0 全部训练。
  VER4 训练 1529 张（6912 / 3253），VER5 训练 1085 张（4437 / 2821），只差 444 张未审 RG0。旧验证集 10 个 tile 有 9 个也在训练里，不再使用。
  写在两个版本各自的 `split.csv`（`src/training/split_samples.py`；图片和标注没动，`folder` 列是图片现在的位置）。README / data.yaml 没改。难例的样本来自 `label_sessions/hardmine1_items.csv`、`hardmine2_items.csv`。
- **训练**：`src/training/train_yolo.py` + `scripts/train_yolo.slurm`（slurm 不进 git）。增强、优化器、batch 32、imgsz 512、seed 300 照 train6；从 `yolo26l.pt` 开始（`MADM_training/pretrained`）。
  epoch 按总步数约 9600 换算：VER4 200（patience 50、close_mosaic 20、warmup 10），VER5 282（70 / 28 / 14）。ultralytics 8.4.90，比 train6 用的旧，不是逐位复现。
- **GPU（BME L40S，用户要求使用率 > 30%）**：单独训一版只有约 30%，加 workers（8 → 16）和换节点本地盘都没用（CPU 只用约 1.5 核）；
  两版在同一张卡上同时训，大部分时间 90% 以上，显存峰值 35.5 GB。试跑作业 3202118、3202161、3202189（`runs/*_test`）。
- 训完自动用 137 张验证图给 best.pt 和 train6 打分（全部 / 用户标的 / 难例，`metrics.csv`）。train6 mAP50：全部 neuron 0.707、glia 0.399；用户标的 0.779 / 0.492；难例 0.697 / 0.392。
  难例是从 train6 易错的细胞里挑的，跟 train6 比会偏向新模型；VER4 和 VER5 谁好最终看 3D blind GT。
- 结果：`MADM_training/runs/20261229_3202215/ver4`、`ver5`（日期以作业开始日为准）。
- 同日（用户要求）：双曝光块打开时改为**重叠显示**（GFP 绿、GFP2 品红、additive，两者都亮处为白），`e` 切换重叠 / 并排。
  注：脚本里截图后立刻切块会让 vispy 崩溃（access violation，旧代码同样），正常操作不受影响。

**训练结果（作业 3202215，1 小时 4 分，GPU 平均使用率 94–96%）**：两版都提前停止。VER4 146 epoch，最好第 96；VER5 188 epoch，最好第 118。

| 137 张验证图 | neuron P / R / mAP50 / mAP50-95 | glia P / R / mAP50 / mAP50-95 |
|---|---|---|
| VER4 | 0.626 / 0.707 / 0.680 / 0.366 | 0.492 / 0.509 / 0.445 / 0.206 |
| VER5 | 0.661 / 0.683 / 0.682 / 0.371 | 0.563 / 0.471 / 0.463 / 0.204 |
| train6 | 0.591 / 0.835 / 0.707 / 0.294 | 0.484 / 0.370 / 0.399 / 0.179 |

- VER4 和 VER5 基本持平（各只训一个 seed，差别在波动范围内），看不出未审 RG0 有帮助或有害。
- 混淆矩阵（默认阈值，全部 137 张）漏掉的 neuron：train6 122、VER4 242、VER5 238；多检的 neuron：539、307、339；glia 找对：144、180、175。
- train6 的比较两头都不公平：难例是从它易错的细胞里挑的（对它不利）；用户标的 32 张里 28 张是 T4 / T10，来自 VER3，它训练或选模型时用过（对它有利）。
- 还不能替换 pipeline 里的 train6：先用 3D blind GT 比，重点看 neuron 漏检。

### 2026-12-30 更正：12-29 的验证分数不代表 pipeline；VER4 / VER5 的 neuron 漏检比 train6 少

- **原因**：Ultralytics `val`（`rect=True`）自动在 512 图四周各加 16 px 边（544 输入），pipeline（`worker.py`）直接送没有边的 512 patch。
  train6 对此很敏感：137 张验证图、阈值 0.25，neuron 漏检有边 150、没边 626（FP 588 / 53）。灰边、黑边、16 / 64 px 结果相近；480 满幅裁图同样检出少。为什么敏感还没查清。
- **按 pipeline 条件（没有边，阈值 0.15，IoU 0.5，同类匹配）**，漏检 / FP：neuron（934 个）train6 444 / 255，VER4 262 / 967，VER5 265 / 889；glia（342 个）212 / 206，144 / 405，154 / 306。
  FP 同为 train6 的数量时，neuron 漏 444 / 473 / 414，glia 漏 212 / 189 / 172（阈值 VER4 0.29 / 0.23，VER5 0.33 / 0.20）。
- train6 在 0.15 漏掉的难例 neuron：训练图 823 个，VER4 找回 648；验证图（没训练过的样本）333 个，VER4 找回 186、VER5 186。
- 12-29 的"漏检多一倍"只在有边时成立。`train_yolo.py` 的 `score` 和训练中选 best.pt 都用有边的 val，还没改。
- 加边对三个模型都有提高（neuron mAP50：train6 0.61 → 0.70，VER4 0.54 → 0.67，VER5 0.59 → 0.67），pipeline 没改。

### 2026-12-30 待办：YOLO patch 重叠区的半截框去重（用户回头检查；现在先做训练）

- **问题**：被 patch 边切断的细胞常只框出一半。tile 内去重（`stitchDetection`，worker.py）只看分数，IoU > 0.4 时分数高的半截框会压掉相邻 patch 的完整框。
- **统计**（只读；FF6 每通道抽 6 个 tile 的 `1_2d_raw/*_candidates.csv`；"切断" = 框贴 patch 内边 ±2 px，"完整框" = 同层没被切断、不更小、盖住它 > 50%）：
  保留框里被切断的 GFP 1471 / 13038（11.3%）、RFP 2719 / 23778（11.4%）。其中：
  - 完整框也留下（一个细胞两个框）：GFP 12%、RFP 19%。`patch_fragment_iomin` 能处理，但 FF6 / FF8 / FF9 / FW2 / FW6 和 ET10 以外的 EGFR 没开；
  - 完整框在去重时被压掉：GFP 30%、RFP 42%。`patch_fragment_iomin` 在去重之后才执行，救不回来；
  - 候选框里没有完整框：GFP 59%、RFP 39%。改去重没用。
- **建议（没做）**：在按分数去重之前，先删掉有完整框盖住的半截框（不管分数），再去重；找不到完整框的半截框保留。
  候选框和 patch 位置都存着，不用重跑 YOLO；但过滤、对齐到共定位都要重跑，适合和换新模型一起做。
  风险：紧挨着的两个细胞可能被误当成"半截 + 完整"（11-07 抽查时覆盖率 0.55–0.57 有个别例子），阈值要看图定。
- 下一步：写独立测试，在 FF6 几个 tile 上比较新旧去重并出对比图，不动 pipeline。

### 2026-12-30 VER4 / VER5 重训：一半训练图保持满幅，验证不加边（作业 3220367）

- **原因**：pipeline 送的是四周没有空白的 512 patch，而 train6 的增强（`degrees` 180、`translate` 0.3）让大多数训练图带灰色空白：
  抽 181 张统计，mosaic 0.5 时 72% 带空白，mosaic 关闭后（最后 20–28 epoch）99%。推测这是不加边时漏检多的原因，还没证实。
- **修改**：新增 `src/training/full_frame.py`（自定义 trainer，不改 Ultralytics）：一半的图只做翻转 + 90° 旋转，另一半照旧；mosaic 0.5 不变。
  每个 epoch 的验证保留，但不加边（`rect=False`），`train_yolo.py` 训完的打分也一样。数据、划分、epoch 数、其他设置同作业 3202215。
- 测试：`test_full_frame.py` 3 个（没有空白、框跟着细胞、关掉 mosaic 后仍有效、另一半仍旋转）和 `test_split_samples.py` 2 个通过；3-epoch 试跑 3220249 正常，GPU 平均 74% / 83%。
- **判断标准**（137 张验证图，不加边，mAP50）：旧 VER4 neuron 0.548 / glia 0.346，train6 0.622 / 0.352；看新模型能否达到旧模型加边时的水平（neuron 约 0.68，glia 约 0.45，Ultralytics 打分）。

**重训结果（作业 3220367，55 分钟，GPU 平均 92% / 95%）**：提前停止，VER4 最好第 66 epoch，VER5 第 76。结果在 `MADM_training/runs/20261230_3220367`。
- 137 张验证图，不加边，mAP50（neuron / glia，Ultralytics 打分）：VER4 0.686 / 0.471，VER5 0.700 / 0.474；旧 VER4 0.548 / 0.346，train6 0.622 / 0.352。达到了旧模型加边时的水平。
  现在加不加边差别很小（VER5 neuron 0.69 / 0.70，自己的打分）→ pipeline 不需要加边；支持"空白导致不加边时漏检"的推测。
- 漏检 / 多检，单一阈值（IoU 0.5）：train6 @0.15 neuron 444 / 255、glia 212 / 206；VER5 @0.25 337 / 240、189 / 111；VER4 @0.25 375 / 227、180 / 120。
  多检数同 train6 时，neuron 漏 444 / 354（VER4）/ 329（VER5），glia 漏 212 / 148 / 153。
- neuron 的 mAP50-95 略低于 train6（VER5 0.369，VER4 0.384，train6 0.398），即框的位置没有更准。
- 限制：best.pt 和阈值都用这 137 张图选的，分数偏乐观；每版只训一次，VER4 和 VER5 的差别不能当真。最终看 3D blind GT。pipeline 的权重和 `conf_thresh` 没改。

### 2026-12-30 3D GT 标注界面（`review_app.py`）：图层、16-bit 对比度、不用科学计数法、z / x 画框

下面是当天改完后的状态（中间试过 `1` / `2` 画框、单击出默认大小框和 glia 贴合，用户不要，已去掉）。

- **多余的 scoring box 层**：以前双曝光块一直带着右边 GFP2 的计分框、pipeline、GT 副本 3 个图层（重叠模式下只是隐藏），图层列表里有两个 scoring box。
  现在这 3 个副本只在并排模式（`e`）才建，名字为 `... (copy on GFP2)`，切回重叠就删掉。计分只看左边 GFP 的 GT（以前也是）。
- **对比度面板**（dock "Contrast (display only)"，`ContrastControl`，照 `label_app`）：黑 / 白电平滑块带数字（可直接输入），单位是原始 16-bit 值，显示该块最小 / 最大值；
  gamma 0.2–2；按钮 Darker / Brighter / Auto / Full range；GFP 和 GFP2 各一组（没有第二曝光时隐藏第二组）。"Auto contrast on every block" 默认开，关掉后换块保留电平。
  在 napari 自带图层控件里改对比度，面板数字跟着变。`[` / `]` = 变暗 / 变亮。只影响显示。
- **Auto**：去掉饱和像素（dtype 最大值）后取整块 1 / 99.7 百分位，不用组织门槛。原来照 `label_app` 用"> 99 百分位 × 5% 才算组织"：FF6 有 7 个 GFP 块有饱和像素
  （GFP_06 占 61%），门槛到约 3300，黑电平高过中位数（GFP_09 黑 2909、中位数 2232 → 现在 380–62796；GFP_02 的 GFP2 2378 / 1546 → 468–58854）。没饱和的块不变。
- **不用科学计数法**（用户要求：任何数字都不要）：napari 状态栏 / 对比度提示用 `.3g`（1123.9 → `1.12e+03`），superqt 滑块标签放不下数字时自己换成 `7e+04`。
  `no_scientific_notation()` 启动时替换 `napari.utils.status_messages.format_float`、`napari.layers.intensity_mixin.format_float` 和 superqt `SliderLabel._format_value`
  （`plain_float`：≥ 1 至多 2 位小数，< 1 三位有效数字）。napari 自带滑块也一起改了；标签宽度按格式化后的数字算，65535 完整显示（真实窗口截图确认）。
- **画框和快捷键**（用户定）：
  - `z` / `x` = 画 neuron / glia 框，只能拖动；单击不生成框（napari 留下的 < 6 px 框直接删掉）。再按同一个键取消画框，回到选择模式（可移动 / 改大小）。画框模式换块后保留。
  - **右键单击**框 = neuron ↔ glia（当前层、鼠标下最小的框；拖动不算；画框模式下也能用）。去掉了 `n` / `g` 和 Esc 停止。
  - **Return** = 标为 reviewed 并到下一块（已跳过的块不改状态；blind 块标 reviewed 后能看 pipeline 框）。
  - napari 默认的 z（平移模式）被占用：按住空格平移，或 `6` / `s` 切平移 / 选择模式。面板显示是否在画、画哪一类；从 napari 工具栏切模式面板也跟着变。
  - 修了单击丢框时 features 行数比图层少一行的问题（等 napari 画完再重建图层）。
- 测试：`test_validation_gt3d` 17 个通过。在 FF6 两块（GFP 带 GFP2、RFP）的副本上测过：图层数（重叠 5、并排 8、切回 5）、电平 / gamma / 自动 / 全范围 / 变亮、napari 控件同步、
  换块保留电平、GFP2 组在 RFP 块隐藏、GT 副本同步；用真实 Qt 鼠标 / 键盘事件测过 z 拖框、单击不加框、z 取消、右键改类别（含画框模式下）、x 画 glia、Return 标 reviewed 并换块、重载后框都在。
  `review_app.py` 不在任何 hash 列表里。
- **快捷键失灵（用户：画了两个框、调了对比度后快捷键没反应）**：napari 的快捷键只有画布有键盘焦点时才生效。点到滑块上方 / 两端的数字（superqt 的数字输入框）后，焦点留在输入框，
  `z` / `x` 被输进去；再点图像焦点也不回来。更糟的是：在数字框里输入后按 Return，这个 Return 还会传给 napari，触发"标为 reviewed 并到下一块"（在副本上复现：块被标 reviewed 并换块）。
  用户的 FF6 session 没受影响（GFP_02 仍是 in_progress、5 个框）。修正（`_keep_keys_on_canvas`）：在图像上按鼠标就把焦点给画布；焦点落到面板里除输入框以外的控件（按钮、滑块、列表）时马上还给画布；
  数字框里的 Return 不再触发 reviewed。快捷键也绑到每个图层上（以前只绑在 GT 层和 viewer，别的图层被选中时 napari 自带的 z / x 会优先）。
- 面板加两个按钮 **Draw neuron (z)** / **Draw glia (x)**（可按下的开关，和快捷键同步，再点一次取消）。面板快捷键说明删掉 u / c / v / , . / e 几行（按键本身还在）。
- 测试：在副本上用真实 Qt 事件测过：点滑块、输入数字 + Return（电平变了、块没被标 reviewed、没换块）、点数字后再点图像、点 Auto、选中其他 4 个图层时 z 都有效；两个按钮和快捷键同步；画布上 Return 正常换块。
  `test_validation_gt3d` 17 个通过。
- **未完成的块下次接着画**（用户要求）：本来每次修改、离开块、关窗口都会存 `gt_cells.csv` / `review.json`，块保持 in_progress，直到标 reviewed（Return 或按钮）。
  但打开时是到列表里**第一个**没完成的块，不一定是上次在画的。现在 `_resume_index()` 打开 `review.json` 的 `updated` 最新的未完成块（没有则第一个未完成块，全完成则第一块）。
  面板加按钮 **Save now (block stays unfinished)**（只保存、不改状态）和一行"Saved 时间, N boxes"。没绑 Ctrl+S（napari 自己用它开保存对话框）。
  测试：副本上用真实事件：Return 完成第 1 块 → 第 2 块画 1 框 → Save now（仍 in_progress）→ 再画 1 框不点保存 → 关窗口；重开直接到第 2 块、2 个框都在；回到已完成的块再关，重开仍到未完成的块。
- **面板按钮点了没反应（用户：标完一块点 "Mark reviewed and go to next" 没成功）**：上面的焦点修正在鼠标按下按钮时就把焦点还给画布；Qt 的按钮按下时失去焦点会取消这次点击
  （`down` 被清掉，松开不发 `clicked`），所以面板里所有按钮（Mark reviewed / Save now / Skip / Reset / Draw / Auto 等）都点不动，Return 键正常。之前的测试按下和松开连着发，没暴露。
  修正：鼠标按着时不抢焦点，松开后（点击已完成）再还给画布。测试：按下和松开之间隔 150 ms 的真实 Qt 事件：旧代码按钮 `down` 变 False、块仍 in_progress；新代码 Draw neuron 打开、
  Mark reviewed 标好并换块，焦点回到画布。框每次修改都已存盘，没点成的块只是状态仍是 in_progress。`test_validation_gt3d` 17 个通过。

### 2027-01-01 3D GT 标注界面：计分框按层变色
- `review_app.py`：计分深度内的层，计分框为绿色细线；计分深度外（OUTSIDE，上下各 3 层）为黄色粗线（宽 4），并排模式的副本同步变色。图例文字同步更新，并写明"每个细胞标在它的中心层，哪怕那层在计分深度外"。
- 评分规则不变（中心落在计分框内、且中心层在计分深度内才计分）。FF6 已标的 GFP_02 / GFP_03：66 / 28 个框里有 17 / 5 个在边界层 3 或 14，外面 3 层一个都没有（按均匀分布，GFP_02 应约 11 个），说明有些中心在计分深度外的细胞被标在了边界层，会被算进计分（pipeline 没检出就成了多出来的 FN）。xy 方向压线的框没问题：按框中心判定，画完整细胞即可。
- 测试：`test_validation_gt3d` 17 个通过；在 GFP_02 副本上用隐藏窗口测过层 2 / 3 / 14 / 15 的颜色和线宽。
- 同日：面板加按钮 "Uncertain on selected boxes (u)"；u / 按钮在没选中框时不再没反应，状态栏提示先按 s 再点框，切换后显示哪个框变成了什么。帮助文字加上 u。隐藏窗口测过（没选中、选中切换两次、存盘），`test_validation_gt3d` 17 个通过。

### 2027-01-01 3D GT 评分：z 方向改为"按露出"（默认），保留"按中心"对照
- 原因：用户把计分深度里露出的每个细胞都标在深度内的层上，包括中心在外面层、只在边界层露出边缘的细胞。按中心计分会把这些细胞算进 GT，pipeline 检不到就成了多出来的 FN。
- `common.py`：`score_block(..., z_rule="exposed")`。xy 仍按框中心。exposed：GT 框所在层在深度内即计分；track 有任一层（有 `pred_members` 时逐层看，没有时看 z 范围）在深度内即计分；配对的两边有一边计分，这一对就计分；不再用 `at_z_edge` 例外。`z_rule="center"` 与旧规则完全相同。新函数 `inside_xy`、`track_exposed`、`scored_track`。
- `confusion.py`：`--z-rule exposed|center`（默认 exposed），另一规则也算一遍，写 `z_rule_comparison.csv`（每个 scope 的 TP/FP/FN/P/R/F1），`summary.json` 记 `z_rule`。面板上"in scoring box … pipeline tracks"按 exposed 计数；图例改成"中心 (x, y) 在框内、且在深度任一层露出的细胞计分；画在绿色层"。`u` 只用于真正判断不了的细胞。
- 测试：`test_validation_gt3d` 18 个通过（新增 `test_exposed_rule`，`at_z_edge` 测试改用 center，并检查 exposed 下三个都计分；CLI 检查对照表）。`test_checkpoint_code_lists` 通过（validation 不在 hash 列表里）。
- FF6 已完成的 2 块（GFP_02、GFP_03）：exposed TP 45 / FP 3 / FN 54（P 0.94，R 0.45）；center TP 43 / FP 3 / FN 54。FN 几乎都在 GFP_02：GT 66、track 33、FN 53（neuron 48），其中 42 个 15 px 内没有任何 track，框多在 14–23 px，是 train6 真的漏检，不是规则或匹配的问题。GFP_03：GT 30、track 53、FN 1。

### 2027-01-01 3D GT 标注界面：打开停在计分深度首层；删帮助文字和对比度按钮
- 新块打开时停在计分深度的第一层（`inner.z0`，FF6 为层 3），不再停在中间层。
- 删掉面板里的快捷键说明（`HELP`）和对比度面板的 Darker / Brighter / Auto / Full range 四个按钮（`[` / `]` 快捷键和"每块自动对比度"保留；删掉不再用的 `ContrastControl.full`）。块列表拿走面板剩下的高度，最小高度能放下全部块（最多 20 行，不用滚动）。快捷键说明仍在模块 docstring 里。
- 测试：`test_validation_gt3d` 18 个通过；隐藏窗口在 FF6 副本和真实 session（存盘函数打桩，不写文件）上看过：起始层 3、四个按钮和帮助文字都没了、20 个块的列表高 366 px 全部显示。
- 同日修正：用户反映 Skip block 按钮不见了。原因是块列表的最小高度（放下全部 20 行）加上面板其余部分，比右侧 dock 分到的高度还高，底部的按钮被截掉。改为：块列表最小 8 行，有多余高度时再拉长；Ground truth 面板放进滚动区，窗口矮时滚动而不截掉按钮；Contrast 面板高度限制在控件本身（`QSizePolicy.Maximum`），右侧多余的高度都给 Ground truth。隐藏窗口测过窗口高 700 / 900 / 1400 / 2000：Contrast 固定 406 px，Ground truth 240 / 440 / 600 / 1540 px，块列表 192 / 192 / 192 / 1125 px，矮时可滚动。
- 同日：面板加按钮 "No tissue in box (reviewed, 0 cells)"（用户选的方案，没有做成 skip 理由）：计分框里没有组织（切片边缘、切片外）的块标为 reviewed、0 个细胞，`review.json` 记 `note: "no tissue"`，照常计分，pipeline 在这里的检出算 FP；再按一次撤销（回到 in_progress）。块里已有框时先确认再删。块列表和信息栏显示这个 note；Mark NOT reviewed / Skip / Reset 会清掉它。skip 对话框提示没有组织时用这个按钮。`confusion.py` 的 per_block.csv 加 `note` 列。副本上测过（拒绝、确认、撤销、再标；confusion 计分、note 列），`test_validation_gt3d` 18 个通过。
- 同日：skip 理由加 "location: section edge / outside the tissue, left out of scoring"。现在三种情况：有组织、没细胞 → 不画框，直接 Mark reviewed（纯阴性，计分）；没组织但要保留 → No tissue 按钮（计分）；觉得没必要保留 → Skip 选 location（不计分，块里的 pipeline 检出也不算）。GFP_08/09/10 由用户在界面里自己改，不批量改文件。
- 同日：按用户意见去掉 No tissue 按钮和 `note`（含 per_block.csv 的 note 列）。没组织但想保留的块，和有组织没细胞的一样，不画框直接 Mark reviewed（计分）；不想保留的用 Skip 选 location（不计分）。skip 对话框文字同步改了。`test_validation_gt3d` 18 个通过。

### 2027-01-01 3D GT：另外 6 个样本抽块 + 样本列表界面；3 模型对比小 pipeline；patch 半截框规则

- **抽块**（`sample_blocks.py` 未改抽法，seed 20270101，每样本每通道 10 块）：结果在 `X:/Fengyi/TSC/validation/gt3d_eval/<样本>`，日志在 `_logs/`。
  TSC_FW2 / TSC_FW7 / TSC12q 用 `DeMBA_P5_narrow_patch_fix` 配准（CTXpl 去掉 507 / 151 / 1016，皮层 70%）；EGFR_DT47 / EGFR_FF_28T1 / EGFR_FW_66T4 没有配准，不分区。
  `gt3d_eval/sessions.txt` 把留在原处的 `gt3d_pilot_FF6` 也列进来。
- **样本列表**（`review_app.py`）：`python -m src.validation.review_app X:/Fengyi/TSC/validation/gt3d_eval` 先列出每个样本的块：完成 / 进行中 / 跳过 / 未开始、各通道完成数、已完成块的框数、最后修改时间；
  双击进入，关掉标注窗口回到列表（数字刷新）。给单个 session 目录时照旧直接打开。`common.find_sessions`、`session_progress`。
- **修 bug：GT 框重复 id**。重新打开块时下一个 id 取"框数 + 1"，删过框后会和已有 id 重复（FF6 GFP_02 有两个 `a77`，都是 neuron，类别没受影响；
  再次保存时第二个会拿第一个的类别）。现在取已用最大编号 + 1，打开块时把已存的重复 id 改名（`next_cell_number`、`unique_cell_ids`）。评分按行，不受影响。
- **3 模型对比小 pipeline**（`src/validation/model_eval.py`，用户定：不从全样本结果里取，单独跑）：只在 GT 块里做 2D 检测 → [半截框规则] → tile 内按类 NMS → 双曝光融合（channel 的 `fusion_iou_thresh`）→ Stage 3 z-linker（config 的 soma 设置）。
  不做 2.25 / 2.75 过滤和拼接（块在 tile core 里）。track 的挑选和评分与 session 自带的 pipeline track 完全相同，存的 pipeline track 一起算作 `pipeline`。
  - `detect`（GPU，`scripts/model_eval_detect.slurm`，不进 git）：整 tile 切片、只跑和块（+64 px）相交的 patch，块的层 ±7；低阈值 0.05 跑一次，存 NMS 前的全部框；阈值之后离线加（> t，和 ultralytics 一样；每 patch 300 框上限会检查）。
  - `score`（CPU）：模型 × 半截框规则开/关 × 阈值；输出 metrics（bootstrap CI + 加权估计）、`paired_vs_reference.csv`（同一批重抽块的配对差值）、`patch_overlap.csv`（patch 重叠带内 / 外）、`cut_boxes.csv`、`outcomes.csv`、`pr_curves.png`。
  - worker 的 YOLO 滑窗抽成 `src/core/yolo_slice.py`（worker 和小 pipeline 共用，输出不变）；`sample_blocks` 抽出 `summarize_tracks`、`select_block_tracks`；`confusion.collect` 加 `pred_loader`。
- **半截框规则**（`src/core/patch_cut_nms.py`，还没接进 worker）：在 tile 内 NMS 之前，每层所有类别一起：框贴自己 patch 的内边（±2 px，tile 边不算）= 半截框。
  另一个完整框同时满足：盖住半截框 > 70%；在每条被切的边上越过切线 ≥ 3 px；其余边对齐（误差 ≤ max(3 px, 完整框该方向尺寸 × 0.2)）→ 同一细胞，删半截框（不比分数）；
  多个完整框取对齐误差最小的。类别可以不同，glia 优先（删掉 glia 半截框时完整框改 glia）。找不到完整框的半截框保留。不用 IoU（两框大小不同）。
- **FF6 实测（不用 GPU）**：用 FF6 已存的 train6 候选框（`1_2d_raw/*_candidates.csv`，conf 0.15）当 detect 输出跑 score，20 块：
  | | TP | FP | FN | P | R |
  |---|---|---|---|---|---|
  | 存的 pipeline track | 164 | 25 | 126 | 0.868 | 0.566 |
  | 小 pipeline 0.15，规则关 | 181 | 60 | 109 | 0.751 | 0.624 |
  | 小 pipeline 0.15，规则开 | 181 | 45 | 109 | 0.801 | 0.624 |
  pipeline 的 164 个 TP 小 pipeline 全部也是 TP（多出的 TP / FP 来自没做的过滤）。规则删掉 GFP 691 / RFP 332 个框，少的 15 个 FP 全在 patch 重叠带里，TP 不变。
- 测试：新增 `test_patch_cut_nms.py`（8）、`test_model_eval.py`（6：滑窗 patch / region、样本列表和进度、id、端到端 score）；`test_validation_gt3d`（18）、`test_checkpoint_code_lists`、`test_patch_fragments`、`test_narrow_patch_fix` 通过。
- 下一步：HPC 提交 `model_eval_detect.slurm`（现在只有 FF6 的 20 块已审；其他样本标完后再提交一次，只补新块）；标其他样本；看 score 结果定模型和阈值；半截框规则接进 worker。

<!-- # PDB_preprocess -->

# PDB_preprocess: PDB 数据处理流水线详细文档

> 基于 `full_processes.sh` 脚本的执行顺序，对各步骤的数据处理逻辑、过滤机制及其可靠性进行详细分析。

---

## 流水线总览

```mermaid
graph TD
    A[Step 1: build_fas_files.py<br/>构建 FASTA 文件] --> B[Step 2: build_seq_clsts.py<br/>序列聚类]
    B --> C[Step 3: build_hdf5_files_ic.py<br/>构建 HDF5 + 索引文件]
    C --> D[Step 4: fix_tsv_cluster_ids.py<br/>修正聚类 ID]
    D --> E[Step 5: build_subsets.py<br/>训练/验证集划分]
    E --> F[Step 6: merge_splits.py<br/>合并拆分文件]
```

---

## Step 1: 构建 FASTA 文件 (`build_fas_files.py`)

### 功能概述
从 PDB SeqRes 文件中解析蛋白质氨基酸序列，经过过滤后输出单体 (monomer) 和多聚体 (multimer) 的 FASTA 文件，同时生成序列去重的 ID 映射文件。

### 输入
- PDB SeqRes 文件（支持 `.gz` 和 `.fasta` / `.txt` 格式）

### 输出
- `fasta.files.mono/` — 单体 FASTA 文件（每个唯一序列一个文件）
- `fasta.files.mult/` — 多聚体 FASTA 文件（每个 PDB ID 一个文件）
- `id_mapping.txt` — 序列去重映射（`原始ID → 代表ID`）
- `prot_ids_mono.txt` — 单体代表序列 ID 列表
- `prot_ids_mult.txt` — 多聚体 PDB ID 列表

### 数据过滤机制

#### 过滤 1：非蛋白质链过滤（主动筛选）
- **位置**：`parse_seqres_file()` 函数
- **逻辑**：解析 SeqRes 文件头行 `>PDB_CHAIN mol:TYPE ...`，仅保留 `mol:protein` 类型的条目，跳过 DNA/RNA 等非蛋白质链。
- **可靠性**：✅ **高**。PDB SeqRes 文件的 `mol:` 字段是标准格式，解析逻辑可靠。

#### 过滤 2：格式异常行跳过（被动跳过）
- **位置**：`parse_seqres_file()` 函数
- **逻辑**：
  - 头行中不包含 `_` 分隔符的 ID → 跳过（`pdb_id = None`）
  - 头行中缺少 `mol:` 字段 → 跳过
- **可靠性**：⚠️ **中等**。依赖 PDB 标准格式，极少数非标准条目可能被静默跳过，但不影响主流数据。

#### 过滤 3：短序列过滤（主动筛选）
- **位置**：`filter_data()` 函数
- **条件**：`len(aa_seq) < 4`（序列长度小于 4 个残基）
- **可靠性**：✅ **高**。极短肽段不具备折叠结构意义，过滤合理。

#### 过滤 4：非标准氨基酸过滤（主动筛选）
- **位置**：`filter_data()` 函数
- **条件**：序列中包含 20 种标准氨基酸以外的字符（如 `X`、`U` 等）
- **可靠性**：✅ **高**。确保后续处理只涉及标准残基，但会丢失含硒代蛋氨酸 (Sec/U) 等特殊残基的链。

#### 过滤 5：单一氨基酸过占比过滤（主动筛选）
- **位置**：`filter_data()` 函数
- **条件**：任意一种氨基酸占序列总长度超过 50%
- **可靠性**：✅ **高**。低复杂度序列（如多聚 Ala/Gly）通常代表人工构建体或低质量结构。

#### 过滤 6：序列去重（主动筛选）
- **位置**：`build_fas_files()` 函数
- **逻辑**：构建序列→蛋白ID的反向映射（`aa_seq_dict_inv`），相同序列的多个链只保留字母序最小的 ID 作为代表。
- **可靠性**：✅ **高**。精确序列匹配去重，不存在误判。

---

## Step 2: 序列聚类 (`build_seq_clsts.py`)

### 功能概述
使用 MMseqs2（或可选 CD-HIT）对单体序列进行聚类，生成聚类映射文件。

### 输入
- `fasta.files.mono/` — Step 1 产出的单体 FASTA 文件
- `prot_ids_mono.txt` — 单体 ID 列表

### 输出
- `prot_clsts_mono_mmseqs2.txt` — 聚类结果（每行：`代表序列 成员1 成员2 ...`）

### 聚类参数
- **MMseqs2**：`--min-seq-id 0.4 -c 0.8 --cov-mode 1`（40% 序列一致性，80% 覆盖率）
- **CD-HIT**：`-c 0.4 -n 2 -T 0`（40% 序列一致性）

### 数据过滤机制

#### 过滤 1：FASTA 文件缺失跳过（被动跳过）
- **位置**：`main()` 中合并 FASTA 阶段
- **逻辑**：`prot_ids_mono.txt` 中列出的 ID 若找不到对应 `.fasta` 文件，打印 Warning 并跳过。
- **可靠性**：⚠️ **中等**。正常流程中不应出现缺失，若出现说明 Step 1 存在问题。

#### 过滤 2：MMseqs2 内部序列丢弃（被动跳过）
- **位置**：`build_seq_clsts_mmseqs2()` 函数
- **逻辑**：MMseqs2 会静默丢弃过短（<~10aa）、低复杂度、或不满足覆盖率阈值的序列。这些序列不会出现在聚类输出中。
- **处理方式**：代码检测到未被覆盖的序列后，仅发出 WARNING 日志，**不会将其作为单例簇添加**。
- **可靠性**：⚠️ **中等偏高**。代码注释说明这些序列在后续 `build_hdf5_files_ic.py` 中也会因原子数不足被过滤，因此丢弃不影响最终结果。但如果有边缘长度的合法序列被 MMseqs2 丢弃，则会缺少聚类信息。

#### 过滤 3：CD-HIT 无代表聚类跳过（被动跳过）
- **位置**：`build_seq_clsts_cdhit()` 函数
- **逻辑**：若解析 `.clstr` 文件时某个聚类未能识别到代表序列（标记 `*`），则跳过该聚类。
- **可靠性**：⚠️ **中等**。正常情况下不应出现，仅在 CD-HIT 输出格式异常时发生。

---

## Step 3: 构建 HDF5 文件 (`build_hdf5_files_ic.py`)

### 功能概述
这是流水线中最核心、过滤逻辑最复杂的步骤。遍历所有 mmCIF 结构文件，解析 3D 坐标数据，进行多层级过滤后写入 HDF5 文件，同时产出 `indices.csv`、`interface_residues.tsv`、`monomer_chains.tsv`、`monomer_chains_all.tsv` 等索引文件。

### 输入
- `mmcif_files/` — 原始 mmCIF 结构文件
- `fasta.files.mult/` — Step 1 产出的多聚体 FASTA
- `id_mapping.txt` — Step 1 产出的 ID 映射（用于序列→聚类代表的查找）

### 输出
- `hdf5.files/` — HDF5 结构数据文件
- `indices.csv` — 所有链和界面的索引（含聚类 ID、分辨率等元信息）
- `interface_residues.tsv` — 界面残基详情
- `monomer_chains.tsv` — 仅含不参与任何界面的单体链
- `monomer_chains_all.tsv` — 所有有效链（含参与界面的链）
- `h2p_mapping.txt` — HDF5 文件名 → PDB ID 映射

### 数据过滤机制（按代码执行顺序）

#### 过滤 1：FASTA 文件缺失跳过（被动跳过）
- **位置**：`build_hdf5_file()` 函数
- **逻辑**：每个 mmCIF 对应的多聚体 FASTA 文件不存在时跳过该 PDB。
- **可靠性**：✅ **高**。若 FASTA 不存在，说明该 PDB 在 Step 1 中被过滤，属于合理级联。

#### 过滤 2：mmCIF 解析失败跳过（被动跳过）
- **位置**：`build_hdf5_file()` 中 `parser.load()` 返回错误
- **逻辑**：mmCIF 文件格式错误或解析器不支持的格式 → 跳过。
- **可靠性**：⚠️ **中等**。依赖 `mmCIFParser` 的实现质量。解析失败的原因不透明，可能丢失少量合法结构。

#### 过滤 3：Assembly 有效性过滤（主动筛选）
- **位置**：`is_valid_assembly()` 函数
- **逻辑**：检查 `assembly_details` 元数据，如果包含 `crystal` 或 `asymmetric` 且不包含 `biological` / `assembly`，则认为是晶格堆积而非生物学组装体，跳过。
- **可靠性**：⚠️ **中等偏低**。基于字符串关键词的启发式判断，可能产生假阳性（误过滤合法结构）或假阴性（漏过非生物学组装体）。不过 `assembly_details` 为空时默认通过，降低了假阳性风险。

#### 过滤 4：链级序列匹配检查（主动筛选 + 被动跳过）
- **位置**：`build_hdf5_file()` 中逐链检查
- **逻辑**：
  - **不在 FASTA 中的链** → 跳过（该链在 Step 1 中被过滤或为非蛋白链）
  - **序列不匹配** → 跳过（CIF 序列与 FASTA 序列不一致，允许 CIF 中的 `X` 匹配 FASTA 中的任意字符）
  - **有效原子数过少**（`< 20`）→ 跳过（结构信息太少）
- **可靠性**：✅ **高**。确保结构数据与序列数据一致性的核心校验。

#### 过滤 5：链完整性过滤（主动筛选）
- **位置**：`build_hdf5_file()` 中 `completeness < 0.5` 检查
- **逻辑**：计算有效 CA 原子数 / 序列长度，若低于 50% 则跳过该链。
- **可靠性**：✅ **高**。完整性过低的链缺乏足够的 3D 坐标信息，排除合理。

#### 过滤 6：链数量截断过滤（主动筛选）
- **位置**：`filter_chains()` 函数
- **逻辑**：当链数 > 20 时，以全局 CA 中心为参考点，按各链到中心的最近距离排序，选取最近的 20 条链；若总 token 数 < 5120，继续添加更远的链直到达到 5120 tokens。
- **可靠性**：⚠️ **中等**。对于大型复合物（如核糖体），此过滤可能丢弃外围但生物学上重要的链。阈值 20/5120 是经验值。

#### 过滤 7：CA 断裂链过滤（主动筛选）
- **位置**：`filter_ca_break_chains()` 函数
- **逻辑**：检查每条链中**序列相邻**的已解析 CA 原子之间的距离，若存在距离 > 10.0 Å 的情况，视为结构不连续（断裂），移除该链。
- **可靠性**：✅ **高**。正常肽键 CA-CA 距离约 3.8 Å，10 Å 阈值非常宽松，超过此值几乎必定是结构错误或严重缺失。

#### 过滤 8：链间碰撞过滤（主动筛选）
- **位置**：`filter_clashing_chains()` 函数
- **逻辑**：迭代检测链间原子碰撞（距离 < 1.7 Å），若某链超过 30% 的原子与其他链发生碰撞，则移除碰撞程度最严重的链。迭代进行直到无碰撞链。
- **可靠性**：✅ **高**。1.7 Å 远小于正常非键接触距离（~3.4 Å），30% 的阈值也很宽松，仅移除严重结构错误。

#### 过滤 9：聚类映射缺失跳过（被动跳过）
- **位置**：`build_hdf5_file()` 中 `GLOBAL_ID_MAPPING.get(mapping_key)` 返回 `None`
- **逻辑**：链的 `{pdb_id}_{chain_id}` 在 `id_mapping.txt` 中找不到对应的聚类代表 → 跳过该链。若整个 PDB 的所有链都无映射 → 跳过整个 PDB。
- **可靠性**：⚠️ **中等**。可能由 Step 1/Step 2 的级联过滤导致。若 ID 格式不一致（如作者链 ID vs. 标签链 ID），可能导致不必要的丢弃。
**NOTE**: 当使用`id_mapping.txt`时，仅对相同序列的进行过滤，并不是对根据序列相似性的Clustering进行过滤。

#### 过滤 10：PDB 无有效链跳过（被动跳过）
- **位置**：`build_hdf5_file()` 中多处 `len(chain_ids) == 0` 检查
- **逻辑**：经过上述所有过滤后若无剩余有效链，跳过该 PDB。
- **可靠性**：✅ **高**。是前序过滤的自然结果。

### 界面检测逻辑

#### 界面残基提取
- **位置**：`get_interfaces_and_residues()` 函数
- **逻辑**：
  1. 提取每条链的所有有效重原子坐标，构建 cKDTree
  2. 先用 bounding box 快速排除不可能有接触的链对
  3. 用 `query_ball_tree(r=cutoff)` 查找 cutoff 范围内（默认 5.0 Å）的原子对
  4. 从接触原子对反推出界面残基
- **可靠性**：✅ **高**。cKDTree 空间查询精确可靠，bounding box 预过滤仅做加速不影响正确性。

#### 单体 vs 界面链分类
- 参与至少一个界面的链 → 仅写入 `monomer_chains_all.tsv`
- 不参与任何界面的链 → 同时写入 `monomer_chains.tsv` 和 `monomer_chains_all.tsv`

---

## Step 4: 修正聚类 ID (`fix_tsv_cluster_ids.py`)

### 功能概述
修正 Step 3 产出文件中可能存在的伪聚类 ID（即 `{pdb_id}_{chain_id}` 而非实际聚类代表），使用 MMseqs2 的聚类映射文件 `prot_clsts_mono_mmseqs2.txt` 替换为正确的聚类代表 ID，并重新计算 weight 列。

### 输入
- `prot_clsts_mono_mmseqs2.txt` — MMseqs2 聚类映射
- `interface_residues.tsv`、`monomer_chains.tsv`、`monomer_chains_all.tsv`、`indices.csv`

### 输出
- `interface_residues_fixed.tsv`、`monomer_chains_fixed.tsv`、`monomer_chains_all_fixed.tsv`、`indices_fixed.csv`

### 数据过滤机制

#### 过滤 1：映射缺失行移除（被动跳过）
- **位置**：各 `fix_*` 函数中
- **逻辑**：
  - **Interface TSV**：`{pdb_id}_{chain_1_id}` 或 `{pdb_id}_{chain_2_id}` 在映射中不存在 → 移除该行
  - **Monomer TSV**：`{pdb_id}_{chain_1_id}` 在映射中不存在 → 移除该行
  - **Indices CSV**：同上逻辑
- **可靠性**：⚠️ **中等**。正常情况下不应存在大量缺失映射，若大量行被移除需检查 Step 1/2 的 ID 格式一致性。

#### 过滤 2：重复映射覆盖（被动行为）
- **位置**：`load_mapping()` 函数
- **逻辑**：若同一成员 ID 出现在多行中（映射到不同代表），后出现的映射会覆盖先前的映射，并发出 WARNING。
- **可靠性**：⚠️ **中等偏低**。正常聚类文件中不应有重复，若出现说明聚类结果有问题。覆盖行为可能导致不一致。

### Weight 计算公式
- **Interface**：`weight = 1.0 / count(sorted(cluster_1_id, cluster_2_id))`
- **Monomer**：`weight = 1.0 / count(cluster_1_id)`

---

## Step 5: 训练/验证集划分 (`build_subsets.py`)

### 功能概述
基于聚类的连通分量进行训练/验证集划分，确保同一连通分量内的所有样本不会同时出现在训练集和验证集中（防止数据泄露）。

### 输入
- `indices_fixed.csv` — Step 4 修正后的索引文件

### 输出
- `train.csv`、`valid.csv` — 训练/验证索引
- `train_monomer_chains.tsv`、`valid_monomer_chains.tsv` — 训练/验证单体链
- `train_interface_residues.tsv`、`valid_interface_residues.tsv` — 训练/验证界面残基

### 数据过滤机制

#### 过滤 1：发布日期过滤（主动筛选）
- **位置**：`filter_data()` 函数
- **条件**：`release_date <= cutoff_date`（默认 `2021-09-30`）
- **可靠性**：✅ **高**。标准的时间截断策略，确保训练数据不包含过新的结构。

#### 过滤 2：Assembly ID 有效性检查（主动筛选）
- **位置**：`filter_data()` 函数
- **条件**：`assembly_id` 不为 NaN 且不为空字符串
- **可靠性**：✅ **高**。缺少 assembly_id 的记录通常是元数据不完整的异常条目。

#### 过滤 3：聚类 ID 有效性过滤（主动筛选）
- **位置**：`filter_data()` 函数
- **逻辑**：
  - `type == 'chain'` 的记录必须有有效的 `cluster_id`
  - `type == 'interface'` 的记录必须同时有有效的 `cluster_1_id` 和 `cluster_2_id`
  - 使用 `clean_id()` 函数处理浮点格式的 ID（如 `123.0` → `123`）和 NaN
- **可靠性**：✅ **高**。缺失聚类 ID 的记录无法参与聚类级别的去泄漏划分。

#### 过滤 4：验证集低分辨率过滤（主动筛选）
- **位置**：`split_dataframe()` 函数
- **逻辑**：划入验证集组的样本中，分辨率 ≥ 3.0 Å 或 `-1.0`（NMR/缺失）的记录被丢弃（不进入训练集也不进入验证集）。
- **可靠性**：⚠️ **中等**。保证验证集质量，但被丢弃的数据完全从数据集中消失，可能减少数据量。注意：训练集组的低分辨率数据不受此过滤影响。

#### 过滤 5：验证集组代表选取（主动筛选）
- **位置**：`split_dataframe()` 函数
- **逻辑**：每个验证组只选取一个代表（interface 优先于 chain，再按分辨率升序排列）。
- **可靠性**：✅ **高**。合理的去冗余策略。

### 聚类分组逻辑
- 使用 Union-Find（并查集）将通过 interface 关联的 cluster 连接为连通分量
- 验证集按 `val_split_ratio`（默认 `0.001`）选取连通分量中较小、有高分辨率数据的组
- 分层采样确保 interface 类型在验证集中有代表性

---

## Step 6: 合并拆分文件 (`merge_splits.py`)

### 功能概述
将 Step 5 产出的训练/验证拆分的 TSV 文件合并回统一的 `merged_*.tsv` 文件。

### 输入
- `train_monomer_chains.tsv` + `valid_monomer_chains.tsv`
- `train_interface_residues.tsv` + `valid_interface_residues.tsv`

### 输出
- `merged_monomer_chains.tsv`
- `merged_interface_residues.tsv`

### 数据过滤机制

#### 过滤 1：文件缺失跳过（被动跳过）
- **位置**：`merge_split_tsvs()` 函数
- **逻辑**：若 `train_*.tsv` 或 `valid_*.tsv` 不存在，发出 WARNING 并跳过该类型。
- **可靠性**：✅ **高**。合理的容错处理。

> **注意**：此步骤不进行任何数据过滤，仅做简单的行级拼接（`pd.concat`），所有列保持不变。

---

## 过滤机制总览表

| 步骤 | 过滤类型 | 过滤条件 | 类别 | 可靠性 |
|------|---------|---------|------|-------|
| Step 1 | 非蛋白质链 | `mol:` 非 protein | 主动 | ✅ 高 |
| Step 1 | 短序列 | 长度 < 4 | 主动 | ✅ 高 |
| Step 1 | 非标准氨基酸 | 含 20 种标准 AA 以外字符 | 主动 | ✅ 高 |
| Step 1 | 低复杂度序列 | 单一 AA > 50% | 主动 | ✅ 高 |
| Step 1 | 格式异常 | 头行不含 `_` 或 `mol:` | 被动 | ⚠️ 中 |
| Step 2 | FASTA 缺失 | 文件不存在 | 被动 | ⚠️ 中 |
| Step 2 | MMseqs2 内部丢弃 | 过短/低复杂度序列 | 被动 | ⚠️ 中高 |
| Step 3 | FASTA 缺失 | 多聚体 FASTA 不存在 | 被动 | ✅ 高 |
| Step 3 | mmCIF 解析失败 | 解析器返回错误 | 被动 | ⚠️ 中 |
| Step 3 | Assembly 有效性 | 关键词启发式判断 | 主动 | ⚠️ 中低 |
| Step 3 | 序列不匹配 | CIF vs FASTA 序列不一致 | 主动 | ✅ 高 |
| Step 3 | 有效原子过少 | 有效原子 < 20 | 主动 | ✅ 高 |
| Step 3 | 链完整性 | CA 原子覆盖率 < 50% | 主动 | ✅ 高 |
| Step 3 | 链数量截断 | 超过 20 条链时按距离截取 | 主动 | ⚠️ 中 |
| Step 3 | CA 断裂 | 相邻 CA 距离 > 10 Å | 主动 | ✅ 高 |
| Step 3 | 链间碰撞 | >30% 原子距离 < 1.7 Å | 主动 | ✅ 高 |
| Step 3 | 聚类映射缺失 | 链 ID 不在映射中 | 被动 | ⚠️ 中 |
| Step 4 | 映射缺失 | 链 ID 不在聚类映射中 | 被动 | ⚠️ 中 |
| Step 4 | 重复映射覆盖 | 同一成员映射到不同代表 | 被动 | ⚠️ 中低 |
| Step 5 | 发布日期截断 | date > cutoff_date | 主动 | ✅ 高 |
| Step 5 | Assembly ID 缺失 | assembly_id 为空 | 主动 | ✅ 高 |
| Step 5 | 聚类 ID 缺失 | cluster_id 为 NaN | 主动 | ✅ 高 |
| Step 5 | 验证集低分辨率 | 分辨率 ≥ 3.0 Å 且在验证组 | 主动 | ⚠️ 中 |
| Step 6 | 文件缺失 | train/valid TSV 不存在 | 被动 | ✅ 高 |

---

## Process Log

build_fas_files:
```bash
2026-03-03 19:44:41,313 - INFO - Parsing /pdb_data/pdb_seqres_2024_12_26.fasta...
2026-03-03 19:44:41,313 - INFO - Opening file: /pdb_data/pdb_seqres_2024_12_26.fasta (Mode: Plain Text)
2026-03-03 19:44:42,859 - INFO - # of PDB IDs (pre-filtering): 224733
2026-03-03 19:44:42,879 - INFO - # of sequences (pre-filtering): 900578
2026-03-03 19:45:19,851 - INFO - # of PDB IDs (post-filtering): 222134
2026-03-03 19:45:19,868 - INFO - # of sequences (post-filtering): 879735
2026-03-03 19:45:19,868 - INFO - Building FASTA files in /pdb_data/processed_pdb_260303...
```

build_hdf5_files:
```bash
2026-03-03 19:46:00,088 - INFO - ============================================================
2026-03-03 19:46:00,088 - INFO - Build HDF5 Files — Runtime Configuration
2026-03-03 19:46:00,088 - INFO -   cif_dir             : /pdb_data/mmcif_files
2026-03-03 19:46:00,088 - INFO -   out_dir             : /pdb_data/processed_pdb_260303
2026-03-03 19:46:00,088 - INFO -   fas_dir             : /pdb_data/processed_pdb_260303/fasta.files.mult
2026-03-03 19:46:00,088 - INFO -   hdf_dir             : /pdb_data/processed_pdb_260303/hdf5.files
2026-03-03 19:46:00,088 - INFO -   map_file            : /pdb_data/processed_pdb_260303/h2p_mapping.txt
2026-03-03 19:46:00,088 - INFO -   csv_file            : /pdb_data/processed_pdb_260303/indices.csv
2026-03-03 19:46:00,088 - INFO -   interface_tsv_file  : /pdb_data/processed_pdb_260303/interface_residues.tsv
2026-03-03 19:46:00,088 - INFO -   monomer_tsv_file    : /pdb_data/processed_pdb_260303/monomer_chains.tsv
2026-03-03 19:46:00,088 - INFO -   all_monomer_tsv_file: /pdb_data/processed_pdb_260303/monomer_chains_all.tsv
2026-03-03 19:46:00,088 - INFO -   id_mapping_file     : /pdb_data/processed_pdb_260303/id_mapping.txt
2026-03-03 19:46:00,088 - INFO -   interface_cutoff    : 5.0 A
2026-03-03 19:46:00,088 - INFO -   n_threads           : 350
2026-03-03 19:46:00,088 - INFO -   n_prots_per_file    : 256
2026-03-03 19:46:00,088 - INFO -   seed                : 42
2026-03-03 19:46:00,088 - INFO - ============================================================
2026-03-03 19:46:00,088 - INFO - Loading ID mapping from /pdb_data/processed_pdb_260303/id_mapping.txt
2026-03-03 19:46:01,820 - INFO - Loaded 879735 chain-to-cluster mappings, 879735 chain clusters
2026-03-03 19:46:02,696 - INFO - Writing indices CSV to /pdb_data/processed_pdb_260303/indices.csv
2026-03-03 19:46:02,718 - INFO - Writing interface residues TSV to /pdb_data/processed_pdb_260303/interface_residues.tsv
2026-03-03 19:46:02,735 - INFO - Writing monomer chains TSV to /pdb_data/processed_pdb_260303/monomer_chains.tsv
2026-03-03 19:46:02,749 - INFO - Writing all monomer chains TSV to /pdb_data/processed_pdb_260303/monomer_chains_all.tsv

2026-03-03 20:55:19,651 - INFO - Back-filling weights for interface TSV: /pdb_data/processed_pdb_260303/interface_residues.tsv
2026-03-03 20:55:52,288 - INFO -   Interface TSV: 846058 rows, 806521 unique cluster_ids
2026-03-03 20:55:52,288 - INFO - Back-filling weights for monomer TSV: /pdb_data/processed_pdb_260303/monomer_chains.tsv
2026-03-03 20:55:54,409 - INFO -   monomer TSV: 99875 rows, 89981 unique cluster_ids
2026-03-03 20:55:54,409 - INFO - Back-filling weights for all_monomer TSV: /pdb_data/processed_pdb_260303/monomer_chains_all.tsv
2026-03-03 20:56:03,974 - INFO -   all_monomer TSV: 719214 rows, 624534 unique cluster_ids
2026-03-03 20:56:04,283 - INFO - Processing complete.
```

fix_tsv_cluster_ids:
```bash
2026-03-05 01:46:53,589 [INFO] Mapping loaded from: /pdb_data/processed_pdb_260303/prot_clsts_mono_mmseqs2.txt
2026-03-05 01:46:53,589 [INFO]   Multi-member clusters : 18475
2026-03-05 01:46:53,589 [INFO]   Singleton clusters    : 22981
2026-03-05 01:46:53,589 [INFO]   Total members mapped  : 158898
2026-03-05 01:46:53,589 [INFO]   Total clusters        : 41456
2026-03-05 01:46:53,589 [INFO] Processing interface TSV: /pdb_data/processed_pdb_260303/interface_residues.tsv
2026-03-05 01:47:03,761 [INFO]   Pass 1 done – rows: 846058, kept: 34969, skipped: 811089
2026-03-05 01:47:13,951 [INFO]   Total rows read     : 846058
2026-03-05 01:47:13,951 [INFO]   Rows kept           : 34969
2026-03-05 01:47:13,951 [INFO]   Rows removed (no map): 811089
2026-03-05 01:47:13,951 [INFO]   cluster_1_id fixed  : 33054
2026-03-05 01:47:13,951 [INFO]   cluster_2_id fixed  : 32099
2026-03-05 01:47:13,951 [INFO]   chain_1 not in map  : 686256
2026-03-05 01:47:13,952 [INFO]   chain_2 not in map  : 786746
2026-03-05 01:47:13,952 [INFO]   Unique cluster_ids  : 16434
2026-03-05 01:47:13,952 [INFO]   Output written to   : /pdb_data/processed_pdb_260303/interface_residues_fixed.tsv

2026-03-05 01:47:13,966 [INFO] Processing monomer TSV: /pdb_data/processed_pdb_260303/monomer_chains.tsv
2026-03-05 01:47:14,311 [INFO]   Pass 1 done – rows: 99875, kept: 44089, skipped: 55786
2026-03-05 01:47:14,820 [INFO]   Total rows read     : 99875
2026-03-05 01:47:14,820 [INFO]   Rows kept           : 44089
2026-03-05 01:47:14,820 [INFO]   Rows removed (no map): 55786
2026-03-05 01:47:14,820 [INFO]   cluster_1_id fixed  : 35409
2026-03-05 01:47:14,820 [INFO]   chain not in map    : 55786
2026-03-05 01:47:14,820 [INFO]   Unique cluster_ids  : 16890
2026-03-05 01:47:14,820 [INFO]   Output written to   : /pdb_data/processed_pdb_260303/monomer_chains_fixed.tsv
```
build_subsets:
```bash
2026-03-05 01:47:30,745 - INFO - Loading monomer data from /pdb_data/processed_pdb_260303/monomer_chains_fixed.tsv...
2026-03-05 01:47:30,905 - INFO -   Loaded 44089 monomer records.
2026-03-05 01:47:30,905 - INFO - Loading interface data from /pdb_data/processed_pdb_260303/interface_residues_fixed.tsv...
2026-03-05 01:47:31,693 - INFO -   Loaded 34969 interface records.
2026-03-05 01:47:31,707 - INFO - Total combined records: 79058
2026-03-05 01:47:31,712 - INFO - Total records: 79058
2026-03-05 01:47:31,712 - INFO - Filtering by date <= 2021-09-30...
2026-03-05 01:47:31,815 - INFO - Normalizing Cluster IDs...
2026-03-05 01:47:32,502 - INFO - Records after filtering: 62231
2026-03-05 01:47:32,561 - INFO - Building connected components from interfaces...
2026-03-05 01:47:33,975 - INFO - Total connected groups: 14554
2026-03-05 01:47:36,035 - INFO - Groups with high-res (<3.0A): 13998
2026-03-05 01:47:36,035 - INFO -   - Chain-only groups: 12134
2026-03-05 01:47:36,035 - INFO -   - Interface-containing groups: 1864
2026-03-05 01:47:36,037 - INFO - Target validation groups: 145 (Ratio: 0.01)
2026-03-05 01:47:36,037 - INFO - Selected 145 groups.
2026-03-05 01:47:36,037 - INFO -   - Chain-only: 126 (Size range: 1-1)
2026-03-05 01:47:36,037 - INFO -   - With-Interface: 19 (Size range: 1-1)
2026-03-05 01:47:39,478 - INFO - Split complete.
2026-03-05 01:47:39,478 - INFO - Train records: 62086
2026-03-05 01:47:39,478 - INFO - Valid records: 145
```

merge_subsets:
```bash
2026-03-05 01:47:45,858 - INFO - === CONFIGURATION - ABOVE ===
2026-03-05 01:47:45,858 - INFO - Reading /pdb_data/processed_pdb_260303/train_monomer_chains.tsv...
2026-03-05 01:47:46,013 - INFO -   train_monomer_chains.tsv: 38588 rows
2026-03-05 01:47:46,013 - INFO - Reading /pdb_data/processed_pdb_260303/valid_monomer_chains.tsv...
2026-03-05 01:47:46,016 - INFO -   valid_monomer_chains.tsv: 126 rows
2026-03-05 01:47:46,020 - INFO -   Merged total: 38714 rows
2026-03-05 01:47:46,020 - INFO -   Recomputing weight for merged monomer_chains...
2026-03-05 01:47:46,170 - INFO -   Recomputed weight for 38714 rows, 15210 unique cluster_ids.
2026-03-05 01:47:46,493 - INFO -   Saved -> /pdb_data/processed_pdb_260303/merged_monomer_chains.tsv
2026-03-05 01:47:46,494 - INFO - Reading /pdb_data/processed_pdb_260303/train_interface_residues.tsv...
2026-03-05 01:47:46,758 - INFO -   train_interface_residues.tsv: 23498 rows
2026-03-05 01:47:46,758 - INFO - Reading /pdb_data/processed_pdb_260303/valid_interface_residues.tsv...
2026-03-05 01:47:46,761 - INFO -   valid_interface_residues.tsv: 19 rows
2026-03-05 01:47:46,769 - INFO -   Merged total: 23517 rows
2026-03-05 01:47:46,769 - INFO -   Recomputing weight for merged interface_residues...
2026-03-05 01:47:46,861 - INFO -   Recomputed weight for 23517 rows, 11685 unique cluster_ids.
2026-03-05 01:47:47,360 - INFO -   Saved -> /pdb_data/processed_pdb_260303/merged_interface_residues.tsv
```

<!-- ## 关键风险点与建议

### 1. Assembly 有效性判断（Step 3）
当前使用关键词启发式（`crystal`、`asymmetric`、`biological`），可能误判。建议增加对 `_pdbx_struct_assembly.oligomeric_details` 字段的解析，或直接使用 PDB 提供的生物学组装体标注。

### 2. 链 ID 格式一致性（Step 3 / Step 4）
`build_hdf5_files_ic.py` 使用的链 ID（author chain ID）可能与 `id_mapping.txt` 中使用的链 ID 格式不一致，导致合法链被跳过。建议在流水线初始阶段统一 ID 格式。

### 3. 链数量截断（Step 3）
对超大复合物的 20 链 + 5120 token 硬限制可能丢弃生物学上重要的外围链。如果下游任务涉及大型复合物分析，建议放宽此限制或采用分区策略。

### 4. 验证集数据丢弃（Step 5）
被分配到验证组但分辨率不够的数据会被完全丢弃（既不在训练集也不在验证集），导致数据浪费。建议考虑将其回退到训练集。

### 5. MMseqs2 序列丢弃（Step 2）
被 MMseqs2 静默丢弃的序列没有聚类 ID，在后续步骤中会级联被跳过。虽然代码注释认为这些序列在 HDF5 构建阶段也会被过滤，但建议在日志中明确统计被丢弃的数量以便监控。 -->

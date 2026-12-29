# Qwen4 35B-A3B 4-bit PLE 独立加载计划

状态：已实现（T1–T6 完成；提取实测通过；全部改动 TU 本地 MSVC/nvcc 编译通过；待 CI 构建与 GPU/服务实测）
日期：2026-12-30
目标运行环境：Windows x64，2× Tesla V100-SXM2 16 GB（sm_70），CUDA 12.8，NInfer v0.4.2
当前服务：`F:/models/ninfer/model-bf16-fc32-index-mtp1208.ninfer`，TP2，200K RAM-KV，CPU Vision，qwen4-35b-a3b / `nvfp4-w8g128-n8k16-w13k32-mtp-w2k4-hcx-w16-draft-fc32`

## 1. 目标

把 PLE（per-layer n-gram embedding）表从当前 FP8 19.07 GiB 降为 IQ4_NL 4-bit 10.73 GiB，节省主机 pinned 内存 8.34 GiB，并保持主模型文件不动、可 A/B 切换。

三项能力：

1. ninfer 支持量化后的 PLE 表（IQ4_NL 4-bit 解码）。
2. 从本地已有 Q4 GGUF 提取 4-bit PLE，生成独立的 override `.ninfer` 文件。
3. ninfer 增加 `--ple-table PATH`，加载 override 表并跳过主 artifact 里的原 PLE 表。

## 2. 事实与依据

### 2.1 当前服务内存（2026-12-30 实测）

| 指标 | 数值 |
|---|---:|
| `infer-serve.exe` PID 10492 Private Bytes | 27.10–27.78 GiB |
| 峰值工作集 | 25.48 GiB |
| Commit 峰值 | 31.73 GiB |
| GPU 显存 | 15,902 + 15,896 MiB ≈ 31.05 GiB（两卡基本占满） |
| PLE pinned host（MappedHost） | 19.07 GiB |

PLE 表组成（当前 artifact 实测）：

- `native/model/language_model/layers/1/ple/ple_embedding/ngram_embedding/shard_0..127/weight`
- 每个对象：shape `[1250028, 128]`，format `FP8_E4M3FN`，layout `contiguous-le-v1`，bytes `160003584`
- 合计 `128 × 160,003,584 = 20,480,458,752 B = 19.07 GiB`
- `ngram_embedding/weight_scale` FP32 = `0.005126953125`，`448 × weight_scale = 2.296875`，即官方 Qwen4 FP8 PLE 配方

### 2.2 已纠正的结论

- 当前 artifact 的 PLE 是官方 FP8 E4M3 直接存储，**不是** NF4 展开表；`agentic387.py` 的 NF4→FP8 展开只适用于 Agentic387 模型转换路径，不能用于从当前文件逐位还原 4-bit。
- 从当前文件直接重压到 4-bit 是二次量化，有损（抽样 NF4 g16 相对 RMSE 7.66%）。
- 本地 GGUF 第二分片自带从 BF16 一次量化得到的 IQ4_NL 表，优先用它。

### 2.3 本地 4-bit PLE 数据源

文件：`F:/models/strata/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf`

| 项 | 值 |
|---|---|
| 文件大小 | 11,520,258,240 B |
| 张量 | `per_layer_token_embd.weight` |
| shape | `(128, 160003584)` |
| ggml type | 20 = IQ4_NL |
| payload 起点 | 文件偏移 **192** |
| payload 长度 | **11,520,258,048 B = 10.73 GiB** |

布局推导：

- 元素总数 `128 × 160,003,584 = 20,480,458,752`，与现有 128 个 shard 完全一致。
- IQ4_NL：每 32 值一块 = 16 B 4-bit 码 + 2 B FP16 scale = 18 B。
- 每行 128 值 = 4 块 = **72 B/行**；`128 × 1,250,028 × 72 = 11,520,258,048 B`。
- 第 i 个 shard 行区间：`[i × 1,250,028, (i+1) × 1,250,028)`，每 shard `90,002,016 B`。

同目录的 `Q4_K_XL-00001` 主干、`trunk40.gguf`、`mmproj-BF16.gguf`、`mtp-rt/` 是 Strata 布局，ninfer 不使用。

### 2.4 磁盘

- `F:` 总 238.8 GB，已用 166.9 GB（含旧文件 47.79 GB），空闲 71.9 GB。
- 新建 override 文件约 11.52 GB，`F:` 空闲足够；不涉及旧文件 47.79 GB + 新文件 86 GB 的误算（旧文件已计入已用）。

## 3. 设计方案

### 3.1 提取脚本与 override 文件

新增工具：`tools/convert/qwen4_35b_a3b/extract_ple_iq4nl.py`（可复用 `tools/convert/qwen3_8_27b/convert_gguf.py` 的 GGUF v3 reader，或直接 seek）。

步骤：

1. 校验 GGUF 文件大小 11,520,258,240 B、tensor `per_layer_token_embd.weight`、shape `(128, 160003584)`、type 20。
2. 读取偏移 192 起 `11,520,258,048 B`。
3. 按行切 128 个对象，每对象 `1,250,028 × 72 B = 90,002,016 B`。
4. 写 v2 `.ninfer` 容器（`NINFER\0\2`，`tools/artifact/container.py` 的 `ArtifactWriter`）：
   - identity：`qwen4-35b-a3b` / `ple-iq4nl`
   - 对象名：`native/model/language_model/layers/1/ple/ple_embedding/ngram_embedding/shard_{i}/weight`
   - format：`U8`
   - shape：`[1250028, 72]`
   - layout：`contiguous-le-v1`
   - 每个对象 bytes：`90002016`
5. 输出：`F:/models/ninfer/qwen4_35b_a3b.ple-iq4nl.ninfer`（约 11.52 GB）。
6. 校验：对象数 128、总对象字节 11,520,258,048、末尾无截断、抽样行字节与 GGUF 源一致。

选择 v2 容器而不是裸文件的原因：复用 `Reader` 的 identity/对象校验和 `Binder`/`materialize` 的 `MappedHost` pinned 路径，override 无需新容器格式。

### 3.2 引擎支持 IQ4_NL PLE

解码规则（实现前必须与 ggml IQ4_NL 参考实现对齐并写测试）：

- 每行 128 维 = 4 个连续 block，每 block 18 B = **2 B little-endian FP16 scale 在前 + 16 B 4-bit 码在后**（与 GGML `block_iq4_nl { ggml_half d; uint8_t qs[16]; }` 一致；已从本地 GGUF 首行字节核对）。
- 每 block 32 值：对 `j=0..15`，低 nibble `qs[j]&0xF` 解出 block 内第 `j` 个值，高 nibble `qs[j]>>4` 解出第 `j+16` 个值，查 16 级表 `kvalues_iq4nl = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113}`，再乘 FP16 scale。
- 每 token 仍只读 16 行（16 个 n-gram hash head），每行 4 块，解码成本可忽略。
- override 表的 block scale 已是绝对 scale，不乘主 artifact 的 `weight_scale`（原有 FP8 `multiplier`）。
- V100 无硬件 FP8/FP4 指令，解码为软件整数/浮点运算，和当前 `decode_fp8` 同一路径，无算力障碍。

代码改动：

| 文件 | 改动 |
|---|---|
| `src/ops/launcher/lexical_features_iq4nl.cu` | 新增独立 TU 与 `lexical_embedding_iq4nl`：`shard_rows=1250028`，行跨步 72 B，每行 4 block，输出仍 128 值/行写入 2048 宽 embedding；block scale 为绝对 scale（implicit multiplier 1） |
| `include/ninfer/ops/lexical_features.h` | 声明 `lexical_embedding_iq4nl` 与 ggml 布局契约 |
| `include/ninfer/types.h` | `EngineOptions::ple_table_path`；`LoadSummary` 追加 `mapped_host_bytes` 与 `ple_table_*` 字段（仅追加） |
| `src/targets/qwen4_35b_a3b/impl/ple_override.{h,cpp}` | 新文件：独立 override Reader 校验（identity `qwen4-35b-a3b/ple-iq4nl`、恰好 128 个 `U8 [1250028,72]`、`contiguous-le-v1`）、Binder/materialize 计划、每 rank mapped-host 指针表 |
| `src/targets/qwen4_35b_a3b/impl/model.cpp` / `.h` | `bind_model` 追加默认参数 `ple_override=false`；主 PLE shard 在 override 时改为 `ValidateOnly`，不 materialize/不 pin |
| `src/targets/qwen4_35b_a3b/impl/model_view.cpp` / `.h` | `PleWeights` 追加 `Decode::{Fp8,Iq4Nl}`（默认 Fp8）；`model_view` 追加默认参数 `ple_override=nullptr`，override 时 shard 指针来自 override 表 |
| `src/targets/qwen4_35b_a3b/impl/text_decoder.cpp` | `ple_embedding` 按 `PleWeights::decode` 分发 FP8 / IQ4_NL |
| `src/targets/qwen4_35b_a3b/package.cpp` / `.h` | `StartupPlan` 持有 override 计划；`construct` 第二次 materialize（进度 phase `ple_table`）并复核 `LoadSummary` 字节数/路径/identity；`LoadedModel` 持有 override image 与指针表 |
| `src/CMakeLists.txt` | 追加 `lexical_features_iq4nl.cu` 与 `ple_override.cpp` 两个源文件 |
| `src/serve/serve_options.{h,cpp}` / `generation_service.cpp` / `http_server.cpp` / `request_log.{h,cpp}` / `apps/serve/main.cpp` | `--ple-table` 解析与 help、选项传递、offload/load 返回 409 `ple_table_override`、server_start 记录 `artifact.ple_table` 与 `artifact.mapped_host_bytes`、启动日志 capacity 行输出 `mapped=` |
| `src/targets/registry.cpp` | 校验 override 扩展名为 `.ninfer` 且仅允许已注册 Qwen4 artifact；`LoadSummary::mapped_host_bytes` 统一赋值 |
| `src/runtime/engine/engine.cpp` | override 时 `retain_model_in_memory` 明确拒绝 |
| `tests/test_serve_options.cpp` / `tests/test_request_log.cpp` | `--ple-table` 解析/空值拒绝、日志路径保护、`ple_table` 与 mapped 字段校验 |
| `tests/ops/test_lexical_features.cpp` | 增加 IQ4_NL mapped-host/CUDA Graph 测试：独立 FP16 解码、nibble/block 顺序、16 组 scale（含负值/次正规/±0/大值）、256 个字节值、BF16 逐字与 FP16 逐字对比 |

约定：`PleWeights` 增加解码模式字段（`Fp8` / `Iq4Nl`），避免运行期按文件猜测。

### 3.3 `--ple-table` 独立加载

CLI 与选项：

- `src/serve/serve_options.cpp`：新增 `--ple-table PATH`，help 文本注明仅 Qwen4，覆盖主 artifact 内 PLE；空值/不存在报错。
- `include/ninfer/options.h`（或实际 `EngineOptions` 所在头文件）：新增 `std::string ple_table_path;`。
- 请求日志 `src/serve/request_log.cpp`：记录 `ple_table` 路径、identity；路径保护同时覆盖主 artifact 与 PLE 表文件。
- 启动器：MVP 通过现有 `EXTRA="--ple-table ..."` 传入，不改 GUI；后续可选在 `tools/v100/launcher_resources.py` 的 `qwen4_tp2_host_plan` 识别 override，mapped 改用表文件对象字节求和。

加载流程：

1. 主 artifact 照常打开 `Reader`；`plan_startup` 检测 `options.ple_table_path`。
2. 若有 override：
   - 打开第二个 `Reader(ple_table_path)`，校验 identity `qwen4-35b-a3b / ple-iq4nl`、恰好 128 个预期名称对象、格式 `U8`、shape `[1250028,72]`、layout `contiguous-le-v1`；不匹配直接报错，不静默回退。
   - 主模型 `bind_model` 对原 128 个 PLE shard 只做 `ValidateOnly`（不 materialize、不读 payload、不 pin 20.48 GB）。
   - override 单独 `Binder(reader, ranks)` 绑定 128 个 `MappedHost` 对象 → `materialize(reader, plan, devices)` 得到 pinned host 指针。
   - 指针写入 `ModelView::PleWeights.shards`，解码模式设 `Iq4Nl`。
3. 无 override：行为与当前完全一致（FP8 路径，保持现有输出）。
4. 生命周期：
   - MVP：override 模式下 `/ninfer/model/offload` 和 `/ninfer/model/load` 明确拒绝并返回错误（避免只保留主文件、丢失 override 表）；`check_host_memory` 相应跳过。
   - 后续可选：`retain_model_in_memory` 同时保留两个文件，`retained_host_bytes` 与 `check_host_memory` 按两文件之和 + 1 GiB 计算。
5. 内存估算：
   - Engine `estimate_memory` / `plan_startup` 的权重统计不含主 PLE，改为按 override 表字节计。
   - `infer-serve` 启动日志的内存行应显示新的 mapped 值。

### 3.4 上游合并兼容性

为满足上游更新仍可正常合并（`track-upstream.yml` 自动 merge + 编译门禁）：

- 主 artifact、容器格式、现有 FP8 PLE 路径与原有算子保持不变；override 为默认关闭的新路径。
- 新逻辑集中在 `src/targets/qwen4_35b_a3b/impl/ple_override.{h,cpp}` 与 `src/ops/launcher/lexical_features_iq4nl.cu`，不改写上游既有函数控制流。
- `bind_model`、`model_view`、`JsonlRequestLog` 的新参数均带默认值，既有调用点不变；`PleWeights` 只追加解码模式字段并保留 FP8 默认值。
- 共享文件只做追加式小 hunk：`EngineOptions::ple_table_path`、`LoadSummary` 的 mapped/override 字段、`--ple-table` 解析、request log 字段、override 下 offload/load 拒绝；不重排、不改名上游代码。
- 上游合并若在 `types.h` / `serve_options.cpp` / `request_log.cpp` 相邻位置冲突，冲突只限上述小 hunk；合并后由 `build-windows.yml` 编译和 host smoke 门禁验证。

## 4. 实现任务清单

- [x] T1 写并运行 `tools/convert/qwen4_35b_a3b/extract_ple_iq4nl.py`，生成 `qwen4_35b_a3b.ple-iq4nl.ninfer`。实测输出 11,520,307,040 B（128 对象 payload 11,520,258,048 B + 127×160 B 256B 对齐填充，payload_offset 28672）；128 对象/总字节/640 抽样行/3 个整 shard SHA256/GGUF 解码 sanity 全部通过。
- [x] T2 写 IQ4_NL 解码参考（C++ host oracle in `test_lexical_features.cpp`）与 GPU kernel 测试向量。
- [x] T3 新增独立 `lexical_features_iq4nl.cu` 并声明入口；FP8 路径保持不变。
- [x] T4 改 Qwen4 `model.cpp` / `model_view` / `text_decoder.cpp`：override 绑定、原 PLE `ValidateOnly`、解码模式切换。
- [x] T5 加 `--ple-table` 选项 + 第二个 Reader/Binder/materialize + 校验 + request log + offload/load 拒绝逻辑。
- [x] T6 更新测试：`test_lexical_features.cpp`、`test_serve_options.cpp`、`test_request_log.cpp`；未改 CI workflow（不新增 artifact 上传目标）。
- [ ] T7 提交分支并触发 CI：`gh workflow run build-windows.yml -f tag=<...> -f prefix=test- -f publish=false`，等待 `windows-x64-cuda12.8-sm70-media` artifact。
- [ ] T8 下载 artifact，停旧服务，部署新 `infer-serve.exe`，带 `--ple-table F:/models/ninfer/qwen4_35b_a3b.ple-iq4nl.ninfer` 启动。
- [ ] T9 验证内存与推理：记录新进程 Private/WS/commit/GPU 与映射值；跑固定 prompt A/B 与 NLL/PPL 小样本。
- [ ] T10 记录结果、限制与回滚方式（保留旧 exe 与旧启动命令；不带 `--ple-table` 即回退 FP8 路径）。

## 5. 验证与验收标准

### 5.1 内存

| 指标 | 当前（FP8） | 目标（override IQ4_NL） |
|---|---:|---:|
| PLE mapped host | 19.07 GiB | 10.73 GiB |
| Private Bytes | 27.1–27.8 GiB | 预期约 18.8–19.5 GiB |
| Commit 峰值 | 31.73 GiB | 预期约 23.4 GiB |
| 主 artifact 内 PLE 是否被 pin | 是 | 否（`ValidateOnly`，不读 payload） |

验收：实测 mapped/Commit 减少量约 8.3–8.4 GiB；主 PLE 对象未被 materialize（可通过加载日志/内存前后对比证明）。

### 5.2 正确性

- GPU 单元测试：IQ4_NL 解码逐值匹配参考实现（含 nibble 顺序、FP16 scale、kvalues 表）。
- 服务冒烟：`/health` 正常；文本请求正常返回；带图 CPU Vision 请求正常（可选）。
- 输出对比：固定若干 prompt（代码/中文/长上下文）记录 token 序列，与当前 FP8 表对照；允许有差异，不允许崩溃/乱码/异常 token。
- 质量回归：小集合 NLL/PPL 对比当前 FP8 表，预期 PPL 差 <0.1%；若要做更严格结论，跑 GPQA 子集对比。

### 5.3 选项与错误路径

- 不带 `--ple-table`：启动与输出与当前一致（回归）。
- `--ple-table` 指向缺失/损坏/identity 不符文件：启动失败并给出明确错误，不静默回退。
- override 模式下 offload/load 请求：明确报错，不产生半加载状态。

### 5.4 当前验证记录（2026-12-30，实现完成时）

- 提取：`python -m tools.convert.qwen4_35b_a3b.extract_ple_iq4nl` 用时 110.5 s；输出 11,520,307,040 B；identity `qwen4-35b-a3b/ple-iq4nl`；128 个 `U8 [1250028,72]` 对象、对象字节和 11,520,258,048 B；每对象 256B 对齐（偏移步长 90,002,176 B，共 20,320 B 填充）；640 抽样行逐字节一致；shard 0/63/127 整 shard SHA256 与源一致；首/末行 IQ4_NL 解码 128 值均有限。独立复检另核对 shard 1/64/126 SHA256 与 768 行。
- 编译：本机 `build-win` 树（MSVC 14.38 + CUDA 12.8，sm_70）对所有改动/新增 TU 单文件编译通过：`lexical_features.cu`、`lexical_features_iq4nl.cu`、`model.cpp`、`model_view.cpp`、`ple_override.cpp`、`package.cpp`、`registry.cpp`、`text_decoder.cpp`、`engine.cpp`、`serve_options.cpp`、`request_log.cpp`、`generation_service.cpp`、`http_server.cpp`、`apps/serve/main.cpp`、`test_lexical_features.cpp`、`test_serve_options.cpp`、`test_request_log.cpp`。
- 未完成：本机 `build-win` 树落后于当前源码约 246 个 TU，完整重链接耗时且 20 GiB GPU 正被运行中的 `infer-serve.exe` 占用，故未在本机运行 GPU 单测/服务 A/B；待 CI（T7）产物后执行 T8–T9。

## 6. 风险与应对

| 风险 | 应对 |
|---|---|
| IQ4_NL nibble/scale/表实现与 ggml 不一致 | 先写 host 参考 + 小表逐值测试；抽样行与 GGUF 源字节核对 |
| 主 artifact 原 PLE 未被真正跳过，仍占 20.48 GB | `ValidateOnly` 路径检查；启动后比对 commit/物理内存；必要时在 materialize 统计中断言 PLE 对象未分配 |
| offload/hot-reload 语义被 override 破坏 | MVP 明确拒绝 override 下 offload/load；后续再支持双文件保留 |
| CI 无 GPU，kernel 问题只能在本地实测暴露 | 写足单元测试向量；CI 可编测试 exe 并上传；本地留停机验证窗口 |
| CI 全量编 430 TU，单轮 1.5–3 小时，无本地编译兜底 | 提交前静态审查、一次合并全部改动；使用 `publish=false` 测试构建 |
| 质量回归超预期（PPL 偏差或输出明显变差） | 保留 FP8 路径；对比 Q8 表方案（20.27 GiB，基本无损）；记录数据后再决定 |
| 磁盘写入 11.5 GB 时与服务读盘竞争 | 提取在服务空闲时执行；`F:` 空闲 71.9 GB 足够 |

## 7. 构建与交付流程（不本地编译）

1. 本地 Python 提取 PLE、生成 override 文件；本地只做脚本与静态检查。
2. 修改代码、测试与 workflow（如需上传测试 exe）；提交并推送分支到 `origin`（`Xxx-Bin/ninfer-v100xN-win`）。
3. GitHub Actions 手动触发 `build-windows.yml`：
   - `tag`: 例如 `v0.4.2-win.test-ple4`
   - `prefix`: `test-`
   - `publish`: `false`
   - runner：`windows-2022`，4 核，全量 ~430 TU，timeout 360 分钟。
4. 下载 artifact `windows-x64-cuda12.8-sm70-media`（`infer-serve.exe` + DLL 的 zip）。
5. 停当前 8888 服务；备份旧 exe；解压部署。
6. 用 override 参数启动并做验证；测完可回滚旧 exe/旧命令。

## 8. 预计时间

| 阶段 | 时间 |
|---|---:|
| 本地提取 PLE + 校验 | 20–30 分钟 |
| 代码改动（T2–T6） | 1–1.5 小时 |
| CI 构建（单轮，windows-2022 4 核全量） | 1.5–3 小时 |
| 下载、部署、停机验证 | 1–1.5 小时 |
| 首轮通过合计 | 约 4–6 小时 |
| 现实预期（含 1–2 轮 CI 返工） | 1 个工作日 |
| 完整质量回归（NLL/GPQA 子集） | 另加半天–1 天 |

## 9. 非目标 / 后续

- 不修改主 artifact `model-bf16-fc32-index-mtp1208.ninfer`（保持 47.79 GB 原样）。
- 不实现 offload 双文件保留（MVP 拒绝；后续可做）。
- 不做 GUI/TUI/WebUI 的 override 选择界面（MVP 用 `EXTRA` 或命令行；后续补 `launcher_resources.py` 估算与配置项）。
- 不做 Q8/BF16 覆盖表的生成（机制支持后可复用同一 override 路径）。
- 不把本地 Strata Q4_K_XL 主干转为 ninfer 格式（与本次 PLE 目标无关）。

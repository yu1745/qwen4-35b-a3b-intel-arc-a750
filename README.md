# Qwen4-35B-A3B · Arc A750 8 GB 专用推理引擎

本项目专为 Intel Arc A750 8 GB 上运行 Qwen4-35B-A3B（UD-IQ4_XS GGUF）实现，
提供命令行引擎和 HTTP 服务。

## 本机实测

- CPU — AMD Ryzen 5 5500，6 核 12 线程
- 内存 — 双通道 DDR4 2666
- GPU — Intel Arc A750

主机内存最低 **32 GB**，推荐 **48 GB**。

### 当前版本的 21K 单流实测

使用下方的 HTTP 启动命令和 `--only-21k`，启用草稿初筛，使用原模型自带的
MTP，每轮验证两个位置。权重文件已在系统页缓存中，首轮没有可复用的提示。

- 首轮输入 21,132 个 token，服务端预填 375.66 tok/s，客户端首字延迟 56.30 秒，
  随后解码 58.37 tok/s。
- 后续六轮输入为 21,306 至 22,143 个 token，每轮只需新增预填 36 至 47 个 token。
  解码中位数为 **81.18 tok/s**，将六轮的解码时间相加后为 **80.77 tok/s**。

每轮生成 128 个 token。解码从首个输出 token 计到最后一个，六轮共计 762 个
间隔，排除预填和等待首字的时间。草稿接受率和专家缓存命中率随对话内容变化。

### 首次公开版的历史数据

以下数据来自首次公开版。冷 Prefill 使用 CLI 从空上下文处理完整提示。解码使用单流 HTTP greedy + MTP，
每档取 6 个热续轮的中位数，每轮生成 128 个 token，按首个到最后一个输出 token
的时间计算。Prefill 和解码来自独立测试，66K 冷 Prefill 使用较早的构建。

| 上下文 | 冷 Prefill（tok/s） | 解码吞吐（tok/s） |
| --- | ---: | ---: |
| 21K | 591.23 | 71.29 |
| 34K | 579.54 | 70.82 |
| 66K | 472.42 | 67.00 |

## 构建

在 Linux x86-64 上安装 CMake 3.20 或更新版本，加载 oneAPI 环境，并确保
`ocloc` 在 `PATH` 中。GPU 推理的 CPU 侧核函数需要 AVX2、FMA 和 F16C。

```sh
git submodule update --init --recursive
CC=icx CXX=icpx cmake -S . -B build/sycl -DCMAKE_BUILD_TYPE=Release \
    -DQWEN4_ENABLE_SYCL=ON
cmake --build build/sycl --parallel
```

### Docker 干净编译

从全新检出初始化 submodule 后，编译并链接引擎、HTTP 服务和 CMake 注册的
测试可执行文件。这个步骤无需 GPU、GGUF 权重或 systemd。

```sh
docker build --no-cache --target sycl .
```

机器资源有限时可加 `--build-arg BUILD_JOBS=2` 降低编译并行度。
这个参数只影响构建。

## 模型路径

本项目使用 Unsloth 发布的 `UD-IQ4_XS` 量化。下载 `UD-IQ4_XS/` 下的两个
GGUF 分片，并将它们放在同一目录。 [魔搭模型文件](https://modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF/files)

用 `--model /path/to/model.gguf` 或 `QWEN4_MODEL_PATH` 指定 GGUF 的第一个分片。
同时设置时，命令行参数优先。需要权重的测试也可以读取 `QWEN4_MODEL_PATH`。

## 运行 HTTP 服务

```sh
export QWEN4_MODEL_PATH=/path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
QWEN4_MTP_SHORTLIST=2 ./build/sycl/qwen4_server --device gpu
```

默认地址为 `http://127.0.0.1:8000/v1`。服务使用贪心解码和模型自带的 MTP。
客户端每轮发送完整历史，服务会尽量复用上次的回答与工具调用。
查看 `usage.prompt_tokens_details.cached_tokens` 可确认复用了多少输入。

- 预填按算子和批量选择 XMX 或 DP4A。默认批量为 512，给解码阶段的专家缓存留出显存。
  长提示占比高时可以测试 `--n-batch 2048`。
- 上面命令中的 `QWEN4_MTP_SHORTLIST=2` 为可选的草稿词表初筛。省略它时草稿也计算全词表。
  主模型始终验证全词表，每层仍选取 8 个路由专家。
- 默认每轮验证两个位置。设置 `QWEN4_MTP_ADAPT_MARGIN=8` 后，满足条件的 GPU 请求
  可以在草稿分差较大时验证四个位置。超过显存 KV 窗口时仍验证两个位置。
- 安装 Level Zero 开发头文件和加载库后重新配置 CMake，可使用专用复制队列传输专家权重。
  缺少这些依赖时使用 SYCL 复制。

服务启动后，在另一个终端用以下命令测试一轮约 21K 的预热和续写。

```sh
python3 tools/bench_agent_decode.py --quick --output /tmp/qwen4-21k.jsonl
```

使用 `--only-21k` 替换 `--quick` 可测六轮续写。请为每次测试指定新的输出文件名。

## CPU 线程

GPU 解码时，CPU 侧线程数默认取进程可用的物理核数。读不到 Linux 拓扑时，
按可用的逻辑 CPU 数设定。预填时，MoE 专家打包与计算默认可用全部逻辑 CPU。
显式指定 `--threads` 会同时限制这两个阶段。

**少于 6 个物理核也可以先用默认设置。** 如果要给其他任务留 CPU，或者容器只设了
CPU quota、没有限制可用 CPU 集，显式设置 `--threads`。例如，4 核机器想留出
一个核的算力，可以从 `--threads 3` 开始。单核机器可用 `--threads 1`。

MoE bridge 启用时会为主线程留一个核，其余可用物理核各分配一个 worker，
直到达到线程池容量。标准 HTTP 服务没有启用该线程池，调整 `--bridge-workers`
对它无效。CPU 核数本身也无需联动调整 `--qsa-ctx` 或 `--vram-cache-mb`。

部署方法和历史实验记录见 [NOTES.md](NOTES.md)。

# 2026-12-24 MI50：与 Strata 同 prompt 的 MoE 段对比（P1 素材）

目的：给「同 prompt、同路由、同字节」的 MoE 段对比准备 Strata 侧的参照——固定
prompt 的 token id、Strata 在同 prompt 上贪心生成的 64 个 token、以及（待补）每层
每 token 的 top-8 专家选择。**这不是模型质量或端到端性能结论**，只是一次跑通的
固定工况与参照数据。

## 设备与版本

- 卡：Radeon Instinct MI50 32GB（gfx906，ROCm 下 60 CU）。
- Strata 引擎：`/home/bing/Strata-gfx906/build-906-merged/strata`（2026-12-19 构建）。
- 权重（原样，不 repack、不转格式）：`trunk40-UD-Q4_K_M.gguf`、专家 pack
  `pack-trunk40`、PLE 分片 `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf`、
  `expert-profile-40x256.bin`，均在 `/home/bing/文档/Strata/Models/qwen4-35b-a3b/`。
- ace 侧：本仓库提交 `695b8b0`（口径修正）之后的工作树。

## 固定 prompt 怎么来的

`prompt_text.txt` 是 2688 个字符的确定文本（一行引导语 + 重复的 JS 片段，
与 Strata `bench/prefill_ab.py` 的造 prompt 方式一致，但没有随机 nonce）：

```
Describe this code in one paragraph.
export function rule(i) { return i === 0 ? 1 : i - 1; }
...（重复到 2688 字符）
```

分词用模型自己的分词器（Strata 仓库里的实现），**不是**另写一套：

```sh
cd /home/bing/Strata-gfx906/terminal/tools
/home/bing/Strata-gfx906/.venv-strata/bin/python -c "
import sys; sys.path.insert(0,'.')
import strata_tokenizer as ST
tok = ST.Tokenizer.from_gguf('/home/bing/文档/Strata/Models/qwen4-35b-a3b/trunk40-UD-Q4_K_M.gguf')
text = open('/tmp/p1/prompt_text.txt').read()
ids = tok.encode(text, parse_special=True)
print(len(ids)); open('/tmp/p1/prompt_text_ids.txt','w').write(' '.join(map(str,ids))+'\n')
"
```

结果 **1045 个 token**，与 Strata 那份 1024 组基线（1045/1047）同量级；`prompt_text_ids.txt`
就是这 1045 个 id。注意 `python3`（3.14）装不了分词器依赖的 `regex`，必须用
Strata 自带的 `.venv-strata`。

## 引擎怎么跑的（generate 模式，贪心，64 新 token）

```sh
cd /home/bing/Strata-gfx906
M=/home/bing/文档/Strata/Models/qwen4-35b-a3b
./build-906-merged/strata --gpu 0 \
  --pack $M/pack-trunk40 --native $M/trunk40-UD-Q4_K_M.gguf \
  --native-dense-gguf $M/trunk40-UD-Q4_K_M.gguf \
  --ple-gguf $M/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf \
  --expert-profile $M/expert-profile-40x256.bin \
  --expert-cache auto --vram-reserve-mib 512 --max-context 262144 --kv int8 \
  --spec 2 --prefill 8192 \
  --tokens-file /tmp/p1/prompt_text_ids.txt --greedy --max-new 64
```

（这个构建的入口不要写 `generate` 子命令，直接给参数；多写一个 `generate` 会被
当成未知参数拒绝。）

### 读数（本机，一次运行）

| 项 | 数 |
| --- | --- |
| prompt | 1045 token（引擎回显与本目录的 `prompt_text_ids.txt` 逐项相同） |
| prefill | 1044 token / 837.9 ms → **1246.0 tok/s**（TTFT 1134.7 ms） |
| decode | 64 token / 411.6 ms → **155.5 tok/s**（`--spec 2`，即 2-token 验证窗） |
| 输出 token | `gen_ref_ids.json` 里的 `output_ids`（贪心，可逐项复现） |

## 已知限制（会直接影响对比口径，必须跟着数字一起引用）

1. **拿不到"关闭投机"的 Strata decode**：这个 IQ pack 在 generate 模式下强制
   `--spec T (T >= 2)`，`--spec 1` 被拒（引擎原话：`pack-trunk40 is a native (IQ)
   pack: it needs --native SHARD1, --spec T (T >= 2) and --prefill CHUNK`）。所以
   上面 155.5 tok/s 是 2-token 验证窗的每 token 墙钟，不是纯逐 token decode。
2. **1024 组那份基线（74.9 / 76.2 / 79.8 tok/s）也带投机**：同日引擎日志里同三条
   计速行都写着 `drafts accepted 2 of 6` / `2 of 4` / `2 of 6`。`71.6 tok/s` 那条是
   另一次短跑（65-token prompt、192 generated、`drafts accepted 4 of 16`）。因此
   任何"我们 vs Strata 的 decode"都必须写明两边各自的投机状态，否则不成立。
3. **routing trace 还没取到**：`--dump-routing` 只在 serve 路径上写记录
   （`drive_pool_multi_impl`，generate 模式的文件是 0 条）。serve 模式要一段 prompt
   文本、由服务端自己分词，因此要么用 HTTP + 本文的 `prompt_text.txt`，要么用引擎的
   stdin 协议。这一步是 P2 的前置，见下。
4. prefill 837.9 ms 含 PLE 查表与专家经主机 arena 上卡（PLE 10.7 GiB 在 RAM、专家
   arena 18.77 GiB 在 RAM），**不含**权重加载与分词；ace 侧的对应数目前还不含 PLE。

## P2 还需要什么（下一步）

- 用 serve 路径 + `--dump-routing` 在**同一段** `prompt_text.txt` 上取 routing
  （每层每 token 的 8 个专家 id），落成 `routing.bin` + 解析后的文本。
- ace 侧新增一个测具：读 `prompt_text_ids.txt` 与 routing，按 GGUF 原样把 48/49/8/16
  混合格式的专家张量读进来（只读，不 repack；无 `ace_buffer_wrap`，只能
  `ace_buffer_write` 上传），按同一份路由跑 prefill 与 T=1 decode，回报墙钟、物理
  权重字节、GB/s 与折算 tok/s。
- 数值口径：记录首个发散的 token 位置 + 发散前逐项一致，不要求全序列相同
  （Strata 自己 CUDA/HIP 之间首 token 就不同）。

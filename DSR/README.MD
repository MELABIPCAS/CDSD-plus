
# CDSD-Plus  dysarthric speech recognition（DSR）

本项目基于 CDSD-Plus 开展构音障碍语音识别实验，支持 seen-speaker、unseen-speaker 和 long-duration personalization 三种基准协议。

## 数据协议

- `1h_seen_speaker`：100 名说话人，按说话人内 8:1:1 划分训练、开发、测试集。
- `1h_unseen_speaker`：按说话人划分，训练/开发/测试为 67/10/23，同一说话人的全部语音只属于一个集合。
- `10h_personalization`：9 名长时说话人，在说话人内按 8:1:1 划分。
- 请使用发布的 CSV 清单或 `wav.scp`、`text` 等基准文件，不要自行重新划分。

## 基线模型

- **Paraformer**：FunASR，非自回归 CIF 解码。
- **Conformer**：WeNet U2++，CTC/attention 混合训练。
- **Whisper-large-v2**：ESPnet2 微调，作为大规模预训练基线。

## 训练配置

- Paraformer：Adam，学习率 `5e-4`，训练 640 epochs，平均最优 10 个验证检查点。
- Conformer：Adam，学习率 `2e-3`，训练 640 epochs，CTC 权重 `0.3`，平均最优 30 个检查点；attention beam size 为 10。
- Whisper-large-v2：ESPnet2，AdamW，学习率 `1e-5`，beam size 为 10，不融合 CTC 或外部语言模型。
- 训练阶段使用速度扰动（0.9、1.0、1.1）和 SpecAugment。

## 评测指标

统一使用字符错误率（CER）。统计前按 utterance ID 对齐参考文本与识别结果，去除普通空格及特殊 token，英文小写；中文字符、英文字母和数字均按一个单位计算。

## 数据读取说明

`1h_seen_speaker` 和 `1h_unseen_speaker` 的训练数据中，分别有 23 条和 25 条录音在当时实验环境中未能正常读取，因此未纳入对应基准训练清单。这些录音仍保留在公开数据中，其他环境下可能可以正常读取；两组排除条目均不足各自训练集的 0.04%。

复现论文结果时，请直接使用发布的基准训练清单；开展其他实验时，可在确认录音能够正常读取后按需纳入。

## 复现建议

1. 下载 CDSD-Plus 并校验音频文件。
2. 按对应协议生成或使用官方划分清单。
3. 准备 `wav.scp`、`text`、`utt2spk` 等文件。
4. 使用对应模型配置完成训练、解码和 CER 计算。
5.训练时统一采用单声道、16khz。
不同实验阶段使用的重采样工具可能存在差异，同一录音在不同处理版本中的采样值可能出现轻微变化。该差异通常不会改变语音内容，但可能对特征提取、数据读取和 CER 结果产生极小幅度的影响。为保证数据的一致性，发布时采用同一版本的音频文件与数据清单。

三个模型训练时用的文件
Paraformer：DSR/FunASR/examples/aishell/paraformer/run.sh
Conformer：DSR/wenet/examples/aishell/s0/run.sh
Espnet：DSR/espnet/egs2/aishell/asr1/run_whisper_finetune.sh
也可以去官方下载相关项目，更改其配置文件



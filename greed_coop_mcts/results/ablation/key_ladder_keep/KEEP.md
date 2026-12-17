# Key ladder keep（大结果，勿删）

只留这些阶段性大结果，供以后按阶段训 AI → 测 syn10k。

路径：`greed_coop_mcts/results/ablation/key_ladder_keep/`  
（工作副本仍在 `ablation/`；这里是冻结拷贝。）

| Tag | K | wall/trial | to_rel | sim_rel | status |
|-----|---|------------|--------|---------|--------|
| `ctrl_k4_steal` | 4 | 180s | +4.7% | +3.5% | 100/100 |
| `ctrl_k8_keyfix` | 8 | 180s | +12.7% | +5.7% | 100/100 |
| `ctrl_k16_keyfix` | 16 | 180s | +16.9% | +7.9% | 100/100 |
| `ctrl_k16_w240` | 16 | 240s | +16.9% | +8.1% | 100/100 |
| `ctrl_k32_es` | ≤32 | 180s | +17.4% | +7.9% | 100/100（已齐） |

机器索引：`KEEP_INDEX.json`。  
同批也已同步进 `../stage_archive_20261213/`。

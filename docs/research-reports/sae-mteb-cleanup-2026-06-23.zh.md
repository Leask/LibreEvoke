# SAE MTEB 本地清理记录

日期：2026-06-23

## 目标

清理会造成混淆的 MTEB 评测产物、cache 和本地无用 checkpoint 副本。保留当前明确
有效的两个历史 checkpoint / baseline：

- simple_c6: `/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-simple-loss-v1/bm25sae_stageb_best.pt`
- M190: `/home/huoju/leask/runs/ii42-m190-m150-fusionnorm-strictscale-v1/bm25sae_stageb_best.pt`

同时保留 MTEB shared materialized tasks 和 simple_c6 MTEB baseline：

- `/home/huoju/leask/runs/mteb-eng-v2-retrieval-history-p0-v1/_shared`
- `/home/huoju/leask/runs/mteb-eng-v2-retrieval-history-p0-v1/simple_c6`

## 删除对象

以下对象属于错误/过时 MTEB 评测、临时 cache、weakshape scratch data，或会把 Q2
B5 误读成 good M310B 的本地 checkpoint 副本：

| Size | Path |
| ---: | --- |
| 4.0K | `/home/huoju/leask/runs/mteb-eng-v2-retrieval-check` |
| 13M | `/home/huoju/leask/runs/mteb-eng-v2-retrieval-smoke-arguana` |
| 941M | `/home/huoju/leask/runs/mteb-eng-v2-retrieval-history-p0-v1/_bm25_cache` |
| 12K | `/home/huoju/leask/runs/mteb-eng-v2-retrieval-history-p0-v1/_report` |
| 5.2G | `/home/huoju/leask/runs/mteb-eng-v2-retrieval-history-p0-v1/b2_recall020_broad_step12000` |
| 5.2G | `/home/huoju/leask/runs/mteb-eng-v2-retrieval-history-p0-v1/m150_a1_c6_dense_miss` |
| 5.2G | `/home/huoju/leask/runs/mteb-eng-v2-retrieval-history-p0-v1/m438a_wide_policy_ndcggap` |
| 264K | `/home/huoju/leask/runs/ii42-mteb-weakshape-candidate-roots-smoke-v1` |
| 1.8G | `/home/huoju/leask/runs/ii42-mteb-weakshape-candidate-roots-v1` |
| 384K | `/home/huoju/leask/runs/ii42-mteb-weakshape-candidate-roots-embed-smoke-v1` |
| 504K | `/home/huoju/leask/runs/ii42-mteb-weakshape-candidate-roots-shared-smoke-v1` |
| 5.2G | `/home/huoju/leask/runs/ii42-mteb-weakshape-training-ready-roots-v1` |
| 1.1M | `/home/huoju/leask/runs/ii42-mteb-weakshape-m130-smoke-v1` |
| 384K | `/home/huoju/leask/runs/ii42-mteb-weakshape-realdata-tiny-v1` |
| 830M | `/home/huoju/leask/runs/ii42-mteb-weakshape-realdata-v1` |
| 129M | `/home/huoju/leask/runs/ii42-mteb-weakshape-realdata-m150-small-v1` |
| 129M | `/home/huoju/leask/runs/ii42-mteb-weakshape-realdata-m150-small-v2` |
| 129M | `/home/huoju/leask/runs/ii42-mteb-weakshape-realdata-b2-small-v2` |
| 1.2G | `/home/huoju/leask/runs/ii42-mteb-weakshape-realdata-v2` |
| 129M | `/home/huoju/leask/runs/ii42-mteb-weakshape-realdata-v2-m150-small-v2` |
| 129M | `/home/huoju/leask/runs/ii42-mteb-weakshape-realdata-v2-b2-small-v2` |
| 5.2G | `/home/huoju/leask/runs/mteb-eng-v2-retrieval-realdata-v2-m150-canary-v1` |
| 5.2G | `/home/huoju/leask/runs/mteb-eng-v2-retrieval-m310b-b5-step1500-v1` |
| 13G | `/home/huoju/leask/runs/mteb-eng-v2-retrieval-m310b-b5-step1500-m310surface-v1` |
| 9.8G | `/home/huoju/leask/runs/mteb-eng-v2-unified-run-audit-v1` |
| 257M | `/home/huoju/leask/runs/ii42-q2-stageb-checkpoints-for-m310b-v1` |

## 后续

清理后重新运行 M190 的 MTEB 10 task eval，输出到新的独立目录：

`/home/huoju/leask/runs/mteb-eng-v2-retrieval-m190-q80d64-m310surface-v1`

# PTCG AI Battle - Expert BC + Failure-Directed PPO v3.2 (>1100 research target)

> Extracted from `envyy23120093__notebooke42f86a56d.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# PTCG AI Battle - Expert BC + Failure-Directed PPO v3.2 (>1100 research target)

Notebook duy nhất cho toàn bộ pipeline: **top-10 expert identity inference -> universal BC -> target-deck transfer -> held-out calibration -> failure-directed PPO/PFSP -> paired exact-v2 promotion -> submission**.

## Input cần Add trên Kaggle

1. Competition **The Pokemon Company - PTCG AI Battle**.
2. Dataset chứa `baseline.ipynb` với `AGENT_PAYLOADS` profile A/B.
3. **Các daily episode datasets gần nhất**, khuyến nghị đủ 7 ngày; episodes-index một mình không chứa replay.
4. **Bắt buộc:** output của smoke v2 có `submission.tar.gz`; dùng làm behavior anchor, exact control và fallback.
5. Optional: episodes-index để đọc daily slugs và dataset chứa `logs/v2`/`logs/v4` để thống kê failure cases.
6. Khi resume: Add output v3.2 có `ptcgabc_champion_outputs/latest_checkpoint.pt` và giữ nguyên data/config/deck/feature fingerprints. Checkpoint v3.0/v3.1 không tương thích.

## Kaggle settings

- Accelerator: **GPU T4**.
- Internet: Off.
- Chạy `Run All`.
- Target: 120,000 valid PPO games; soft deadline 10.75 giờ, reserve 45 phút cho evaluation/package.

Notebook luôn giữ `submission_candidate.tar.gz`. `submission.tar.gz` chỉ đổi sang candidate khi candidate vượt held-out calibration, paired promotion và runtime/package gates; nếu không, file này giữ exact v2.

Mục tiêu >1100 là research target, không phải cam kết leaderboard.

<!-- notebook cell 3 -->

## 2. Input discovery và exact-v2 audit

Cell tìm official `cg`, baseline payload A/B, daily replay datasets và exact smoke-v2 package. Exact v2 là input bắt buộc; không có silent fallback sang embedded seed, random agent hoặc v4.

<!-- notebook cell 5 -->

## 3. Shared feature contract

Feature extractor được chèn nguyên văn vào submission runtime. Schema gồm tên/dtype cho 152 numeric và 32 categorical features. Mỗi replay seat dùng module stateful riêng để baseline feature history khớp runtime.

<!-- notebook cell 7 -->

## 4. Daily data, top-10 identities và BC corpus

Base identity là `TeamName + deck hash`. Khi cùng team/cùng deck có score history bimodal đủ mạnh, notebook tách thêm rating tracks; trường hợp không đủ bằng chứng được ghi là unresolved. Score-pair assignment, deck evidence và ambiguity đều được xuất report.

Target-deck data ưu tiên native compatible decisions; nếu thiếu train/valid/test, notebook bootstrap exact-v2 states trên deck profile A.

<!-- notebook cell 9 -->

## 5. Dataset, model và feature audit

Universal model dùng shared option/value trunk, categorical embeddings và expert embeddings. Source BC state được bảo toàn riêng cho clone fidelity; target expert index 10 được transfer/fine-tune riêng. LightGBM chỉ là held-out feature audit, không deploy.

<!-- notebook cell 11 -->

## 6. Universal BC, target transfer và held-out calibration

Universal BC học 10 source experts rồi đóng băng `SOURCE_CLONE_MODEL`. Target stage distill source consensus và fine-tune target expert. Source clone fidelity dùng source validation/test; runtime gates fit trên target validation nhưng phải pass untouched target test.

<!-- notebook cell 13 -->

## 7. Failure analysis

Top-agent losses và optional own v2/v4 logs tạo descriptive failure tags. Frozen-policy disagreement không phải counterfactual Q và không tạo positive labels. Replayable scenarios chỉ được sinh từ seeded on-policy PPO losses.

<!-- notebook cell 15 -->

## 8. Simulator và PFSP league

Top-agent code không có trong public logs. League dùng source-test-qualified universal-BC expert proxies gắn modal decks, cộng baseline A/B, random, frozen target BC, exact v2 và Hall of Fame. Report luôn gọi các top clones là proxy.

<!-- notebook cell 17 -->

## 9. Multi-select PPO/GAE + PFSP

Curriculum: 10k BC warmup, 30k failure-directed games, 50k top-clone PFSP và 30k Hall-of-Fame/generalization. Single/multi-select đều dùng ordered Plackett-Luce; old/new log-prob dùng cùng temperature. Checkpoint mỗi 2k valid games hoặc 30 phút.

<!-- notebook cell 19 -->

## 10. Checkpoint tournament và promotion

BC, best quick checkpoint, latest PPO và tối đa hai Hall-of-Fame states được screen ungated trên fixed panel. Checkpoint thắng được recalibrate, verified trên target test, rồi paired với exact v2 bằng cùng opponent/seed/seat. Exact v2 là control bắt buộc.

<!-- notebook cell 21 -->

## 11. Compact NumPy export và parity

Deployment export selected checkpoint cùng selected calibration, `Q_COEF=0` và baseline bonus. Trainer/NumPy policy-Q outputs phải đạt numerical parity trước khi build tar.

<!-- notebook cell 23 -->

## 12. Clean-room package và reports

Candidate tar được kiểm tra safe members, raw execution không có `__file__`, Kaggle entrypoint, deck hash, local battles, model calls, numerical parity, package size, p50/p95/max latency và traced peak memory.

<!-- notebook cell 25 -->

## Sau khi chạy

1. Đọc `ptcgabc_champion_outputs/final_summary.md` và `evaluation_summary.json`.
2. Kiểm tra `final_choice`, selected held-out calibration, paired delta/CI, failure delta, regressions và runtime p95.
3. Nếu dừng ở soft limit, Save Version rồi Add output đó vào run mới với `RESUME=True`.
4. Nộp `/kaggle/working/submission.tar.gz`.
5. Tải reports, `failure_scenarios.jsonl`, `failure_transition_matrix.csv`, `pfsp_matrix.csv` và representative replays để phân tích.

`submission_candidate.tar.gz` là model mới để audit. `submission.tar.gz` là artifact đã qua promotion hoặc exact-v2 fallback.

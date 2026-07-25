# Iwapalace Resource Balance 1000 Fixed Agent

> Extracted from `map1e114514__iwapalace-resource-balance-1000-fixed-agent.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Iwapalace Resource Balance 1000 Fixed Agent

## 日本語

これはイワパレス / Crustle 専用の Pokemon TCG AI Battle 提出パッケージです。提出 ZIP は `submission_iwapalace_resource_balance_1000_fixed.zip` で、同じ ZIP は Competition submission ref `53897094` として `COMPLETE`、public score `812.2` まで確認済みです。

方針は、Resource Pressure 版で効いていたリソース保護を残しつつ、完成盤面での過剰サーチや手札更新を抑える安定化です。イワパレスを主軸に、ヒーローマント、グロウ草エネルギー、ミストエネルギーで耐久し、マシマシラと悪エネルギーでダメカン移動の圧力を作ります。

主なガードは、ヒーローマントをイワパレス以外へ貼らないこと、ふうせんをイシズマイ / イワパレスへ貼らないこと、マシマシラへの悪エネルギー過剰貼りを避けること、薄い山札や完成盤面で不要なサーチを減らすこと、トラッシュコストでイワパレスライン・ヒーローマント・エネルギーを守ることです。

## English

This is a dedicated Iwapalace / Crustle submission package for the Pokemon TCG AI Battle competition. The submitted archive is `submission_iwapalace_resource_balance_1000_fixed.zip`; the same archive was verified as Competition submission ref `53897094` with status `COMPLETE` and public score `812.2`.

The policy keeps the useful resource-protection parts from the Resource Pressure version while rolling back the over-search behavior that appeared on completed boards. The deck plan is to build around Crustle, use Hero's Mantle, Grow Grass Energy, and Mist Energy for durability, then use Munkidori plus Dark Energy to apply damage-counter pressure.

The safety layers prevent Hero's Mantle from being attached to non-Crustle targets, avoid Air Balloon on Dwebble / Crustle, avoid excessive Dark Energy on Munkidori, reduce unnecessary search and hand-refresh actions when the deck is thin or the board is complete, and protect the Crustle line, Hero's Mantle, and energy cards during discard-cost decisions.

<!-- notebook cell 2 -->

## Package contents / 同梱ファイル

The original ZIP is embedded in this notebook and restored by the first code cell, so the notebook can run even when Kaggle does not place auxiliary upload files next to the notebook source.

元の ZIP は Notebook 内に埋め込んであり、最初のコードセルで復元します。Kaggle 側で補助アップロードファイルが Notebook 横に配置されない場合でも実行できます。

- `submission_iwapalace_resource_balance_1000_fixed.zip`: final submission archive / 最終提出 ZIP
- `submission_files/main.py`: Kaggle entry point / Kaggle 提出エントリ
- `submission_files/agent.py`: self-contained heuristic + tabular Q policy / ヒューリスティックと Q モデルを統合した本体
- `submission_files/q_model_submit.json`: sanitized Q overlay / サニタイズ済み Q 値
- `submission_files/deck.csv`, `submission_files/deck_generated.csv`: deck files / デッキ CSV

<!-- notebook cell 4 -->

## Minimal entry check / 最小エントリ確認

`main.agent(observation)` returns the deck list when there is no select request, and delegates real select decisions to `agent.choose_action`. The following cell is only a lightweight interface check; competition judging is done by the official environment.

`select` が無い観測では `main.agent(observation)` がデッキリストを返し、実戦中の選択は `agent.choose_action` に委譲します。次のセルはインターフェースの軽い確認だけで、正式評価は Competition 環境で行われます。

<!-- notebook cell 6 -->

## Rebuild the ZIP / ZIP 再生成

This recreates the same submission-file layout from `submission_files`. It is useful if you want to inspect or re-download the archive from the notebook output.

`submission_files` から提出 ZIP と同じファイル構成を再生成します。Notebook 出力から中身を確認・再取得したい場合に使えます。

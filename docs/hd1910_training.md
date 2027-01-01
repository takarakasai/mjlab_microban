# Feetech HD-1910 版の学習手順

このブランチ（`feetech-hd1910`）は、Microban のサーボを Feetech HD-1910-C001 に置き換えた機体向けに、
歩行ポリシーを学習し直すための変更です。

- アクチュエータモデル: `src/mjlab_microban/robot/params/hd1910_m6.json`
  （JoyandAI/microduck_rl の BAM 同定値、Apache-2.0。kp はファームウェア単位）
- ロボットモデル: `src/mjlab_microban/robot/microban/robot_hd1910.xml`（サーボ 1 個あたり +3 g）
- 環境変数 `MICROBAN_SERVO` で切り替え: `hd1910`（既定）/ `xl330`（元の設定）

## 必要なもの

- NVIDIA GPU 付きの Linux PC（Windows の場合は WSL2 + CUDA）。VRAM 8 GB 以上を推奨。
- NVIDIA ドライバ（`nvidia-smi` が動くこと）
- [uv](https://docs.astral.sh/uv/getting-started/installation/)

## 手順

```bash
git clone -b feetech-hd1910 https://github.com/takarakasai/mjlab_microban.git
cd mjlab_microban
uv sync

# 1. 環境の確認（ロボットが表示され、ゼロ入力で立って倒れるだけなら OK）
uv run play Mjlab-Velocity-Microban --agent zero

# 2. 学習（GPU の VRAM が足りなければ num-envs を 2048 や 1024 に下げる）
uv run train Mjlab-Velocity-Microban --env.scene.num-envs 4096 --agent.logger tensorboard

# 摩擦の計算の確認（GPU 不要、1 分ほど）
uv run python tests/test_bam_friction.py

# 3. 結果の確認
uv run play Mjlab-Velocity-Microban --checkpoint-file logs/rsl_rl/mjlab_microban_velocity/<日付>/model_<番号>.pt

# 4. ONNX に書き出し（カレントディレクトリに policy.onnx ができる）
uv run python src/mjlab_microban/scripts/export_onnx.py --checkpoint logs/rsl_rl/mjlab_microban_velocity/<日付>/model_<番号>.pt
```

書き出した `policy.onnx` を microban（`feetech-hd1910` ブランチ）の `src/agents/walk.onnx` に置き換えます。
元の XL330 用のファイルは `walk_xl330.onnx` などに名前を変えて残しておくと比較できます。

## うまくいかないとき

- `uv sync` で bam の取得に失敗する: bam は microban のシミュレーションと同じ版（git の 34936e2）に固定しています。
  プロキシ環境では `git` の https 設定を確認してください。
- 依存パッケージは 2026 年 7 月時点の版に固定しています（pyproject の `exclude-newer`）。mjlab 1.3.0 は新しい torch では動きません。
- メモリ不足（CUDA out of memory）: `--env.scene.num-envs` を下げる。
- サーボの実測重量が分かったら、microban 側の `src/model/update_servo_mass.py --delta-g <実測g - 18>` で（18 g は XL330 の重量）
  MJCF を作り直し、`robot_hd1910.xml` を差し替えてから学習し直す。

## 実機での注意

- 最初は吊った状態で `walk` を動かし、関節の向き・ゼロ点（microban 側の `HD1910_DIRECTION`, `HD1910_ZERO_OFFSET`）を確認してください。
- 学習時の kp は 6（HD-1910 ファーム単位）、Kd は 20 です。実機側の `HD1910_PD_RL` と一致させてください。
- 転ばないことだけで判断しないでください。その場に立つだけのポリシーでも、シミュレーションではあまり転びません。指令した速度で進むかも確認します。

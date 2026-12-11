# fart-lbm-sim

2次元格子ボルツマン法（LBM, D2Q9）で、ガスの噴出と括約筋の自励振動を計算し、圧力変動を音声（`.wav`）と動画（`.mp4`）にする実験プロジェクト。

## 進捗

| Milestone | 内容 | 状態 |
|---|---|---|
| 0 | Docker + GPU の動作確認 | 完了（2026-12-11） |
| 1 | 固定スリットの噴流、WAV / 動画のパイプライン | 未着手 |
| 2 | 強制振動による音色テスト | 未着手 |
| 3 | 自励振動 FSI とパラメータ実験 | 未着手 |

## 使い方

NVIDIA ドライバ、Docker Compose、NVIDIA Container Toolkit が必要。

```bash
docker compose build
docker compose run --rm sim python3 scripts/check_gpu.py
```

コンテナは UID/GID 1000 で動く。異なる場合は `HOST_UID` / `HOST_GID` を環境変数で渡す。

`scripts/check_gpu.py` は次を確認し、1〜3 のどれかが失敗すると 0 以外で終了する。

1. Taichi が CUDA で動いている（Taichi は CUDA の初期化に失敗しても、警告だけで CPU に切り替わる）
2. ffmpeg（libx264）、libsndfile、matplotlib（Agg）が使える
3. D2Q9 の定在音波の音速が理論値 $1/\sqrt{3}$ と 0.5% 以内で一致する
4. D2Q9 のスループット（計算時間の見積もり用）

## 環境の選定理由

- **CUDA 12.8.1 base イメージ**: 12.4 は Blackwell（RTX 50 系）より前の版。Taichi は CUDA のコード生成器を内蔵し、ホストドライバの libcuda だけを使うので、base で足りる。`--build-arg BASE_IMAGE=...` で変更できる
- **Python 3.11 は uv で導入**: Ubuntu 22.04 の apt にある 3.11 は 3.11.0~rc1
- **依存の固定**: 直接の依存は `requirements.in`、固定した版は `requirements.txt`

## スケーリング（M1 の設計値）

音速を実物に合わせる: $c_s\,\Delta x/\Delta t = 343$ m/s、つまり $\Delta t = \Delta x / (\sqrt{3} \cdot 343)$。

| 量 | $\Delta x$ = 0.25 mm | $\Delta x$ = 0.125 mm |
|---|---|---|
| $\Delta t$ | 0.42 µs | 0.21 µs |
| 0.5 秒に必要なステップ数 | 1.19 M | 2.38 M |
| 実際の空気の粘性（$1.5\times10^{-5}$ m²/s）での緩和時間 $\tau$ | 0.5003 | 0.5006 |

- **流速の上限**: $Ma < 0.2$ は約 69 m/s。ベルヌーイ（密度 1.2 kg/m³）で差圧 約 2.8 kPa に相当し、これが内圧設定の上限になる
- **粘性**: 実際の空気の $\tau$ は 0.5 に近すぎて安定しない。粘性を上げるか LES を使うことになり、レイノルズ数は実物より下がる
- **低音は近傍場**: 100 Hz の波長は約 3.4 m で、計算領域（十数 cm）よりずっと長い。仮想マイクが拾うのは主に近傍の圧力変動になる。波長より薄いスポンジ層は、低音を十分には吸収できない

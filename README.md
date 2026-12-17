# fart-lbm-sim

2次元格子ボルツマン法（LBM, D2Q9）で、ガスの噴出と括約筋の自励振動を計算し、圧力変動を音声（`.wav`）と動画（`.mp4`）にする実験プロジェクト。

## 進捗

| Milestone | 内容 | 状態 |
|---|---|---|
| 0 | Docker + GPU の動作確認 | 完了（2026-12-11） |
| 1 | 固定スリットの噴流、WAV / 動画のパイプライン | 完了（2026-12-11） |
| 2 | 強制振動による音色テスト | 完了（2026-12-11） |
| 3 の準備 | おならっぽさを音の特徴量で表す（[#4](https://github.com/s-sasaki-earthsea-wizard/fart-lbm-sim/issues/4)） | 進行中。実録音との比較まで（2026-12-17） |
| 3 | 自励振動 FSI とパラメータ実験 | 未着手 |

## 使い方

NVIDIA ドライバ、Docker Compose、NVIDIA Container Toolkit が必要。

```bash
docker compose build
```

### 実験の実行

```bash
GIT_COMMIT=$(git describe --always --dirty) \
  docker compose run --rm sim python3 scripts/run_experiment.py configs/m2_short.yaml
```

| 設定 | 内容 | RTX 5080 での計算時間 |
|---|---|---|
| `m1_fixed_slit.yaml` | 固定スリット、0.5 秒 | 約 4 分（動画込み） |
| `m2_short.yaml` | 不規則に開閉する壁、0.35 秒 | 約 4 分（動画込み） |
| `m2_long.yaml` | 同じ種類の動き、0.8 秒 | 約 5 分（動画なし） |
| `m2_regular.yaml` | 規則正しく開閉する壁、0.8 秒 | 約 5 分（動画なし） |

`outputs/<name>/` に次のファイルができる。`GIT_COMMIT` は出力に版を記録するためのもので、省略できる。動画が要らなければ `--no-video` を付ける。

| ファイル | 内容 |
|---|---|
| `dqdt.wav` | 音。出口の流量の時間変化 dQ/dt から作る |
| `spectrogram.png` | 音と、診断用のマイクの圧力の、波形とスペクトログラム |
| `jet.mp4` / `jet.png` | 渦度と圧力のスローモーション動画と、その最後のフレーム |
| `signals.npz` | 毎ステップの流量（m²/s）とマイクの圧力（Pa） |
| `meta.json` | 設定、版、流量係数などの記録 |

WAV はファイルごとに音量を揃えているので、ファイルどうしの音の大きさは比べられない（換算値は `meta.json` の `wav_full_scale`）。

### 壁の動きの試聴（GPU 不要）

```bash
docker compose run --rm sim python3 scripts/try_aperture.py configs/aperture_trial.yaml
```

スリットの開き方を式で与え、定常流の式で流量を計算して音にする。数秒で終わるので、どんな動きがおならに聞こえるかを LBM の前に試せる。出力は `outputs/aperture_trial/` にでき、`all.wav` は全部を音量を揃えて続けたもの。

動きは与えたものなので、おならに聞こえても、人体がそう動いている証拠にはならない。空気の慣性と噴流の乱れは無視している。

### 動作確認

```bash
docker compose run --rm sim python3 scripts/check_gpu.py  # GPU と環境
docker compose run --rm sim python3 scripts/check_m1.py   # スリットの流量と音声変換
docker compose run --rm sim python3 scripts/check_m2.py   # 動く壁
docker compose run --rm score python3 scripts/check_features.py  # 周期ごとの特徴量（合成音、GPU 不要、約 2 分）
```

コンテナは UID/GID 1000 で動く。異なる場合は `HOST_UID` / `HOST_GID` を環境変数で渡す。

`scripts/check_gpu.py` は次を確認し、1〜3 のどれかが失敗すると 0 以外で終了する。

1. Taichi が CUDA で動いている（Taichi は CUDA の初期化に失敗しても、警告だけで CPU に切り替わる）
2. ffmpeg（libx264）、libsndfile、matplotlib（Agg）が使える
3. D2Q9 の定在音波の音速が理論値 $1/\sqrt{3}$ と 0.5% 以内で一致する
4. D2Q9 のスループット（計算時間の見積もり用）

## M1 の結果

設定は [ADR](https://github.com/s-sasaki-earthsea-wizard/fart-lbm-sim/wiki) に従う。ADR で決めていない開き（2 mm）と差圧（2.8 kPa）は仮の値。
図と数値は `configs/m1_fixed_slit.yaml` をコミット 7bb340a で実行したもの（[meta.json](docs/m1/meta.json)）。
音は [docs/m1/dqdt.wav](docs/m1/dqdt.wav)。

![噴流の渦度と圧力（30 ms 時点）](docs/m1/jet.png)

![マイクの圧力と dQ/dt の波形とスペクトログラム](docs/m1/spectrogram.png)

- 0.5 秒（238 万ステップ）を発散せずに計算できた。流量係数は 0.73 で ADR-0001 の値と一致する
- 最大マッハ数は 0.26。平均の流速は 0.2 未満だが、局所的には超える
- 音はどちらも、はっきりした音程の無い雑音になる。マイクは 500 Hz 以下、dQ/dt は 1〜2 kHz が主成分

### マイクの圧力と減速層

マイクが拾う圧力の主な成分は音波ではなく、近くを通る渦の低圧部である。
2 次元の渦は壊れにくく、計算領域に溜まるので、そのままではマイクの圧力が時間とともに大きくなる。
そこで開放境界の手前 40 mm に、流速を緩やかに落とす層（`drag_mm`、`drag_strength`）を置いた。

| 0.5 秒間のマイクの圧力（50 ms ごとの実効値） | 最小 | 最大 |
|---|---|---|
| 減速層なし | 61 Pa | 463 Pa |
| 減速層あり（採用） | 20 Pa | 43 Pa |

### 既知の制約

- **空洞の共鳴が音に混ざる**: dQ/dt の 2.7 kHz の成分（最大成分より約 10 dB 低い）は、スリット上流の空洞（長さ 32 mm）の 1/4 波長共鳴である。空洞を 16 mm にすると 5.3 kHz に移ることを確かめた
- **マイクの音は信用できない**: マイクは減速層の内側にあり、層の中の値は物理的に正しいとは限らない。渦の診断には使えるが、音としては `dqdt.wav` を使う（[ADR-0003](https://github.com/s-sasaki-earthsea-wizard/fart-lbm-sim/wiki/ADR-0003-Audio-Sources)、[ADR-0004](https://github.com/s-sasaki-earthsea-wizard/fart-lbm-sim/wiki/ADR-0004-Drag-Layer)）
- **減速層は実在しない**: 溜まった渦を捨てるための数値処理である。3 次元で渦が壊れる現象の代わりにはならない
- **おならには聞こえない**: 固定スリットには流れを断続させる弁が無い（[調査レポート](https://github.com/s-sasaki-earthsea-wizard/fart-lbm-sim/wiki/Flatus-Sound-Mechanism)）

## M2 の結果

スリットの壁を不規則に開閉させると、おならに聞こえる音になった。
図は `configs/m2_short.yaml` をコミット 47adef2 で実行したもの（[meta.json](docs/m2/meta.json)）。
音は [docs/m2/dqdt.wav](docs/m2/dqdt.wav)。
この音は壁の漏れを直した後のもので、まだ試聴していない（下の感想は 532cf6f の音に対するもの）。

![壁が開閉するスリットからの噴流（160 ms 時点）](docs/m2/jet.png)

![音（dQ/dt）と、診断用のマイクの圧力](docs/m2/spectrogram.png)

1 人が聴いた感想は次のとおり（全体は[試聴の記録](https://github.com/s-sasaki-earthsea-wizard/fart-lbm-sim/wiki/Listening-Tests)）。

| 音 | 感想 |
|---|---|
| 壁が不規則に動き（周期 ±20%、開き ±30%）、音程が下がる | おならっぽい |
| 上の音の 5 kHz 以上を、シュー音に置き換える（採用） | おならっぽさが増す |
| 上の音の 5 kHz 以上をカットする | ブザーに近い |
| 壁が規則正しく動く | ただの電子音のブザー |

- **不規則さは、流れからは生まれない。** 壁を規則正しく動かすと、流量のピークのばらつきは周期ごとに 0.7% しかなかった。少なくとも今の条件（2 次元、粘性は空気の約 17 倍）では、壁の側に不規則さが要る
- **壁の動きは計算の入力である。** おならに聞こえても、人体がそう動いている証拠にはならない

### 既知の制約（M2）

- **シュー音は計算結果ではない。** LBM の音の 5 kHz 以上は、ほとんどが壁が格子を越えるときの雑音だった（固定スリットの噴流より 46 dB 大きく、84% が毎周期同じ形で出る）。そこで `m2_short.yaml` と `m2_long.yaml` では、流量に合わせて強さが変わる雑音に置き換えている（`audio.hiss`、[ADR-0003](https://github.com/s-sasaki-earthsea-wizard/fart-lbm-sim/wiki/ADR-0003-Audio-Sources)）
- **空洞の共鳴が残っている。** M1 と同じ 2.7 kHz の成分が、音の最大成分より約 25 dB 下にある。2.7 kHz と 8 kHz を除くとブザーらしさが減ったので、次に対処を検討する

## おならっぽさの採点（M3 の前の準備）

試聴した音を、公開データの実際のおならの録音と、AudioSet で学習した判定器で比べた（[ADR-0007](https://github.com/s-sasaki-earthsea-wizard/fart-lbm-sim/wiki/ADR-0007-Fart-Likeness-Score)、[#4](https://github.com/s-sasaki-earthsea-wizard/fart-lbm-sim/issues/4)）。
数値と図は、コミット f9c35f7 で実行したもの（[docs/likeness/](docs/likeness/)）。

```bash
./scripts/fetch_fsd50k.sh   # FSD50K eval（約 6.3 GB）と判定器の重みを data/ へ。先に data/ の symlink を作る
docker compose build score
docker compose run --rm score python3 scripts/score_likeness.py --window 2 --pad noise
```

`data/` は NAS への symlink なので、コンテナに NAS を同じパスでマウントする `docker-compose.override.yml` が要る（コミットしない）。
CPU だけで動き、1 回 5 分ほどかかる。

- **判定器**: PANNs の CNN14。各音を 2 秒の窓の中央に置き、-60 dB の雑音を下に敷く
- **2 つの数値**: クラス `Fart` の出力と、埋め込みが近い実録音 10 本のうちのおならの割合
- **対照**: FSD50K eval のおなら 97 本（196 イベント）、げっぷ、ブザー、ほかのクラス 300 本、白色と桃色の雑音
- **感想の段階**: [sounds/listening/labels.csv](sounds/listening/labels.csv)。0 はブザー、電子音、雑音、1 は中間、2 はおならっぽい。39 本のうち 29 本は採点の前に決め、残りの 10 本は採点の後に聴いた（[付け方](sounds/listening/README.md#感想の段階labelscsv)）

![試聴した音と FSD50K の、判定器の出力と近い実録音のおならの割合](docs/likeness/2s_noise/likeness.svg)

| AUC（ペアの大小が合う割合） | `Fart` の出力 | 近い実録音 |
|---|---|---|
| 実録音: おなら > ほかのクラス | 0.91 | 0.89 |
| 実録音: おなら > げっぷ | 0.90 | 0.91 |
| 実録音: おなら > ブザー | 0.85 | 0.89 |
| 試聴した音: 段階 2 > 段階 0（基準は 0.8 以上） | **0.71** | **0.48** |
| 段階 2 と 0 で迷いの無いものだけ | 0.78 | 0.45 |
| 実録音のおなら > 試聴した段階 2 | 0.72 | 0.77 |

- **実録音どうしは分けられる。** 判定器はおならを、げっぷやブザーを含むほかの音から 0.85〜0.91 で見分ける。データは数値の解析に使える
- **試聴の感想とは合わない。** 採点の前に決めた基準 0.8 に届かなかった。基準を決めたときの 29 本では 0.65（[c32bdc4 の結果](https://github.com/s-sasaki-earthsea-wizard/fart-lbm-sim/blob/c32bdc4f7d022496f17587fe6b2fa4910ce6846d/docs/likeness/2s_noise/summary.json)）、感想を 10 本足して 0.71 である。近い実録音のほうは偶然と区別できない
- **うちの音は、どれも実録音から遠い。** `Fart` の出力の中央値は、実録音のおならの 0.11 に対して、段階 2 でも 0.005 である。ほかのクラス（0.0003）よりは 1 桁高い
- **窓の取り方で値が変わる。** 1 秒の窓を無音で埋めると、実録音どうしの見分けも 0.71〜0.80 に落ちる（[1s_zeros](docs/likeness/1s_zeros/summary.json)）

### 特徴量

判定器が合わなかったので、先に特徴量でおならっぽさを表すことにした（ADR-0007、2026-12-17 改訂）。
定義は [`src/audio_metrics.py`](src/audio_metrics.py) と [`scripts/score_likeness.py`](scripts/score_likeness.py) にある。
0.5 より小さい AUC は、その特徴量が逆向きに効くことを表す。

| 特徴量 | 試聴した音: 段階 2 > 0 | 実録音: おなら > ほかのクラス | 実録音のおなら > 試聴した段階 2 |
|---|---|---|---|
| 波高率 | **0.95** | 0.52 | 0.38 |
| 脈動の強さ | **0.82** | 0.62 | 0.39 |
| 周期性 | 0.17 | 0.58 | 0.34 |
| 基音 | 0.07 | 0.42 | 0.70 |
| スペクトル重心 | 0.51 | 0.47 | **0.81** |
| 長さ | 0.53 | 0.46 | 0.26 |

- **波高率と脈動の強さは、試聴の感想をよく分ける。** ただし、試聴した音を後から眺めて見つけた関係である。採点の後に感想を足した 10 本では、段階 2 の 1 本（`falling`）の波高率が段階 0 の 9 本すべてより大きく、脈動の強さは 9 本中 7 本より大きかった。1 本対 9 本なので、証拠としては弱い
- **同じ 2 つは、実録音のおならを見分けない。** 測っているのは「規則正しいブザーではないこと」で、おならそのものらしさではない
- **音程は、試聴の設計と絡んでいる。** 段階 0 には規則的な 150 Hz の音が多く、第 2 回はすべて 110 Hz だった
- **うちの音は、実録音よりこもっている。** スペクトル重心の中央値は、実録音のおならの 918 Hz に対して、試聴した段階 2 は約 340 Hz である

試聴した音は 39 本しかなく、独立でもない（第 4 回は第 3 回の 1 つの音の加工）。
感想は 1 人が、どの音かを知った状態で付けたもので、盲検ではない。

### 実録音との比較（周期ごとの特徴量）

実録音のおならの特徴量の分布を取り、うちの音がその中のどこに入るかを見た（[#4](https://github.com/s-sasaki-earthsea-wizard/fart-lbm-sim/issues/4) の 3 節）。
数値と図は、コミット 6d0b95b で実行したもの（[docs/likeness/features/](docs/likeness/features/)）。
2 回実行して、表、要約、図がバイト単位で一致することを確かめた。

```bash
docker compose run --rm score python3 scripts/check_features.py    # 測り方の確かめ（合成音）
docker compose run --rm score python3 scripts/compare_features.py  # 実録音とうちの音の比較（約 20 秒）
```

![実録音のおならと、うちの音の特徴量。灰色の帯は実録音の 10〜90% 点と 25〜75% 点](docs/likeness/features/features.svg)

**実録音の選び方。**
FSD50K eval のおなら 97 本を、投稿者の文（題、説明、タグ）だけで 3 つに分けた（[一覧と根拠の語句](docs/likeness/fsd50k_eval_fart_clips.csv)）。
音は聴かず、特徴量も見ずに分けた。

| 分類 | 本数 | 例 |
|---|---|---|
| `real`（本物と述べている） | 32 | "my fart"、"I ate too much curry and got gas" |
| `unstated`（何も述べていない） | 44 | "A quick fart."、"indoor fart" |
| `not_real`（別の作り方、加工） | 21 | "Made by mouth"、"fart loop"、"Just kidding..." |

声や笑いなど、ほかのラベルも付いたクリップは、どの集合からも外した。
主な集合は `real` の 27 本（52 イベント）、選別への感度を見る集合は `real` と `unstated` の 68 本（132 イベント）である。

**測り方。**
パルスを 1 つずつ見つけ、隣り合う周期の差から揺らぎを出す（[`src/cycle_metrics.py`](src/cycle_metrics.py)）。
自己相関による音程（[`src/audio_metrics.py`](src/audio_metrics.py)）は、不規則なパルス列で外れる。試聴した段階 2 の音では、設定 110 Hz に対して 73 Hz や 47 Hz と出ていた。新しい測り方では 109 Hz と出る。

- 周期の速さ: 周期の中央値の逆数
- 音程の変化: イベントの最初から最後までの変化（半音）
- 周期の揺らぎ: 隣り合う周期の差の平均を、周期の平均で割った値
- 振幅の揺らぎ: 隣り合うパルスの大きさの差の平均を、大きさの平均で割った値

揺らぎの大きさがわかっている合成音で確かめた（[`scripts/check_features.py`](scripts/check_features.py)、基準は実録音に掛ける前に決めた）。
周期の速さ、周期の揺らぎ、振幅の揺らぎ、音程の変化は、雑音（SN 比 20 dB）や 4 kHz の低域通過を掛けても、93〜100% の音で基準の誤差に収まった。
雑音だけの音は、20 本すべてを「測れない」と判定した。
**直接音と同じ大きさの残響の中では、周期の揺らぎを 0.03〜0.2 大きく見積もる。** この条件では基準を満たしていない（直接音より 10 dB 小さい残響なら、78〜92% の音で収まる）。そういう音は、隣り合う周期の波形の一致度が下がるので、一致度の中央値が 0.9 に届かない音を「測れない」として外している。

**結果。**
帯は 10〜90% 点、かっこの中は中央値である。

| 特徴量 | 実録音 `real` | `real` + `unstated` | うちの音（周期 ±20%、開き ±30%、19 本） | 読み |
|---|---|---|---|---|
| 測れたイベント | 16 / 52 | 45 / 132 | 19 / 19 | |
| 周期の揺らぎ | 0.017〜0.15（0.060） | 0.025〜0.17（0.063） | 0.10〜0.12 | **範囲に入る**（19 本中 18 本が 25〜75% 点の間） |
| 振幅の揺らぎ | 0.05〜0.15（0.11） | 0.055〜0.20（0.13） | 0.25〜0.41 | **範囲の上に出る**（19 本すべて。90% 点の約 2 倍） |
| 周期の速さ（Hz） | 104〜423（210） | 74〜355（151） | 89〜109 | 下の端。`real` では 14 本が範囲の下、`unstated` を足すと範囲に入る（選別に左右される） |
| 音程の変化（半音） | -7.9〜+7.1（-2.4） | -7.9〜+8.9（-0.1） | -8 の設定の 14 本は -8.2〜-6.7 | 下の端（10% 点の前後） |
| 長さ（秒） | 0.09〜1.2（0.27） | 0.10〜1.3（0.30） | 0.35、0.80 | 範囲に入る |
| スペクトル重心（Hz） | 213〜3600（1060） | 116〜2810（824） | 217〜815 | 範囲の下のほう |

- **M2 の「周期 ±20%」は、測った値で 0.10 になり、実録音の範囲に入る。** 設定値より小さいのは、音になるのが隙間の閉じる瞬間で、その間隔は前後の周期をまぜた値になるためである
- **M2 の「開き ±30%」は、測った値で約 0.3 になり、実録音より大きい。** 測れた実録音の最大は、`real` の 16 イベントで 0.20 である。`unstated` を足した 45 イベントでも、0.25 を超えるのは 2 つしか無い
- **規則正しい音（±3%、14 本）は、どちらの揺らぎも実録音の下に出る。** 周期の揺らぎは中央値 0.016 で、11 本が実録音の 10% 点（0.017）より小さい。振幅の揺らぎは 0.02〜0.06 で、12 本が 10% 点（0.05）より小さい。14 本のうち 13 本は、試聴で段階 0（ブザー、電子音）だった
- **揺らぎが実録音の範囲に入るだけでは、おならに聞こえない。** `mild`（±10%、±15%）は周期の揺らぎ 0.051、振幅の揺らぎ 0.14 で、どちらも実録音の範囲に入るが、試聴の感想は「電子音」（段階 0）だった。1 本だけの観察である
- 実録音の音程が下がるのは、`real` で 16 イベント中 11、`unstated` を足すと 45 中 25 である。決まった向きがあるとは言えない

**注意。**

- **結論は暫定である。** 主な集合で測れたのは 16 イベントで、実行の前に決めた目安の 30 に届かない。dev（おなら 533 本）を足せば増やせる
- **測れたのは、周期のきれいな実録音だけである。** `real` の 52 イベントのうち 36 は測れなかった。その中には、目で見るとパルス列だが形のそろわないものもある。荒れたおならの揺らぎは、この表より大きい可能性がある
- **「測れる」の判定は、実録音に 1 回掛けた後で厳しくした。** 最初の判定では、M1 の固定スリットの雑音が「周期の揺らぎ 0.38 のパルス列」として通った。合成音で調べると、一致度が 0.9 より下では値が当てにならなかった（正しいのは 5〜40%）ので、0.9 を条件に足した。最初の判定では、`real` で測れたのは 31 イベント、周期の揺らぎは 0.027〜0.38（中央値 0.18）、振幅の揺らぎは 0.06〜0.36（0.15）で、M2 の振幅の揺らぎは範囲の上の端だった
- うちの 19 本は独立ではない。壁の動きは数通りで、残りはその加工である
- 「本物」は投稿者の言い分で、確かめていない

## Data credits

リポジトリに入れているのは、採点の数値、図、クリップの ID と各クリップのライセンスだけで、音声は再配布していない。

- **FSD50K**（全体は [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。各クリップは CC0、CC BY、CC BY-NC、CC Sampling+ のどれかで、[docs/likeness/](docs/likeness/) の `events.csv` と [`fsd50k_eval_fart_clips.csv`](docs/likeness/fsd50k_eval_fart_clips.csv) の `license` 列に載せた）。`fsd50k_eval_fart_clips.csv` の `evidence` 列は、FSD50K のメタデータにある投稿者の題、説明、タグからの短い引用で、`uploader` 列が投稿者である。音声から判定器の出力と特徴量を計算した。音声そのものは改変も再配布もしていない
  > Eduardo Fonseca, Xavier Favory, Jordi Pons, Frederic Font, Xavier Serra. "FSD50K: an Open Dataset of Human-Labeled Sound Events", arXiv 2020. [doi:10.5281/zenodo.4060432](https://doi.org/10.5281/zenodo.4060432)
- **PANNs の学習済みの重み**（`Cnn14_mAP=0.431.pth`、[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)、[doi:10.5281/zenodo.3987831](https://doi.org/10.5281/zenodo.3987831)）。改変せずに使った
  > Qiuqiang Kong, Yin Cao, Turab Iqbal, Yuxuan Wang, Wenwu Wang, and Mark D. Plumbley. "PANNs: Large-scale pretrained audio neural networks for audio pattern recognition." IEEE/ACM Transactions on Audio, Speech, and Language Processing 28 (2020): 2880-2894.
- **PANNs のコード**（MIT License）。[`src/panns_cnn14.py`](src/panns_cnn14.py) は [audioset_tagging_cnn](https://github.com/qiuqiangkong/audioset_tagging_cnn/blob/d2f4b8c18eab44737fcc0de1248ae21eb43f6aa4/pytorch/models.py) の CNN14 から学習用の部分を除いたもの。著作権表示とライセンス文はファイルの先頭にある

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

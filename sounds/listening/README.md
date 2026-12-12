# 試聴した音

試聴の回ごとに、聴いた音をそのまま置く。
感想は Wiki の[おならレビュー全集](https://github.com/s-sasaki-earthsea-wizard/fart-lbm-sim/wiki/Listening-Reviews)、条件のまとめは[試聴の記録](https://github.com/s-sasaki-earthsea-wizard/fart-lbm-sim/wiki/Listening-Tests)にある。
レビューの時刻は、ここにある WAV の中の位置である。

**ここのファイルは上書きしない。**
コードを直すと音が変わるので、作り直すとレビューと別の音になる。
新しい試聴は、新しい番号のファイルとして足す。

| ファイル | 回 | 作った版 | 作り直すと |
|---|---|---|---|
| `0_m1_dqdt.wav`、`0_m1_mic.wav` | 第 0 回（2026-12-11） | 7bb340a、`configs/m1_fixed_slit.yaml` | 確かめていない（GPU が要る） |
| `1_aperture_trial.wav` | 第 1 回 | 0127b52、`configs/aperture_trial.yaml` | 一致する（下の注） |
| `1_hiss_after_fix.wav` | 第 1 回の後 | ae338a0 | 一致する |
| `2_aperture_trial2.wav` | 第 2 回 | 352bb2b、`configs/aperture_trial2.yaml` | 2899422 まで一致する |
| `3_m2_compare.wav` | 第 3 回 | LBM は 532cf6f、簡易モデルは 81b32e8 | 一致しない（34011dc で LBM の音が変わった） |
| `4_m2_hiss.wav` | 第 4 回 | LBM は 532cf6f | 一致しない（同上） |

「一致する」は、その版で作り直した WAV がバイト単位で同じになったという意味である。
WAV はファイルごとに音量を揃えているので、ファイルどうしの音の大きさは比べられない。

## 第 1 回の注

聴いた後に、シュー音の大きさの決め方を直した（ae338a0）。
直した後の版で作ると、変わるのは 0:16 の hiss だけになる。
`1_aperture_trial.wav` は聴いた時点の 0127b52 で作り直したもので、当時のファイルそのものは残っていない。
`1_hiss_after_fix.wav` は、直した後の hiss である。

## 第 3 回と第 4 回の作り方

どちらも、一度だけ使ったスクリプトで LBM の結果をつないで作った。
それぞれの音を実効値で揃え、0.6 秒の無音を挟んでいる。

第 3 回（`3_m2_compare.wav`）:

| 開始（秒） | 音 |
|---|---|
| 0.0 | `m2_short` の LBM（532cf6f） |
| 0.9 | 同じ動きの簡易モデル（`configs/m2_reference.yaml` の short） |
| 1.9 | `m2_long` の LBM |
| 3.3 | 同じ動きの簡易モデル（long） |
| 4.7 | `m2_regular` の LBM |
| 6.1 | 0.0 の音に、6 次 Butterworth の 4 kHz ローパス（ゼロ位相） |
| 7.0 | 1.9 の音に、同じローパス |

第 4 回（`4_m2_hiss.wav`）は、`m2_long` の LBM（532cf6f）を加工した。

| 開始（秒） | 音 |
|---|---|
| 0.0 | そのまま |
| 1.4 | 5 kHz 以上（4 次 Butterworth、ゼロ位相）を、流量に比例するシュー音に置き換え。シュー音の実効値は、取り除いた成分と同じ |
| 2.8 | 同じく、2 倍のシュー音 |
| 4.2 | 5 kHz 以上を取り除いただけ |
| 5.6 | 2.7 kHz（Q = 4）と 8 kHz（Q = 6）のノッチ |

1.4 秒の置き換えは、後に `AudioConfig.hiss` になった（04aeb02）。

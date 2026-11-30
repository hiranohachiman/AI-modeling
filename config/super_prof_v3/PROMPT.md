# タスク: ブランド・設問に対する回答者プロファイル項目の精密重み設計（Super-Prof v3）

あなたは日本の消費者行動・マーケティング調査の専門家です。
担当ファイル `brands_partNN.csv` に含まれる各ブランド（`brand`, `category`, `qtype`）について、
首都圏 20〜59 歳パネル（2,494 人）の中で**「その設問に肯定的に答える人（買いたい/利用したい/好感がもてる/興味がある）」を最も正確に識別できるプロファイル項目**を
`items_v3.csv`（全 399 項目）の中から **12〜20 項目** 選び、符号付きの重要度重み **`weight`（`-3.0 〜 +3.0`、0.5 刻み推奨）** を付けて CSV 出力してください。

## なぜこの設計が重要か（旧版からの 5 大改善点）
1. **負の重み（`-3.0 〜 -0.5`）を積極的に使う**:
   - 例: 子供がいない・年齢が合わない、男性にとっての女性専用コスメ、持家50代にとっての引越し/賃貸、高年収にとってのカードローン、`PSY_REC_FRUGAL`（必要最低限しか買わない）など、「買わない・興味がない人」を弾く強い負の重みを入れること！
2. **WEB・情報検索（`CINFO_*`, `WEB_*`）とカテゴリ関与度（`SCALE_*`）を必ず活用する**:
   - 例: 動画配信→`WEB_TVER/NETFLIX/PRIME/HULU/ABEMA` + `CINFO_03/SCALE_03`
   - 化粧品・高価格帯ヘアケア→`WEB_COSME/WEB_WOMAN_CNT/WEB_IG` + `CINFO_12/13` + `SCALE_12/13`
   - 外食・ファストフード→`CINFO_11/SCALE_11` + `WEB_TABELOG/GURUNAVI/HOTPEPPER` + `CH_13`
   - カードローン→`CINFO_06/SCALE_06` + `PI_17/PS_17` + `SEN_27` + `INCOME(-)` + `ASSETS(-)`
   - 湿布・医薬品・水虫・ビタミン→`CINFO_14/SCALE_14` + `SYM_04/05/06/09/27/21/02/14/33` + `PI_51/PS_51/PI_52/PI_53` + `STORE_DRUG_USER/CH_04`
   - 不動産・住宅・引越→`CINFO_01/SCALE_01` + `HOME_RENT_PRIV/HOME_RENT_PUBLIC/HOME_OWN_HOUSE` + `GOODS2_*`
   - 家電・金融→`WEB_KAKAKU/WEB_NETBANK/WEB_STOCK` + `CINFO_16/02/05` + `SCALE_16/02/05`
3. **ピンポイント直結特徴を絶対に逃さない**:
   - **鉄道**: 京浜急行→`RAIL_KEIKYU(+3.0)`, `RAIL_KEIKYU_AREA(+3.0)`, `PREF_KANAGAWA(+2.5)`, `PREF_TOKYO(+1.0)`, `PREF_NORTH_KANTO(-2.0)` / JR東日本→`RAIL_JR_EAST(+3.0)`, `RAIL_ANY_CNT(+2.0)`, `WEB_NORIKAE(+1.5)` / JR東海→`RAIL_TOKAIDO(+2.5)`, `HOB_26(+2.0)`, `PI_20(+1.5)`, `INCOME(+1.5)`
   - **教育の厳密年齢分離**: こどもちゃれんじ→`CHILD_0_6(+3.0)`, `CHILD_13_18(-1.5)`, `SINGLE(-2.0)` / 進研ゼミ・トライ→`CHILD_7_12(+3.0)`, `CHILD_13_18(+2.5)`, `SINGLE(-2.0)` / スタディサプリENGLISH・DMM英会話・ユーキャン→`PI_23(+3.0)`, `PS_23(+2.5)`, `PSY_NC_THINK(+2.0)`, `PSY_RF_PROMO(+1.5)`, `JOB_OFFICE(+1.5)`
   - **オーラル分離**: ポリデント→`AGE_50S(+3.0)`, `AGE(+3.0)`, `FAMILY_3GEN(+2.0)`, `SYM_33(+2.5)`, `AGE_20S(-2.5)` / シュミテクト→`SYM_33(+3.0)`, `AGE(+1.5)`, `PI_10/STORE_DRUG_USER`
   - **PB・店舗直結**: セブンプレミアム→`STORE_SEVEN(+3.0)`, `SEN_22(+2.5)` / PB湿布→`SEN_22(+2.5)`, `SEN_01(+2.0)` / ユニクロ→`PI_18(+3.0)`, `PS_18(+2.5)` / 青山・AOKI→`JOB_OFFICE(+3.0)`, `FEMALE(-2.0)`, `JOB_HOMEMAKER(-2.5)`
   - **自動車 EV/車種**: リーフ→`GOODS2_01(+3.0)`, `GOODS_01(+2.0)`, `SEN_17(+1.5)` / セレナ→`WITH_KIDS(+2.5)`, `CHILD_7_12(+2.0)`, `SINGLE(-2.5)` / フィット→`GOODS2_02(+2.0)`, `GOODS2_03(+2.0)`
   - **UR賃貸住宅**: `HOME_RENT_PUBLIC(+3.0)`, `HOME_RENT_PRIV(+2.0)`, `PI_14(+3.0)`, `HOME_OWN_HOUSE(-2.5)`
   - **水虫薬**: `SYM_27(+3.0)`, `FEMALE(-2.0)`, `AGE_40S(+1.0)`, `AGE_50S(+1.5)`, `STORE_DRUG_USER(+1.5)`
   - **洗剤・柔軟剤・消臭剤**: 2値の `PI_08` だけでなく連続頻度の **`PS_08(+3.0)`** + `CH_03/CH_04/STORE_DRUG_USER/STORE_SUPER_USER` + `FEMALE(+1.5)` + `MARRIED/WITH_KIDS` + `SINGLE(-1.5)` を必ず入れる！
   - **ビール vs 発泡酒・第三のビール**: スーパードライ/一番搾り→`PI_44(+3.0)`, `PS_44(+3.0)` / 金麦/本麒麟→`PI_45(+3.0)`, `PS_45(+3.0)`, `SEN_01(+1.5)` / 翠・TheCHOYA→`PI_46(+3.0)`, `PS_46(+3.0)`
4. **学習ブランド（`split=train`）もテストブランド（`split=test`）と全く同じ最高水準の丁寧さ・項目数（12〜20 項目）で設計すること**（L2 CV 検証と係数学習にそのまま使うため！）。
5. **`items_v3.csv` に存在する正確な `item` コードだけを出力すること**（綴りミス・存在しないコード禁止）。

## 厳守事項
- 読んでよいファイルは `config/super_prof_v3/` 内の `PROMPT.md`, `items_v3.csv`, 担当の `brands_partNN.csv` だけです。ワークスペース内の他のファイルを読む・検索することは禁止です。
- Web 検索は禁止。知識だけで判断してください。
- ルールベースのスクリプトで雑に自動生成せず、ブランドごとの消費者ターゲット像を考えて丁寧に設計して CSV に書いてください（出来上がった CSV の構文・存在チェックのみ Python 可）。

## 出力フォーマット
指定されたパス `config/super_prof_v3/v3_<モデル名>_part<番号>.csv` にヘッダ付き CSV を出力：
- ヘッダ: `brand,item,weight`
- `brands_partNN.csv` の全ブランドを含めること（各ブランド 12〜20 行）。
- `weight` は `-3.0`〜`+3.0` の非ゼロ数値（0.5 刻み推奨、最重要は `±3.0`、準重要 `±2.0〜2.5`、補助 `±0.5〜1.5`）。

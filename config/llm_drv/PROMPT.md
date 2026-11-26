# タスク: ブランドごとに「購入・利用の決め手タイプ」を、消費価値観 9 軸・購買チャネル 10 軸の重みで指定する

首都圏在住 20〜59歳 男女 2,494人のインターネット調査パネルに、多数のブランドについて
「今後買いたいか / 利用したいか / 好感がもてるか」などを聞いています。回答者ごとに、消費価値観(安さ重視・品質重視・有名ブランド志向・流行追随…)と
日頃使う購買チャネル(コンビニ・ドラッグストア・ネット通販…)が分かっています。

**対象ブランド(232個、`targets.csv`)** のそれぞれについて、「そのブランドに肯定的に答える人は、どの価値観・どのチャネルの人か」を
`axes.csv` の 19 軸に対する重みで指定してください。この重みと回答者の軸スコアの積を予測モデルの特徴にします。

## 軸(`axes.csv`)
- 消費価値観 9 軸: `val_price`(安さ・コスパ), `val_quality`(品質・長持ち・安全), `val_brand`(有名ブランド志向・定番ロイヤル), `val_trend`(流行・評判),
  `val_design`(デザイン・個性・ライフスタイル), `val_conv`(利便性・時短), `val_info`(情報収集・発信), `val_eco`(環境・日本製), `val_splurge`(好きなものには出費)
- 購買チャネル 10 軸: `ch_conv`(コンビニ), `ch_gms`(総合スーパー), `ch_super`(食品スーパー), `ch_drug`(ドラッグストア), `ch_dept`(百貨店), `ch_mall`(モール),
  `ch_elec`(家電量販店), `ch_online`(ネット通販), `ch_catalog`(カタログ・TV 通販), `ch_fastfood`(ファストフード店)

## 指定の仕方
- 重みは整数で **+3(その軸が高い人ほど強く肯定的)〜+1(弱く)、0(関係なし)、−1〜−3(その軸が高い人ほど否定的)**。
- 1 ブランドにつき **非ゼロの軸を 2〜7 個**。残りは 0。価値観軸・チャネル軸それぞれ少なくとも 1 つは非ゼロにしてください。
- ブランドの「売り」と「売り場」を考えてください。例:
  - 第3のビール(金麦・本麒麟): `val_price:+3, val_brand:-1, ch_super:+2, ch_conv:+1`
  - プレミアムビール(一番搾り・スーパードライ): `val_brand:+2, val_quality:+1, ch_super:+1, ch_conv:+2`
  - 高価格帯の美白化粧品: `val_quality:+2, val_splurge:+2, val_brand:+1, val_price:-2, ch_dept:+2, ch_drug:+1`
  - プチプラのシートマスク: `val_price:+3, val_trend:+2, ch_drug:+3, ch_online:+1`
  - サロンパス(貼り薬): `val_brand:+2, val_quality:+1, ch_drug:+3`
  - セブンプレミアム強炭酸水(PB): `val_price:+3, val_conv:+1, ch_conv:+3, val_brand:-1`
  - ユニクロ: `val_price:+2, val_quality:+1, val_conv:+1, ch_mall:+2, ch_online:+1`
  - 百貨店クレカ・高級車・ジン等の嗜好品: `val_splurge`, `val_design`, `val_brand` を正に、`val_price` を負に
  - 通信教育・引越し・保険などサービス: チャネルは `ch_online` や `ch_catalog` を使い、価値観は `val_info`, `val_quality` など
- 同じカテゴリでもブランドの価格帯・ポジショニング(PB / 定番 / プレミアム / 新興・トレンド)で向きを変えてください。これが最も重要です。
- 対象には学習側(set=train)も含まれます。全ブランドについて同じ基準で指定してください。

## 入力
- `config/llm_drv/targets.csv`: brand, category, question(何を聞いた設問か), set
- `config/llm_drv/axes.csv`: axis, group, description, items(対応する調査項目。参考)

## 出力
`config/llm_drv/drv_<モデル名>.csv` に、ヘッダ付き・ワイド形式で書いてください:
`brand,val_price,val_quality,val_brand,val_trend,val_design,val_conv,val_info,val_eco,val_splurge,ch_conv,ch_gms,ch_super,ch_drug,ch_dept,ch_mall,ch_elec,ch_online,ch_catalog,ch_fastfood`
- brand は targets.csv の brand の綴りそのまま。232 行(targets.csv の各行に 1 行。「三井不動産」のように 2 回出るブランドは同じ値で 2 行書いて構いません)。
- 全セルに整数(−3〜3)を入れてください(空欄不可)。
- 最後にブランドの抜けと綴り、値域、各行の非ゼロ数(2〜7)を確認してください。

## 厳守事項
- 読んでよいファイルは `config/llm_drv/` 内の 3 ファイル(PROMPT.md, targets.csv, axes.csv)だけです。ワークスペース内の他のファイルを読む・検索する・一覧することは禁止です。
- Web 検索は行わず、あなたの知識で判断してください。CSV を書き出すためにツールを使うのは構いません。

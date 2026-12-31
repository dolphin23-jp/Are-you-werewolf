# Are you werewolf?

**[GitHub Pages でプレイする](https://dolphin23-jp.github.io/Are-you-werewolf/)**

円卓を囲む17人で、人間1人とAI16人が対戦するチャット人狼です。
スマホ・PCどちらでも、名前を入力して「ゲームを始める」を押すと遊べます。

## ブラウザ版の遊び方

- 初回はブラウザでPythonを実行するためのデータを読み込みます。APIキーやアプリのインストールは不要です。
- 役職を確認して集会場へ。顔をタップすると、その人の発言、公開された判定、投票履歴、自分用メモを開けます。
- 吹き出しをタップすると元の発言へ移動します。画面下部のチャットを広げると、日別表示、引用返信、議論の一時停止が使えます。
- 役職を名乗るときは「占い師CO。アカリは白です。」のように明示します。「手帳」で公開された申告を確認できます。
- 「投票へ進む」で議論を終了します。投票や夜の行動では、相手の顔から候補を選び、画面のボタンで確定します。投票結果の画面で各回の票の内訳を確認できます。

Pages版は端末内で動くルールベースのAIを使用し、発言は定型文と盤面情報から作ります。外部AIの利用料はかかりません。
試合はタブ内で進行し、ページを再読み込みしたり閉じたりすると終了します。
生成AIと対戦したい場合は、下記のサーバー版を使用してください。

## 本番APIを使う前の検証モック

**[検証モックを開く](https://dolphin23-jp.github.io/Are-you-werewolf/?mode=history)** ・ **[シード値2で試す](https://dolphin23-jp.github.io/Are-you-werewolf/?mode=history&seed=2)**

通常対戦と同じ円卓で、発言や投票を変えて反応を比較できます。どちらも端末内で動きます。

1. 「検証モック」を選択します。シード値が同じなら配役も同じです。空欄のときは自動で決まり、試合後に確認できます。
2. 例えばシード値2で議論を始め、「ハルト、誰を疑ってる？」と送ってみてください。生きている相手の名前から始めるか、相手の発言に返信し、末尾に「？」を付けると本人が答えます。「昨日は誰に投票した？」なども試せます。宛先は「@名前」、引用元の発言者、文頭の名前の順で決まります。
3. 「指定：ソウタ」で吊り先を提案できます。「指定撤回」で自分の提案を取り消せます。提案は各自が投票先を決める材料の一つです。
4. 議論中は「手帳」から自分の吊り提案・CO・判定を撤回できます。内容を確認して「撤回を発言」を押すと全体に伝わります。COを撤回すると自分が出した判定も取り消され、過去の発言はログに残ります。
5. 人狼のときは「人狼チャット」の「襲撃の相談」から候補を選んで送信できます。仲間の返事を参考にしてください。提案は襲撃先の決定材料になり、採用は確約されません。
6. 脱落後に「早送り」を押すと、残りのAI発言と投票を順番に処理して次の結果へ進みます。
7. 終了後に「投票・夜の行動の理由を見る」を開き、日別にAIの判断材料を確認します。「同じ配役で試す」で最初からやり直せます。比較時は発言を入れる順番や、議論を終えるタイミングも揃えてください。

過去15試合の公開発言1,409件から選んだ99の表現を、現在の名前や判定、投票履歴に合わせて使います。さらに、17人村330試合の昼の公開発言125,553件から、時期ごとの短い発言・質問・投票や夜の話題の割合を集計しました。この傾向に合わせて新しく書いた台詞を、各人の口調と現在の公開情報に合わせて使い分けます。研究用の実ログや参加者名は配信しません。

初日は役職の名乗りや意見を確認し、中盤は票替え、前夜の犠牲者、判定の食い違いに注目します。生存者が6人以下になると、残った人の投票と発言を見直す台詞が増えます。投票・占い・護衛・襲撃には、サーバー版の陣営別評価や候補の優先順位を使います。過去の試合をそのまま再生する機能はありません。生成AIや本番の推論処理全体は動かさないため、自由な会話の理解や本番での勝率の評価には限界があります。

終了後にダウンロードするJSONの `mock_decisions` にAIの行動と判断材料、`mock_sources` に使用した表現の元ファイル（`backend/artifacts/` 以下）と発言IDを記録します。新作の台詞を使った箇所は `mock_patterns` に発言ID・話題・口調を記録します。JSONにはこの試合の全役職や非公開チャットも含まれるため、共有する際は内容を確認してください。

## 構成

```
are-you-werewolf/
  backend/    Python。共通ゲームエンジン、ブラウザ版の対戦AI、サーバー版のFastAPIと生成AI
  frontend/   Vite + React + TypeScript
```

## ゲームルール(17人)

| 役職 | 人数 | 陣営 |
|---|---|---|
| 村人 | 7 | 村人陣営 |
| 人狼 | 3 | 人狼陣営 |
| 狂人 | 1 | 人狼陣営 |
| 占い師 | 1 | 村人陣営 |
| 霊媒師 | 1 | 村人陣営 |
| 狩人 | 1 | 村人陣営 |
| 妖狐 | 1 | 妖狐陣営 |
| 共有者 | 2 | 村人陣営 |

## サーバー版で遊ぶ（GitHub Codespaces）

ブラウザだけで完結します。パソコンへのインストールは一切不要です。

1. GitHub のリポジトリページで **Code → Codespaces → Create codespace** をクリック
2. ブラウザ上で VS Code が開き、自動セットアップが走る(数分)
3. ターミナルで次を実行

   ```bash
   bash .devcontainer/start.sh
   ```

4. 下部の **ポート** タブに出る **8000番** のURLを開くと遊べます

APIキーを設定しなくても、**モックAI相手にそのまま遊べます**(通信費ゼロ)。
OpenAI API を使う場合は次項へ。

## APIキーの入力手順(GitHub の設定画面)

> **このリポジトリは公開(public)です。APIキーはリポジトリのファイルには絶対に書きません。**
> GitHub の Secrets 画面に入力すると、Codespace に環境変数として渡されます。

GitHub の [Codespaces secrets](https://github.com/settings/codespaces) で、このリポジトリだけに次の3つを登録します。

| 名前 | 値 |
| --- | --- |
| `WEREWOLF_LLM_PROVIDER` | `openai` |
| `OPENAI_API_KEY` | [OpenAI で発行したキー](https://platform.openai.com/api-keys) |
| `WEREWOLF_ACCESS_PASSWORD` | 長いランダムなパスワード |

Claude から移行する場合はプロバイダを変更し、OpenAI のキーを追加します。既存のパスワードは引き続き使えます。
Codespace を停止して再起動し、`/api/health` の `llm_provider` が `openai` になっていることを確認します。
ログイン名は `werewolf` です。ローカルでは `backend/.env.example` を `backend/.env` にコピーして同じ値を設定できます。

### OpenAI 標準モード

`WEREWOLF_LLM_PROVIDER=openai` で、`WEREWOLF_OPENAI_MODEL` が未設定なら標準モードになります。
以前の設定にモデル名が残っている場合は `WEREWOLF_OPENAI_MODEL=standard` に変更してください。
再起動後、`/api/health` の `llm_model` が `standard` になります。3モデルを利用できるプロジェクトのキーが必要です。

| 場面 | モデル | 推論量 |
| --- | --- | --- |
| 通常発言・短い反応 | GPT-6 Luna | none |
| 指名質問への回答 | GPT-6 Luna | low |
| グレー考察・結果報告・反論・議論の要約・投票・夜行動 | GPT-6.1 Terra | low |
| 人狼・共有者の作戦会議 | GPT-6.1 Terra | medium |
| 生存4人以下の議論・投票 | GPT-6.2 Sol | medium |

終盤の判定を優先します。配役を漏らさないよう、生存者数だけを使います。
考察と発言は同じリクエストで生成します。ゲーム全体で同時実行数は最大6件で、全モデルの費用を合算します。
モデルごとの使用比率は展開によって変わります。

API は従量課金です。`WEREWOLF_SESSION_MAX_COST_USD` は1ゲームの概算上限で、キャッシュ割引を含めず、通信失敗時も見積額を計上します。
従来の Claude も `WEREWOLF_LLM_PROVIDER=anthropic` と `WEREWOLF_ANTHROPIC_API_KEY` で選択できます。

### 別の選択肢: luna(gpt-6-luna、休眠中)

以前の実プロバイダ **gpt-6-luna**(OpenAI互換API)も選べます。これまでの計測
(`docs/approach-reset-2026-10.md` の §2.1b など)はこのモデルの値です。使う場合は
Codespaces secrets に `WEREWOLF_LLM_PROVIDER=luna`、`LUNA_API_KEY`(実際のキー)、
`LUNA_BASE_URL`(OpenAI互換エンドポイントURL)を登録します。モデルは `LUNA_MODEL`
(既定 `gpt-6-luna`)、思考量は `LUNA_REASONING_EFFORT=low` などで変えられます。
luna も課金があるので、`WEREWOLF_ACCESS_PASSWORD` が空ならサーバーは起動しません
(ローカル専用の `WEREWOLF_ALLOW_OPEN_ACCESS=true` は anthropic と同じ)。luna には料金表が
無いため、セッションの上限は金額ではなく要求数(1セッション5000要求)で掛かります。

## 推論エンジン(v3 / v2 / legacy)

AIの疑い・投票・夜行動・発言は既定で **v3** エンジンが担います。事実台帳・論理
ソルバー・検証・発言順・公開義務(結果の公開、CO)はコードが保証し、**誰を疑うか・
誰に投票するか・夜に何をするか・何を言うかは、モデルが「盤面メモ」を読んで決めます**。
発言はチャット調で、定型文は挿入しません。同じモデル(gpt-6-luna)・同じシードで比べると、
v3 は v2 より約4倍速く(27分と1時間53分)、呼び出しの失敗がありませんでした
(`docs/approach-reset-2026-10.md` の §2.1b)。

**v2**(`WEREWOLF_REASONING_ENGINE=v2`)は、コードが結論を決め、モデルは言い回し
だけを担当する以前の方式です。比較用に残してあり、保守のみです。**legacy** は、
投票・夜行動・発言内容のすべてをモデルに任せる、さらに前の方式です。どちらも
`WEREWOLF_LLM_PROVIDER` と同じ要領で、Codespaces secrets・`backend/.env`・Docker の
環境変数のいずれかに設定すると切り替わります。反映確認は `/api/health` の
`"reasoning_engine"` で行えます(`v3` が既定)。

> Codespaces secrets や常設デプロイの環境変数に、以前の値(`v2` など)が
> 残っていると、そちらが優先されます。v3 にしたい場合は、その設定を削除するか
> `v3` に直してください。

Claude の思考量は、議論・投票・夜行動・チャットごとに `WEREWOLF_ANTHROPIC_EFFORT_*` で
変えられます(既定は議論とチャットが `low`、投票と夜行動が `medium`。`docs/evaluation.md`)。

### ローカルで動かす場合(任意)

```bash
cd backend
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env      # ここにキーを書く(.env は gitignore 済み)
cd ../frontend && pnpm install && pnpm build
cd ../backend && uvicorn app.main:app --reload
```

`.env` が git から見えないことは次で確認できます(**何も出なければ安全**)。

```bash
git status --porcelain backend/.env
```

### なぜ公開リポジトリでも安全か

- キーはリポジトリのファイルに一切書きません。GitHub の Secrets 画面(または
  gitignore 済みの `backend/.env`)にだけ入力します。
- APIキーは**バックエンドのプロセス内のみ**で使われます。フロントエンドは
  自分と同じオリジンにリクエストするだけで、キーを一切知りません。
- **`VITE_` 接頭辞の変数にキーを書かないでください。** Viteは `VITE_*` を
  ブラウザ向けバンドルに埋め込むため、書くと全訪問者にキーが露出します。
  LLMのキーは常にバックエンド側(`OPENAI_API_KEY`、Claude なら `WEREWOLF_ANTHROPIC_API_KEY`、luna なら `LUNA_API_KEY`)に
  置いてください。
- CI(`.github/workflows/ci.yml`)はモックだけで動き、キーを一切使いません。キーを使うのは
  手動実行だけの評価ワークフローで、GitHub の Actions secrets から渡します。
- 実環境変数は `.env` より優先されます。Codespaces や各種ホスティングの
  環境変数設定に登録すれば、コードも `.env` も不要です。

万一キーをコミットしてしまった場合は、履歴から消すより先に
**発行元(Anthropic Console)でそのキーを失効(revoke)させ、新しいキーを再発行**してください。

## 構成上のポイント: 単一ポート

バックエンド(FastAPI)がビルド済みのフロントエンドも配信します。
API・画面・WebSocket がすべて同一オリジンなので:

- 転送するポートが1つで済む(Codespaces のポート転送と相性が良い)
- CORS 設定が不要
- WebSocket はページのスキームを継承するため、Codespaces の HTTPS 転送でも
  `wss://` が自動的に使われる

フロントエンドを開発サーバーで動かす場合(`pnpm dev`)も、Vite が `/api` と
`/ws` をバックエンドへプロキシするので、コード側は常に同一オリジン前提の
1経路だけで済みます。

## 常設デプロイ(Docker)

Codespaceを毎回起動せず、スマートフォンなどから同じURLで遊ぶ場合は、付属の
`Dockerfile`をWebサービス型のホスティングへデプロイします。サービスには最低限、
次のSecretを設定してください。

```text
WEREWOLF_LLM_PROVIDER=openai
OPENAI_API_KEY=<実際のキー>
WEREWOLF_OPENAI_MODEL=standard
WEREWOLF_ACCESS_PASSWORD=<長いランダムなパスワード>
WEREWOLF_SESSION_MAX_COST_USD=30
```

公開URLを第三者に使われるとAPI費用が発生するため、`WEREWOLF_ACCESS_PASSWORD`は
必ず設定してください(課金対象のプロバイダでは、未設定だとサーバーが起動しません)。ブラウザの
認証画面ではユーザー名`werewolf`と、設定したパスワードを入力します。`/api/health`だけは
ホスティングの死活監視用に認証不要です。OpenAI 側の利用額も確認してください。

```bash
docker build -t are-you-werewolf .
docker run --rm -p 8000:8000 --env-file backend/.env are-you-werewolf
```

`--env-file` は値をそのまま渡し、行末の `# コメント`・空白・引用符を取り除きません。
`backend/.env` では、コメントは値とは別の行に書き、値を引用符で囲まないでください
(`.env.example` はその形にしてあります)。`KEY=  # コメント` と書くと、空のつもりの値が
コメントの文字列になります。`WEREWOLF_ACCESS_PASSWORD` だけは空白のあとに `#` が続く値を
空として扱いますが、`KEY=#...` の形やほかの設定は守られません。

現在のゲームセッションはメモリ保存なので、サービスは1インスタンスで運用し、
プレイ中に再起動・スケールダウンしない設定にしてください。

```bash
# 画面のホットリロードが欲しいときだけ、2つ起動する
cd backend && uvicorn app.main:app --reload   # ターミナル1
cd frontend && pnpm dev                        # ターミナル2 → localhost:5173
```

## テスト

```bash
# バックエンド(全てモックプロバイダ、ネットワーク不要)
cd backend && pytest

# フロントエンド
cd frontend && pnpm test
```

ヘッドレスでAIの挙動を確認したい場合:

```bash
cd backend && python scripts/dry_run.py --seed 1 --provider mock
```

## AIの品質評価

日本語の自然さ・人格の維持・役職整合性・矛盾・人狼の連携・JSON成功率・応答時間・
実コストを測る評価ハーネスがあります。

**スマホだけで実行できます**: リポジトリの **Actions** タブ →
**AI評価** → **Run workflow** をタップすると評価が走り、レポートが実行ページに
そのまま表示されます(ターミナル不要)。

ターミナルから実行する場合:

```bash
cd backend
python scripts/check_llm.py                                       # まず接続確認(少ない呼び出しだけ)
python scripts/evaluate.py --games 1 --provider anthropic --max-cost 20
```

`--provider anthropic` では、費用の上限 `--max-cost`(USD)の指定が必須です。推定費用が
上限を超えそうになると、その呼び出しを送らずに評価を止めます。

詳細は `docs/evaluation.md` を参照してください。モデル・思考量ごとの応答時間を測る
「レイテンシ測定」と、AIの発言を人間が見分けられるかを測る人間判定クイズは
`docs/measurement-scripts.md` にあります。

人間がプレイするゲームでは、`/api/health` が `llm_model` を返し、ゲーム画面の取得結果
(`/view`)に `ai_budget_exhausted`・`ai_cost_usd` が入ります。セッションの費用上限
(`WEREWOLF_SESSION_MAX_COST_USD`)に達するとAIは発言・投票を止め、画面に知らせが出ます。
`WEREWOLF_LOG_LEVEL` はアプリ自身のログ(プロバイダの失敗の警告を含む)にも効きます。

## 設計ドキュメント

実装計画・設計思想の詳細は `docs/architecture.md` を参照してください。
現在の優先順位と、実プロバイダを Anthropic に切り替えた理由・設定は
`docs/approach-reset-2026-10.md`(§11)にあります。

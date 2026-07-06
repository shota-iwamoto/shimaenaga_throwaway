import marimo

__generated_with = "0.20.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Shimaenaga ランキングサンプル

    **Attentive Histogram GBDT** による学習ランキング(Learning to Rank)デモです。
    `ShimaenagaRanker`(LambdaMART, `objective="lambdarank"`)を使い、
    合成した検索ログ風データで各クエリ内のドキュメントを関連度順に並べ替えます。

    - 各 **クエリ** は複数のドキュメント(候補)を持ちます。
    - 各ドキュメントには `0〜4` の **関連度(relevance grade)** が付与されています。
    - モデルはクエリ内でドキュメントのスコアを学習し、**NDCG** で評価します。

    下のスライダーで **Tier** やハイパーパラメータを変えると、結果が自動で再計算されます。
    """)
    return


@app.cell
def _():
    import numpy as np

    from shimaenaga import ShimaenagaRanker

    return ShimaenagaRanker, np


@app.cell
def _(np):
    # ── 合成 Learning-to-Rank データセット ────────────────────────────
    # 各クエリは docs_per_query 件のドキュメントを持つ。関連度は隠れた
    # 線形結合に基づいて 0..4 のグレードへ離散化する(現実のクリックログを模倣)。
    rng = np.random.RandomState(42)
    n_queries = 300
    docs_per_query = 12
    n_features = 10

    def make_query(rs):
        feats = rs.randn(docs_per_query, n_features).astype(np.float32)
        latent = feats[:, 0] * 1.5 - feats[:, 1] + 0.7 * feats[:, 2]
        latent += rs.randn(docs_per_query) * 0.3  # ノイズ
        norm = (latent - latent.min()) / (np.ptp(latent) + 1e-9)
        grades = np.clip(np.round(norm * 4), 0, 4).astype(np.float32)
        return feats, grades

    X_all, y_all = [], []
    for _ in range(n_queries):
        _f, _g = make_query(rng)
        X_all.append(_f)
        y_all.append(_g)

    X = np.vstack(X_all)
    y = np.concatenate(y_all)
    # 全クエリが同サイズなので group は一定値の配列
    n_train_q = 240
    group_train = np.full(n_train_q, docs_per_query, np.int32)
    group_test = np.full(n_queries - n_train_q, docs_per_query, np.int32)

    split = n_train_q * docs_per_query
    X_train, y_train = X[:split], y[:split]
    X_test, y_test = X[split:], y[split:]
    return (
        X_test,
        X_train,
        docs_per_query,
        group_test,
        group_train,
        n_features,
        n_queries,
        n_train_q,
        y_test,
        y_train,
    )


@app.cell(hide_code=True)
def _(docs_per_query, mo, n_features, n_queries, n_train_q):
    mo.md(f"""
    ## データセット(合成)

    - クエリ数: `{n_queries}`(学習 `{n_train_q}` / 検証 `{n_queries - n_train_q}`)
    - クエリあたりドキュメント数: `{docs_per_query}`
    - 特徴量: `{n_features}` 個
    - 関連度グレード: `0`(無関係)〜 `4`(高関連)
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    tier = mo.ui.dropdown(
        options={
            "Tier-0: 純粋GBDT(注意なし)": 0,
            "Tier-1: Attentive Readout": 1,
            "Tier-2: + Self-Attention": 2,
        },
        value="Tier-1: Attentive Readout",
        label="Tier(注意機構)",
    )
    num_iterations = mo.ui.slider(
        50, 400, value=100, step=50, label="num_iterations(反復数)", show_value=True
    )
    learning_rate = mo.ui.slider(
        0.01, 0.3, value=0.1, step=0.01, label="learning_rate(学習率)", show_value=True
    )
    num_tokens = mo.ui.slider(
        2, 8, value=4, step=1, label="num_tokens(トークン数)", show_value=True
    )
    num_heads = mo.ui.slider(
        1, 4, value=2, step=1, label="num_heads(注意ヘッド数)", show_value=True
    )

    controls = mo.vstack(
        [tier, num_iterations, learning_rate, num_tokens, num_heads]
    )
    mo.md(f"## ハイパーパラメータ\n{controls}")
    return learning_rate, num_heads, num_iterations, num_tokens, tier


@app.cell
def _(
    ShimaenagaRanker,
    X_train,
    group_train,
    learning_rate,
    num_heads,
    num_iterations,
    num_tokens,
    tier,
    y_train,
):
    ranker = ShimaenagaRanker(
        tier=tier.value,
        num_tokens=num_tokens.value,
        num_heads=num_heads.value,
        d_attn=4,
        num_iterations=num_iterations.value,
        learning_rate=learning_rate.value,
        token_num_leaves=16,
        gate_num_leaves=8,
        inner_refit_steps=2,
        min_data_in_leaf=5,
        lambda_v=1.0,
        lambda_q=0.1,
        lambda_k=0.1,
        seed=42,
    )
    ranker.fit(X_train, y_train, group=group_train)
    return (ranker,)


@app.cell
def _(X_test, group_test, np, ranker, y_test):
    from sklearn.metrics import ndcg_score

    scores = ranker.predict(X_test)

    # クエリ(group)ごとに NDCG@k を計算して平均する。
    def mean_ndcg(y_true, y_score, groups, k):
        vals = []
        offset = 0
        for g in groups:
            true_g = y_true[offset : offset + g]
            score_g = y_score[offset : offset + g]
            vals.append(ndcg_score([true_g], [score_g], k=k))
            offset += g
        return float(np.mean(vals))

    ndcg5 = mean_ndcg(y_test, scores, group_test, k=5)
    ndcg10 = mean_ndcg(y_test, scores, group_test, k=10)
    return mean_ndcg, ndcg10, ndcg5, scores


@app.cell(hide_code=True)
def _(mo, ndcg10, ndcg5):
    mo.hstack(
        [
            mo.stat(f"{ndcg5:.4f}", label="NDCG@5", caption="上位5件の順位品質"),
            mo.stat(f"{ndcg10:.4f}", label="NDCG@10", caption="上位10件の順位品質"),
        ],
        justify="start",
        gap=2,
    )
    return


@app.cell(hide_code=True)
def _(docs_per_query, mo, np, scores, y_test):
    # 先頭クエリで「予測スコア順に並べたときの関連度」を確認する。
    g0_true = y_test[:docs_per_query]
    g0_score = scores[:docs_per_query]
    order = np.argsort(-g0_score)  # スコア降順

    rows = "\n".join(
        f"| {rank + 1} | {g0_score[idx]:.3f} | {int(g0_true[idx])} |"
        for rank, idx in enumerate(order)
    )
    mo.md(
        f"""
        ## 検証クエリ #0 のランキング結果

        モデルの予測スコアで降順に並べた結果です。
        上位ほど関連度(右列)が高ければ、ランキングが成功しています。

        | 予測順位 | 予測スコア | 真の関連度 |
        |:--:|:--:|:--:|
        {rows}
        """
    )
    return


@app.cell(hide_code=True)
def _(group_test, mean_ndcg, np, scores, y_test):
    import matplotlib.pyplot as plt

    # 検証クエリごとの NDCG@5 分布
    per_query = []
    _offset = 0
    for _g in group_test:
        per_query.append(
            mean_ndcg(
                y_test[_offset : _offset + _g],
                scores[_offset : _offset + _g],
                [_g],
                k=5,
            )
        )
        _offset += _g

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(per_query, bins=20, color="#4C78A8", edgecolor="white")
    ax.axvline(
        np.mean(per_query),
        color="red",
        ls="--",
        lw=1.5,
        label=f"mean = {np.mean(per_query):.3f}",
    )
    ax.set_xlabel("NDCG@5 (per query)")
    ax.set_ylabel("Number of queries")
    ax.set_title("Per-query NDCG@5 distribution")
    ax.legend()
    fig.tight_layout()
    fig
    return


@app.cell
def _():
    import marimo as mo

    return (mo,)


if __name__ == "__main__":
    app.run()

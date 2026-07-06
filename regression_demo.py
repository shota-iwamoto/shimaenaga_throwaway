import marimo

__generated_with = "0.20.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Shimaenaga 回帰サンプル

    **Attentive Histogram GBDT** によるサンプル回帰デモです。
    ヒストグラム GBDT にサンプルごとのトークン注意機構を組み込んだ
    `ShimaenagaRegressor` を使い、California Housing データセットで
    住宅価格(中央値)を予測します。

    下のスライダーで **Tier**(注意機構の有無)やハイパーパラメータを
    変えると、結果が自動で再計算されます。
    """)
    return


@app.cell
def _():
    import numpy as np

    from shimaenaga import ShimaenagaRegressor

    return ShimaenagaRegressor, np


@app.cell
def _(np):
    from sklearn.datasets import fetch_california_housing
    from sklearn.model_selection import train_test_split

    data = fetch_california_housing()
    X = data.data.astype(np.float32)
    y = data.target.astype(np.float32)  # 住宅価格中央値 (×10万USD)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    return X_test, X_train, data, y_test, y_train


@app.cell(hide_code=True)
def _(X_test, X_train, data, mo):
    mo.md(f"""
    ## データセット

    - データ: **California Housing**
    - 学習データ: `{X_train.shape[0]:,}` 件 / 検証データ: `{X_test.shape[0]:,}` 件
    - 特徴量(`{X_train.shape[1]}` 個): {", ".join(f"`{n}`" for n in data.feature_names)}
    - 目的変数: 住宅価格の中央値(単位: 10万USD)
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
        50, 500, value=200, step=50, label="num_iterations(反復数)", show_value=True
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
    ShimaenagaRegressor,
    X_train,
    learning_rate,
    num_heads,
    num_iterations,
    num_tokens,
    tier,
    y_train,
):
    model = ShimaenagaRegressor(
        tier=tier.value,
        num_tokens=num_tokens.value,
        num_heads=num_heads.value,
        d_attn=4,
        num_iterations=num_iterations.value,
        learning_rate=learning_rate.value,
        token_num_leaves=16,
        gate_num_leaves=8,
        inner_refit_steps=2,
        min_data_in_leaf=20,
        lambda_v=1.0,
        lambda_q=0.1,
        lambda_k=0.1,
        seed=42,
    )
    model.fit(X_train, y_train)
    return (model,)


@app.cell
def _(X_test, model, y_test):
    from sklearn.metrics import (
        mean_absolute_error,
        r2_score,
        root_mean_squared_error,
    )

    y_pred = model.predict(X_test)
    rmse = root_mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    return mae, r2, rmse, y_pred


@app.cell(hide_code=True)
def _(mae, mo, r2, rmse):
    mo.hstack(
        [
            mo.stat(f"{rmse:.4f}", label="RMSE", caption="平方根平均二乗誤差"),
            mo.stat(f"{mae:.4f}", label="MAE", caption="平均絶対誤差"),
            mo.stat(f"{r2:.4f}", label="R²", caption="決定係数"),
        ],
        justify="start",
        gap=2,
    )
    return


@app.cell(hide_code=True)
def _(y_pred, y_test):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_test, y_pred, s=8, alpha=0.3, edgecolors="none")
    lims = [
        float(min(y_test.min(), y_pred.min())),
        float(max(y_test.max(), y_pred.max())),
    ]
    ax.plot(lims, lims, "r--", lw=1.5, label="perfect (y = y_hat)")
    ax.set_xlabel("Actual (x100k USD)")
    ax.set_ylabel("Predicted (x100k USD)")
    ax.set_title("Predicted vs Actual")
    ax.legend()
    ax.set_aspect("equal")
    fig.tight_layout()
    fig
    return


@app.cell
def _():
    import marimo as mo

    return (mo,)


if __name__ == "__main__":
    app.run()

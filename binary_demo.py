import marimo

__generated_with = "0.20.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Shimaenaga バイナリ分類サンプル

    **Attentive Histogram GBDT** による二値分類デモです。
    ヒストグラム GBDT にサンプルごとのトークン注意機構を組み込んだ
    `ShimaenagaClassifier`(`num_class=1`)を使い、Breast Cancer データセット
    (569 件・30 特徴量)で腫瘍が良性か悪性かを判定します。

    下のスライダーで **Tier**(注意機構の有無)やハイパーパラメータを
    変えると、結果が自動で再計算されます。
    """)
    return


@app.cell
def _():
    import numpy as np

    from shimaenaga import ShimaenagaClassifier

    return ShimaenagaClassifier, np


@app.cell
def _(np):
    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import train_test_split

    data = load_breast_cancer()
    X = data.data.astype(np.float32)
    y = data.target  # 0=malignant(悪性), 1=benign(良性)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=0, stratify=y
    )
    return X_test, X_train, data, y_test, y_train


@app.cell(hide_code=True)
def _(X_test, X_train, data, mo):
    mo.md(f"""
    ## データセット

    - データ: **Breast Cancer Wisconsin**(scikit-learn 付属)
    - 学習データ: `{X_train.shape[0]}` 件 / 検証データ: `{X_test.shape[0]}` 件
    - 特徴量: `{X_train.shape[1]}` 個
    - クラス: `{data.target_names[0]}`(悪性, label=0) / `{data.target_names[1]}`(良性, label=1)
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
        50, 400, value=150, step=50, label="num_iterations(反復数)", show_value=True
    )
    learning_rate = mo.ui.slider(
        0.01, 0.3, value=0.05, step=0.01, label="learning_rate(学習率)", show_value=True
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
    ShimaenagaClassifier,
    X_train,
    learning_rate,
    num_heads,
    num_iterations,
    num_tokens,
    tier,
    y_train,
):
    clf = ShimaenagaClassifier(
        num_class=1,  # binary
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
        seed=0,
    )
    clf.fit(X_train, y_train)
    return (clf,)


@app.cell
def _(X_test, clf, y_test):
    from sklearn.metrics import (
        accuracy_score,
        log_loss,
        roc_auc_score,
    )

    y_pred = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)  # shape (n, 2)
    pos_proba = y_proba[:, 1]

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, pos_proba)
    ll = log_loss(y_test, y_proba)
    return acc, auc, ll, pos_proba, y_pred


@app.cell(hide_code=True)
def _(acc, auc, ll, mo):
    mo.hstack(
        [
            mo.stat(f"{acc:.4f}", label="Accuracy", caption="正解率"),
            mo.stat(f"{auc:.4f}", label="AUC-ROC", caption="ROC 曲線下面積"),
            mo.stat(f"{ll:.4f}", label="Log-loss", caption="対数損失"),
        ],
        justify="start",
        gap=2,
    )
    return


@app.cell(hide_code=True)
def _(data, mo, y_pred, y_test):
    from sklearn.metrics import classification_report

    report = classification_report(
        y_test, y_pred, target_names=list(data.target_names)
    )
    mo.md(f"## クラス別レポート\n```\n{report}\n```")
    return


@app.cell(hide_code=True)
def _(auc, pos_proba, y_test):
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    fpr, tpr, _ = roc_curve(y_test, pos_proba)

    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot(fpr, tpr, lw=2, label=f"ROC (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], "r--", lw=1, label="random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend(loc="lower right")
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

import marimo

__generated_with = "0.20.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Shimaenaga MNIST 画像分類サンプル

    **Attentive Histogram GBDT** による手書き数字(MNIST, 28×28 = 784 画素)
    の 10 クラス分類デモです。各画素を特徴量として `ShimaenagaClassifier` に与え、
    トークン注意機構で画素グループ間の相互作用を学習します。

    > MNIST は 70,000 枚と大きいため、学習時間を抑える目的でサブサンプリング
    > しています。下のスライダーで学習枚数・反復数や **Tier** を変えると、
    > 結果が自動で再計算されます(枚数・反復数を上げると時間がかかります)。
    """)
    return


@app.cell
def _():
    import numpy as np

    from shimaenaga import ShimaenagaClassifier

    return ShimaenagaClassifier, np


@app.cell(hide_code=True)
def _(mo):
    train_size = mo.ui.slider(
        2000, 20000, value=8000, step=2000, label="学習枚数", show_value=True
    )
    test_size = mo.ui.slider(
        1000, 5000, value=2000, step=1000, label="検証枚数", show_value=True
    )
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
        30, 150, value=80, step=10, label="num_iterations(反復数)", show_value=True
    )
    learning_rate = mo.ui.slider(
        0.05, 0.3, value=0.15, step=0.05, label="learning_rate(学習率)", show_value=True
    )
    num_tokens = mo.ui.slider(
        7, 49, value=16, step=7, label="num_tokens(トークン数)", show_value=True
    )
    num_heads = mo.ui.slider(
        1, 4, value=2, step=1, label="num_heads(注意ヘッド数)", show_value=True
    )

    controls = mo.vstack(
        [
            train_size,
            test_size,
            tier,
            num_iterations,
            learning_rate,
            num_tokens,
            num_heads,
        ]
    )
    mo.md(f"## 設定\n{controls}")
    return (
        learning_rate,
        num_heads,
        num_iterations,
        num_tokens,
        test_size,
        tier,
        train_size,
    )


@app.cell
def _(np, test_size, train_size):
    from sklearn.datasets import fetch_openml
    from sklearn.model_selection import train_test_split

    # MNIST 784 をダウンロード(初回のみ。以降は scikit-learn がキャッシュ)。
    mnist = fetch_openml("mnist_784", version=1, as_frame=False)
    X_all = mnist.data.astype(np.float32) / 255.0  # 0..1 に正規化
    y_all = mnist.target.astype(np.int64)

    X_train, X_test, y_train, y_test = train_test_split(
        X_all,
        y_all,
        train_size=train_size.value,
        test_size=test_size.value,
        random_state=0,
        stratify=y_all,
    )
    return X_test, X_train, y_test, y_train


@app.cell(hide_code=True)
def _(X_test, X_train, mo):
    mo.md(f"""
    ## データセット

    - データ: **MNIST**(手書き数字, OpenML `mnist_784`)
    - 学習データ: `{X_train.shape[0]:,}` 枚 / 検証データ: `{X_test.shape[0]:,}` 枚
    - 特徴量: `{X_train.shape[1]}` 画素(28×28, 0〜1 に正規化)
    - クラス数: `10`(数字 0〜9)
    """)
    return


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
        num_class=10,  # 0〜9 の 10 クラス softmax
        tier=tier.value,
        num_tokens=num_tokens.value,  # 784 画素を画素グループ(トークン)に分割
        num_heads=num_heads.value,
        d_attn=4,
        num_iterations=num_iterations.value,
        learning_rate=learning_rate.value,
        token_num_leaves=16,
        gate_num_leaves=8,
        inner_refit_steps=2,
        min_data_in_leaf=10,
        lambda_v=1.0,
        lambda_q=0.1,
        lambda_k=0.1,
        seed=0,
    )
    clf.fit(X_train, y_train)
    return (clf,)


@app.cell
def _(X_test, clf, y_test):
    from sklearn.metrics import accuracy_score, log_loss

    y_pred = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)
    acc = accuracy_score(y_test, y_pred)
    ll = log_loss(y_test, y_proba, labels=list(range(10)))
    return acc, ll, y_pred


@app.cell(hide_code=True)
def _(acc, ll, mo):
    mo.hstack(
        [
            mo.stat(f"{acc:.4f}", label="Accuracy", caption="正解率"),
            mo.stat(f"{ll:.4f}", label="Log-loss", caption="対数損失"),
        ],
        justify="start",
        gap=2,
    )
    return


@app.cell(hide_code=True)
def _(X_test, np, y_pred, y_test):
    import matplotlib.pyplot as plt

    # 検証データから 20 枚を表示し、予測ラベルを確認する。
    # 正解は黒、誤りは赤で表示。
    rng_view = np.random.RandomState(0)
    idxs = rng_view.choice(len(X_test), size=20, replace=False)

    fig_s, axes = plt.subplots(4, 5, figsize=(8, 6.6))
    for ax, idx in zip(axes.ravel(), idxs):
        ax.imshow(X_test[idx].reshape(28, 28), cmap="gray")
        correct = y_pred[idx] == y_test[idx]
        ax.set_title(
            f"pred={y_pred[idx]} / true={y_test[idx]}",
            fontsize=8,
            color="black" if correct else "red",
        )
        ax.axis("off")
    fig_s.suptitle("Sample predictions (red = misclassified)")
    fig_s.tight_layout()
    fig_s
    return


@app.cell(hide_code=True)
def _(y_pred, y_test):
    import matplotlib.pyplot as plt2
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(y_test, y_pred, labels=list(range(10)))

    fig_c, ax_c = plt2.subplots(figsize=(6, 5.5))
    im = ax_c.imshow(cm, cmap="Blues")
    ax_c.set_xticks(range(10))
    ax_c.set_yticks(range(10))
    ax_c.set_xlabel("Predicted")
    ax_c.set_ylabel("Actual")
    ax_c.set_title("Confusion Matrix")

    thresh = cm.max() / 2.0
    for i in range(10):
        for j in range(10):
            if cm[i, j] > 0:
                ax_c.text(
                    j,
                    i,
                    int(cm[i, j]),
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if cm[i, j] > thresh else "black",
                )
    fig_c.colorbar(im, ax=ax_c, fraction=0.046, pad=0.04)
    fig_c.tight_layout()
    fig_c
    return


@app.cell
def _():
    import marimo as mo

    return (mo,)


if __name__ == "__main__":
    app.run()

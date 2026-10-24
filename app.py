"""
K-NN ve K-Means Deney Paneli (Streamlit)

Çalıştırma:  streamlit run app.py

Sol panelin en üstünden algoritma seçilir (K-NN ya da K-Means). Sonra veri (hazır veri seti / CSV)
ve algoritma parametreleri seçilir; sağ tarafta sonuçlar anında güncellenir.
Düzen kuralı: her satır iki eşit sütundur, her panelin başlık / kontrol / grafik / açıklama
alanları sabit yüksekliktedir; böylece sol ve sağ paneller her zaman hizalıdır.
"""

import base64
import io
import re
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from matplotlib.colors import to_rgb
from matplotlib.ticker import FuncFormatter
from sklearn.cluster import KMeans, kmeans_plusplus
from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

st.set_page_config(page_title="K-NN ve K-Means Deney Paneli", layout="wide")
plt.rcParams.update({"font.size": 12, "axes.labelsize": 13, "legend.fontsize": 10, "xtick.labelsize": 11, "ytick.labelsize": 11})

MIN_SAMPLES = 20      # bundan az satırla anlamlı deney yapılamaz
MAX_CLASSES = 30      # bundan fazla sınıf varsa hedef sütun büyük ihtimalle yanlış
GRID = 160            # 2D karar sınırı ızgara çözünürlüğü
GRID3 = 16            # 3D bölge bulutu: eksen başına nokta sayısı (16^3 = 4096)
PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
           "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]
KM_COLORS = ["#4F6D8F", "#D6962A", "#C9543B", "#7A9E7E", "#9A6F9A",
             "#8C7A3F", "#3E8E8E", "#6B4A33", "#C77C97", "#8A8A8A"]   # sunumdaki küme renkleri
TEST_SIZE = 0.25      # eğitim/test bölmesi sabit
SPLIT_SEED = 42
METRICS = ["euclidean", "manhattan", "chebyshev", "minkowski"]
KM_K_MAX = 10         # K-Means için en büyük K
FIG_SIZE = (7.4, 5.0)   # tüm matplotlib grafikleri aynı boyutta çizilir

# Sabit yükseklikler (piksel): sol ve sağ paneller bu sayede her zaman hizalı kalır
CTRL_H = 80           # başlığın altındaki kontrol alanı
PANEL_H = 440         # 1. grafik satırı
CAP_H = 84            # grafik altı açıklama alanı
TABLE_H = 300         # 2. satır (tablo / grafik)
PAD = 24              # kapsayıcı payı (kaydırma çubuğu çıkmasın)


# ----------------------------------------------------------------------------
# Düzen yardımcıları
# ----------------------------------------------------------------------------
def fixed_box(height):
    """Sabit yükseklikli, kenarlıksız kapsayıcı (eski Streamlit sürümlerinde sade kapsayıcıya düşer)."""
    try:
        return st.container(height=height, border=False)
    except TypeError:
        return st.container()


def show_fig(fig, height=PANEL_H):
    """Matplotlib grafiğini sabit yükseklikli bir kutuda gösterir (genişliğe göre ölçeklenir, yüksekliği sabittir)."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120)
    plt.close(fig)
    b64 = base64.b64encode(buf.getvalue()).decode()
    st.markdown(
        f'<div style="height:{height}px;display:flex;justify-content:center;align-items:flex-start;">'
        f'<img src="data:image/png;base64,{b64}" style="max-width:100%;max-height:100%;object-fit:contain;"/></div>',
        unsafe_allow_html=True,
    )


def fail(message: str):
    """Hata mesajını göster ve uygulamayı kontrollü şekilde durdur."""
    st.error(message)
    st.stop()


def fmt_num(v):
    """Küme profili için sayı biçimi: büyükler tam sayı (56.683), küçükler tek ondalık."""
    if abs(v) >= 10:
        return f"{v:,.0f}".replace(",", ".")
    return f"{v:.1f}"


def tint(color, a=0.86):
    return tuple(x + (1 - x) * a for x in to_rgb(color))


@st.cache_data(show_spinner=False)
def read_csv_bytes(raw: bytes) -> pd.DataFrame:
    """CSV'yi okur; ayracı (, ; tab) ve Türkçe kodlamayı otomatik dener."""
    for enc in ("utf-8-sig", "cp1254", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(raw), sep=None, engine="python", encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError("Dosya kodlaması okunamadı.")


def is_id_like(name, series):
    """Kimlik benzeri sütun: adında 'id' geçen ya da her satırı farklı olan tam sayı sütunu."""
    if re.search(r"(^|[^a-z0-9])id($|[^a-z0-9])", str(name).lower()):
        return True
    s = series.dropna()
    return len(s) >= MIN_SAMPLES and pd.api.types.is_integer_dtype(s) and s.is_unique


# ----------------------------------------------------------------------------
# K-NN: model ve yardımcılar
# ----------------------------------------------------------------------------
def sync_k_from_slider():
    st.session_state["k_num"] = st.session_state["k_slider"]


def sync_k_from_number():
    st.session_state["k_slider"] = st.session_state["k_num"]


def knn_params(k, metric, p, weights):
    params = dict(n_neighbors=k, weights=weights, metric=metric)
    if metric == "minkowski":
        params["p"] = p
    return params


def build_model(k, metric, p, weights, scale):
    """Ölçekleme + K-NN. Scaler Pipeline içinde olduğu için sadece eğitim verisine fit edilir."""
    return Pipeline(
        [
            ("scaler", StandardScaler() if scale else "passthrough"),
            ("knn", KNeighborsClassifier(**knn_params(k, metric, p, weights))),
        ]
    )


@st.cache_data(show_spinner=False)
def accuracy_curve(X_tr, X_te, y_tr, y_te, ks, metric, p, weights, scale):
    """Her k için eğitim ve test doğruluğu."""
    if scale:
        sc = StandardScaler().fit(X_tr)
        X_tr, X_te = sc.transform(X_tr), sc.transform(X_te)
    train_acc, test_acc = [], []
    for k in ks:
        knn = KNeighborsClassifier(**knn_params(k, metric, p, weights)).fit(X_tr, y_tr)
        train_acc.append(knn.score(X_tr, y_tr))
        test_acc.append(knn.score(X_te, y_te))
    return train_acc, test_acc


def prepare_projection(dim, X_tr, X_te, y_tr, y_te, features, model, k, metric, p, weights, scale):
    """Karar sınırı grafiği için dim (2 veya 3) boyutlu görünüm hazırlar.

    Özellik sayısı dim'e eşitse asıl model doğrudan çizilir; fazlaysa PCA ile dim boyuta
    indirilip ayrı bir K-NN eğitilir. Özellik sayısı dim'den azsa None döner.
    """
    n_feat = len(features)
    if n_feat < dim:
        return None
    if n_feat == dim:
        return dict(model=model, Xtr=X_tr, Xte=X_te, labels=[str(f) for f in features], note="")
    Xa, Xb = X_tr, X_te
    if scale:
        sc = StandardScaler().fit(X_tr)
        Xa, Xb = sc.transform(X_tr), sc.transform(X_te)
    pca = PCA(n_components=dim, random_state=0).fit(Xa)
    Ztr, Zte = pca.transform(Xa), pca.transform(Xb)
    plot_model = build_model(k, metric, p, weights, False).fit(Ztr, y_tr)
    note = (
        f" {n_feat} özellik PCA ile {dim} boyuta indirildi (varyansın %{pca.explained_variance_ratio_.sum() * 100:.1f}'i). "
        f"Grafik bu {dim} boyutla eğitilmiş ayrı bir modeli gösterir "
        f"(test doğruluğu %{plot_model.score(Zte, y_te) * 100:.1f}); yukarıdaki yüzdeler tüm özelliklerle hesaplanır."
    )
    return dict(model=plot_model, Xtr=Ztr, Xte=Zte, labels=[f"PC{i + 1}" for i in range(dim)], note=note)


def plot_boundary(model, Xtr2, Xte2, ytr, yte, class_names, xlabel, ylabel):
    n_cls = len(class_names)
    colors = plt.cm.tab10(np.arange(n_cls) % 10)

    pts = np.vstack([Xtr2, Xte2])
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    pad = 0.08 * np.where(hi - lo > 0, hi - lo, 1.0)
    xx, yy = np.meshgrid(
        np.linspace(lo[0] - pad[0], hi[0] + pad[0], GRID),
        np.linspace(lo[1] - pad[1], hi[1] + pad[1], GRID),
    )
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    fig, ax = plt.subplots(figsize=FIG_SIZE)
    ax.contourf(xx, yy, Z, levels=np.arange(n_cls + 1) - 0.5, colors=colors, alpha=0.25)
    for c in range(n_cls):
        m_tr, m_te = ytr == c, yte == c
        ax.scatter(Xtr2[m_tr, 0], Xtr2[m_tr, 1], color=colors[c], s=30,
                   edgecolor="white", linewidth=0.5, label=class_names[c])
        ax.scatter(Xte2[m_te, 0], Xte2[m_te, 1], color=colors[c], s=56, marker="^",
                   edgecolor="black", linewidth=0.8)
    ax.scatter([], [], marker="^", color="lightgray", edgecolor="black", label="Test noktaları")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=10, loc="best", ncol=2 if n_cls > 6 else 1)
    fig.tight_layout()
    return fig


def plot_boundary_3d(model, Xtr3, Xte3, ytr, yte, class_names, labels, show_cloud):
    """Etkileşimli 3D grafik: eğitim/test noktaları + (isteğe bağlı) yarı saydam bölge bulutu."""
    n_cls = len(class_names)
    color = lambda c: PALETTE[c % len(PALETTE)]
    fig = go.Figure()

    if show_cloud:
        pts = np.vstack([Xtr3, Xte3])
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        pad = 0.08 * np.where(hi - lo > 0, hi - lo, 1.0)
        axes = [np.linspace(lo[i] - pad[i], hi[i] + pad[i], GRID3) for i in range(3)]
        gx, gy, gz = np.meshgrid(*axes, indexing="ij")
        grid = np.c_[gx.ravel(), gy.ravel(), gz.ravel()]
        pred = model.predict(grid)
        for c in range(n_cls):
            m = pred == c
            if m.any():
                fig.add_trace(go.Scatter3d(
                    x=grid[m, 0], y=grid[m, 1], z=grid[m, 2], mode="markers",
                    marker=dict(size=3, color=color(c)), opacity=0.10,
                    hoverinfo="skip", showlegend=False,
                ))

    for c in range(n_cls):
        m_tr, m_te = ytr == c, yte == c
        fig.add_trace(go.Scatter3d(
            x=Xtr3[m_tr, 0], y=Xtr3[m_tr, 1], z=Xtr3[m_tr, 2], mode="markers",
            marker=dict(size=3.5, color=color(c), line=dict(width=0.5, color="white")),
            name=class_names[c], legendgroup=class_names[c],
        ))
        fig.add_trace(go.Scatter3d(
            x=Xte3[m_te, 0], y=Xte3[m_te, 1], z=Xte3[m_te, 2], mode="markers",
            marker=dict(size=5, symbol="diamond", color=color(c), line=dict(width=1, color="black")),
            name=f"{class_names[c]} (test)", legendgroup=class_names[c], showlegend=False,
        ))
    fig.add_trace(go.Scatter3d(
        x=[None], y=[None], z=[None], mode="markers",
        marker=dict(size=5, symbol="diamond", color="lightgray", line=dict(width=1, color="black")),
        name="Test noktaları",
    ))
    fig.update_layout(
        scene=dict(xaxis_title=labels[0], yaxis_title=labels[1], zaxis_title=labels[2]),
        margin=dict(l=0, r=0, t=10, b=0), height=PANEL_H,
        legend=dict(orientation="h", y=-0.02),
    )
    return fig


def plot_curve(ks, train_acc, test_acc, current_k):
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    ax.plot(ks, [a * 100 for a in train_acc], marker="o", ms=4, label="Eğitim doğruluğu")
    ax.plot(ks, [a * 100 for a in test_acc], marker="s", ms=4, label="Test doğruluğu")
    ax.axvline(current_k, color="gray", linestyle="--", linewidth=1, label=f"Seçili k = {current_k}")
    ax.set_xlabel("k (komşu sayısı)")
    ax.set_ylabel("Doğruluk (%)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=10)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------
# K-Means: model ve yardımcılar
# ----------------------------------------------------------------------------
def silhouette_or_none(Z, labels):
    n_lab = len(set(labels.tolist()))
    if n_lab < 2 or n_lab >= len(labels):
        return None
    return float(silhouette_score(Z, labels, sample_size=min(len(Z), 3000), random_state=0))


@st.cache_data(show_spinner=False)
def km_summary(X, k, init, n_init, max_iter, seed, scale):
    """Seçili ayarlarla K-Means'i çalıştırır; ölçekleme açıksa kümeleme ölçeklenmiş uzayda yapılır."""
    Z = StandardScaler().fit_transform(X) if scale else X
    km = KMeans(n_clusters=k, init=init, n_init=n_init, max_iter=max_iter, random_state=seed).fit(Z)
    return dict(labels=km.labels_, inertia=float(km.inertia_), n_iter=int(km.n_iter_),
                silhouette=silhouette_or_none(Z, km.labels_), centers_z=km.cluster_centers_)


@st.cache_data(show_spinner=False)
def k_curve(X, init, n_init, max_iter, seed, scale, k_max=KM_K_MAX):
    """K = 1..k_max için inertia ve silhouette (dirsek grafiği)."""
    Z = StandardScaler().fit_transform(X) if scale else X
    ks, inertia, sil = list(range(1, k_max + 1)), [], []
    for k in ks:
        km = KMeans(n_clusters=k, init=init, n_init=n_init, max_iter=max_iter, random_state=seed).fit(Z)
        inertia.append(float(km.inertia_))
        sil.append(silhouette_or_none(Z, km.labels_) if k >= 2 else None)
    return ks, inertia, sil


def _assign(Z, C):
    return ((Z[:, None, :] - C[None, :, :]) ** 2).sum(-1).argmin(1)


@st.cache_data(show_spinner=False)
def lloyd_trace(Z, k, init, n_init, max_iter, seed):
    """Tur tur gösteri: n_init denemesinin en iyisinin Lloyd turlarını döndürür.

    Her tur: noktaları en yakın merkeze ata, merkezleri grubun ortalamasına kaydır.
    states[t] = (merkezler, etiketler); t=0 başlangıç merkezleridir.
    """
    best = None
    rs = np.random.RandomState(seed)      # sklearn da denemeler boyunca aynı üreteci sırayla kullanır
    for trial in range(n_init):
        if init == "k-means++":
            C, _ = kmeans_plusplus(Z, k, random_state=rs)
        else:
            C = Z[rs.choice(len(Z), k, replace=False, p=np.full(len(Z), 1.0 / len(Z)))]   # sklearn ile aynı çekiliş
        C = np.array(C, dtype=float)
        labels = _assign(Z, C)
        states = [(C.copy(), labels.copy())]
        for _ in range(max_iter):
            newC = C.copy()
            for j in range(k):
                m = labels == j
                if m.any():
                    newC[j] = Z[m].mean(0)
            newlab = _assign(Z, newC)
            states.append((newC.copy(), newlab.copy()))
            converged = bool((newlab == labels).all())
            C, labels = newC, newlab
            if converged:
                break
        final_c, final_l = states[-1]
        inertia = float(((Z - final_c[final_l]) ** 2).sum())
        if best is None or inertia < best[0]:
            best = (inertia, states)
    return best


def state_inertia(Z, C, labels):
    return float(((Z - C[labels]) ** 2).sum())


def make_view(dim, X, Z, scaler, features):
    """Kümeleri 2D/3D göstermek için dönüşüm: özellik sayısı dim'e eşitse gerçek birimlerde, fazlaysa PCA ile."""
    n = len(features)
    if n < dim:
        return None
    if n == dim:
        tf = (lambda C: scaler.inverse_transform(C)) if scaler is not None else (lambda C: C)
        return dict(P=X, tf=tf, labels=[str(c) for c in features], note="")
    pca = PCA(n_components=dim, random_state=0).fit(Z)
    return dict(P=pca.transform(Z), tf=pca.transform, labels=[f"PC{i + 1}" for i in range(dim)],
                note=f" {n} özellik PCA ile {dim} boyuta indirildi (varyansın %{pca.explained_variance_ratio_.sum() * 100:.1f}'i).")


def plot_clusters_2d(P, ranks, centers, prev_centers, colors, xlabel, ylabel):
    k = len(centers)
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    for r in range(k):
        m = ranks == r
        ax.scatter(P[m, 0], P[m, 1], s=30, color=colors[r], edgecolor="white", linewidth=0.4,
                   label=f"Küme {r + 1} ({int(m.sum())})", zorder=3)
    if prev_centers is not None:
        for r in range(k):
            ax.scatter([prev_centers[r, 0]], [prev_centers[r, 1]], s=380, facecolor="none", edgecolor=colors[r],
                       linewidth=1.5, linestyle=(0, (2, 2)), alpha=0.7, zorder=4)
            if np.linalg.norm(centers[r] - prev_centers[r]) > 1e-9:
                ax.annotate("", xy=centers[r], xytext=prev_centers[r], zorder=5,
                            arrowprops=dict(arrowstyle="-|>", color=colors[r], lw=1.6, shrinkA=8, shrinkB=10))
    for r in range(k):
        ax.scatter([centers[r, 0]], [centers[r, 1]], s=420, facecolor=tint(colors[r]), edgecolor=colors[r], linewidth=2.6, zorder=6)
        ax.scatter([centers[r, 0]], [centers[r, 1]], s=70, facecolor=colors[r], edgecolor="none", zorder=7)
    ax.scatter([], [], s=140, facecolor="white", edgecolor="gray", linewidth=2, label="Küme merkezi")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    big = lambda a: np.nanmax(np.abs(a)) >= 10000
    if big(P[:, 0]):
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", ".")))
    if big(P[:, 1]):
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", ".")))
    ax.grid(alpha=0.25)
    ax.legend(fontsize=10, loc="best", ncol=2 if k > 6 else 1)
    fig.tight_layout()
    return fig


def plot_clusters_3d(P, ranks, centers, colors, labels):
    k = len(centers)
    fig = go.Figure()
    for r in range(k):
        m = ranks == r
        fig.add_trace(go.Scatter3d(x=P[m, 0], y=P[m, 1], z=P[m, 2], mode="markers",
                                   marker=dict(size=3.5, color=colors[r], line=dict(width=0.5, color="white")),
                                   name=f"Küme {r + 1} ({int(m.sum())})"))
    fig.add_trace(go.Scatter3d(x=centers[:, 0], y=centers[:, 1], z=centers[:, 2], mode="markers",
                               marker=dict(size=8, symbol="diamond", color=[colors[r] for r in range(k)], line=dict(width=2, color="black")),
                               name="Küme merkezi"))
    fig.update_layout(scene=dict(xaxis_title=labels[0], yaxis_title=labels[1], zaxis_title=labels[2]),
                      margin=dict(l=0, r=0, t=10, b=0), height=PANEL_H, legend=dict(orientation="h", y=-0.02))
    return fig


def plot_k_choice(ks, inertia, sil, mode, current_k):
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    if mode == "Dirsek":
        ax.plot(ks, inertia, marker="o", ms=5, color="#4F6D8F", label="Inertia")
        ax.scatter([current_k], [inertia[ks.index(current_k)]], s=120, color="#C9543B", zorder=5, label=f"Seçili K = {current_k}")
        ax.set_ylabel("Inertia (iç mesafe kareleri toplamı)")
    else:
        kk = [k for k, s in zip(ks, sil) if s is not None]
        ss = [s for s in sil if s is not None]
        ax.plot(kk, ss, marker="o", ms=5, color="#4F6D8F", label="Silhouette")
        if current_k in kk:
            ax.scatter([current_k], [ss[kk.index(current_k)]], s=120, color="#C9543B", zorder=5, label=f"Seçili K = {current_k}")
        ax.set_ylabel("Silhouette (yüksek = daha ayrık kümeler)")
    ax.axvline(current_k, color="gray", linestyle="--", linewidth=1)
    ax.set_xlabel("K (küme sayısı)")
    ax.set_xticks(ks)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=10)
    fig.tight_layout()
    return fig


def rank_clusters(labels, X, y, k):
    """Kümeleri sıralar: ikili etiket varsa etiket oranına göre (küçükten büyüğe), yoksa ilk özelliğin ortalamasına göre."""
    if y is not None and len(np.unique(y)) == 2:
        key = [float((y[labels == c] == 1).mean()) if (labels == c).any() else 0.0 for c in range(k)]
    else:
        key = [float(X[labels == c, 0].mean()) if (labels == c).any() else 0.0 for c in range(k)]
    order = np.argsort(key, kind="stable")
    rank_of = np.empty(k, dtype=int)
    rank_of[order] = np.arange(k)
    return rank_of


# ----------------------------------------------------------------------------
# Veri kaynağı bölümleri (sol panel)
# ----------------------------------------------------------------------------
def ready_dataset(name):
    loaders = {"Iris": load_iris, "Wine": load_wine, "Breast Cancer": load_breast_cancer}
    d = loaders[name](as_frame=True)
    df = d.frame.copy()
    df["sinif"] = df["target"].map(lambda i: str(d.target_names[i]))
    return df.drop(columns="target"), "sinif"


def choose_columns(df, default_target, optional_label=False):
    """Hedef (K-NN) ya da isteğe bağlı etiket (K-Means) ve özellik sütunlarını seçtirir."""
    cols = list(df.columns)
    if optional_label:
        opts = ["(kullanma)"] + cols
        idx = opts.index(default_target) if default_target in opts else 0
        chosen = st.sidebar.selectbox(
            "Etiket sütunu (isteğe bağlı)", opts, index=idx,
            help="K-Means etiketi görmez; etiket yalnızca bulunan kümeleri sonradan karşılaştırmak için kullanılır.")
        target = None if chosen == "(kullanma)" else chosen
    else:
        idx = cols.index(default_target) if default_target in cols else len(cols) - 1
        target = st.sidebar.selectbox("Hedef (etiket) sütunu", cols, index=idx)
    numeric = [c for c in df.select_dtypes(include="number").columns if c != target]
    id_like = [c for c in numeric if is_id_like(c, df[c])]
    default = [c for c in numeric if c not in id_like]
    skipped = [c for c in cols if c != target and c not in numeric]
    if skipped:
        st.sidebar.warning(
            "Sayısal olmayan sütunlar özellik olarak kullanılamaz: "
            + ", ".join(map(str, skipped))
            + ". (Ondalık ayracı virgül ise noktaya çevirin.)"
        )
    features = st.sidebar.multiselect(
        "Özellik sütunları", numeric, default=default,
        help="İki özellik seçerseniz grafik doğrudan çizilir; daha fazlasında PCA ile indirgenir.",
    )
    if id_like:
        st.sidebar.caption("Kimlik benzeri sütun varsayılan seçili gelmedi: " + ", ".join(map(str, id_like))
                           + ". İsterseniz yukarıdan ekleyebilirsiniz.")
    return target, features


def load_df():
    st.sidebar.header("1 · Veri")
    source = st.sidebar.radio("Veri kaynağı", ["Hazır veri seti", "CSV yükle"])
    if source == "Hazır veri seti":
        name = st.sidebar.selectbox("Veri seti", ["Iris", "Wine", "Breast Cancer"])
        return ready_dataset(name)
    uploaded = st.sidebar.file_uploader("CSV dosyası seçin", type=["csv"])
    if uploaded is None:
        st.info("Başlamak için soldan bir CSV dosyası yükleyin ya da hazır bir veri seti seçin.")
        st.stop()
    try:
        df = read_csv_bytes(uploaded.getvalue())
    except Exception as exc:  # bozuk / boş dosya
        fail(f"CSV okunamadı: {exc}")
    if df.shape[1] < 2:
        fail("CSV en az 2 sütun içermeli (özellik + hedef). Ayraç karakterini kontrol edin.")
    return df, df.columns[-1]


def clean(df, features, target):
    cols = features + ([target] if target else [])
    data = df[cols].replace([np.inf, -np.inf], np.nan)
    n_before = len(data)
    data = data.dropna()
    if len(data) < n_before:
        st.warning(f"Eksik değer içeren {n_before - len(data)} satır çıkarıldı.")
    if len(data) < MIN_SAMPLES:
        fail(f"Kullanılabilir satır sayısı çok az ({len(data)}). En az {MIN_SAMPLES} satır gerekli.")
    return data


def encode_labels(raw):
    if pd.api.types.is_numeric_dtype(raw):
        if (raw == raw.round()).all():
            raw = raw.round().astype(int)
    else:
        raw = raw.astype(str)
    enc = LabelEncoder()
    return enc.fit_transform(raw), [str(c) for c in enc.classes_]


# ----------------------------------------------------------------------------
# K-NN SAYFASI
# ----------------------------------------------------------------------------
def run_knn(df, default_target):
    target, features = choose_columns(df, default_target)
    if not features:
        fail("En az bir sayısal özellik sütunu seçmelisiniz.")
    data = clean(df, features, target)

    raw_target = data[target]
    if raw_target.nunique() > MAX_CLASSES:
        fail(
            f"'{target}' sütununda {raw_target.nunique()} farklı değer var; sınıflandırma için uygun "
            "görünmüyor (regresyon sütunu ya da kimlik numarası olabilir). Hedef sütunu kontrol edin."
        )
    if raw_target.nunique() < 2:
        fail(f"'{target}' sütununda tek bir sınıf var. K-NN için en az 2 sınıf gerekli.")
    y, class_names = encode_labels(raw_target)
    X = data[features].to_numpy(dtype=float)

    try:
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=TEST_SIZE, random_state=SPLIT_SEED, stratify=y)
    except ValueError:
        st.warning("Sınıflardan biri çok az örnek içerdiği için katmanlı (stratified) bölme yapılamadı; rastgele bölündü.")
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=TEST_SIZE, random_state=SPLIT_SEED)

    st.sidebar.header("2 · K-NN parametreleri")
    k_max = len(X_tr)
    for key in ("k_slider", "k_num"):
        st.session_state.setdefault(key, min(5, k_max))
        st.session_state[key] = int(min(max(st.session_state[key], 1), k_max))
    st.sidebar.slider("k (komşu sayısı)", 1, k_max, key="k_slider", on_change=sync_k_from_slider,
                      help="Üst sınır eğitim verisi sayısıdır. Aşağıdaki kutuyla birbirine bağlıdır.")
    st.sidebar.number_input("k değerini yaz (veya + / − kullan)", min_value=1, max_value=k_max, step=1,
                            key="k_num", on_change=sync_k_from_number)
    k = int(st.session_state["k_slider"])
    metric = st.sidebar.selectbox("Mesafe metriği", METRICS)
    p = int(st.sidebar.number_input("p (yalnızca minkowski)", 1, 10, 2, disabled=metric != "minkowski",
                                    help="p=1 Manhattan, p=2 Öklid, büyük p Chebyshev'e yaklaşır."))
    weights = st.sidebar.selectbox("weights (oy ağırlığı)", ["uniform", "distance"])
    scale = st.sidebar.checkbox("Ölçekleme uygula (StandardScaler)", value=True)

    model = build_model(k, metric, p, weights, scale).fit(X_tr, y_tr)
    train_acc, test_acc = model.score(X_tr, y_tr), model.score(X_te, y_te)
    n_feat = len(features)

    # --- Satır 1: metrikler
    c1, c2 = st.columns(2)
    c1.metric("Eğitim doğruluğu", f"%{train_acc * 100:.1f}")
    c2.metric("Test doğruluğu", f"%{test_acc * 100:.1f}")

    # --- Satır 2: başlıklar
    h1, h2 = st.columns(2)
    h1.subheader("Karar sınırı")
    h2.subheader("k'ya göre doğruluk")

    # --- Satır 3: kontrol alanı (iki taraf da aynı yükseklikte)
    k1, k2 = st.columns(2)
    with k1, fixed_box(CTRL_H):
        can_3d = n_feat >= 3
        a, b = st.columns(2)
        view = a.radio("Görünüm", ["2D", "3D"], horizontal=True, disabled=not can_3d,
                       help="3D görünüm için en az 3 özellikli veri gerekir.")
        dim = 3 if (view == "3D" and can_3d) else 2
        show_cloud = True
        if dim == 3:
            show_cloud = b.checkbox("Bölge bulutunu göster", value=True,
                                    help="Modelin uzayın her bölgesi için tahminini soluk noktalarla gösterir.")
    with k2, fixed_box(CTRL_H):
        st.caption("Doğruluğun k'ya göre değişimi. Kesikli çizgi seçili k değerini gösterir; "
                   "eğitim ve test eğrileri arasındaki fark aşırı uyumu gösterir.")

    # --- Satır 4: grafikler
    g1, g2 = st.columns(2)
    proj = prepare_projection(dim, X_tr, X_te, y_tr, y_te, features, model, k, metric, p, weights, scale)
    with g1, fixed_box(PANEL_H + PAD):
        if proj is None:
            st.info("Karar sınırı grafiği için en az 2 özellik gerekir.")
        elif dim == 2:
            fig = plot_boundary(proj["model"], proj["Xtr"], proj["Xte"], y_tr, y_te, class_names,
                                proj["labels"][0], proj["labels"][1])
            show_fig(fig)
        else:
            st.plotly_chart(plot_boundary_3d(proj["model"], proj["Xtr"], proj["Xte"], y_tr, y_te,
                                             class_names, proj["labels"], show_cloud))
    k_hi = min(len(X_tr), max(100, k))
    ks = tuple(int(v) for v in np.unique(np.linspace(1, k_hi, min(k_hi, 60)).round()))
    tr_curve, te_curve = accuracy_curve(X_tr, X_te, y_tr, y_te, ks, metric, p, weights, scale)
    with g2, fixed_box(PANEL_H + PAD):
        show_fig(plot_curve(ks, tr_curve, te_curve, k))

    # --- Satır 5: açıklamalar
    a1, a2 = st.columns(2)
    with a1, fixed_box(CAP_H):
        if proj is None:
            st.caption("Karar sınırı için en az 2 özellik seçin.")
        elif dim == 2:
            st.caption("Daire: eğitim noktaları · Üçgen: test noktaları · Arka plan: modelin tahmin bölgeleri." + proj["note"])
        else:
            st.caption("Daire: eğitim noktaları · Elmas: test noktaları"
                       + (" · Soluk bulutlar: modelin tahmin bölgeleri" if show_cloud else "")
                       + ". Fareyle döndürebilir, tekerlekle yakınlaştırabilirsiniz." + proj["note"])
    best = int(np.argmax(te_curve))
    with a2, fixed_box(CAP_H):
        st.caption(f"Bu aralıkta en yüksek test doğruluğu k={ks[best]} için %{te_curve[best] * 100:.1f} "
                   "(eşitlikte en küçük k gösterilir).")

    st.subheader("Veri önizleme")
    st.dataframe(data.head(50))
    st.caption(f"İlk {min(50, len(data))} satır gösteriliyor (toplam {len(data)} satır). Yalnızca seçili özellik sütunları ve hedef sütun yer alır.")


# ----------------------------------------------------------------------------
# K-MEANS SAYFASI
# ----------------------------------------------------------------------------
def sync_km_from_slider():
    st.session_state["km_k_num"] = st.session_state["km_k_slider"]


def sync_km_from_number():
    st.session_state["km_k_slider"] = st.session_state["km_k_num"]


def profile_table(X, features, ranks, k, y, label, classes):
    """Küme profili: kişi sayısı, özellik ortalamaları ve (varsa) etiket oranı."""
    rows = []
    for r in range(k):
        m = ranks == r
        row = {"Küme": f"● {r + 1}", "Kişi": int(m.sum())}
        for j, f in enumerate(features):
            row[f"{f} (ort.)"] = fmt_num(float(X[m, j].mean())) if m.any() else "-"
        if y is not None and m.any():
            if len(classes) == 2:
                row[f"{label} = {classes[1]} oranı"] = f"%{(y[m] == 1).mean() * 100:.0f}"
            else:
                vals, cnt = np.unique(y[m], return_counts=True)
                top = int(vals[np.argmax(cnt)])
                row["En sık etiket"] = f"{classes[top]} (%{cnt.max() / m.sum() * 100:.0f})"
        rows.append(row)
    return pd.DataFrame(rows)


def run_kmeans(df, default_label):
    label, features = choose_columns(df, default_label, optional_label=True)
    if not features:
        fail("En az bir sayısal özellik sütunu seçmelisiniz.")
    if label is not None and df[label].nunique() > MAX_CLASSES:
        st.sidebar.warning(f"'{label}' sütununda çok fazla farklı değer var; etiket karşılaştırması kapatıldı.")
        label = None
    data = clean(df, features, label)
    X = data[features].to_numpy(dtype=float)
    y, classes = (None, None)
    if label is not None:
        if data[label].nunique() < 2:
            st.sidebar.warning(f"'{label}' sütununda tek bir değer var; etiket karşılaştırması kapatıldı.")
            label = None
        else:
            y, classes = encode_labels(data[label])

    # --- 2 · parametreler
    st.sidebar.header("2 · K-Means parametreleri")
    for key in ("km_k_slider", "km_k_num"):
        st.session_state.setdefault(key, 3)
        st.session_state[key] = int(min(max(st.session_state[key], 2), KM_K_MAX))
    st.sidebar.slider("K (küme sayısı)", 2, KM_K_MAX, key="km_k_slider", on_change=sync_km_from_slider,
                      help="K'yı algoritma bulmaz, biz veririz. Aşağıdaki kutuyla birbirine bağlıdır.")
    st.sidebar.number_input("K değerini yaz (veya + / − kullan)", min_value=2, max_value=KM_K_MAX, step=1,
                            key="km_k_num", on_change=sync_km_from_number)
    k = int(st.session_state["km_k_slider"])
    init = st.sidebar.selectbox("init (başlangıç merkezleri)", ["k-means++", "random"],
                                help="k-means++ merkezleri baştan birbirinden uzak seçer; random rastgele seçer.")
    n_init = int(st.sidebar.number_input("n_init (deneme sayısı)", 1, 50, 10,
                                         help="Algoritma bu kadar farklı başlangıçla çalıştırılır, inertia'sı en düşük sonuç seçilir."))
    max_iter = int(st.sidebar.number_input("max_iter (en çok tur)", 1, 1000, 300,
                                           help="Bir denemede en fazla kaç tur dönüleceği (güvenlik sınırı)."))
    seed = int(st.sidebar.number_input("random_state", 0, 9999, 0))
    scale = st.sidebar.checkbox("Ölçekleme uygula (StandardScaler)", value=True)

    scaler = StandardScaler().fit(X) if scale else None
    Z = scaler.transform(X) if scale else X

    # --- 3 · gösteri
    st.sidebar.header("3 · Gösteri")
    show_steps = st.sidebar.checkbox("Tur tur oynat", value=False,
                                     help="Merkezlerin her turda nasıl kaydığını gösterir (n_init denemesinin en iyisinin turları).")
    res = km_summary(X, k, init, n_init, max_iter, seed, scale)
    trace = lloyd_trace(Z, k, init, n_init, max_iter, seed)
    states = trace[1]
    n_turn = len(states) - 1
    turn = 0
    if show_steps:
        if n_turn > 0:
            st.session_state["km_turn"] = int(min(max(st.session_state.get("km_turn", 0), 0), n_turn))
            st.sidebar.slider("Tur", 0, n_turn, key="km_turn",
                              help="0: başlangıç merkezleri · son tur: merkezler artık oynamaz.")
            turn = int(st.session_state["km_turn"])
        else:
            st.sidebar.caption("Bu ayarlarda algoritma ilk turda durdu.")

    ranks_of = rank_clusters(res["labels"], X, y, k)
    ranks = ranks_of[res["labels"]]
    colors = KM_COLORS

    # --- Satır 1: metrikler
    if show_steps:
        Ct, Lt = states[turn]
        m_inertia, m_sil = state_inertia(Z, Ct, Lt), silhouette_or_none(Z, Lt)
        l_in, l_si = f"Inertia (tur {turn})", f"Silhouette (tur {turn})"
    else:
        m_inertia, m_sil = res["inertia"], res["silhouette"]
        l_in, l_si = "Inertia", "Silhouette"
    c1, c2 = st.columns(2)
    c1.metric(l_in, (f"{m_inertia:,.1f}" if abs(m_inertia) < 1e6 else f"{m_inertia:.3e}"), help="Her noktanın kendi küme merkezine uzaklığının karelerinin toplamı. "
                                              "Ölçekleme açıksa ölçeklenmiş uzayda hesaplanır; düşük = kümeler sıkı.")
    c2.metric(l_si, "-" if m_sil is None else f"{m_sil:.2f}",
              help="-1 ile 1 arası; yüksek = kümeler birbirinden ayrık ve sıkı.")

    # --- Satır 2: başlıklar
    h1, h2 = st.columns(2)
    h1.subheader("Kümeler" + (f" · tur {turn}/{n_turn}" if show_steps else ""))
    h2.subheader("K seçimi")

    # --- Satır 3: kontroller
    n_feat = len(features)
    k1, k2 = st.columns(2)
    with k1, fixed_box(CTRL_H):
        can_3d = n_feat >= 3
        view = st.radio("Görünüm", ["2D", "3D"], horizontal=True, disabled=not can_3d,
                        help="3D görünüm için en az 3 özellikli veri gerekir.")
        dim = 3 if (view == "3D" and can_3d) else 2
    with k2, fixed_box(CTRL_H):
        mode = st.radio("Eğri", ["Dirsek", "Silhouette"], horizontal=True,
                        help="Dirsek: K'ya göre inertia. Silhouette: K'ya göre kümelerin ayrıklığı.")

    # --- Satır 4: grafikler
    g1, g2 = st.columns(2)
    vw = make_view(dim, X, Z, scaler, features)
    with g1, fixed_box(PANEL_H + PAD):
        if vw is None:
            st.info("Kümeler grafiği için en az 2 özellik gerekir.")
        else:
            if show_steps:
                Ct, Lt = states[turn]
                centers = vw["tf"](Ct)
                prev = vw["tf"](states[turn - 1][0]) if turn > 0 else None
                pts_ranks, cols = Lt, colors
            else:
                centers_by_rank = np.zeros_like(res["centers_z"])
                for raw in range(k):
                    centers_by_rank[ranks_of[raw]] = res["centers_z"][raw]
                centers = vw["tf"](centers_by_rank)
                prev, pts_ranks, cols = None, ranks, colors
            if dim == 2:
                show_fig(plot_clusters_2d(vw["P"], pts_ranks, centers, prev, cols, vw["labels"][0], vw["labels"][1]))
            else:
                st.plotly_chart(plot_clusters_3d(vw["P"], pts_ranks, centers, cols, vw["labels"]))
    ks_, inertia_, sil_ = k_curve(X, init, n_init, max_iter, seed, scale)
    with g2, fixed_box(PANEL_H + PAD):
        show_fig(plot_k_choice(ks_, inertia_, sil_, mode, k))

    # --- Satır 5: açıklamalar
    a1, a2 = st.columns(2)
    with a1, fixed_box(CAP_H):
        if vw is None:
            st.caption("Kümeler için en az 2 özellik seçin.")
        elif show_steps:
            final_same = abs(trace[0] - res["inertia"]) <= 1e-3 * max(1.0, res["inertia"])
            st.caption(
                f"Tur {turn}: noktalar en yakın merkeze atanır, merkezler grubun ortalamasına kayar. Soluk halka önceki merkezi, ok kaymayı gösterir. "
                f"Gösteri, {n_init} denemenin en iyisinin turlarını oynatır; son turdaki inertia ana sonuçla "
                + ("aynıdır." if final_same else "küçük farkla ayrışabilir (sklearn farklı başlangıçlar kullanır).") + vw["note"])
        else:
            st.caption(f"Renk: küme · Halka: küme merkezi · Algoritma {res['n_iter']} turda durdu." + vw["note"])
    with a2, fixed_box(CAP_H):
        if mode == "Dirsek":
            drops = [(inertia_[i - 1] - inertia_[i]) / inertia_[i - 1] * 100 for i in range(1, len(inertia_))]
            st.caption("K arttıkça inertia her zaman düşer; düşüşün belirgin yavaşladığı K 'dirsek' sayılır. "
                       "Dirsek belirgin değilse K'yı amaca göre seçin. Her adımdaki düşüş (K=1→2, 2→3, …): "
                       + ", ".join(f"%{d:.0f}" for d in drops[:6]) + ".")
        else:
            valid = [(kk, s) for kk, s in zip(ks_, sil_) if s is not None]
            kb, sb = max(valid, key=lambda t: t[1])
            st.caption(f"En yüksek silhouette K={kb} için {sb:.2f}. Silhouette K=1'de tanımsızdır. "
                       "Ölçekli ve ölçeksiz değerler birbiriyle karşılaştırılamaz (mesafeler farklı).")

    # --- Satır 6: başlıklar
    p1, p2 = st.columns(2)
    p1.subheader("Küme profili")
    p2.subheader("Ölçekleme farkı")

    # --- Satır 7: tablo ve grafik (sabit yükseklik)
    binary = y is not None and len(classes) == 2
    t1, t2 = st.columns(2)
    with t1, fixed_box(TABLE_H + PAD):
        prof = profile_table(X, features, ranks, k, y, label, classes)
        styled = prof.style.apply(lambda col: [f"color: {colors[i % len(colors)]}; font-weight: 700" for i in range(len(col))], subset=["Küme"])
        st.dataframe(styled, hide_index=True, height=TABLE_H)
    with t2, fixed_box(TABLE_H + PAD):
        res_u = km_summary(X, k, init, n_init, max_iter, seed, False)
        res_s = km_summary(X, k, init, n_init, max_iter, seed, True)
        vals, texts = {}, {}
        for name, rr in (("Ölçeksiz", res_u), ("Ölçekli", res_s)):
            rk = rank_clusters(rr["labels"], X, y, k)[rr["labels"]]
            if binary:
                v = [float((y[rk == r] == 1).mean() * 100) if (rk == r).any() else 0.0 for r in range(k)]
                texts[name] = [f"%{x:.0f}" for x in v]
            else:
                v = sorted([int((rk == r).sum()) for r in range(k)])
                texts[name] = [str(x) for x in v]
            vals[name] = v
        fig = go.Figure()
        for name, color in (("Ölçeksiz", "#C9B8A0"), ("Ölçekli", "#D97757")):
            fig.add_trace(go.Bar(x=[f"Küme {i + 1}" for i in range(k)], y=vals[name], name=name, marker_color=color,
                                 text=texts[name], textposition="outside"))
        fig.update_layout(barmode="group", height=TABLE_H, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.12),
                          yaxis=dict(title=(f"{label} = {classes[1]} oranı (%)" if binary else "Kişi sayısı"),
                                     range=[0, 115] if binary else None))
        st.plotly_chart(fig)

    # --- Satır 8: açıklamalar
    b1, b2 = st.columns(2)
    with b1, fixed_box(CAP_H):
        if label is None:
            st.caption("Etiket sütunu seçilmedi; yalnızca kümelerin büyüklükleri ve özellik ortalamaları gösteriliyor.")
        else:
            ari = adjusted_rand_score(y, ranks)
            st.caption(f"Etiket kullanılmadı: kümeler yalnızca özelliklerden bulundu, etiket ('{label}') sonradan karşılaştırma için gösterilir. "
                       f"Etiketlerle uyum (ARI): {ari:.2f}.")
    with b2, fixed_box(CAP_H):
        st.caption("Aynı K ve ayarlarla ölçeksiz ve ölçekli çalıştırma. "
                   + ("Kümeler etiket oranına göre sıralıdır." if binary else "Kümeler büyüklüğe göre sıralıdır.")
                   + " Ölçeksizken büyük değer aralıklı özellik (ör. maaş) mesafeyi tek başına belirler.")

    st.subheader("Veri önizleme")
    st.dataframe(data.head(50))
    st.caption(f"İlk {min(50, len(data))} satır gösteriliyor (toplam {len(data)} satır). Yalnızca seçili özellik sütunları"
               + (" ve etiket sütunu" if label else "") + " yer alır.")


# ----------------------------------------------------------------------------
# ANA AKIŞ
# ----------------------------------------------------------------------------
def main():
    st.sidebar.header("Algoritma")
    algo = st.sidebar.radio("Algoritma seçimi", ["K-NN", "K-Means"], horizontal=True, label_visibility="collapsed")
    st.title("K-NN (K En Yakın Komşu) Deney Paneli" if algo == "K-NN" else "K-Means (K-Ortalamalar) Deney Paneli")
    df, default_target = load_df()
    if algo == "K-NN":
        run_knn(df, default_target)
    else:
        label_default = default_target
        if default_target not in ("sinif",) and df[default_target].nunique() > 10:
            label_default = "(kullanma)"
        run_kmeans(df, label_default)


if __name__ == "__main__":
    main()

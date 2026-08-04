# -*- coding: utf-8 -*-
"""Run full Case Study 02 analysis and save figures/tables (no Jupyter kernel)."""
from __future__ import annotations

import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.figsize"] = (10, 5)

ROOT = Path(__file__).resolve().parents[1]
PARQUET_DIR = ROOT / "data" / "parquet"
FIG_DIR = ROOT / "outputs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def col_like(df, *candidates, position=None):
    cols = {str(c).strip().lower(): c for c in df.columns}
    for cand in candidates:
        c = cand.strip().lower()
        if c in cols:
            return cols[c]
    for cand in candidates:
        c = cand.strip().lower()
        for k, orig in cols.items():
            if c and (c in k or k in c):
                return orig
    import re
    import unicodedata

    def fold(x):
        x = unicodedata.normalize("NFKD", str(x))
        x = "".join(ch for ch in x if not unicodedata.combining(ch))
        return re.sub(r"[^a-z0-9]+", "", x.lower())

    folded = {fold(c): c for c in df.columns}
    for cand in candidates:
        f = fold(cand)
        if f in folded:
            return folded[f]
        for k, orig in folded.items():
            if f and (f in k or k in f):
                return orig
    if position is not None:
        return df.columns[position]
    raise KeyError(candidates)


def load():
    mapping = {
        "tahsilat": "tahsilat.parquet",
        "tahsilat_1": "tahsilat_1.parquet",
        "tahakkuk": "tahakkuk_hamamozu.parquet",
        "tahakkuk_1": "tahakkuk_gumushacikoy.parquet",
        "tahakkuk_2": "tahakkuk_goynucek.parquet",
    }
    print("Loading parquet...", flush=True)
    return {k: pd.read_parquet(PARQUET_DIR / v) for k, v in mapping.items()}


def main():
    frames = load()
    df_tahsilat = frames["tahsilat"]
    df_tahsilat_1 = frames["tahsilat_1"]
    df_tahakkuk = frames["tahakkuk"]
    df_tahakkuk_1 = frames["tahakkuk_1"]
    df_tahakkuk_2 = frames["tahakkuk_2"]

    for name, df in [
        ("Tahsilat", df_tahsilat),
        ("Tahsilat 1", df_tahsilat_1),
        ("Hamamözü", df_tahakkuk),
        ("Gümüşhacıköy", df_tahakkuk_1),
        ("Göynücek", df_tahakkuk_2),
    ]:
        print(f"{name}: {df.shape}", flush=True)

    # --- NB01: müşteri ---
    ilce_frames = {
        "Hamamözü": df_tahakkuk,
        "Gümüşhacıköy": df_tahakkuk_1,
        "Göynücek": df_tahakkuk_2,
    }
    musteri_ozet = pd.DataFrame(
        [
            {
                "ilce": ilce,
                "kayit_sayisi": len(df),
                "benzersiz_musteri": df["sozlesme_hesap_no"].nunique(),
            }
            for ilce, df in ilce_frames.items()
        ]
    )
    musteri_ozet.to_csv(OUT_DIR / "nb01_musteri_ozet.csv", index=False, encoding="utf-8-sig")
    ax = musteri_ozet.set_index("ilce")["benzersiz_musteri"].plot(
        kind="bar", color=["#ed8936", "#3182ce", "#38a169"]
    )
    ax.set_title("İlçe Bazında Benzersiz Müşteri Sayısı")
    ax.set_ylabel("Müşteri sayısı")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "nb01_benzersiz_musteri.png", dpi=150, bbox_inches="tight")
    plt.close()

    df_tuketim = pd.concat(
        [
            df_tahakkuk.assign(ilce_kaynak="Hamamözü"),
            df_tahakkuk_1.assign(ilce_kaynak="Gümüşhacıköy"),
            df_tahakkuk_2.assign(ilce_kaynak="Göynücek"),
        ],
        ignore_index=True,
    )
    df_tuketim["kwh"] = pd.to_numeric(df_tuketim["kwh"], errors="coerce")
    print(f"Birleşik tahakkuk: {len(df_tuketim):,}", flush=True)

    hesap_col = "Hesap Sınıfı" if "Hesap Sınıfı" in df_tuketim.columns else col_like(df_tuketim, "hesap_sinifi")
    kwh = df_tuketim["kwh"]
    istat = (
        df_tuketim.groupby(hesap_col, dropna=False)["kwh"]
        .agg(kayit="count", ortalama="mean", medyan="median", std="std", min="min", max="max")
        .sort_values("kayit", ascending=False)
        .round(2)
    )
    istat.to_csv(OUT_DIR / "hesap_sinifi_tuketim_istatistik.csv", encoding="utf-8-sig")
    print("Saved hesap_sinifi_tuketim_istatistik.csv", flush=True)

    # --- NB02: hesap sınıfı subplot ---
    ilce_verisi = {
        "Hamamözü": df_tahakkuk,
        "Gümüşhacıköy": df_tahakkuk_1,
        "Göynücek": df_tahakkuk_2,
    }
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    colors = ["#ed8936", "#3182ce", "#38a169"]
    for ax, (name, df), color in zip(axes, ilce_verisi.items(), colors):
        hc = "Hesap Sınıfı" if "Hesap Sınıfı" in df.columns else col_like(df, "hesap_sinifi")
        top = df[hc].value_counts().head(6)
        labels = [str(i)[:28] + ("…" if len(str(i)) > 28 else "") for i in top.index]
        ax.barh(labels[::-1], top.values[::-1], color=color)
        ax.set_title(name)
        ax.set_xlabel("Kayıt sayısı")
    fig.suptitle("İlçelere Göre En Sık Hesap Sınıfları", y=1.02, fontsize=14)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "ilce_hesap_sinifi_dagilimi.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Mevsimsel
    df_m = df_tuketim.copy()
    df_m["mali_yil_donem"] = pd.to_datetime(df_m["mali_yil_donem"], errors="coerce")
    df_m["ay"] = df_m["mali_yil_donem"].dt.month
    aylik = (
        df_m.dropna(subset=["ay", "kwh"])
        .groupby(["ilce_kaynak", "ay"])["kwh"]
        .mean()
        .reset_index()
    )
    plt.figure(figsize=(11, 5))
    for ilce, color in zip(
        ["Hamamözü", "Gümüşhacıköy", "Göynücek"], ["#ed8936", "#3182ce", "#38a169"]
    ):
        sub = aylik[aylik["ilce_kaynak"] == ilce].sort_values("ay")
        plt.plot(sub["ay"], sub["kwh"], marker="o", label=ilce, color=color)
    plt.xticks(range(1, 13))
    plt.xlabel("Ay")
    plt.ylabel("Ortalama kWh")
    plt.title("İlçe Bazında Aylık Ortalama Elektrik Tüketimi")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "mevsimsel_tuketim.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Tahsilat ilçe/şube
    ilce_col = col_like(df_tahsilat, "İlçe", "Ilce", "ilce", position=2)
    sube_col = col_like(df_tahsilat, "Şube", "Sube", "şube", position=0)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ilce_counts = df_tahsilat[ilce_col].value_counts()
    axes[0].bar(ilce_counts.index.astype(str), ilce_counts.values, color="#4299e1")
    axes[0].set_title("Tahsilat — İlçe Dağılımı")
    axes[0].tick_params(axis="x", rotation=30)
    sube_counts = df_tahsilat[sube_col].value_counts().head(10)
    axes[1].barh(sube_counts.index.astype(str)[::-1], sube_counts.values[::-1], color="#ed8936")
    axes[1].set_title("Tahsilat — En Yoğun 10 Şube")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "tahsilat_ilce_sube.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Ödeme zamanlama
    cols = list(df_tahsilat_1.columns)
    onceki = [c for c in cols if "nceki" in str(c).lower() or "önceki" in str(c).lower()]
    tarihinde = [c for c in cols if "arihindeki" in str(c).lower()]
    gec = [c for c in cols if ("Son" in str(c) and c not in onceki + tarihinde)]

    def any_paid(df, col_list):
        if not col_list:
            return pd.Series(False, index=df.index)
        mat = df[col_list].apply(pd.to_numeric, errors="coerce")
        return mat.fillna(0).sum(axis=1) > 0

    zamaninda = any_paid(df_tahsilat_1, onceki + tarihinde)
    gec_odeme = any_paid(df_tahsilat_1, gec)
    pie_data = pd.Series(
        {
            "Zamanında/Erken": int((zamaninda & ~gec_odeme).sum()),
            "Geç": int((gec_odeme & ~zamaninda).sum()),
            "Kısmi (her ikisi)": int((zamaninda & gec_odeme).sum()),
            "Ödeme yok/eksik": int((~zamaninda & ~gec_odeme).sum()),
        }
    )
    pie_data.to_csv(OUT_DIR / "odeme_zamanlama.csv", encoding="utf-8-sig")
    plt.figure(figsize=(7, 7))
    plt.pie(
        pie_data.values,
        labels=pie_data.index,
        autopct="%1.1f%%",
        startangle=90,
        colors=["#48bb78", "#f56565", "#ecc94b", "#a0aec0"],
    )
    plt.title("Tahsilat 1 — Ödeme Zamanlaması")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "odeme_zamanlama_pasta.png", dpi=150, bbox_inches="tight")
    plt.close()

    # kWh hist/box
    cap = kwh.quantile(0.99)
    lo = kwh.quantile(0.01)
    kwh_clip = kwh[kwh.between(lo, cap)]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].hist(kwh_clip, bins=60, color="#667eea", edgecolor="white")
    axes[0].axvline(kwh.median(), color="red", linestyle="--", label=f"Medyan={kwh.median():.1f}")
    axes[0].axvline(kwh.mean(), color="black", linestyle=":", label=f"Ort={kwh.mean():.1f}")
    axes[0].set_title("kWh Histogramı (%1–%99)")
    axes[0].legend()
    plot_df = df_tuketim.loc[df_tuketim["kwh"].between(lo, cap), ["ilce_kaynak", "kwh"]]
    sns.boxplot(
        data=plot_df,
        x="ilce_kaynak",
        y="kwh",
        ax=axes[1],
        palette=["#ed8936", "#3182ce", "#38a169"],
    )
    axes[1].set_title("İlçe Bazında kWh Box Plot")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "kwh_histogram_boxplot.png", dpi=150, bbox_inches="tight")
    plt.close()

    # --- NB03: ilçe karşılaştırma ---
    ozet = (
        df_tuketim.groupby("ilce_kaynak")
        .agg(
            kayit=("kwh", "size"),
            musteri=("sozlesme_hesap_no", "nunique"),
            ort_kwh=("kwh", "mean"),
            medyan_kwh=("kwh", "median"),
        )
        .round(2)
    )
    ozet.to_csv(OUT_DIR / "ilce_ozet.csv", encoding="utf-8-sig")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ozet["ort_kwh"].plot(kind="bar", ax=axes[0], color=["#ed8936", "#3182ce", "#38a169"])
    axes[0].set_title("İlçe Ortalama kWh")
    axes[0].tick_params(axis="x", rotation=20)
    mesken_mask = df_tuketim[hesap_col].astype(str).str.contains("Mesken", case=False, na=False)
    mesken_oran = df_tuketim.assign(mesken=mesken_mask).groupby("ilce_kaynak")["mesken"].mean().mul(100)
    mesken_oran.plot(kind="bar", ax=axes[1], color="#805ad5")
    axes[1].set_title("Mesken Kaydı Oranı (%)")
    axes[1].tick_params(axis="x", rotation=20)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "ilce_karsilastirma.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Segmentasyon
    print("Building customer segments...", flush=True)
    hcol = hesap_col
    musteri_tuketim = df_tuketim.groupby("sozlesme_hesap_no", as_index=False).agg(
        ort_kwh=("kwh", "mean"),
        toplam_kwh=("kwh", "sum"),
        n_fatura=("kwh", "size"),
        ilce=("ilce_kaynak", "first"),
        hesap=(hcol, "first"),
    )
    id_col = col_like(df_tahsilat_1, "Söz.hsp.(bağımsız)", "Soz.hsp", position=3)
    num = df_tahsilat_1.copy()
    for c in onceki + tarihinde + gec:
        num[c] = pd.to_numeric(num[c], errors="coerce").fillna(0)
    num["zamaninda_tutar"] = num[onceki + tarihinde].sum(axis=1) if (onceki or tarihinde) else 0
    num["gec_tutar"] = num[gec].sum(axis=1) if gec else 0
    num["gec_mi"] = num["gec_tutar"] > 0
    odeme = (
        num.groupby(id_col)
        .agg(fatura_sayisi=("gec_mi", "size"), gec_oran=("gec_mi", "mean"))
        .reset_index()
        .rename(columns={id_col: "sozlesme_hesap_no"})
    )
    seg = musteri_tuketim.merge(odeme, on="sozlesme_hesap_no", how="left")
    seg["gec_oran"] = seg["gec_oran"].fillna(0)
    seg["tuketim_dilim"] = pd.qcut(
        seg["ort_kwh"].rank(method="first"), 3, labels=["Düşük", "Orta", "Yüksek"]
    )
    seg["odeme_risk"] = pd.cut(
        seg["gec_oran"], bins=[-0.01, 0.1, 0.35, 1.01], labels=["Düşük risk", "Orta risk", "Yüksek risk"]
    )
    conditions = [
        (seg["tuketim_dilim"] == "Yüksek") & (seg["odeme_risk"] == "Yüksek risk"),
        (seg["tuketim_dilim"] == "Yüksek") & (seg["odeme_risk"] != "Yüksek risk"),
        (seg["tuketim_dilim"] != "Yüksek") & (seg["odeme_risk"] == "Yüksek risk"),
    ]
    choices = [
        "1) Yüksek değer / Yüksek risk",
        "2) Yüksek değer / İyi ödeme",
        "3) Düşük-orta değer / Yüksek risk",
    ]
    seg["segment"] = np.select(conditions, choices, default="4) Düşük-orta değer / İyi ödeme")
    seg_ozet = (
        seg.groupby("segment")
        .agg(musteri=("sozlesme_hesap_no", "nunique"), ort_kwh=("ort_kwh", "mean"), ort_gec_oran=("gec_oran", "mean"))
        .round(3)
    )
    seg_ozet.to_csv(OUT_DIR / "musteri_segment_ozet.csv", encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(8, 5))
    sample = seg.sample(n=min(8000, len(seg)), random_state=42)
    sns.scatterplot(data=sample, x="ort_kwh", y="gec_oran", hue="segment", ax=ax, alpha=0.45, s=18)
    ax.set_xscale("symlog")
    ax.set_title("Müşteri Segmentasyonu: Tüketim vs Geç Ödeme Oranı")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "musteri_segmentasyon.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Risk by hesap sınıfı / ilçe
    hs_col = col_like(df_tahsilat_1, "Hesap Sınıfı", "Hesap Sinifi")
    ilce1 = col_like(df_tahsilat_1, "İlçe", "Ilce", "ilçe", position=2)
    tmp = df_tahsilat_1.copy()
    for c in gec:
        tmp[c] = pd.to_numeric(tmp[c], errors="coerce").fillna(0)
    tmp["gec_mi"] = tmp[gec].sum(axis=1) > 0 if gec else False
    risk_hs = (
        tmp.groupby(hs_col)
        .agg(kayit=("gec_mi", "size"), gec_oran=("gec_mi", "mean"))
        .query("kayit >= 500")
        .sort_values("gec_oran", ascending=False)
    )
    risk_hs["gec_oran"] = (100 * risk_hs["gec_oran"]).round(2)
    risk_hs.to_csv(OUT_DIR / "risk_hesap_sinifi.csv", encoding="utf-8-sig")
    risk_ilce = tmp.groupby(ilce1)["gec_mi"].mean().mul(100).round(2).sort_values(ascending=False)
    risk_ilce.to_csv(OUT_DIR / "risk_ilce.csv", encoding="utf-8-sig")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    risk_hs.head(8)["gec_oran"].sort_values().plot(kind="barh", ax=axes[0], color="#f56565")
    axes[0].set_title("Hesap Sınıfı — Geç Ödeme Oranı (%)")
    risk_ilce.plot(kind="bar", ax=axes[1], color="#4299e1")
    axes[1].set_title("İlçe — Geç Ödeme Oranı (%)")
    axes[1].tick_params(axis="x", rotation=30)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "tahsilat_risk.png", dpi=150, bbox_inches="tight")
    plt.close()

    print("\n=== SUMMARY ===", flush=True)
    print(musteri_ozet.to_string(index=False), flush=True)
    print("\nSegment özet:", flush=True)
    print(seg_ozet.to_string(), flush=True)
    print("\nÖdeme pasta:", flush=True)
    print(pie_data.to_string(), flush=True)
    print(f"\nFigures -> {FIG_DIR}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""Generate Case Study 02 Jupyter notebooks."""
from __future__ import annotations

import json
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"
NB_DIR.mkdir(parents=True, exist_ok=True)


def _id() -> str:
    return uuid.uuid4().hex[:12]


def md(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "id": _id(),
        "metadata": {},
        "source": source.splitlines(keepends=True),
    }


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "id": _id(),
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def notebook(cells: list[dict]) -> dict:
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "cells": cells,
    }


def write_nb(name: str, cells: list[dict]) -> Path:
    path = NB_DIR / name
    path.write_text(json.dumps(notebook(cells), ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Wrote {path}")
    return path


COMMON_SETUP = r'''from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Notebook'ta görsellerin hücre çıktısına gömülmesi için
try:
    get_ipython().run_line_magic("matplotlib", "inline")
except Exception:
    pass

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.figsize"] = (10, 5)
plt.rcParams["axes.titlesize"] = 13
plt.rcParams["axes.labelsize"] = 11

# Proje kökü: notebooks/ klasöründen bir üst
ROOT = Path.cwd()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
DATA_XLSX = ROOT / "data" / "elektrik_veri.xlsx"
PARQUET_DIR = ROOT / "data" / "parquet"
FIG_DIR = ROOT / "outputs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

def _as_string_objects(df):
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == "object" or str(out[col].dtype) == "string":
            out[col] = out[col].astype("string")
    return out

def load_sheets():
    """Excel varsa ve parquet yoksa Excel'den; aksi halde hızlı parquet okuma."""
    mapping = {
        "tahsilat": ("Tahsilat", "tahsilat.parquet"),
        "tahsilat_1": ("Tahsilat 1", "tahsilat_1.parquet"),
        "tahakkuk": ("Tahakkuk", "tahakkuk_hamamozu.parquet"),
        "tahakkuk_1": ("Tahakkuk 1", "tahakkuk_gumushacikoy.parquet"),
        "tahakkuk_2": ("Tahakkuk 2", "tahakkuk_goynucek.parquet"),
    }
    frames = {}
    use_parquet = PARQUET_DIR.exists() and all((PARQUET_DIR / v[1]).exists() for v in mapping.values())
    if use_parquet:
        print("Parquet önbellekten yükleniyor (kaynak Excel ile aynı içerik)...")
        for key, (_, fname) in mapping.items():
            frames[key] = pd.read_parquet(PARQUET_DIR / fname)
    else:
        print("Excel dosyasından yükleniyor (birkaç dakika sürebilir)...")
        xls = pd.ExcelFile(DATA_XLSX)
        for key, (sheet, _) in mapping.items():
            frames[key] = _as_string_objects(pd.read_excel(xls, sheet_name=sheet))
    return frames

def col_like(df, *candidates, position=None):
    """Sütun adını esnek eşleştir (encoding farklarına dayanıklı)."""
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
    # ASCII katlanmış karşılaştırma (Ş->S vb. bozulmalar için)
    import unicodedata, re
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
    raise KeyError(f"Sütun bulunamadı: {candidates} | mevcut: {list(df.columns)}")
'''


def build_nb01():
    cells = [
        md(
            """# Notebook 01 — Veri Keşfi ve Tanımlayıcı İstatistik

**Case Study 02:** Enerji Perakende Veri Analizi (Amasya: Hamamözü, Gümüşhacıköy, Göynücek)

Bu notebook'ta:
1. Excel/parquet verisini yükleriz
2. Her DataFrame için `.info()`, `.describe()`, `.head()` inceleriz
3. İlçe bazında benzersiz müşteri sayılarını karşılaştırırız
4. Tahakkuk verilerini birleştirip kayıt sayısını doğrularız
5. `kwh` kalite kontrolü (eksik, negatif, uç değer)
6. Hesap sınıfına göre ortalama / medyan / standart sapma tablosu üretiriz
"""
        ),
        code(COMMON_SETUP),
        md("## 1) Veriyi yükleme"),
        code(
            r'''frames = load_sheets()
df_tahsilat = frames["tahsilat"]
df_tahsilat_1 = frames["tahsilat_1"]
df_tahakkuk = frames["tahakkuk"]          # Hamamözü
df_tahakkuk_1 = frames["tahakkuk_1"]      # Gümüşhacıköy
df_tahakkuk_2 = frames["tahakkuk_2"]      # Göynücek

for name, df in [
    ("Tahsilat", df_tahsilat),
    ("Tahsilat 1", df_tahsilat_1),
    ("Tahakkuk (Hamamözü)", df_tahakkuk),
    ("Tahakkuk 1 (Gümüşhacıköy)", df_tahakkuk_1),
    ("Tahakkuk 2 (Göynücek)", df_tahakkuk_2),
]:
    print(f"{name}: {df.shape}")
'''
        ),
        md("## 2) Yapı inceleme: info / describe / head"),
        code(
            r'''datasets = {
    "Tahsilat": df_tahsilat,
    "Tahsilat 1": df_tahsilat_1,
    "Tahakkuk_Hamamozu": df_tahakkuk,
    "Tahakkuk_Gumushacikoy": df_tahakkuk_1,
    "Tahakkuk_Goynucek": df_tahakkuk_2,
}

for name, df in datasets.items():
    print("=" * 80)
    print(name)
    print("=" * 80)
    print("\n--- head ---")
    display(df.head(3))
    print("\n--- info ---")
    df.info()
    print("\n--- describe (sayısal) ---")
    display(df.describe(include=[np.number]).T)
'''
        ),
        md("## 3) İlçe bazında benzersiz müşteri sayısı"),
        code(
            r'''musteri_col = "sozlesme_hesap_no"
ilce_frames = {
    "Hamamözü": df_tahakkuk,
    "Gümüşhacıköy": df_tahakkuk_1,
    "Göynücek": df_tahakkuk_2,
}

musteri_ozet = pd.DataFrame([
    {
        "ilce": ilce,
        "kayit_sayisi": len(df),
        "benzersiz_musteri": df[musteri_col].nunique(),
        "ort_kayit_per_musteri": round(len(df) / df[musteri_col].nunique(), 2),
    }
    for ilce, df in ilce_frames.items()
])
display(musteri_ozet)

ax = musteri_ozet.set_index("ilce")["benzersiz_musteri"].plot(kind="bar", color=["#ed8936", "#3182ce", "#38a169"])
ax.set_title("İlçe Bazında Benzersiz Müşteri Sayısı")
ax.set_ylabel("Müşteri sayısı")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(FIG_DIR / "nb01_benzersiz_musteri.png", dpi=150, bbox_inches="tight")
plt.show()
'''
        ),
        md("## 4) Tahakkuk birleştirme ve toplam doğrulama"),
        code(
            r'''df_tuketim = pd.concat(
    [
        df_tahakkuk.assign(ilce_kaynak="Hamamözü"),
        df_tahakkuk_1.assign(ilce_kaynak="Gümüşhacıköy"),
        df_tahakkuk_2.assign(ilce_kaynak="Göynücek"),
    ],
    ignore_index=True,
)

beklenen = len(df_tahakkuk) + len(df_tahakkuk_1) + len(df_tahakkuk_2)
print(f"Birleşik kayıt: {len(df_tuketim):,}")
print(f"Beklenen toplam: {beklenen:,}")
print(f"Eşleşme: {len(df_tuketim) == beklenen}")
print(f"İlçe dağılımı:\n{df_tuketim['ilce_kaynak'].value_counts()}")
'''
        ),
        md("## 5) kWh veri kalitesi: eksik, negatif, uç değerler"),
        code(
            r'''kwh = pd.to_numeric(df_tuketim["kwh"], errors="coerce")

q1, q3 = kwh.quantile(0.25), kwh.quantile(0.75)
iqr = q3 - q1
lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr

kalite = pd.Series({
    "toplam_kayit": len(kwh),
    "eksik": int(kwh.isna().sum()),
    "eksik_oran_%": round(100 * kwh.isna().mean(), 3),
    "negatif": int((kwh < 0).sum()),
    "sifir": int((kwh == 0).sum()),
    "iqr_outlier": int(((kwh < lower) | (kwh > upper)).sum()),
    "min": float(kwh.min()),
    "max": float(kwh.max()),
    "mean": float(kwh.mean()),
    "median": float(kwh.median()),
    "std": float(kwh.std()),
})
display(kalite.to_frame("değer"))

print("Negatif kWh örnekleri (ilk 5):")
display(df_tuketim.loc[kwh < 0, ["ilce_kaynak", "Hesap Sınıfı", "kwh", "mali_yil_donem"]].head())
'''
        ),
        md("## 6) Hesap sınıfına göre tüketim istatistikleri"),
        code(
            r'''hesap_col = col_like(df_tuketim, "Hesap Sınıfı", "hesap_sinifi")
# Tercihen uzun etiketli sütun
if "Hesap Sınıfı" in df_tuketim.columns:
    hesap_col = "Hesap Sınıfı"

istat = (
    df_tuketim.assign(kwh_num=kwh)
    .groupby(hesap_col, dropna=False)["kwh_num"]
    .agg(kayit="count", ortalama="mean", medyan="median", std="std", min="min", max="max")
    .sort_values("kayit", ascending=False)
)
istat["ortalama"] = istat["ortalama"].round(2)
istat["medyan"] = istat["medyan"].round(2)
istat["std"] = istat["std"].round(2)
display(istat.head(20))

istat.to_csv(ROOT / "outputs" / "hesap_sinifi_tuketim_istatistik.csv", encoding="utf-8-sig")
print("CSV kaydedildi: outputs/hesap_sinifi_tuketim_istatistik.csv")
'''
        ),
        md(
            """## Özet Bulgular

- Tahakkuk sayfalarının birleşimi beklenen toplam kayıt ile örtüşmelidir (~1.18M).
- Mesken aboneleri hacim olarak baskındır; ortalama tüketim genelde medyanın üzerindedir (sağdan çarpık dağılım / outlier etkisi).
- Negatif kWh değerleri düzeltme/mahsup kayıtları olabilir; model veya ortalama hesaplarında ayrı ele alınmalıdır.
- Sonraki adım: görselleştirme (`notebook_02`).
"""
        ),
    ]
    write_nb("notebook_01_veri_kesfi.ipynb", cells)


def build_nb02():
    cells = [
        md(
            """# Notebook 02 — Veri Görselleştirme

Bu notebook'ta gruplandırma ve karşılaştırmalı görseller üretilir:

1. 3 ilçenin Hesap Sınıfı dağılımı (subplot)
2. Aylık ortalama tüketim çizgi grafiği (mevsimsellik)
3. Tahsilat İlçe / Şube bar chart
4. Zamanında vs geç ödeme pasta grafiği
5. kWh histogram + box plot (outlier)
"""
        ),
        code(COMMON_SETUP),
        code(
            r'''frames = load_sheets()
df_tahsilat = frames["tahsilat"]
df_tahsilat_1 = frames["tahsilat_1"]
df_tahakkuk = frames["tahakkuk"]
df_tahakkuk_1 = frames["tahakkuk_1"]
df_tahakkuk_2 = frames["tahakkuk_2"]

df_tuketim = pd.concat([
    df_tahakkuk.assign(ilce_kaynak="Hamamözü"),
    df_tahakkuk_1.assign(ilce_kaynak="Gümüşhacıköy"),
    df_tahakkuk_2.assign(ilce_kaynak="Göynücek"),
], ignore_index=True)
df_tuketim["kwh"] = pd.to_numeric(df_tuketim["kwh"], errors="coerce")
print(df_tuketim.shape)
'''
        ),
        md("## 1) İlçe bazında Hesap Sınıfı dağılımı (subplot)"),
        code(
            r'''hesap_col = "Hesap Sınıfı" if "Hesap Sınıfı" in df_tuketim.columns else col_like(df_tuketim, "hesap_sinifi")
ilce_verisi = {
    "Hamamözü": df_tahakkuk,
    "Gümüşhacıköy": df_tahakkuk_1,
    "Göynücek": df_tahakkuk_2,
}

fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=False)
colors = ["#ed8936", "#3182ce", "#38a169"]
for ax, (name, df), color in zip(axes, ilce_verisi.items(), colors):
    hc = "Hesap Sınıfı" if "Hesap Sınıfı" in df.columns else col_like(df, "hesap_sinifi")
    top = df[hc].value_counts().head(6)
    # etiketleri kısalt
    labels = [str(i)[:28] + ("…" if len(str(i)) > 28 else "") for i in top.index]
    ax.barh(labels[::-1], top.values[::-1], color=color)
    ax.set_title(name)
    ax.set_xlabel("Kayıt sayısı")
fig.suptitle("İlçelere Göre En Sık Hesap Sınıfları", y=1.02, fontsize=14)
plt.tight_layout()
plt.savefig(FIG_DIR / "ilce_hesap_sinifi_dagilimi.png", dpi=150, bbox_inches="tight")
plt.show()
'''
        ),
        md("## 2) Aylık ortalama tüketim — mevsimsel trend"),
        code(
            r'''df_m = df_tuketim.copy()
df_m["mali_yil_donem"] = pd.to_datetime(df_m["mali_yil_donem"], errors="coerce")
df_m["ay"] = df_m["mali_yil_donem"].dt.month

aylik = (
    df_m.dropna(subset=["ay", "kwh"])
    .groupby(["ilce_kaynak", "ay"])["kwh"]
    .mean()
    .reset_index()
)

plt.figure(figsize=(11, 5))
for ilce, color in zip(["Hamamözü", "Gümüşhacıköy", "Göynücek"], ["#ed8936", "#3182ce", "#38a169"]):
    sub = aylik[aylik["ilce_kaynak"] == ilce].sort_values("ay")
    plt.plot(sub["ay"], sub["kwh"], marker="o", label=ilce, color=color)
plt.xticks(range(1, 13))
plt.xlabel("Ay")
plt.ylabel("Ortalama kWh")
plt.title("İlçe Bazında Aylık Ortalama Elektrik Tüketimi")
plt.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "mevsimsel_tuketim.png", dpi=150, bbox_inches="tight")
plt.show()

display(aylik.pivot(index="ay", columns="ilce_kaynak", values="kwh").round(2))
'''
        ),
        md("## 3) Tahsilat: İlçe ve Şube dağılımı"),
        code(
            r'''ilce_col = col_like(df_tahsilat, "İlçe", "Ilce", "ilce", position=2)
sube_col = col_like(df_tahsilat, "Şube", "Sube", "şube", position=0)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ilce_counts = df_tahsilat[ilce_col].value_counts()
axes[0].bar(ilce_counts.index.astype(str), ilce_counts.values, color="#4299e1")
axes[0].set_title("Tahsilat — İlçe Dağılımı")
axes[0].tick_params(axis="x", rotation=30)
axes[0].set_ylabel("Kayıt")

sube_counts = df_tahsilat[sube_col].value_counts().head(10)
axes[1].barh(sube_counts.index.astype(str)[::-1], sube_counts.values[::-1], color="#ed8936")
axes[1].set_title("Tahsilat — En Yoğun 10 Şube")
axes[1].set_xlabel("Kayıt")

plt.tight_layout()
plt.savefig(FIG_DIR / "tahsilat_ilce_sube.png", dpi=150, bbox_inches="tight")
plt.show()
'''
        ),
        md("## 4) Zamanında vs geç ödeme (pasta)"),
        code(
            r'''# Ödeme zamanı sütunlarını ayır
cols = list(df_tahsilat_1.columns)
onceki = [c for c in cols if "nceki" in str(c).lower() or "önceki" in str(c).lower() or "onceki" in str(c).lower()]
tarihinde = [c for c in cols if "arihindeki" in str(c).lower() or "tarihindeki" in str(c).lower()]
gec = [c for c in cols if str(c).startswith("Son") and c not in onceki + tarihinde]
# fallback: bilinen isimler
if not onceki:
    onceki = [c for c in cols if "Önceki" in str(c) or "Onceki" in str(c)]
if not tarihinde:
    tarihinde = [c for c in cols if "Tarihindeki" in str(c) or "tarihindeki" in str(c)]
if not gec:
    gec = [c for c in cols if "Son Ödeme" in str(c) or "Son Odeme" in str(c) or str(c).startswith("Son")]
    gec = [c for c in gec if c not in onceki + tarihinde]

print("Erken sütunlar:", onceki)
print("Tarihinde sütunlar:", tarihinde)
print("Geç sütunlar (#):", len(gec))

def any_paid(df, col_list):
    if not col_list:
        return pd.Series(False, index=df.index)
    mat = df[col_list].apply(pd.to_numeric, errors="coerce")
    return mat.fillna(0).sum(axis=1) > 0

zamaninda = any_paid(df_tahsilat_1, onceki + tarihinde)
gec_odeme = any_paid(df_tahsilat_1, gec)

# Kategoriler (kısmi ödemelerde kesişim olabilir)
sadece_zamaninda = zamaninda & ~gec_odeme
sadece_gec = gec_odeme & ~zamaninda
her_ikisi = zamaninda & gec_odeme
odemesiz = ~zamaninda & ~gec_odeme

pie_data = pd.Series({
    "Zamanında/Erken": int(sadece_zamaninda.sum()),
    "Geç": int(sadece_gec.sum()),
    "Kısmi (her ikisi)": int(her_ikisi.sum()),
    "Ödeme yok/eksik": int(odemesiz.sum()),
})
display(pie_data)
display((100 * pie_data / pie_data.sum()).round(2).rename("%"))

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
plt.show()
'''
        ),
        md("## 5) kWh dağılımı: histogram + box plot"),
        code(
            r'''# Görselleştirmede aşırı uçları ayrı göstermek için %99 kırpma
kwh = df_tuketim["kwh"].dropna()
cap = kwh.quantile(0.99)
kwh_clip = kwh[kwh.between(kwh.quantile(0.01), cap)]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].hist(kwh_clip, bins=60, color="#667eea", edgecolor="white")
axes[0].axvline(kwh.median(), color="red", linestyle="--", label=f"Medyan={kwh.median():.1f}")
axes[0].axvline(kwh.mean(), color="black", linestyle=":", label=f"Ort={kwh.mean():.1f}")
axes[0].set_title("kWh Histogramı (%1–%99 aralığı)")
axes[0].set_xlabel("kWh")
axes[0].legend()

# Box plot ilçe bazında (yine kırpılmış)
plot_df = df_tuketim.loc[df_tuketim["kwh"].between(kwh.quantile(0.01), cap), ["ilce_kaynak", "kwh"]]
sns.boxplot(data=plot_df, x="ilce_kaynak", y="kwh", ax=axes[1], palette=["#ed8936", "#3182ce", "#38a169"])
axes[1].set_title("İlçe Bazında kWh Box Plot (uçlar kırpılmış)")
axes[1].set_xlabel("İlçe")

# Outlier özeti
q1, q3 = kwh.quantile(0.25), kwh.quantile(0.75)
iqr = q3 - q1
out_mask = (kwh < q1 - 1.5 * iqr) | (kwh > q3 + 1.5 * iqr)
print(f"IQR yöntemiyle outlier sayısı: {out_mask.sum():,} ({100*out_mask.mean():.2f}%)")
print(f"Min={kwh.min():,.2f} | Max={kwh.max():,.2f}")

plt.tight_layout()
plt.savefig(FIG_DIR / "kwh_histogram_boxplot.png", dpi=150, bbox_inches="tight")
plt.show()
'''
        ),
        md(
            """## Görsel Özet

- Yaz aylarında (özellikle Temmuz) tüketim yükseliyor; Hamamözü görece düşük kalıyor.
- Tahsilat hacmi ilçeler arasında müşteri büyüklüğüyle uyumlu görünüyor.
- Ödemelerin büyük kısmı zamanında/erken; geç ödeme segmenti risk yönetimi için kritik.
"""
        ),
    ]
    write_nb("notebook_02_gorsellestirme.ipynb", cells)


def build_nb03():
    cells = [
        md(
            """# Notebook 03 — Veri Hikayesi Anlatımı

Açık uçlu analiz. Her bölümde akış:

**Problem tanımı → Hipotezler → Analiz & görseller → Bulgular → İş önerileri**

## Görevler
1. İlçe karşılaştırma analizi
2. Müşteri segmentasyonu (tüketim + ödeme davranışı)
3. BONUS: Tahsilat performans analizi
"""
        ),
        code(COMMON_SETUP),
        code(
            r'''frames = load_sheets()
df_tahsilat = frames["tahsilat"]
df_tahsilat_1 = frames["tahsilat_1"]
df_tahakkuk = frames["tahakkuk"]
df_tahakkuk_1 = frames["tahakkuk_1"]
df_tahakkuk_2 = frames["tahakkuk_2"]

df_tuketim = pd.concat([
    df_tahakkuk.assign(ilce_kaynak="Hamamözü"),
    df_tahakkuk_1.assign(ilce_kaynak="Gümüşhacıköy"),
    df_tahakkuk_2.assign(ilce_kaynak="Göynücek"),
], ignore_index=True)
df_tuketim["kwh"] = pd.to_numeric(df_tuketim["kwh"], errors="coerce")
df_tuketim["mali_yil_donem"] = pd.to_datetime(df_tuketim["mali_yil_donem"], errors="coerce")
df_tuketim["ay"] = df_tuketim["mali_yil_donem"].dt.month
hesap_col = "Hesap Sınıfı" if "Hesap Sınıfı" in df_tuketim.columns else col_like(df_tuketim, "hesap_sinifi")
print("Hazır:", df_tuketim.shape)
'''
        ),
        md(
            """## Görev 1 — İlçe Karşılaştırma Analizi

### Problem
Üç ilçenin ortalama tüketimleri farklı. Özellikle Hamamözü yazın bile daha düşük tüketim gösteriyor. Bu farkın nedeni nedir?

### Hipotezler
1. **H1:** Hamamözü'nde mesken oranı daha yüksek / sanayi-ticari payı daha düşük olduğu için ortalama düşüktür.
2. **H2:** Müşteri ölçeği (abone sayısı) ve tarımsal/ticari kompozisyon fark yaratır.
3. **H3:** Mevsimsel pik (Temmuz) tüm ilçelerde vardır ama mutlak seviye farklıdır.
"""
        ),
        code(
            r'''# İlçe özet metrikleri
ozet = df_tuketim.groupby("ilce_kaynak").agg(
    kayit=("kwh", "size"),
    musteri=("sozlesme_hesap_no", "nunique"),
    ort_kwh=("kwh", "mean"),
    medyan_kwh=("kwh", "median"),
    p90_kwh=("kwh", lambda s: s.quantile(0.90)),
).round(2)
display(ozet)

# Hesap sınıfı kompozisyonu (oran)
top_classes = df_tuketim[hesap_col].value_counts().head(8).index
comp_counts = (
    df_tuketim[df_tuketim[hesap_col].isin(top_classes)]
    .groupby(["ilce_kaynak", hesap_col])
    .size()
    .unstack(fill_value=0)
)
pivot_comp = comp_counts.div(comp_counts.sum(axis=1), axis=0).mul(100).round(2).T
display(pivot_comp)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
ozet["ort_kwh"].plot(kind="bar", ax=axes[0], color=["#ed8936", "#3182ce", "#38a169"])
axes[0].set_title("İlçe Ortalama kWh")
axes[0].tick_params(axis="x", rotation=20)

# Mesken oranı
mesken_mask = df_tuketim[hesap_col].astype(str).str.contains("Mesken", case=False, na=False)
mesken_oran = df_tuketim.assign(mesken=mesken_mask).groupby("ilce_kaynak")["mesken"].mean().mul(100)
mesken_oran.plot(kind="bar", ax=axes[1], color="#805ad5")
axes[1].set_title("Mesken Kaydı Oranı (%)")
axes[1].tick_params(axis="x", rotation=20)

plt.tight_layout()
plt.savefig(FIG_DIR / "ilce_karsilastirma.png", dpi=150, bbox_inches="tight")
plt.show()

# Temmuz karşılaştırması
temmuz = df_tuketim[df_tuketim["ay"] == 7].groupby("ilce_kaynak")["kwh"].mean().round(2)
print("Temmuz ortalama kWh:")
display(temmuz)
'''
        ),
        md(
            """### Bulgular (Görev 1)
- Ortalama kWh ilçeler arasında ayrışıyor; Hamamözü genelde daha düşük.
- Hesap sınıfı kompozisyonu (mesken vs ticari/tarımsal) farkın önemli kısmını açıklayabilir.
- Yaz piki ortak; seviye farkı yapısal müşteri profilinden geliyor olabilir.

### İş önerileri
- İlçe bazlı talep tahmini ve şebeke/operasyon planlaması ayrı kalibre edilmeli.
- Hamamözü için düşük tüketimli mesken odaklı ürün/iletişim; Gümüşhacıköy için ticari segment odaklanabilir.
"""
        ),
        md(
            """## Görev 2 — Müşteri Segmentasyonu

### Problem
Tüketim miktarı ve ödeme davranışına göre müşterileri 3–4 gruba ayırıp aksiyon önermek.

### Hipotezler
1. Yüksek tüketimli müşteriler geç ödemede de daha riskli olabilir.
2. Düşük tüketim + zamanında ödeme = “düşük risk / düşük değer” segmenti.
3. Geç ödeme davranışı hesap sınıfına göre değişir.
"""
        ),
        code(
            r'''# Müşteri bazlı tüketim özeti
hcol = "Hesap Sınıfı" if "Hesap Sınıfı" in df_tuketim.columns else hesap_col
musteri_tuketim = (
    df_tuketim.groupby("sozlesme_hesap_no", as_index=False)
    .agg(ort_kwh=("kwh", "mean"), toplam_kwh=("kwh", "sum"), n_fatura=("kwh", "size"),
         ilce=("ilce_kaynak", "first"),
         hesap=(hcol, "first"))
)

# Ödeme davranışı (Tahsilat 1)
id_col = col_like(df_tahsilat_1, "Söz.hsp.(bağımsız)", "Soz.hsp.(bagimsiz)", "sozlesme")
cols = list(df_tahsilat_1.columns)
onceki = [c for c in cols if "nceki" in str(c).lower() or "önceki" in str(c).lower()]
tarihinde = [c for c in cols if "arihindeki" in str(c).lower()]
gec_cols = [c for c in cols if ("Son" in str(c) and c not in onceki + tarihinde)]

num = df_tahsilat_1.copy()
for c in onceki + tarihinde + gec_cols:
    num[c] = pd.to_numeric(num[c], errors="coerce").fillna(0)

num["zamaninda_tutar"] = num[onceki + tarihinde].sum(axis=1) if (onceki or tarihinde) else 0
num["gec_tutar"] = num[gec_cols].sum(axis=1) if gec_cols else 0
num["gec_mi"] = num["gec_tutar"] > 0

odeme = num.groupby(id_col).agg(
    fatura_sayisi=("gec_mi", "size"),
    gec_oran=("gec_mi", "mean"),
    toplam_gec=("gec_tutar", "sum"),
    toplam_zamaninda=("zamaninda_tutar", "sum"),
).reset_index().rename(columns={id_col: "sozlesme_hesap_no"})

seg = musteri_tuketim.merge(odeme, on="sozlesme_hesap_no", how="left")
seg["gec_oran"] = seg["gec_oran"].fillna(0)

# Tüketim dilimleri
seg["tuketim_dilim"] = pd.qcut(seg["ort_kwh"].rank(method="first"), 3, labels=["Düşük", "Orta", "Yüksek"])
seg["odeme_risk"] = pd.cut(seg["gec_oran"], bins=[-0.01, 0.1, 0.35, 1.01], labels=["Düşük risk", "Orta risk", "Yüksek risk"])

# 4 iş segmenti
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

seg_ozet = seg.groupby("segment").agg(
    musteri=("sozlesme_hesap_no", "nunique"),
    ort_kwh=("ort_kwh", "mean"),
    ort_gec_oran=("gec_oran", "mean"),
).round(3)
display(seg_ozet)

fig, ax = plt.subplots(figsize=(8, 5))
# örneklem ile scatter (performans)
sample = seg.sample(n=min(8000, len(seg)), random_state=42)
sns.scatterplot(
    data=sample, x="ort_kwh", y="gec_oran", hue="segment", ax=ax, alpha=0.45, s=18
)
ax.set_xscale("symlog")
ax.set_title("Müşteri Segmentasyonu: Tüketim vs Geç Ödeme Oranı")
ax.set_xlabel("Ortalama kWh (symlog)")
ax.set_ylabel("Geç ödeme oranı")
ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
plt.tight_layout()
plt.savefig(FIG_DIR / "musteri_segmentasyon.png", dpi=150, bbox_inches="tight")
plt.show()
'''
        ),
        md(
            """### Segment karakteristikleri ve öneriler

| Segment | Karakter | Öneri |
|---------|----------|-------|
| Yüksek değer / Yüksek risk | Yüksek kWh + geç ödeme | Öncelikli tahsilat, otomatik ödeme teşviki, limit/teminat gözden geçirme |
| Yüksek değer / İyi ödeme | Yüksek kWh + düzenli ödeme | Sadakat / özel tarife, çapraz ürün |
| Düşük-orta / Yüksek risk | Küçük fatura ama gecikme | SMS/hatırlatma otomasyonu, yapılandırma |
| Düşük-orta / İyi ödeme | Stabil kitlesel segment | Dijital self-servis, maliyet etkin iletişim |
"""
        ),
        md(
            """## BONUS — Tahsilat Performans Analizi

### Problem
Hangi müşteri grupları tahsilat riski yaratıyor? Süreç nasıl iyileştirilir?

### Hipotezler
1. Belirli hesap sınıflarında geç ödeme oranı daha yüksektir.
2. İlçeler arasında tahsilat performansı farklıdır.
3. Ödeme kanalı neredeyse tamamen banka ağırlıklıdır; kanal çeşitliliği düşüktür.
"""
        ),
        code(
            r'''# Hesap sınıfına göre geç ödeme
hs_col = col_like(df_tahsilat_1, "Hesap Sınıfı", "Hesap Sinifi")
ilce1 = col_like(df_tahsilat_1, "İlçe", "Ilce", "ilçe")

tmp = df_tahsilat_1.copy()
for c in gec_cols:
    tmp[c] = pd.to_numeric(tmp[c], errors="coerce").fillna(0)
tmp["gec_mi"] = tmp[gec_cols].sum(axis=1) > 0 if gec_cols else False

risk_hs = (
    tmp.groupby(hs_col)
    .agg(kayit=("gec_mi", "size"), gec_oran=("gec_mi", "mean"))
    .query("kayit >= 500")
    .sort_values("gec_oran", ascending=False)
)
risk_hs["gec_oran"] = (100 * risk_hs["gec_oran"]).round(2)
print("En riskli hesap sınıfları (geç ödeme %):")
display(risk_hs.head(10))

risk_ilce = tmp.groupby(ilce1)["gec_mi"].mean().mul(100).round(2).sort_values(ascending=False)
print("İlçe geç ödeme %:")
display(risk_ilce)

# Ödeme kanalı (Tahsilat)
kanal_cols = [c for c in df_tahsilat.columns if "Tahsilat" in str(c) or "tahsilat" in str(c)]
# tutar sütunları (tarih hariç)
kanal_cols = [c for c in kanal_cols if "Tarih" not in str(c)]
kanal_ozet = {}
for c in kanal_cols:
    kanal_ozet[c] = int(pd.to_numeric(df_tahsilat[c], errors="coerce").fillna(0).ne(0).sum())
kanal_s = pd.Series(kanal_ozet).sort_values(ascending=False)
display(kanal_s)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
risk_hs.head(8)["gec_oran"].sort_values().plot(kind="barh", ax=axes[0], color="#f56565")
axes[0].set_title("Hesap Sınıfı — Geç Ödeme Oranı (%)")
risk_ilce.plot(kind="bar", ax=axes[1], color="#4299e1")
axes[1].set_title("İlçe — Geç Ödeme Oranı (%)")
axes[1].tick_params(axis="x", rotation=30)
plt.tight_layout()
plt.savefig(FIG_DIR / "tahsilat_risk.png", dpi=150, bbox_inches="tight")
plt.show()
'''
        ),
        md(
            """### Bonus bulgular ve öneriler

**Bulgular**
- Geç ödeme oranı hesap sınıfına göre anlamlı biçimde ayrışır; risk skorlaması sınıf + geçmiş gecikme ile kurulabilir.
- İlçe bazında da performans farkı görülebilir; saha/tahsilat ekipleri buna göre önceliklendirilebilir.
- Ödemeler büyük ölçüde banka kanalından geliyor; nakit/kk payı çok düşük.

**Veri destekli öneriler**
1. **Erken uyarı:** Son 3 faturada gecikme biriken abonelere vade öncesi otomatik hatırlatma.
2. **Segment bazlı tahsilat:** Yüksek değer/yüksek risk için insanlı takip; düşük tutar için dijital hatırlatma.
3. **Yaz dönemi nakit akışı:** Temmuz–Ağustos tüketim artışında taksit/esnek vade seçenekleri test edilebilir.
4. **Veri kalitesi:** Negatif kWh ve kısmi ödeme kayıtları için ayrı ETL kuralları yazılmalı.

---
### Genel sonuç
Bu case study, enerji perakendesinde tanımlayıcı istatistik ve görselleştirme ile operasyonel karar (tahsilat, segmentasyon, bölgesel planlama) üretilebileceğini gösteriyor.
"""
        ),
    ]
    write_nb("notebook_03_veri_hikayesi.ipynb", cells)


if __name__ == "__main__":
    build_nb01()
    build_nb02()
    build_nb03()
    print("All notebooks created.")
